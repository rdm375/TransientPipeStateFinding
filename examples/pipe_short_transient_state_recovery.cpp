// SPDX-License-Identifier: AGPL-3.0-only
#include "pipe_state/initializer_seed.hpp"
#include "pipe_state/model.hpp"
#include "pipe_state/steady_state.hpp"

#include "asdole/adaptive.hpp"
#include "asdole/matrix_free_differentiation.hpp"
#include "thermomodel/methane_caloric.hpp"
#include "thermomodel/peng_robinson.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr double final_time = 600.0;
constexpr double pulse_start = 601.0;
constexpr double pulse_end = 1'201.0;
constexpr double prehistory_duration = 300.0;
constexpr double nominal_flow = 100.0;
constexpr double pulse_flow = 102.0;
constexpr double pressure_sigma_pa = 1000.0;
constexpr double inlet_flow_sigma_kg_s = 1.0;
constexpr double theta = 0.65;
constexpr double observation_interval = 3.0;
constexpr int default_maximum_optimizer_iterations = 100;
constexpr std::size_t lbfgs_history = 6;

struct WindowAdequacyOptions {
    double checkpoint_interval_s{60.0};
    double prior_relative_sigma{0.01};
    double target_posterior_std_ratio{0.5};
    double target_coordinate_coverage{0.9};
};

struct WindowAdequacyPoint {
    double horizon_s{};
    std::size_t observation_count{};
    double overall_rms_posterior_std_ratio{};
    double mass_rms_posterior_std_ratio{};
    double flow_rms_posterior_std_ratio{};
    double mass_coordinate_coverage{};
    double flow_coordinate_coverage{};
    bool adequate{};
};

constexpr std::array<double, 8> anchor_times{
    150.0, 300.0, 450.0, 600.0, 900.0, 1'200.0, 1'500.0, 1'800.0};
std::vector<double> integration_targets(double horizon)
{
    std::vector<double> result{horizon, pulse_start, pulse_end};
    for (const double anchor : anchor_times)
        if (anchor <= horizon) result.push_back(anchor);
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

struct Observation {
    double outlet_pressure{};
    double inlet_flow{};
};

struct ObservationSample {
    double time{};
    std::size_t left_node{};
    std::size_t right_node{};
    double right_weight{};
};

struct ForwardRun {
    std::vector<double> times;
    std::vector<asdole::Vector> states;
    std::vector<double> step_flows;
    std::vector<asdole::MatrixFreeStepStages> step_stages;
    std::size_t accepted_steps{};
    std::size_t rejected_steps{};
};

using CachedDerivativeMap = std::unordered_map<
    const double*, pipe_state::IsothermalPipeModel::CachedStateDerivatives>;

double dot(std::span<const double> a, std::span<const double> b)
{
    if (a.size() != b.size()) throw std::invalid_argument("dot-product size mismatch");
    double value = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) value += a[i] * b[i];
    return value;
}

double norm(std::span<const double> x)
{
    return std::sqrt(dot(x, x));
}

double flow_at(double time)
{
    return time < pulse_start ? nominal_flow
        : (time < pulse_end ? pulse_flow : nominal_flow);
}

asdole::GmresOptions linear_options()
{
    asdole::GmresOptions options;
    options.relative_tolerance = 1.0e-11;
    options.absolute_tolerance = 1.0e-13;
    return options;
}

asdole::MatrixFreeStepper make_stepper(
    const pipe_state::IsothermalPipeModel& model, double flow,
    const CachedDerivativeMap* cached_derivatives = nullptr)
{
    const auto rhs = [&model, flow](auto state, auto value) {
        model.scaled_rhs(state, value, flow);
    };
    const auto jacobian = [&model, flow, cached_derivatives](auto state, auto direction, auto value) {
        if (cached_derivatives) {
            const auto found = cached_derivatives->find(state.data());
            if (found == cached_derivatives->end())
                throw std::logic_error("no cached pipe derivatives for trajectory state");
            found->second.jacobian_action(direction, value);
            return;
        }
        model.scaled_jacobian_action(state, direction, value, flow);
    };
    return asdole::MatrixFreeStepper(rhs, jacobian, theta, linear_options());
}

asdole::MatrixFreeDerivativeActions make_derivatives(
    const pipe_state::IsothermalPipeModel& model, double flow,
    const CachedDerivativeMap* cached_derivatives = nullptr)
{
    return {
        [&model, flow, cached_derivatives](auto state, auto cotangent, auto value) {
            if (cached_derivatives) {
                const auto found = cached_derivatives->find(state.data());
                if (found == cached_derivatives->end())
                    throw std::logic_error("no cached pipe derivatives for trajectory state");
                found->second.jacobian_transpose_action(cotangent, value);
                return;
            }
            model.scaled_jacobian_transpose_action(state, cotangent, value, flow);
        },
        [&model, flow, cached_derivatives](auto state, auto direction, auto vector, auto value) {
            if (cached_derivatives) {
                const auto found = cached_derivatives->find(state.data());
                if (found == cached_derivatives->end())
                    throw std::logic_error("no cached pipe derivatives for trajectory state");
                found->second.jacobian_directional_action(direction, vector, value);
                return;
            }
            model.scaled_jacobian_directional_action(
                state, direction, vector, value, flow);
        },
        [&model, flow, cached_derivatives](auto state, auto left, auto right) {
            if (cached_derivatives) {
                const auto found = cached_derivatives->find(state.data());
                if (found == cached_derivatives->end())
                    throw std::logic_error("no cached pipe derivatives for trajectory state");
                return found->second.hessian_bilinear_pullback(left, right);
            }
            return model.scaled_hessian_bilinear_pullback(
                state, left, right, flow);
        }};
}

ForwardRun generate_truth(
    const pipe_state::IsothermalPipeModel& model,
    std::span<const double> initial_state,
    bool prehistory = false,
    double analysis_horizon = final_time)
{
    asdole::AdaptiveOptions adaptive;
    adaptive.absolute_tolerance = 1.0e-8;
    adaptive.relative_tolerance = 1.0e-6;
    adaptive.maximum_step = 60.0;
    const asdole::StepSizeController controller(theta, adaptive);

    ForwardRun run;
    asdole::Vector state(initial_state.begin(), initial_state.end());
    run.times.push_back(0.0);
    run.states.push_back(state);
    double time = 0.0;
    double h = 0.1;
    std::size_t target_index = 0;
    std::size_t attempts = 0;
    const double horizon = prehistory ? prehistory_duration : analysis_horizon;
    const std::vector<double> targets = prehistory
        ? std::vector<double>{prehistory_duration} : integration_targets(analysis_horizon);
    const auto flow_schedule = [prehistory](double t) {
        return prehistory ? pulse_flow : flow_at(t);
    };
    double active_flow = flow_schedule(time);
    auto stepper = make_stepper(model, active_flow);
    while (time < horizon) {
        if (++attempts > 100'000)
            throw std::runtime_error("transient truth run exceeded attempt limit");
        while (target_index < targets.size() &&
               targets[target_index] <= time + 1.0e-10)
            ++target_index;
        if (target_index == targets.size()) break;
        const double stop_time = targets[target_index];
        const double remaining = stop_time - time;
        h = std::min(h, remaining);
        const double current_flow = flow_schedule(time);
        if (current_flow != active_flow) {
            active_flow = current_flow;
            stepper = make_stepper(model, active_flow);
        }
        const auto trial = stepper.step(state, h);
        const auto decision = controller.assess(state, trial.step, h);
        if (decision.accept) {
            state = trial.step.state;
            time = h == remaining ? stop_time : time + h;
            run.times.push_back(time);
            run.states.push_back(state);
            run.step_flows.push_back(active_flow);
            ++run.accepted_steps;
        } else {
            ++run.rejected_steps;
        }
        if (!decision.accept && h <= adaptive.minimum_step * (1.0 + 1.0e-12))
            throw std::runtime_error("transient truth run reached minimum step");
        h = decision.next_step;
    }
    if (run.times.empty() || std::abs(run.times.back() - horizon) > 1.0e-8)
        throw std::runtime_error("transient truth run did not reach its horizon");
    return run;
}

ForwardRun replay_fixed_grid(
    const pipe_state::IsothermalPipeModel& model,
    std::span<const double> initial_state,
    const ForwardRun& reference,
    std::size_t first_node)
{
    if (first_node >= reference.times.size() ||
        reference.step_flows.size() + 1 != reference.times.size())
        throw std::invalid_argument("invalid frozen trajectory slice");
    ForwardRun run;
    run.times.assign(reference.times.begin() + static_cast<std::ptrdiff_t>(first_node),
                     reference.times.end());
    run.states.reserve(run.times.size());
    run.states.emplace_back(initial_state.begin(), initial_state.end());
    run.step_flows.assign(
        reference.step_flows.begin() + static_cast<std::ptrdiff_t>(first_node),
        reference.step_flows.end());
    asdole::Vector state(initial_state.begin(), initial_state.end());
    std::unique_ptr<asdole::MatrixFreeStepper> stepper;
    double active_flow = std::numeric_limits<double>::quiet_NaN();
    for (std::size_t k = 0; k < run.step_flows.size(); ++k) {
        const double flow = run.step_flows[k];
        if (flow != active_flow) {
            active_flow = flow;
            stepper = std::make_unique<asdole::MatrixFreeStepper>(
                make_stepper(model, flow));
        }
        const double h = run.times[k + 1] - run.times[k];
        auto stages = stepper->step_stages(state, h);
        state = stages.state;
        run.step_stages.push_back(std::move(stages));
        run.states.push_back(state);
    }
    return run;
}

std::vector<Observation> observe(
    const ForwardRun& run,
    const pipe_state::IsothermalPipeModel& model,
    std::span<const ObservationSample> samples)
{
    std::vector<Observation> result;
    result.reserve(samples.size());
    for (const auto& sample : samples) {
        if (sample.left_node >= run.states.size() ||
            sample.right_node >= run.states.size())
            throw std::out_of_range("observation node is outside the trajectory");
        asdole::Vector state(run.states[sample.left_node].size());
        const double left_weight = 1.0 - sample.right_weight;
        for (std::size_t i = 0; i < state.size(); ++i)
            state[i] = left_weight * run.states[sample.left_node][i] +
                sample.right_weight * run.states[sample.right_node][i];
        const auto physical = model.decode(model.unscale_state(state));
        result.push_back({physical.pressure.back(), physical.flow.front()});
    }
    return result;
}

std::vector<ObservationSample> observation_samples(
    const ForwardRun& run, double horizon)
{
    std::vector<double> sample_times;
    for (double time = 0.0; time <= horizon + 1.0e-9;
         time += observation_interval)
        sample_times.push_back(std::min(time, horizon));
    if (sample_times.empty() || std::abs(sample_times.back() - horizon) > 1.0e-9)
        sample_times.push_back(horizon);

    std::vector<ObservationSample> result;
    result.reserve(sample_times.size());
    for (const double time : sample_times) {
        const auto right = std::lower_bound(run.times.begin(), run.times.end(), time);
        if (right == run.times.end())
            throw std::runtime_error("fixed observation time exceeds the trajectory");
        const std::size_t right_node = static_cast<std::size_t>(right - run.times.begin());
        if (std::abs(*right - time) <= 1.0e-8) {
            result.push_back({time, right_node, right_node, 0.0});
        } else {
            if (right_node == 0)
                throw std::runtime_error("fixed observation time precedes the trajectory");
            const std::size_t left_node = right_node - 1;
            const double span = run.times[right_node] - run.times[left_node];
            const double right_weight = (time - run.times[left_node]) / span;
            result.push_back({time, left_node, right_node, right_weight});
        }
    }
    return result;
}

struct LinearizedSegment {
    std::size_t first_step{};
    std::vector<asdole::Vector> states;
    std::vector<double> step_sizes;
    CachedDerivativeMap cached_derivatives;
    std::unique_ptr<asdole::MatrixFreeStepper> stepper;
    std::unique_ptr<asdole::MatrixFreeTrajectoryLinearization> trajectory;
};

struct StepReference {
    const LinearizedSegment* segment{};
    std::size_t local_step{};
};

class CompositeSensitivity {
public:
    CompositeSensitivity(
        const pipe_state::IsothermalPipeModel& model,
        const ForwardRun& run,
        std::span<const ObservationSample> samples,
        bool cache_state_derivatives = false)
        : model_(model), run_(run),
          samples_(samples.begin(), samples.end()),
          pressure_gradients_(samples.size())
    {
        if (run.step_flows.size() + 1 != run.states.size() ||
            run.step_stages.size() != run.step_flows.size())
            throw std::invalid_argument("trajectory step and state counts differ");
        const std::size_t n = model.configuration().cells;
        for (std::size_t sample = 0; sample < samples_.size(); ++sample) {
            const auto& location = samples_[sample];
            if (location.left_node >= run.states.size() ||
                location.right_node >= run.states.size())
                throw std::out_of_range("observation node is outside the trajectory");
            asdole::Vector state(run.states[location.left_node].size());
            const double left_weight = 1.0 - location.right_weight;
            for (std::size_t i = 0; i < state.size(); ++i)
                state[i] = left_weight * run.states[location.left_node][i] +
                    location.right_weight * run.states[location.right_node][i];
            pressure_gradients_[sample] = model.scaled_pressure_observation_gradient(
                state, n);
        }

        step_references_.resize(run.step_flows.size());
        std::size_t begin = 0;
        while (begin < run.step_flows.size()) {
            const double flow = run.step_flows[begin];
            std::size_t end = begin + 1;
            while (end < run.step_flows.size() && run.step_flows[end] == flow) ++end;
            auto segment = std::make_unique<LinearizedSegment>();
            segment->first_step = begin;
            segment->states.assign(
                run.states.begin() + static_cast<std::ptrdiff_t>(begin),
                run.states.begin() + static_cast<std::ptrdiff_t>(end + 1));
            segment->step_sizes.reserve(end - begin);
            for (std::size_t k = begin; k < end; ++k)
                segment->step_sizes.push_back(run.times[k + 1] - run.times[k]);
            if (cache_state_derivatives) {
                for (std::size_t k = 0; k < segment->step_sizes.size(); ++k) {
                    const auto& state = segment->states[k];
                    segment->cached_derivatives.emplace(
                        state.data(), model.cache_state_derivatives(state, flow));
                }
            }
            const auto* derivative_cache = cache_state_derivatives
                ? &segment->cached_derivatives : nullptr;
            segment->stepper = std::make_unique<asdole::MatrixFreeStepper>(
                make_stepper(model, flow, derivative_cache));
            std::vector<asdole::MatrixFreeStepStages> cached_stages(
                run.step_stages.begin() + static_cast<std::ptrdiff_t>(begin),
                run.step_stages.begin() + static_cast<std::ptrdiff_t>(end));
            segment->trajectory = std::make_unique<asdole::MatrixFreeTrajectoryLinearization>(
                *segment->stepper,
                make_derivatives(model, flow, derivative_cache),
                segment->states, segment->step_sizes, std::move(cached_stages));
            const auto* segment_pointer = segment.get();
            segments_.push_back(std::move(segment));
            for (std::size_t k = 0; k < end - begin; ++k)
                step_references_[begin + k] = {segment_pointer, k};
            begin = end;
        }
    }

    [[nodiscard]] std::size_t input_dimension() const noexcept
    {
        return model_.state_size();
    }

    [[nodiscard]] std::size_t output_dimension() const noexcept
    {
        return 2 * samples_.size();
    }

    struct DirectionAction {
        asdole::Vector observations;
        std::vector<asdole::Vector> state_tangents;
    };

    [[nodiscard]] DirectionAction apply_with_state_tangents(
        std::span<const double> direction) const
    {
        if (direction.size() != input_dimension())
            throw std::invalid_argument("TLM direction has wrong state dimension");
        DirectionAction action;
        action.state_tangents.resize(run_.states.size());
        auto& tangent = action.state_tangents;
        tangent[0].assign(direction.begin(), direction.end());
        for (std::size_t k = 0; k < step_references_.size(); ++k) {
            const auto& ref = step_references_[k];
            tangent[k + 1] = ref.segment->trajectory->apply_step(
                tangent[k], ref.local_step);
        }
        auto& observations = action.observations;
        observations.reserve(output_dimension());
        const std::size_t n = model_.configuration().cells;
        const double flow_scale = model_.configuration().flow_state_scale;
        for (std::size_t sample = 0; sample < samples_.size(); ++sample) {
            const auto& location = samples_[sample];
            const double left_weight = 1.0 - location.right_weight;
            double pressure_tangent = left_weight *
                dot(pressure_gradients_[sample], tangent[location.left_node]);
            double flow_tangent = left_weight * tangent[location.left_node][n];
            if (location.right_node != location.left_node) {
                pressure_tangent += location.right_weight *
                    dot(pressure_gradients_[sample], tangent[location.right_node]);
                flow_tangent += location.right_weight * tangent[location.right_node][n];
            }
            observations.push_back(pressure_tangent);
            observations.push_back(flow_scale * flow_tangent);
        }
        return action;
    }

    [[nodiscard]] asdole::Vector apply(std::span<const double> direction) const
    {
        return apply_with_state_tangents(direction).observations;
    }

    [[nodiscard]] asdole::Vector transpose_apply(
        std::span<const double> cotangent) const
    {
        if (cotangent.size() != output_dimension())
            throw std::invalid_argument("adjoint cotangent has wrong observation dimension");
        const std::size_t n = model_.configuration().cells;
        const double flow_scale = model_.configuration().flow_state_scale;
        std::vector<asdole::Vector> loads(
            run_.states.size(), asdole::Vector(input_dimension(), 0.0));
        for (std::size_t sample = 0; sample < samples_.size(); ++sample) {
            const auto& location = samples_[sample];
            const double left_weight = 1.0 - location.right_weight;
            for (std::size_t i = 0; i < input_dimension(); ++i)
                loads[location.left_node][i] += left_weight *
                    cotangent[2 * sample] * pressure_gradients_[sample][i];
            loads[location.left_node][n] += left_weight *
                cotangent[2 * sample + 1] * flow_scale;
            if (location.right_node != location.left_node) {
                for (std::size_t i = 0; i < input_dimension(); ++i)
                    loads[location.right_node][i] += location.right_weight *
                        cotangent[2 * sample] * pressure_gradients_[sample][i];
                loads[location.right_node][n] += location.right_weight *
                    cotangent[2 * sample + 1] * flow_scale;
            }
        }
        asdole::Vector costate = loads.back();
        for (std::size_t reverse = step_references_.size(); reverse > 0; --reverse) {
            const std::size_t k = reverse - 1;
            const auto& ref = step_references_[k];
            costate = ref.segment->trajectory->adjoint_step(costate, ref.local_step);
            for (std::size_t i = 0; i < input_dimension(); ++i)
                costate[i] += loads[k][i];
        }
        return costate;
    }

    [[nodiscard]] asdole::Vector weighted_transpose_apply(
        std::span<const double> cotangent,
        std::span<const double> weights) const
    {
        if (weights.size() != samples_.size() || cotangent.size() != output_dimension())
            throw std::invalid_argument("weighted adjoint dimensions differ");
        asdole::Vector weighted(cotangent.begin(), cotangent.end());
        for (std::size_t k = 0; k < weights.size(); ++k) {
            weighted[2 * k] *= weights[k] /
                (pressure_sigma_pa * pressure_sigma_pa);
            weighted[2 * k + 1] *= weights[k] /
                (inlet_flow_sigma_kg_s * inlet_flow_sigma_kg_s);
        }
        return transpose_apply(weighted);
    }

    [[nodiscard]] asdole::Vector weighted_gram_action(
        std::span<const double> direction,
        std::span<const double> weights) const
    {
        const auto observation_direction = apply(direction);
        return weighted_transpose_apply(observation_direction, weights);
    }

private:
    const pipe_state::IsothermalPipeModel& model_;
    const ForwardRun& run_;
    std::vector<ObservationSample> samples_;
    std::vector<asdole::Vector> pressure_gradients_;
    std::vector<std::unique_ptr<LinearizedSegment>> segments_;
    std::vector<StepReference> step_references_;
};

struct WeakSingularMode {
    double singular_value{};
    double singular_value_ratio{};
    double left_residual_norm{};
    double right_residual_norm{};
    double relative_triplet_residual{};
    double backward_triplet_error{};
    double remaining_error_projection{};
    bool unresolved{};
};

struct WeakSvdAnalysis {
    bool converged{};
    std::size_t sweeps{};
    std::size_t numerical_rank{};
    std::size_t unresolved_dimension{};
    double maximum_column_correlation{std::numeric_limits<double>::quiet_NaN()};
    double right_orthogonality_defect{std::numeric_limits<double>::quiet_NaN()};
    double maximum_backward_triplet_error{};
    double rank_relative_cutoff{};
    double unresolved_error_projection{};
    double projection_onto_three_weak_modes{};
    std::vector<asdole::Vector> right_modes; // weakest to strongest
    asdole::Vector unresolved_error_component;
    std::array<double, anchor_times.size()> unresolved_state_gain{};
    std::vector<WeakSingularMode> spectrum; // ordered weakest to strongest
    std::vector<WindowAdequacyPoint> window_adequacy;
    double earliest_adequate_horizon_s{std::numeric_limits<double>::quiet_NaN()};
};

long double column_dot(std::span<const double> matrix,
                       std::size_t rows,
                       std::size_t columns,
                       std::size_t first,
                       std::size_t second)
{
    long double sum = 0.0L;
    for (std::size_t row = 0; row < rows; ++row)
        sum += static_cast<long double>(matrix[row * columns + first]) *
               matrix[row * columns + second];
    return sum;
}


// Add observation information in chronological prefixes, then compute the
// diagonal of the prior-scaled linear-Gaussian posterior covariance. The
// identity prior makes this factorization positive definite even when the
// observations leave exact null directions.
void compute_window_adequacy(
    WeakSvdAnalysis& result,
    std::span<const double> whitened_jacobian,
    std::size_t observation_rows,
    std::size_t state_dimension,
    std::span<const ObservationSample> samples,
    std::span<const double> prior_standard_deviations,
    const WindowAdequacyOptions& options)
{
    if (observation_rows != 2 * samples.size() ||
        prior_standard_deviations.size() != state_dimension ||
        state_dimension == 0 || state_dimension % 2 != 0)
        throw std::invalid_argument("window-adequacy dimensions differ");
    if (!(options.checkpoint_interval_s > 0.0) ||
        !(options.prior_relative_sigma > 0.0) ||
        !(options.target_posterior_std_ratio > 0.0) ||
        !(options.target_coordinate_coverage > 0.0 &&
          options.target_coordinate_coverage <= 1.0))
        throw std::invalid_argument("invalid window-adequacy options");

    const std::size_t mass_dimension = state_dimension / 2;
    std::vector<double> information(state_dimension * state_dimension, 0.0);
    for (std::size_t i = 0; i < state_dimension; ++i)
        information[i * state_dimension + i] = 1.0;

    const double final_window = samples.empty() ? 0.0 : samples.back().time;
    std::vector<double> checkpoints{0.0};
    for (double t = options.checkpoint_interval_s;
         t < final_window - 1.0e-9; t += options.checkpoint_interval_s)
        checkpoints.push_back(t);
    if (checkpoints.empty() || std::abs(checkpoints.back() - final_window) > 1.0e-9)
        checkpoints.push_back(final_window);

    std::size_t included_samples = 0;
    for (const double horizon : checkpoints) {
        std::size_t new_count = included_samples;
        while (new_count < samples.size() &&
               samples[new_count].time <= horizon + 1.0e-9)
            ++new_count;

        for (std::size_t sample = included_samples; sample < new_count; ++sample) {
            for (std::size_t channel = 0; channel < 2; ++channel) {
                const std::size_t row = 2 * sample + channel;
                for (std::size_t i = 0; i < state_dimension; ++i) {
                    const double zi = whitened_jacobian[row * state_dimension + i] *
                        prior_standard_deviations[i];
                    for (std::size_t j = 0; j <= i; ++j) {
                        const double zj = whitened_jacobian[row * state_dimension + j] *
                            prior_standard_deviations[j];
                        information[i * state_dimension + j] += zi * zj;
                    }
                }
            }
        }
        included_samples = new_count;

        // Cholesky factorize the symmetric prior-plus-data information matrix.
        std::vector<double> lower(state_dimension * state_dimension, 0.0);
        for (std::size_t i = 0; i < state_dimension; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                long double value = information[i * state_dimension + j];
                for (std::size_t k = 0; k < j; ++k)
                    value -= static_cast<long double>(
                        lower[i * state_dimension + k]) *
                        lower[j * state_dimension + k];
                if (i == j) {
                    if (!(value > 0.0L))
                        throw std::runtime_error(
                            "window-adequacy information matrix is not positive definite");
                    lower[i * state_dimension + j] =
                        std::sqrt(static_cast<double>(value));
                } else {
                    lower[i * state_dimension + j] =
                        static_cast<double>(value) /
                        lower[j * state_dimension + j];
                }
            }
        }

        // For F = L L^T, diag(F^-1)_j = ||L^-1 e_j||^2.
        std::vector<double> posterior_variance(state_dimension, 0.0);
        std::vector<double> solve(state_dimension, 0.0);
        for (std::size_t column = 0; column < state_dimension; ++column) {
            std::fill(solve.begin(), solve.end(), 0.0);
            for (std::size_t i = 0; i < state_dimension; ++i) {
                long double value = i == column ? 1.0L : 0.0L;
                for (std::size_t k = 0; k < i; ++k)
                    value -= static_cast<long double>(
                        lower[i * state_dimension + k]) * solve[k];
                solve[i] = static_cast<double>(value) /
                    lower[i * state_dimension + i];
            }
            long double variance = 0.0L;
            for (const double value : solve)
                variance += static_cast<long double>(value) * value;
            posterior_variance[column] =
                std::clamp(static_cast<double>(variance), 0.0, 1.0);
        }

        long double total_variance = 0.0L;
        long double mass_variance = 0.0L;
        long double flow_variance = 0.0L;
        std::size_t mass_covered = 0;
        std::size_t flow_covered = 0;
        for (std::size_t i = 0; i < state_dimension; ++i) {
            const double standard_deviation = std::sqrt(posterior_variance[i]);
            total_variance += posterior_variance[i];
            if (i < mass_dimension) {
                mass_variance += posterior_variance[i];
                mass_covered += standard_deviation <=
                    options.target_posterior_std_ratio;
            } else {
                flow_variance += posterior_variance[i];
                flow_covered += standard_deviation <=
                    options.target_posterior_std_ratio;
            }
        }

        WindowAdequacyPoint point;
        point.horizon_s = horizon;
        point.observation_count = included_samples;
        point.overall_rms_posterior_std_ratio = std::sqrt(
            static_cast<double>(total_variance / state_dimension));
        point.mass_rms_posterior_std_ratio = std::sqrt(
            static_cast<double>(mass_variance / mass_dimension));
        point.flow_rms_posterior_std_ratio = std::sqrt(
            static_cast<double>(flow_variance / mass_dimension));
        point.mass_coordinate_coverage =
            static_cast<double>(mass_covered) / mass_dimension;
        point.flow_coordinate_coverage =
            static_cast<double>(flow_covered) / mass_dimension;
        point.adequate =
            point.mass_coordinate_coverage >= options.target_coordinate_coverage &&
            point.flow_coordinate_coverage >= options.target_coordinate_coverage;
        if (point.adequate && !std::isfinite(result.earliest_adequate_horizon_s))
            result.earliest_adequate_horizon_s = horizon;
        result.window_adequacy.push_back(point);
    }
}

// Direct one-sided Jacobi SVD of the whitened observation Jacobian A = W^(1/2)J.
// This avoids squaring the condition number by forming J^T W J. Columns of A
// are obtained from the cached-trajectory TLM; right vectors are accumulated
// through the Jacobi rotations. Every singular triplet is checked against
// both A v = sigma u and A^T u = sigma v.
WeakSvdAnalysis analyze_remaining_error_weak_modes(
    const CompositeSensitivity& sensitivity,
    std::span<const double> weights,
    std::span<const double> remaining_error,
    std::span<const ObservationSample> samples,
    std::span<const double> prior_standard_deviations,
    const WindowAdequacyOptions& adequacy_options,
    std::span<const double> column_scales = {})
{
    const std::size_t n = sensitivity.input_dimension();
    const std::size_t m = sensitivity.output_dimension();
    if (remaining_error.size() != n || weights.size() * 2 != m ||
        (!column_scales.empty() && column_scales.size() != n))
        throw std::invalid_argument("SVD analysis dimensions differ");

    // Row-major dense whitened Jacobian. With this example's 402 by 200
    // dimensions it occupies less than one megabyte and is a transparent
    // reference calculation for subsequent matrix-free approximations.
    std::vector<double> a(m * n, 0.0);
    asdole::Vector direction(n, 0.0);
    std::cerr << "building whitened observation Jacobian (" << m << " x " << n
              << ") with TLM basis directions\n";
    for (std::size_t column = 0; column < n; ++column) {
        direction[column] = column_scales.empty() ? 1.0 : column_scales[column];
        const auto image = sensitivity.apply(direction);
        direction[column] = 0.0;
        if ((column + 1) % 25 == 0 || column + 1 == n)
            std::cerr << "  SVD Jacobian columns " << column + 1 << '/' << n << '\n';
        for (std::size_t sample = 0; sample < weights.size(); ++sample) {
            const double root_weight = std::sqrt(weights[sample]);
            a[(2 * sample) * n + column] = root_weight * image[2 * sample] /
                pressure_sigma_pa;
            a[(2 * sample + 1) * n + column] = root_weight * image[2 * sample + 1] /
                inlet_flow_sigma_kg_s;
        }
    }

    const std::vector<double> original_a = a;
    std::vector<double> right_vectors(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) right_vectors[i * n + i] = 1.0;
    constexpr std::size_t maximum_sweeps = 100;
    constexpr double correlation_tolerance = 5.0e-14;
    WeakSvdAnalysis result;

    auto maximum_correlation = [&]() {
        double maximum = 0.0;
        for (std::size_t p = 0; p < n; ++p) {
            const long double alpha = column_dot(a, m, n, p, p);
            if (!(alpha > 0.0L)) continue;
            for (std::size_t q = p + 1; q < n; ++q) {
                const long double beta = column_dot(a, m, n, q, q);
                if (!(beta > 0.0L)) continue;
                const long double gamma = column_dot(a, m, n, p, q);
                const double correlation = static_cast<double>(
                    std::abs(gamma) / std::sqrt(alpha * beta));
                maximum = std::max(maximum, correlation);
            }
        }
        return maximum;
    };

    for (std::size_t sweep = 0; sweep < maximum_sweeps; ++sweep) {
        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const long double alpha = column_dot(a, m, n, p, p);
                const long double beta = column_dot(a, m, n, q, q);
                const long double gamma = column_dot(a, m, n, p, q);
                if (!(alpha > 0.0L) || !(beta > 0.0L) ||
                    std::abs(gamma) <= correlation_tolerance * std::sqrt(alpha * beta))
                    continue;

                const long double tau = (beta - alpha) / (2.0L * gamma);
                const long double sign = tau < 0.0L ? -1.0L : 1.0L;
                const long double tangent = sign /
                    (std::abs(tau) + std::sqrt(1.0L + tau * tau));
                const double c = static_cast<double>(1.0L /
                    std::sqrt(1.0L + tangent * tangent));
                const double sn = static_cast<double>(tangent) * c;
                for (std::size_t row = 0; row < m; ++row) {
                    const double ap = a[row * n + p];
                    const double aq = a[row * n + q];
                    a[row * n + p] = c * ap - sn * aq;
                    a[row * n + q] = sn * ap + c * aq;
                }
                for (std::size_t row = 0; row < n; ++row) {
                    const double vp = right_vectors[row * n + p];
                    const double vq = right_vectors[row * n + q];
                    right_vectors[row * n + p] = c * vp - sn * vq;
                    right_vectors[row * n + q] = sn * vp + c * vq;
                }
            }
        }
        result.sweeps = sweep + 1;
        result.maximum_column_correlation = maximum_correlation();
        if (result.maximum_column_correlation <= correlation_tolerance) {
            result.converged = true;
            break;
        }
    }

    std::vector<double> singular_values(n, 0.0);
    for (std::size_t column = 0; column < n; ++column)
        singular_values[column] = std::sqrt(static_cast<double>(
            std::max(0.0L, column_dot(a, m, n, column, column))));
    std::vector<std::size_t> order(n);
    for (std::size_t i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
        return singular_values[lhs] < singular_values[rhs];
    });
    const double sigma_max = singular_values[order.back()];
    if (!(sigma_max > 0.0) || !std::isfinite(sigma_max)) {
        result.spectrum.resize(n);
        result.unresolved_dimension = n;
        result.rank_relative_cutoff = static_cast<double>(std::max(m, n)) *
            std::numeric_limits<double>::epsilon();
        result.unresolved_error_component.assign(
            remaining_error.begin(), remaining_error.end());
        result.unresolved_error_projection = norm(remaining_error) > 0.0 ? 1.0 : 0.0;
        result.projection_onto_three_weak_modes = result.unresolved_error_projection;
        for (auto& mode : result.spectrum) {
            mode.relative_triplet_residual = std::numeric_limits<double>::infinity();
            mode.unresolved = true;
        }
        return result;
    }

    const double error_norm = norm(remaining_error);
    result.spectrum.resize(n);
    double maximum_triplet_backward_error = 0.0;
    std::vector<asdole::Vector> right_modes;
    right_modes.reserve(n);
    for (std::size_t mode_index = 0; mode_index < n; ++mode_index) {
        const std::size_t column = order[mode_index];
        const double sigma = singular_values[column];
        asdole::Vector v(n), av(m, 0.0);
        for (std::size_t i = 0; i < n; ++i)
            v[i] = right_vectors[i * n + column];
        for (std::size_t row = 0; row < m; ++row) {
            long double sum = 0.0L;
            for (std::size_t j = 0; j < n; ++j)
                sum += static_cast<long double>(original_a[row * n + j]) * v[j];
            av[row] = static_cast<double>(sum);
        }
        asdole::Vector u(m, 0.0);
        if (sigma > 0.0)
            for (std::size_t row = 0; row < m; ++row)
                u[row] = a[row * n + column] / sigma;

        long double left_square = 0.0L;
        for (std::size_t row = 0; row < m; ++row) {
            const long double residual = static_cast<long double>(av[row]) - sigma * u[row];
            left_square += residual * residual;
        }
        asdole::Vector atu(n, 0.0);
        for (std::size_t j = 0; j < n; ++j) {
            long double sum = 0.0L;
            for (std::size_t row = 0; row < m; ++row)
                sum += static_cast<long double>(original_a[row * n + j]) * u[row];
            atu[j] = static_cast<double>(sum);
        }
        long double right_square = 0.0L;
        for (std::size_t j = 0; j < n; ++j) {
            const long double residual = static_cast<long double>(atu[j]) - sigma * v[j];
            right_square += residual * residual;
        }
        const double left_residual = std::sqrt(static_cast<double>(left_square));
        const double right_residual = std::sqrt(static_cast<double>(right_square));
        const double triplet_residual = std::max(left_residual, right_residual);
        const double backward_error = triplet_residual / sigma_max;
        const double error_coefficient = dot(v, remaining_error);
        const double projection = error_norm > 0.0
            ? std::abs(error_coefficient) / error_norm : 0.0;
        result.spectrum[mode_index] = {
            sigma,
            sigma / sigma_max,
            left_residual,
            right_residual,
            sigma > 0.0 ? triplet_residual / sigma
                        : std::numeric_limits<double>::infinity(),
            backward_error,
            projection,
            false};
        right_modes.push_back(std::move(v));
        maximum_triplet_backward_error =
            std::max(maximum_triplet_backward_error, backward_error);
    }

    // Normwise backward error gives a scale-aware numerical-rank floor. The
    // factor of two leaves room for singular-value and triplet residual error;
    // the dimension-scaled epsilon term is the conventional roundoff floor.
    const double roundoff_floor = static_cast<double>(std::max(m, n)) *
        std::numeric_limits<double>::epsilon();
    result.maximum_backward_triplet_error = maximum_triplet_backward_error;
    result.rank_relative_cutoff = std::max(
        roundoff_floor, 2.0 * maximum_triplet_backward_error);
    result.unresolved_error_component.assign(n, 0.0);
    for (std::size_t mode_index = 0; mode_index < n; ++mode_index) {
        auto& mode = result.spectrum[mode_index];
        mode.unresolved = mode.singular_value_ratio <= result.rank_relative_cutoff;
        if (mode.unresolved) {
            ++result.unresolved_dimension;
            const double coefficient = dot(right_modes[mode_index], remaining_error);
            for (std::size_t i = 0; i < n; ++i)
                result.unresolved_error_component[i] += coefficient * right_modes[mode_index][i];
        } else {
            ++result.numerical_rank;
        }
    }
    const double unresolved_norm = norm(result.unresolved_error_component);
    result.unresolved_error_projection = error_norm > 0.0
        ? unresolved_norm / error_norm : 0.0;

    double three_weak_projection_square = 0.0;
    for (std::size_t i = 0; i < std::min<std::size_t>(3, n); ++i) {
        const double coefficient = dot(right_modes[i], remaining_error);
        three_weak_projection_square += coefficient * coefficient;
    }
    result.projection_onto_three_weak_modes = error_norm > 0.0
        ? std::sqrt(three_weak_projection_square) / error_norm
        : 0.0;
    result.right_modes = right_modes;
    if (column_scales.empty())
        compute_window_adequacy(result, original_a, m, n, samples,
                                prior_standard_deviations, adequacy_options);

    double orthogonality_defect = 0.0;
    const std::size_t reported = std::min<std::size_t>(3, n);
    for (std::size_t i = 0; i < reported; ++i) {
        for (std::size_t j = 0; j < reported; ++j) {
            const double product = dot(right_modes[i], right_modes[j]);
            orthogonality_defect = std::max(orthogonality_defect,
                std::abs(product - (i == j ? 1.0 : 0.0)));
        }
    }
    result.right_orthogonality_defect = orthogonality_defect;

    return result;
}

struct LocalSolve {
    double objective{};
    double data_objective{};
    double regularization_objective{};
    double pressure_objective{};
    double flow_objective{};
    asdole::Vector gradient;
    double adjoint_defect{};
    double directional_pressure_response{};
    double directional_flow_response{};
    std::array<double, anchor_times.size()> directional_state_gain;
};

// Generalized Tikhonov penalty in prior-scaled coordinates, restricted to
// weak right-singular directions of the whitened observation Jacobian.
// q = D^{-1}(x - x_background), and J_reg = lambda/2 ||V_w^T q||^2.
struct WeakModeRegularizer {
    asdole::Vector background;
    asdole::Vector prior_scales;
    std::vector<asdole::Vector> weak_modes;
    double strength{};

    double value_and_add_gradient(std::span<const double> state,
                                  asdole::Vector* gradient) const
    {
        if (strength == 0.0 || weak_modes.empty()) return 0.0;
        if (state.size() != background.size() || prior_scales.size() != state.size())
            throw std::invalid_argument("weak-mode regularizer dimensions differ");
        asdole::Vector q(state.size());
        for (std::size_t i = 0; i < state.size(); ++i)
            q[i] = (state[i] - background[i]) / prior_scales[i];
        double value = 0.0;
        for (const auto& mode : weak_modes) {
            const double coefficient = dot(mode, q);
            value += 0.5 * strength * coefficient * coefficient;
            if (gradient) {
                for (std::size_t i = 0; i < state.size(); ++i)
                    (*gradient)[i] += strength * coefficient * mode[i] /
                        prior_scales[i];
            }
        }
        return value;
    }
};

double objective_on_frozen_grid(
    const pipe_state::IsothermalPipeModel& model,
    std::span<const double> initial_state,
    const ForwardRun& truth,
    std::size_t first_node,
    std::span<const ObservationSample> samples,
    std::span<const Observation> data,
    std::span<const double> weights,
    const WeakModeRegularizer* regularizer)
{
    const auto run = replay_fixed_grid(model, initial_state, truth, first_node);
    const auto predictions = observe(run, model, samples);
    if (predictions.size() != data.size() || weights.size() != data.size())
        throw std::invalid_argument("frozen-grid observation dimensions differ");
    double objective = 0.0;
    for (std::size_t k = 0; k < predictions.size(); ++k) {
        const double rp = predictions[k].outlet_pressure - data[k].outlet_pressure;
        const double rq = predictions[k].inlet_flow - data[k].inlet_flow;
        objective += 0.5 * weights[k] *
            (rp * rp / (pressure_sigma_pa * pressure_sigma_pa) +
             rq * rq / (inlet_flow_sigma_kg_s * inlet_flow_sigma_kg_s));
    }
    if (regularizer)
        objective += regularizer->value_and_add_gradient(initial_state, nullptr);
    return objective;
}

LocalSolve linearize(
    const pipe_state::IsothermalPipeModel& model,
    std::span<const double> initial_state,
    const ForwardRun& truth,
    std::size_t first_node,
    std::span<const ObservationSample> samples,
    std::span<const Observation> data,
    std::span<const double> weights,
    bool check_adjoint,
    const WeakModeRegularizer* regularizer,
    std::span<const double> diagnostic_direction = {})
{
    const auto run = replay_fixed_grid(model, initial_state, truth, first_node);
    const auto predictions = observe(run, model, samples);
    if (predictions.size() != data.size() || weights.size() != data.size())
        throw std::invalid_argument("frozen-grid observation dimensions differ");
    CompositeSensitivity sensitivity(model, run, samples);
    asdole::Vector residual;
    residual.reserve(2 * predictions.size());
    double objective = 0.0;
    double pressure_objective = 0.0;
    double flow_objective = 0.0;
    for (std::size_t k = 0; k < predictions.size(); ++k) {
        const double rp = predictions[k].outlet_pressure - data[k].outlet_pressure;
        const double rq = predictions[k].inlet_flow - data[k].inlet_flow;
        residual.push_back(rp);
        residual.push_back(rq);
        pressure_objective += 0.5 * weights[k] *
            rp * rp / (pressure_sigma_pa * pressure_sigma_pa);
        flow_objective += 0.5 * weights[k] *
            rq * rq / (inlet_flow_sigma_kg_s * inlet_flow_sigma_kg_s);
    }
    objective = pressure_objective + flow_objective;
    auto gradient = sensitivity.weighted_transpose_apply(residual, weights);
    const double regularization_objective = regularizer
        ? regularizer->value_and_add_gradient(initial_state, &gradient) : 0.0;
    objective += regularization_objective;
    double adjoint_defect = 0.0;
    double directional_pressure_response = 0.0;
    double directional_flow_response = 0.0;
    std::array<double, anchor_times.size()> directional_state_gain;
    directional_state_gain.fill(std::numeric_limits<double>::quiet_NaN());
    if (check_adjoint) {
        asdole::Vector direction(diagnostic_direction.begin(), diagnostic_direction.end());
        const bool has_diagnostic_direction = !direction.empty();
        if (has_diagnostic_direction && direction.size() != model.state_size())
            throw std::invalid_argument("diagnostic TLM direction has wrong state dimension");
        if (!has_diagnostic_direction) direction.resize(model.state_size());
        asdole::Vector cotangent(sensitivity.output_dimension());
        if (!has_diagnostic_direction) {
            for (std::size_t i = 0; i < direction.size(); ++i)
                direction[i] = std::sin(0.17 * static_cast<double>(i + 1));
        }
        for (std::size_t i = 0; i < cotangent.size(); ++i)
            cotangent[i] = std::cos(0.11 * static_cast<double>(i + 1));
        const auto action = sensitivity.apply_with_state_tangents(direction);
        const auto pullback = sensitivity.transpose_apply(cotangent);
        const double left = dot(action.observations, cotangent);
        const double right = dot(direction, pullback);
        adjoint_defect = std::abs(left - right) /
            std::max({1.0, std::abs(left), std::abs(right)});

        if (has_diagnostic_direction) {
            double pressure_sum = 0.0;
            double flow_sum = 0.0;
            for (std::size_t k = 0; k < weights.size(); ++k) {
                const double pressure = action.observations[2 * k] / pressure_sigma_pa;
                const double flow = action.observations[2 * k + 1] / inlet_flow_sigma_kg_s;
                pressure_sum += weights[k] * pressure * pressure;
                flow_sum += weights[k] * flow * flow;
            }
            directional_pressure_response = std::sqrt(pressure_sum);
            directional_flow_response = std::sqrt(flow_sum);
            const double initial_direction_norm = norm(direction);
            if (initial_direction_norm > 0.0) {
                for (std::size_t i = 0; i < anchor_times.size(); ++i) {
                    if (anchor_times[i] > run.times.back()) continue;
                    const auto found = std::find_if(run.times.begin(), run.times.end(),
                        [time = anchor_times[i]](double value) {
                            return std::abs(value - time) <= 1.0e-8;
                        });
                    if (found == run.times.end())
                        throw std::runtime_error("diagnostic state-gain anchor is absent from run grid");
                    const auto node = static_cast<std::size_t>(found - run.times.begin());
                    directional_state_gain[i] = norm(action.state_tangents[node]) /
                        initial_direction_norm;
                }
            }
        }
    }

    return {objective, pressure_objective + flow_objective,
            regularization_objective, pressure_objective, flow_objective,
            gradient, adjoint_defect,
            directional_pressure_response, directional_flow_response,
            directional_state_gain};
}

struct FullHorizonFitResult {
    double initial_objective{};
    double final_objective{};
    double initial_data_objective{};
    double final_data_objective{};
    double initial_regularization_objective{};
    double final_regularization_objective{};
    double weak_mode_regularization_strength{};
    std::size_t regularized_weak_mode_count{};
    double initial_pressure_objective{};
    double initial_flow_objective{};
    double final_pressure_objective{};
    double final_flow_objective{};
    double initial_gradient_norm{};
    double final_gradient_norm{};
    double newton_guess_relative_error{};
    double recovered_initial_state_relative_error{};
    std::array<double, anchor_times.size()> anchor_state_relative_errors{};
    double adjoint_defect{};
    double gradient_fd_error{};
    double initial_error_pressure_response{};
    double initial_error_flow_response{};
    std::array<double, anchor_times.size()> initial_error_state_gain{};
    double remaining_error_pressure_tlm_norm{};
    double remaining_error_flow_tlm_norm{};
    double final_pressure_residual_norm{};
    double final_flow_residual_norm{};
    double remaining_error_pressure_cosine{};
    double remaining_error_flow_cosine{};
    WeakSvdAnalysis remaining_error_weak_modes{};
    int accepted_iterations{};
    int optimizer_iteration_limit{};
    int objective_evaluations{};
    int gradient_evaluations{};
    bool converged{};
    bool line_search_failed{};
};

FullHorizonFitResult recover_full_horizon(
    const pipe_state::IsothermalPipeModel& model,
    const ForwardRun& truth,
    const std::vector<Observation>& truth_observations,
    std::span<const ObservationSample> samples,
    std::span<const double> newton_guess,
    const WindowAdequacyOptions& adequacy_options,
    double weak_mode_regularization_strength,
    int maximum_optimizer_iterations)
{
    if (truth_observations.size() != samples.size() || truth.states.empty())
        throw std::invalid_argument("full-horizon truth and observations differ in size");
    const std::vector<double> weights(samples.size(), 1.0);
    asdole::Vector prior_standard_deviations(newton_guess.size());
    for (std::size_t i = 0; i < newton_guess.size(); ++i)
        prior_standard_deviations[i] = adequacy_options.prior_relative_sigma *
            std::max(1.0e-8, std::abs(newton_guess[i]));
    WeakModeRegularizer regularizer;
    regularizer.background.assign(newton_guess.begin(), newton_guess.end());
    regularizer.prior_scales = prior_standard_deviations;
    regularizer.strength = weak_mode_regularization_strength;
    if (weak_mode_regularization_strength > 0.0) {
        const auto background_run = replay_fixed_grid(model, newton_guess, truth, 0);
        CompositeSensitivity background_sensitivity(model, background_run, samples, true);
        const asdole::Vector zero_error(newton_guess.size(), 0.0);
        const auto prior_scaled_svd = analyze_remaining_error_weak_modes(
            background_sensitivity, weights, zero_error, samples,
            prior_standard_deviations, adequacy_options, prior_standard_deviations);
        if (!prior_scaled_svd.converged)
            throw std::runtime_error(
                "prior-scaled sensitivity SVD did not converge; refusing weak-mode penalty");
        const double weak_sigma_cutoff = std::sqrt(std::max(
            0.0, 1.0 / (adequacy_options.target_posterior_std_ratio *
                        adequacy_options.target_posterior_std_ratio) - 1.0));
        for (std::size_t i = 0; i < prior_scaled_svd.spectrum.size(); ++i) {
            if (prior_scaled_svd.spectrum[i].singular_value <= weak_sigma_cutoff)
                regularizer.weak_modes.push_back(prior_scaled_svd.right_modes[i]);
        }
        std::cerr << "prior-scaled weak-mode Tikhonov strength="
                  << weak_mode_regularization_strength << " weak modes="
                  << regularizer.weak_modes.size() << '/' << newton_guess.size()
                  << " posterior-std cutoff="
                  << adequacy_options.target_posterior_std_ratio << '\n';
    }
    const WeakModeRegularizer* active_regularizer =
        weak_mode_regularization_strength > 0.0 ? &regularizer : nullptr;
    asdole::Vector estimate(newton_guess.begin(), newton_guess.end());
    int accepted_iterations = 0;
    int objective_evaluations = 0;
    int gradient_evaluations = 0;
    double gradient_fd_error = 0.0;
    asdole::Vector newton_error(estimate.size());
    for (std::size_t i = 0; i < estimate.size(); ++i)
        newton_error[i] = estimate[i] - truth.states.front()[i];
    auto local = linearize(model, estimate, truth, 0,
                           samples, truth_observations, weights, true,
                           active_regularizer, newton_error);
    ++gradient_evaluations;
    ++objective_evaluations;
    const double initial_objective = local.objective;
    const double initial_data_objective = local.data_objective;
    const double initial_regularization_objective = local.regularization_objective;
    const double initial_pressure_objective = local.pressure_objective;
    const double initial_flow_objective = local.flow_objective;
    const double initial_error_pressure_response = local.directional_pressure_response;
    const double initial_error_flow_response = local.directional_flow_response;
    const auto initial_error_state_gain = local.directional_state_gain;
    const double initial_gradient_norm = norm(local.gradient);
    const double gradient_tolerance = 1.0e-6 * std::max(1.0, initial_gradient_norm);
    const double adjoint_defect_at_initial = local.adjoint_defect;

    asdole::Vector probe(estimate.size());
    for (std::size_t i = 0; i < probe.size(); ++i)
        probe[i] = std::sin(0.23 * static_cast<double>(i + 1));
    const double probe_norm = norm(probe);
    for (double& value : probe) value /= probe_norm;
    constexpr double epsilon = 1.0e-5;
    asdole::Vector plus = estimate, minus = estimate;
    for (std::size_t i = 0; i < estimate.size(); ++i) {
        plus[i] += epsilon * probe[i];
        minus[i] -= epsilon * probe[i];
    }
    const double plus_objective = objective_on_frozen_grid(
        model, plus, truth, 0, samples, truth_observations, weights,
        active_regularizer);
    const double minus_objective = objective_on_frozen_grid(
        model, minus, truth, 0, samples, truth_observations, weights,
        active_regularizer);
    objective_evaluations += 2;
    const double finite_difference = (plus_objective - minus_objective) /
        (2.0 * epsilon);
    const double adjoint_directional = dot(local.gradient, probe);
    gradient_fd_error = std::abs(finite_difference - adjoint_directional) /
        std::max({1.0e-8, std::abs(finite_difference),
                  std::abs(adjoint_directional)});

    struct HistoryPair { asdole::Vector s, y; double inverse_curvature; };
    std::vector<HistoryPair> history;
    bool converged = initial_gradient_norm <= gradient_tolerance;
    bool line_search_failed = false;
    for (int iteration = 0; iteration < maximum_optimizer_iterations; ++iteration) {
        if (norm(local.gradient) <= gradient_tolerance) {
            converged = true;
            break;
        }

        asdole::Vector q = local.gradient;
        std::vector<double> history_alpha(history.size(), 0.0);
        for (std::size_t reverse = history.size(); reverse > 0; --reverse) {
            const std::size_t i = reverse - 1;
            history_alpha[i] = history[i].inverse_curvature * dot(history[i].s, q);
            for (std::size_t j = 0; j < q.size(); ++j)
                q[j] -= history_alpha[i] * history[i].y[j];
        }
        double scale = 1.0;
        if (!history.empty()) {
            const auto& last = history.back();
            const double yy = dot(last.y, last.y);
            if (yy > 0.0) scale = dot(last.s, last.y) / yy;
        }
        asdole::Vector direction(q.size());
        for (std::size_t j = 0; j < q.size(); ++j) direction[j] = scale * q[j];
        for (std::size_t i = 0; i < history.size(); ++i) {
            const double beta = history[i].inverse_curvature *
                dot(history[i].y, direction);
            for (std::size_t j = 0; j < direction.size(); ++j)
                direction[j] += history[i].s[j] * (history_alpha[i] - beta);
        }
        for (double& value : direction) value = -value;
        double slope = dot(local.gradient, direction);
        if (!(slope < 0.0) || !std::isfinite(slope)) {
            history.clear();
            for (std::size_t j = 0; j < direction.size(); ++j)
                direction[j] = -local.gradient[j];
            slope = -dot(local.gradient, local.gradient);
        }
        const double direction_norm = norm(direction);
        const double maximum_step_norm = 0.05 * std::max(1.0, norm(estimate));
        if (direction_norm > maximum_step_norm) {
            const double factor = maximum_step_norm / direction_norm;
            for (double& value : direction) value *= factor;
            slope = dot(local.gradient, direction);
        }

        bool accepted = false;
        asdole::Vector accepted_candidate;
        double alpha = 1.0;
        std::string last_trial_failure;
        for (int line = 0; line < 10; ++line) {
            asdole::Vector candidate = estimate;
            for (std::size_t i = 0; i < candidate.size(); ++i)
                candidate[i] += alpha * direction[i];
            ++objective_evaluations;
            double candidate_objective = std::numeric_limits<double>::infinity();
            try {
                candidate_objective = objective_on_frozen_grid(
                    model, candidate, truth, 0, samples,
                    truth_observations, weights, active_regularizer);
            } catch (const std::exception& error) {
                // Invalid trial states (for example, outside the PR density
                // domain) are line-search rejections, not fatal regressions.
                last_trial_failure = error.what();
            }
            if (std::isfinite(candidate_objective) && slope < 0.0 &&
                candidate_objective <= local.objective + 1.0e-4 * alpha * slope) {
                accepted_candidate = std::move(candidate);
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            line_search_failed = true;
            std::cerr << "full-horizon line search failed after 10 trials";
            if (!last_trial_failure.empty())
                std::cerr << "; last invalid trial: " << last_trial_failure;
            std::cerr << '\n';
            break;
        }
        ++accepted_iterations;
        estimate = std::move(accepted_candidate);
        auto next_local = linearize(model, estimate, truth, 0,
                                    samples, truth_observations, weights, false,
                                    active_regularizer);
        ++gradient_evaluations;
        ++objective_evaluations;
        asdole::Vector s(estimate.size()), y(estimate.size());
        for (std::size_t i = 0; i < estimate.size(); ++i) {
            s[i] = alpha * direction[i];
            y[i] = next_local.gradient[i] - local.gradient[i];
        }
        const double curvature = dot(s, y);
        if (curvature > 1.0e-12 * norm(s) * norm(y)) {
            if (history.size() == lbfgs_history) history.erase(history.begin());
            history.push_back({std::move(s), std::move(y), 1.0 / curvature});
        } else {
            history.clear();
        }
        local = std::move(next_local);
        std::cerr << "full-horizon optimizer_iteration="
                  << accepted_iterations << " objective=" << local.objective
                  << " gradient_norm=" << norm(local.gradient) << '\n';
    }

    const auto& final_local = local;
    converged = converged || norm(final_local.gradient) <= gradient_tolerance;
    const auto recovered = replay_fixed_grid(model, estimate, truth, 0);
    asdole::Vector remaining_error(estimate.size());
    for (std::size_t i = 0; i < estimate.size(); ++i)
        remaining_error[i] = estimate[i] - truth.states.front()[i];
    // Weak-mode analysis applies many Hessian-vector products to this one
    // frozen trajectory. Cache state-dependent Jacobian and Hessian data so
    // each TLM/adjoint direction reuses its EOS and friction derivatives.
    CompositeSensitivity final_sensitivity(model, recovered, samples, true);
    auto remaining_error_weak_modes = analyze_remaining_error_weak_modes(
        final_sensitivity, weights, remaining_error, samples,
        prior_standard_deviations, adequacy_options);
    std::cerr << "direct one-sided Jacobi SVD converged="
              << (remaining_error_weak_modes.converged ? "yes" : "no")
              << " sweeps=" << remaining_error_weak_modes.sweeps
              << " max column correlation="
              << remaining_error_weak_modes.maximum_column_correlation
              << " numerical rank=" << remaining_error_weak_modes.numerical_rank
              << "/" << model.state_size()
              << " unresolved dimension=" << remaining_error_weak_modes.unresolved_dimension
              << " relative cutoff=" << remaining_error_weak_modes.rank_relative_cutoff
              << '\n';
    if (std::isfinite(remaining_error_weak_modes.earliest_adequate_horizon_s))
        std::cerr << "prior-scaled window adequacy first met at "
                  << remaining_error_weak_modes.earliest_adequate_horizon_s
                  << " s (both mass and flow coverage targets met)\n";
    else
        std::cerr << "prior-scaled window adequacy target was not met by "
                  << samples.back().time << " s\n";
    const double unresolved_component_norm =
        norm(remaining_error_weak_modes.unresolved_error_component);
    remaining_error_weak_modes.unresolved_state_gain.fill(
        std::numeric_limits<double>::quiet_NaN());
    if (unresolved_component_norm > 0.0) {
        const auto unresolved_tangent = final_sensitivity.apply_with_state_tangents(
            remaining_error_weak_modes.unresolved_error_component);
        for (std::size_t i = 0; i < anchor_times.size(); ++i) {
            if (anchor_times[i] > recovered.times.back()) continue;
            const auto found = std::find_if(recovered.times.begin(), recovered.times.end(),
                [time = anchor_times[i]](double value) {
                    return std::abs(value - time) <= 1.0e-8;
                });
            if (found == recovered.times.end())
                throw std::runtime_error("unresolved-subspace TLM anchor is absent from run grid");
            const auto node = static_cast<std::size_t>(found - recovered.times.begin());
            remaining_error_weak_modes.unresolved_state_gain[i] =
                norm(unresolved_tangent.state_tangents[node]) / unresolved_component_norm;
        }
    }
    const auto remaining_error_observation_tangent =
        final_sensitivity.apply(remaining_error);
    double pressure_tangent_square = 0.0;
    double flow_tangent_square = 0.0;
    double pressure_residual_square = 0.0;
    double flow_residual_square = 0.0;
    double pressure_tangent_residual_dot = 0.0;
    double flow_tangent_residual_dot = 0.0;
    const auto final_observations = observe(recovered, model, samples);
    for (std::size_t k = 0; k < samples.size(); ++k) {
        const double pressure_tangent = remaining_error_observation_tangent[2 * k] /
            pressure_sigma_pa;
        const double flow_tangent = remaining_error_observation_tangent[2 * k + 1] /
            inlet_flow_sigma_kg_s;
        const double pressure_residual =
            (final_observations[k].outlet_pressure - truth_observations[k].outlet_pressure) /
            pressure_sigma_pa;
        const double flow_residual =
            (final_observations[k].inlet_flow - truth_observations[k].inlet_flow) /
            inlet_flow_sigma_kg_s;
        pressure_tangent_square += weights[k] * pressure_tangent * pressure_tangent;
        flow_tangent_square += weights[k] * flow_tangent * flow_tangent;
        pressure_residual_square += weights[k] * pressure_residual * pressure_residual;
        flow_residual_square += weights[k] * flow_residual * flow_residual;
        pressure_tangent_residual_dot += weights[k] * pressure_tangent * pressure_residual;
        flow_tangent_residual_dot += weights[k] * flow_tangent * flow_residual;
    }
    const double remaining_error_pressure_tlm_norm = std::sqrt(pressure_tangent_square);
    const double remaining_error_flow_tlm_norm = std::sqrt(flow_tangent_square);
    const double final_pressure_residual_norm = std::sqrt(pressure_residual_square);
    const double final_flow_residual_norm = std::sqrt(flow_residual_square);
    const double remaining_error_pressure_cosine =
        pressure_tangent_square > 0.0 && pressure_residual_square > 0.0
        ? pressure_tangent_residual_dot /
            (remaining_error_pressure_tlm_norm * final_pressure_residual_norm)
        : 0.0;
    const double remaining_error_flow_cosine =
        flow_tangent_square > 0.0 && flow_residual_square > 0.0
        ? flow_tangent_residual_dot /
            (remaining_error_flow_tlm_norm * final_flow_residual_norm)
        : 0.0;
    auto relative_state_error = [](std::span<const double> actual,
                                   std::span<const double> expected) {
        asdole::Vector difference(actual.size());
        for (std::size_t i = 0; i < actual.size(); ++i)
            difference[i] = actual[i] - expected[i];
        return norm(difference) / std::max(1.0e-30, norm(expected));
    };
    std::array<double, anchor_times.size()> anchor_errors{};
    for (std::size_t i = 0; i < anchor_times.size(); ++i) {
        anchor_errors[i] = std::numeric_limits<double>::quiet_NaN();
        if (anchor_times[i] > truth.times.back()) continue;
        const auto found = std::find_if(truth.times.begin(), truth.times.end(),
            [time = anchor_times[i]](double value) { return std::abs(value - time) <= 1.0e-8; });
        if (found == truth.times.end())
            throw std::runtime_error("state-evaluation anchor is absent from truth grid");
        const auto node = static_cast<std::size_t>(found - truth.times.begin());
        anchor_errors[i] = relative_state_error(recovered.states[node], truth.states[node]);
    }
    FullHorizonFitResult result;
    result.initial_objective = initial_objective;
    result.final_objective = final_local.objective;
    result.initial_data_objective = initial_data_objective;
    result.final_data_objective = final_local.data_objective;
    result.initial_regularization_objective = initial_regularization_objective;
    result.final_regularization_objective = final_local.regularization_objective;
    result.weak_mode_regularization_strength = weak_mode_regularization_strength;
    result.regularized_weak_mode_count = regularizer.weak_modes.size();
    result.initial_pressure_objective = initial_pressure_objective;
    result.initial_flow_objective = initial_flow_objective;
    result.final_pressure_objective = final_local.pressure_objective;
    result.final_flow_objective = final_local.flow_objective;
    result.initial_gradient_norm = initial_gradient_norm;
    result.final_gradient_norm = norm(final_local.gradient);
    result.newton_guess_relative_error = relative_state_error(newton_guess, truth.states.front());
    result.recovered_initial_state_relative_error = relative_state_error(estimate, truth.states.front());
    result.anchor_state_relative_errors = anchor_errors;
    result.adjoint_defect = std::max(adjoint_defect_at_initial, final_local.adjoint_defect);
    result.gradient_fd_error = gradient_fd_error;
    result.initial_error_pressure_response = initial_error_pressure_response;
    result.initial_error_flow_response = initial_error_flow_response;
    result.initial_error_state_gain = initial_error_state_gain;
    result.remaining_error_pressure_tlm_norm = remaining_error_pressure_tlm_norm;
    result.remaining_error_flow_tlm_norm = remaining_error_flow_tlm_norm;
    result.final_pressure_residual_norm = final_pressure_residual_norm;
    result.final_flow_residual_norm = final_flow_residual_norm;
    result.remaining_error_pressure_cosine = remaining_error_pressure_cosine;
    result.remaining_error_flow_cosine = remaining_error_flow_cosine;
    result.remaining_error_weak_modes = remaining_error_weak_modes;
    result.accepted_iterations = accepted_iterations;
    result.optimizer_iteration_limit = maximum_optimizer_iterations;
    result.objective_evaluations = objective_evaluations;
    result.gradient_evaluations = gradient_evaluations;
    result.converged = converged;
    result.line_search_failed = line_search_failed;
    return result;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        std::size_t cells = 100;
        double horizon_s = final_time;
        std::filesystem::path spectrum_path =
            "results/short-transient-singular-spectrum.csv";
        std::filesystem::path window_adequacy_path =
            "results/short-transient-window-adequacy.csv";
        WindowAdequacyOptions adequacy_options;
        double weak_mode_regularization_strength = 1.0;
        int maximum_optimizer_iterations = default_maximum_optimizer_iterations;
        for (int arg = 1; arg < argc; ++arg) {
            const std::string option = argv[arg];
            if (option == "--cells" && arg + 1 < argc) {
                cells = static_cast<std::size_t>(std::stoul(argv[++arg]));
            } else if (option == "--horizon-s" && arg + 1 < argc) {
                horizon_s = std::stod(argv[++arg]);
            } else if (option == "--spectrum-csv" && arg + 1 < argc) {
                spectrum_path = argv[++arg];
            } else if (option == "--window-adequacy-csv" && arg + 1 < argc) {
                window_adequacy_path = argv[++arg];
            } else if (option == "--window-step-s" && arg + 1 < argc) {
                adequacy_options.checkpoint_interval_s = std::stod(argv[++arg]);
            } else if (option == "--prior-relative-sigma" && arg + 1 < argc) {
                adequacy_options.prior_relative_sigma = std::stod(argv[++arg]);
            } else if (option == "--target-relative-std" && arg + 1 < argc) {
                adequacy_options.target_posterior_std_ratio = std::stod(argv[++arg]);
            } else if (option == "--target-state-coverage" && arg + 1 < argc) {
                adequacy_options.target_coordinate_coverage = std::stod(argv[++arg]);
            } else if (option == "--weak-mode-regularization" && arg + 1 < argc) {
                weak_mode_regularization_strength = std::stod(argv[++arg]);
            } else if (option == "--max-iterations" && arg + 1 < argc) {
                maximum_optimizer_iterations = std::stoi(argv[++arg]);
            } else {
                throw std::invalid_argument(
                    "usage: pipe_short_transient_state_recovery [--cells N] "
                    "[--horizon-s S] "
                    "[--spectrum-csv PATH] [--window-adequacy-csv PATH] "
                    "[--window-step-s S] [--prior-relative-sigma F] "
                    "[--target-relative-std F] [--target-state-coverage F] "
                    "[--weak-mode-regularization F] [--max-iterations N]");
            }
        }

        if (!std::isfinite(horizon_s) || horizon_s < 600.0)
            throw std::invalid_argument(
                "--horizon-s must be finite and at least 600 seconds");
        if (!std::isfinite(adequacy_options.checkpoint_interval_s) ||
            adequacy_options.checkpoint_interval_s <= 0.0 ||
            !std::isfinite(adequacy_options.prior_relative_sigma) ||
            adequacy_options.prior_relative_sigma <= 0.0 ||
            !std::isfinite(adequacy_options.target_posterior_std_ratio) ||
            adequacy_options.target_posterior_std_ratio <= 0.0 ||
            adequacy_options.target_posterior_std_ratio > 1.0 ||
            !std::isfinite(adequacy_options.target_coordinate_coverage) ||
            adequacy_options.target_coordinate_coverage <= 0.0 ||
            adequacy_options.target_coordinate_coverage > 1.0 ||
            !std::isfinite(weak_mode_regularization_strength) ||
            weak_mode_regularization_strength < 0.0 ||
            maximum_optimizer_iterations <= 0)
            throw std::invalid_argument("invalid window-adequacy option values");
        pipe_state::Configuration configuration;
        configuration.cells = cells;
        configuration.outlet_mass_flow = nominal_flow;
        thermomodel::PengRobinson methane(
            thermomodel::make_methane_nasa_low_cp());
        pipe_state::IsothermalPipeModel model(configuration, methane);
        const auto seed = pipe_state::make_isothermal_initializer_seed(configuration, methane);
        const auto steady = pipe_state::solve_steady_state(
            model, model.encode(seed.pressure_flow), {1.0e-12, 100});
        const auto nominal_state = model.scale_state(steady.conserved_state);
        std::cerr << "generating deterministic truth prehistory at "
                  << pulse_flow << " kg/s for " << prehistory_duration << " s\n";
        const auto prehistory = generate_truth(model, nominal_state, true);
        std::cerr << "prehistory accepted_steps=" << prehistory.accepted_steps
                  << " rejected_steps=" << prehistory.rejected_steps << '\n';
        const auto truth_initial_state = prehistory.states.back();
        std::cerr << "generating transient truth on " << cells
                  << " cells with " << observation_interval
                  << " s observation spacing\n";
        const auto truth = generate_truth(model, truth_initial_state, false, horizon_s);
        std::cerr << "truth accepted_steps=" << truth.accepted_steps
                  << " rejected_steps=" << truth.rejected_steps << '\n';
        const auto samples = observation_samples(truth, horizon_s);
        const auto data = observe(truth, model, samples);
        std::cerr << "starting transient state optimization from the Newton state\n";
        const auto fit = recover_full_horizon(
            model, truth, data, samples, nominal_state, adequacy_options,
            weak_mode_regularization_strength, maximum_optimizer_iterations);

        const bool passed = truth.accepted_steps > 0 &&
            fit.accepted_iterations > 0 && !fit.line_search_failed &&
            std::isfinite(fit.initial_objective) &&
            std::isfinite(fit.final_objective) &&
            std::isfinite(fit.final_gradient_norm) &&
            fit.final_objective < fit.initial_objective &&
            fit.adjoint_defect < 1.0e-6 && fit.gradient_fd_error < 1.0e-3;

        std::cout << std::setprecision(12)
                  << "cells,initial_state_dimension,prehistory_steps,truth_nodes,accepted_steps,"
                     "rejected_steps,observation_interval_s,observation_count,horizon_s,"
                     "window_adequacy_first_met_s,window_prior_relative_sigma,"
                     "window_target_relative_std,window_target_state_coverage,"
                     "newton_guess_state_error,initial_objective,final_objective,"
                     "initial_data_objective,final_data_objective,"
                     "initial_regularization_objective,final_regularization_objective,"
                     "weak_mode_regularization_strength,regularized_weak_mode_count,"
                     "initial_pressure_objective,initial_flow_objective,"
                     "final_pressure_objective,final_flow_objective,"
                     "initial_gradient_norm,final_gradient_norm,accepted_iterations,"
                     "objective_evaluations,gradient_evaluations,optimizer_iteration_limit,status,"
                     "recovered_t0_state_error,"
                     "state_error_150s,state_error_300s,state_error_450s,state_error_600s,"
                     "state_error_900s,state_error_1200s,state_error_1500s,state_error_1800s,"
                     "adjoint_dot_defect,gradient_fd_relative_error,"
                     "newton_error_pressure_whitened_response_norm,"
                     "newton_error_flow_whitened_response_norm,"
                     "newton_error_state_gain_150s,newton_error_state_gain_300s,"
                     "newton_error_state_gain_450s,newton_error_state_gain_600s,"
                     "newton_error_state_gain_900s,newton_error_state_gain_1200s,"
                     "newton_error_state_gain_1500s,newton_error_state_gain_1800s,"
                     "remaining_error_pressure_tlm_norm,remaining_error_flow_tlm_norm,"
                     "final_pressure_residual_norm,final_flow_residual_norm,"
                     "remaining_error_pressure_cosine,remaining_error_flow_cosine,"
                     "svd_converged,svd_jacobi_sweeps,svd_max_column_correlation,"
                     "svd_weak_right_orthogonality_defect,"
                     "svd_numerical_rank,svd_unresolved_dimension,svd_rank_relative_cutoff,"
                     "svd_max_triplet_backward_error,"
                     "remaining_error_projection_onto_unresolved_subspace,"
                     "unresolved_error_state_gain_150s,unresolved_error_state_gain_300s,"
                     "unresolved_error_state_gain_450s,unresolved_error_state_gain_600s,"
                     "unresolved_error_state_gain_900s,unresolved_error_state_gain_1200s,"
                     "unresolved_error_state_gain_1500s,unresolved_error_state_gain_1800s,"
                     "remaining_error_projection_onto_three_weak_right_singular_vectors,"
                     "weak_mode_1_sigma,weak_mode_1_sigma_ratio,"
                     "weak_mode_1_left_residual_norm,weak_mode_1_right_residual_norm,"
                     "weak_mode_1_relative_triplet_residual,weak_mode_1_backward_triplet_error,"
                     "weak_mode_1_error_projection,"
                     "weak_mode_2_sigma,weak_mode_2_sigma_ratio,"
                     "weak_mode_2_left_residual_norm,weak_mode_2_right_residual_norm,"
                     "weak_mode_2_relative_triplet_residual,weak_mode_2_backward_triplet_error,"
                     "weak_mode_2_error_projection,"
                     "weak_mode_3_sigma,weak_mode_3_sigma_ratio,"
                     "weak_mode_3_left_residual_norm,weak_mode_3_right_residual_norm,"
                     "weak_mode_3_relative_triplet_residual,weak_mode_3_backward_triplet_error,"
                     "weak_mode_3_error_projection\n"
                  << cells << ',' << model.state_size() << ','
                  << prehistory.accepted_steps << ',' << truth.times.size() << ','
                  << truth.accepted_steps << ',' << truth.rejected_steps << ','
                  << observation_interval << ',' << samples.size() << ','
                  << truth.times.back() << ','
                  << fit.remaining_error_weak_modes.earliest_adequate_horizon_s << ','
                  << adequacy_options.prior_relative_sigma << ','
                  << adequacy_options.target_posterior_std_ratio << ','
                  << adequacy_options.target_coordinate_coverage << ','
                  << fit.newton_guess_relative_error << ','
                  << fit.initial_objective << ',' << fit.final_objective << ','
                  << fit.initial_data_objective << ',' << fit.final_data_objective << ','
                  << fit.initial_regularization_objective << ','
                  << fit.final_regularization_objective << ','
                  << fit.weak_mode_regularization_strength << ','
                  << fit.regularized_weak_mode_count << ','
                  << fit.initial_pressure_objective << ',' << fit.initial_flow_objective << ','
                  << fit.final_pressure_objective << ',' << fit.final_flow_objective << ','
                  << fit.initial_gradient_norm << ',' << fit.final_gradient_norm << ','
                  << fit.accepted_iterations << ',' << fit.objective_evaluations << ','
                  << fit.gradient_evaluations << ',' << fit.optimizer_iteration_limit << ','
                  << (fit.converged ? "converged" :
                      (fit.line_search_failed ? "line_search_failed" : "max_iterations")) << ','
                  << fit.recovered_initial_state_relative_error << ','
                  << fit.anchor_state_relative_errors[0] << ','
                  << fit.anchor_state_relative_errors[1] << ','
                  << fit.anchor_state_relative_errors[2] << ','
                  << fit.anchor_state_relative_errors[3] << ','
                  << fit.anchor_state_relative_errors[4] << ','
                  << fit.anchor_state_relative_errors[5] << ','
                  << fit.anchor_state_relative_errors[6] << ','
                  << fit.anchor_state_relative_errors[7] << ','
                  << fit.adjoint_defect << ',' << fit.gradient_fd_error << ','
                  << fit.initial_error_pressure_response << ','
                  << fit.initial_error_flow_response << ','
                  << fit.initial_error_state_gain[0] << ','
                  << fit.initial_error_state_gain[1] << ','
                  << fit.initial_error_state_gain[2] << ','
                  << fit.initial_error_state_gain[3] << ','
                  << fit.initial_error_state_gain[4] << ','
                  << fit.initial_error_state_gain[5] << ','
                  << fit.initial_error_state_gain[6] << ','
                  << fit.initial_error_state_gain[7] << ','
                  << fit.remaining_error_pressure_tlm_norm << ','
                  << fit.remaining_error_flow_tlm_norm << ','
                  << fit.final_pressure_residual_norm << ','
                  << fit.final_flow_residual_norm << ','
                  << fit.remaining_error_pressure_cosine << ','
                  << fit.remaining_error_flow_cosine << ','
                  << (fit.remaining_error_weak_modes.converged ? 1 : 0) << ','
                  << fit.remaining_error_weak_modes.sweeps << ','
                  << fit.remaining_error_weak_modes.maximum_column_correlation << ','
                  << fit.remaining_error_weak_modes.right_orthogonality_defect << ','
                  << fit.remaining_error_weak_modes.numerical_rank << ','
                  << fit.remaining_error_weak_modes.unresolved_dimension << ','
                  << fit.remaining_error_weak_modes.rank_relative_cutoff << ','
                  << fit.remaining_error_weak_modes.maximum_backward_triplet_error << ','
                  << fit.remaining_error_weak_modes.unresolved_error_projection << ','
                  << fit.remaining_error_weak_modes.unresolved_state_gain[0] << ','
                  << fit.remaining_error_weak_modes.unresolved_state_gain[1] << ','
                  << fit.remaining_error_weak_modes.unresolved_state_gain[2] << ','
                  << fit.remaining_error_weak_modes.unresolved_state_gain[3] << ','
                  << fit.remaining_error_weak_modes.unresolved_state_gain[4] << ','
                  << fit.remaining_error_weak_modes.unresolved_state_gain[5] << ','
                  << fit.remaining_error_weak_modes.unresolved_state_gain[6] << ','
                  << fit.remaining_error_weak_modes.unresolved_state_gain[7] << ','
                  << fit.remaining_error_weak_modes.projection_onto_three_weak_modes;
        for (std::size_t i = 0; i < std::min<std::size_t>(3,
                 fit.remaining_error_weak_modes.spectrum.size()); ++i) {
            const auto& mode = fit.remaining_error_weak_modes.spectrum[i];
            std::cout << ',' << mode.singular_value
                      << ',' << mode.singular_value_ratio
                      << ',' << mode.left_residual_norm
                      << ',' << mode.right_residual_norm
                      << ',' << mode.relative_triplet_residual
                      << ',' << mode.backward_triplet_error
                      << ',' << mode.remaining_error_projection;
        }
        std::cout << '\n';
        if (!spectrum_path.parent_path().empty())
            std::filesystem::create_directories(spectrum_path.parent_path());
        std::ofstream spectrum_file(spectrum_path);
        if (!spectrum_file)
            throw std::runtime_error("could not open singular-spectrum output: " +
                                     spectrum_path.string());
        spectrum_file << std::setprecision(17)
                      << "weak_to_strong_index,sigma,sigma_ratio,left_residual_norm,"
                         "right_residual_norm,relative_triplet_residual,"
                         "backward_triplet_error,remaining_error_projection,unresolved\n";
        for (std::size_t i = 0; i < fit.remaining_error_weak_modes.spectrum.size(); ++i) {
            const auto& mode = fit.remaining_error_weak_modes.spectrum[i];
            spectrum_file << i + 1 << ',' << mode.singular_value << ','
                          << mode.singular_value_ratio << ',' << mode.left_residual_norm << ','
                          << mode.right_residual_norm << ','
                          << mode.relative_triplet_residual << ','
                          << mode.backward_triplet_error << ','
                          << mode.remaining_error_projection << ','
                          << (mode.unresolved ? 1 : 0) << '\n';
        }
        if (!spectrum_file)
            throw std::runtime_error("failed while writing singular-spectrum output: " +
                                     spectrum_path.string());
        std::cerr << "full singular spectrum written to "
                  << spectrum_path.string() << '\n';

        if (!window_adequacy_path.parent_path().empty())
            std::filesystem::create_directories(window_adequacy_path.parent_path());
        std::ofstream window_file(window_adequacy_path);
        if (!window_file)
            throw std::runtime_error("could not open window-adequacy output: " +
                                     window_adequacy_path.string());
        window_file << std::setprecision(17)
                    << "window_s,observation_count,prior_relative_sigma,"
                       "overall_rms_posterior_std_ratio,"
                       "cell_mass_rms_posterior_std_ratio,flow_rms_posterior_std_ratio,"
                       "cell_mass_fraction_below_target,flow_fraction_below_target,"
                       "target_posterior_std_ratio,target_coordinate_coverage,adequate\n";
        for (const auto& point : fit.remaining_error_weak_modes.window_adequacy)
            window_file << point.horizon_s << ',' << point.observation_count << ','
                        << adequacy_options.prior_relative_sigma << ','
                        << point.overall_rms_posterior_std_ratio << ','
                        << point.mass_rms_posterior_std_ratio << ','
                        << point.flow_rms_posterior_std_ratio << ','
                        << point.mass_coordinate_coverage << ','
                        << point.flow_coordinate_coverage << ','
                        << adequacy_options.target_posterior_std_ratio << ','
                        << adequacy_options.target_coordinate_coverage << ','
                        << (point.adequate ? 1 : 0) << '\n';
        if (!window_file)
            throw std::runtime_error("failed while writing window-adequacy output: " +
                                     window_adequacy_path.string());
        std::cerr << "window adequacy profile written to "
                  << window_adequacy_path.string() << '\n';
        if (!passed)
            throw std::runtime_error(
                "transient update failed to improve the objective or derivative checks");
    } catch (const std::exception& error) {
        std::cerr << "pipe_short_transient_state_recovery: "
                  << error.what() << '\n';
        return 1;
    }
    return 0;
}
