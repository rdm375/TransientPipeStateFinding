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
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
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
constexpr int maximum_optimizer_iterations = 16;
constexpr std::size_t lbfgs_history = 6;

constexpr std::array<double, 4> anchor_times{
    150.0, 300.0, 450.0, 600.0};
std::vector<double> integration_targets()
{
    std::vector<double> result{pulse_start, pulse_end, final_time,
        anchor_times[0], anchor_times[1], anchor_times[2], anchor_times[3]};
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
    const pipe_state::IsothermalPipeModel& model, double flow)
{
    const auto rhs = [&model, flow](auto state, auto value) {
        model.scaled_rhs(state, value, flow);
    };
    const auto jacobian = [&model, flow](auto state, auto direction, auto value) {
        model.scaled_jacobian_action(state, direction, value, flow);
    };
    return asdole::MatrixFreeStepper(rhs, jacobian, theta, linear_options());
}

asdole::MatrixFreeDerivativeActions make_derivatives(
    const pipe_state::IsothermalPipeModel& model, double flow)
{
    return {
        [&model, flow](auto state, auto cotangent, auto value) {
            model.scaled_jacobian_transpose_action(state, cotangent, value, flow);
        },
        [&model, flow](auto state, auto direction, auto vector, auto value) {
            model.scaled_jacobian_directional_action(
                state, direction, vector, value, flow);
        },
        [&model, flow](auto state, auto left, auto right) {
            return model.scaled_hessian_bilinear_pullback(
                state, left, right, flow);
        }};
}

ForwardRun generate_truth(
    const pipe_state::IsothermalPipeModel& model,
    std::span<const double> initial_state,
    bool prehistory = false)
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
    const double horizon = prehistory ? prehistory_duration : final_time;
    const std::vector<double> targets = prehistory
        ? std::vector<double>{prehistory_duration} : integration_targets();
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

std::vector<ObservationSample> observation_samples(const ForwardRun& run)
{
    std::vector<ObservationSample> result;
    for (double time = 0.0; time <= final_time; time += observation_interval) {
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
        std::span<const ObservationSample> samples)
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
            segment->stepper = std::make_unique<asdole::MatrixFreeStepper>(
                make_stepper(model, flow));
            std::vector<asdole::MatrixFreeStepStages> cached_stages(
                run.step_stages.begin() + static_cast<std::ptrdiff_t>(begin),
                run.step_stages.begin() + static_cast<std::ptrdiff_t>(end));
            segment->trajectory = std::make_unique<asdole::MatrixFreeTrajectoryLinearization>(
                *segment->stepper, make_derivatives(model, flow),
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

struct WeakModeEstimate {
    double eigenvalue_over_scale{};
    double eigenvector_residual_over_scale{};
    double remaining_error_projection{};
    double observation_gain{};
};

// Shifted power iteration on I - (J^T W J)/scale targets a weakly
// observed mode that overlaps the remaining state error.
WeakModeEstimate estimate_error_seeded_weak_mode(
    const CompositeSensitivity& sensitivity,
    std::span<const double> weights,
    std::span<const double> remaining_error)
{
    const std::size_t n = sensitivity.input_dimension();
    if (remaining_error.size() != n)
        throw std::invalid_argument("weak-mode seed has wrong state dimension");
    const double error_norm = norm(remaining_error);
    if (!(error_norm > 0.0)) return {};

    asdole::Vector mode(n);
    for (std::size_t i = 0; i < n; ++i)
        mode[i] = std::sin(0.37 * static_cast<double>(i + 1));
    double mode_norm = norm(mode);
    for (double& value : mode) value /= mode_norm;

    double largest_ritz = 0.0;
    for (int iteration = 0; iteration < 6; ++iteration) {
        const auto image = sensitivity.weighted_gram_action(mode, weights);
        largest_ritz = std::max(0.0, dot(mode, image));
        const double image_norm = norm(image);
        if (!(image_norm > 0.0)) return {};
        for (std::size_t i = 0; i < n; ++i)
            mode[i] = image[i] / image_norm;
    }

    const double spectral_scale = 2.0 * largest_ritz;
    if (!(spectral_scale > 0.0) || !std::isfinite(spectral_scale)) return {};

    for (std::size_t i = 0; i < n; ++i)
        mode[i] = remaining_error[i] / error_norm;
    for (int iteration = 0; iteration < 12; ++iteration) {
        const auto image = sensitivity.weighted_gram_action(mode, weights);
        for (std::size_t i = 0; i < n; ++i)
            mode[i] -= image[i] / spectral_scale;
        mode_norm = norm(mode);
        if (!(mode_norm > 0.0) || !std::isfinite(mode_norm)) return {};
        for (double& value : mode) value /= mode_norm;
    }

    const auto image = sensitivity.weighted_gram_action(mode, weights);
    const double rayleigh = std::max(0.0, dot(mode, image));
    asdole::Vector eigen_residual(n);
    for (std::size_t i = 0; i < n; ++i)
        eigen_residual[i] = image[i] - rayleigh * mode[i];

    return {rayleigh / spectral_scale,
            norm(eigen_residual) / spectral_scale,
            std::abs(dot(mode, remaining_error)) / error_norm,
            std::sqrt(rayleigh)};
}

struct LocalSolve {
    double objective{};
    double pressure_objective{};
    double flow_objective{};
    asdole::Vector gradient;
    double adjoint_defect{};
    double directional_pressure_response{};
    double directional_flow_response{};
    std::array<double, anchor_times.size()> directional_state_gain{};
};

double objective_on_frozen_grid(
    const pipe_state::IsothermalPipeModel& model,
    std::span<const double> initial_state,
    const ForwardRun& truth,
    std::size_t first_node,
    std::span<const ObservationSample> samples,
    std::span<const Observation> data,
    std::span<const double> weights)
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
    const auto gradient = sensitivity.weighted_transpose_apply(residual, weights);
    double adjoint_defect = 0.0;
    double directional_pressure_response = 0.0;
    double directional_flow_response = 0.0;
    std::array<double, anchor_times.size()> directional_state_gain{};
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

    return {objective, pressure_objective, flow_objective, gradient, adjoint_defect,
            directional_pressure_response, directional_flow_response,
            directional_state_gain};
}

struct FullHorizonFitResult {
    double initial_objective{};
    double final_objective{};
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
    WeakModeEstimate remaining_error_weak_mode{};
    int accepted_iterations{};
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
    std::span<const double> newton_guess)
{
    if (truth_observations.size() != samples.size() || truth.states.empty())
        throw std::invalid_argument("full-horizon truth and observations differ in size");
    const std::vector<double> weights(samples.size(), 1.0);
    asdole::Vector estimate(newton_guess.begin(), newton_guess.end());
    int accepted_iterations = 0;
    int objective_evaluations = 0;
    int gradient_evaluations = 0;
    double gradient_fd_error = 0.0;
    asdole::Vector newton_error(estimate.size());
    for (std::size_t i = 0; i < estimate.size(); ++i)
        newton_error[i] = estimate[i] - truth.states.front()[i];
    auto local = linearize(model, estimate, truth, 0,
                           samples, truth_observations, weights, true, newton_error);
    ++gradient_evaluations;
    ++objective_evaluations;
    const double initial_objective = local.objective;
    const double initial_pressure_objective = local.pressure_objective;
    const double initial_flow_objective = local.flow_objective;
    const double initial_error_pressure_response = local.directional_pressure_response;
    const double initial_error_flow_response = local.directional_flow_response;
    const auto initial_error_state_gain = local.directional_state_gain;
    const double initial_gradient_norm = norm(local.gradient);
    const double gradient_tolerance = 1.0e-5 * std::max(1.0, initial_gradient_norm);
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
        model, plus, truth, 0, samples, truth_observations, weights);
    const double minus_objective = objective_on_frozen_grid(
        model, minus, truth, 0, samples, truth_observations, weights);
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
                    truth_observations, weights);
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
                                    samples, truth_observations, weights, false);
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

    CompositeSensitivity final_sensitivity(model, recovered, samples);
    const auto remaining_error_weak_mode = estimate_error_seeded_weak_mode(
        final_sensitivity, weights, remaining_error);
    const auto remaining_error_tangent =
        final_sensitivity.apply(remaining_error);
    const auto final_observations = observe(recovered, model, samples);

    double pressure_tangent_square = 0.0;
    double flow_tangent_square = 0.0;
    double pressure_residual_square = 0.0;
    double flow_residual_square = 0.0;
    double pressure_tangent_residual_dot = 0.0;
    double flow_tangent_residual_dot = 0.0;

    for (std::size_t k = 0; k < samples.size(); ++k) {
        const double dp = remaining_error_tangent[2 * k] / pressure_sigma_pa;
        const double dq = remaining_error_tangent[2 * k + 1] /
            inlet_flow_sigma_kg_s;
        const double rp =
            (final_observations[k].outlet_pressure -
             truth_observations[k].outlet_pressure) / pressure_sigma_pa;
        const double rq =
            (final_observations[k].inlet_flow -
             truth_observations[k].inlet_flow) / inlet_flow_sigma_kg_s;

        pressure_tangent_square += weights[k] * dp * dp;
        flow_tangent_square += weights[k] * dq * dq;
        pressure_residual_square += weights[k] * rp * rp;
        flow_residual_square += weights[k] * rq * rq;
        pressure_tangent_residual_dot += weights[k] * dp * rp;
        flow_tangent_residual_dot += weights[k] * dq * rq;
    }

    const double remaining_error_pressure_tlm_norm =
        std::sqrt(pressure_tangent_square);
    const double remaining_error_flow_tlm_norm =
        std::sqrt(flow_tangent_square);
    const double final_pressure_residual_norm =
        std::sqrt(pressure_residual_square);
    const double final_flow_residual_norm =
        std::sqrt(flow_residual_square);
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
    result.remaining_error_weak_mode = remaining_error_weak_mode;
    result.accepted_iterations = accepted_iterations;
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
        if (argc == 3 && std::string(argv[1]) == "--cells")
            cells = static_cast<std::size_t>(std::stoul(argv[2]));
        else if (argc != 1)
            throw std::invalid_argument(
                "usage: pipe_short_transient_state_recovery [--cells N]");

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
        const auto truth = generate_truth(model, truth_initial_state);
        std::cerr << "truth accepted_steps=" << truth.accepted_steps
                  << " rejected_steps=" << truth.rejected_steps << '\n';
        const auto samples = observation_samples(truth);
        const auto data = observe(truth, model, samples);
        std::cerr << "starting one transient state update from the Newton state\n";
        const auto fit = recover_full_horizon(
            model, truth, data, samples, nominal_state);

        const bool passed = truth.accepted_steps > 0 &&
            fit.converged && !fit.line_search_failed &&
            std::isfinite(fit.initial_objective) &&
            std::isfinite(fit.final_objective) &&
            std::isfinite(fit.final_gradient_norm) &&
            fit.final_objective < fit.initial_objective &&
            fit.adjoint_defect < 1.0e-6 && fit.gradient_fd_error < 1.0e-3;

        std::cout << std::setprecision(12)
                  << "cells,initial_state_dimension,prehistory_steps,truth_nodes,accepted_steps,"
                     "rejected_steps,observation_interval_s,observation_count,horizon_s,"
                     "newton_guess_state_error,initial_objective,final_objective,"
                     "initial_pressure_objective,initial_flow_objective,"
                     "final_pressure_objective,final_flow_objective,"
                     "initial_gradient_norm,final_gradient_norm,accepted_iterations,"
                     "objective_evaluations,gradient_evaluations,status,"
                     "recovered_t0_state_error,"
                     "state_error_150s,state_error_300s,state_error_450s,state_error_600s,"
                     "adjoint_dot_defect,gradient_fd_relative_error,"
                     "newton_error_pressure_whitened_response_norm,"
                     "newton_error_flow_whitened_response_norm,"
                     "newton_error_state_gain_150s,newton_error_state_gain_300s,"
                     "newton_error_state_gain_450s,newton_error_state_gain_600s,"
                     "remaining_error_pressure_tlm_norm,remaining_error_flow_tlm_norm,"
                     "final_pressure_residual_norm,final_flow_residual_norm,"
                     "remaining_error_pressure_cosine,remaining_error_flow_cosine,"
                     "weak_mode_eigenvalue_over_scale,weak_mode_ritz_residual_over_scale,"
                     "remaining_error_projection_onto_weak_mode,weak_mode_observation_gain\n"
                  << cells << ',' << model.state_size() << ','
                  << prehistory.accepted_steps << ',' << truth.times.size() << ','
                  << truth.accepted_steps << ',' << truth.rejected_steps << ','
                  << observation_interval << ',' << samples.size() << ','
                  << truth.times.back() << ',' << fit.newton_guess_relative_error << ','
                  << fit.initial_objective << ',' << fit.final_objective << ','
                  << fit.initial_pressure_objective << ',' << fit.initial_flow_objective << ','
                  << fit.final_pressure_objective << ',' << fit.final_flow_objective << ','
                  << fit.initial_gradient_norm << ',' << fit.final_gradient_norm << ','
                  << fit.accepted_iterations << ',' << fit.objective_evaluations << ','
                  << fit.gradient_evaluations << ','
                  << (fit.converged ? "converged" :
                      (fit.line_search_failed ? "line_search_failed" : "max_iterations")) << ','
                  << fit.recovered_initial_state_relative_error << ','
                  << fit.anchor_state_relative_errors[0] << ','
                  << fit.anchor_state_relative_errors[1] << ','
                  << fit.anchor_state_relative_errors[2] << ','
                  << fit.anchor_state_relative_errors[3] << ','
                  << fit.adjoint_defect << ',' << fit.gradient_fd_error << ','
                  << fit.initial_error_pressure_response << ','
                  << fit.initial_error_flow_response << ','
                  << fit.initial_error_state_gain[0] << ','
                  << fit.initial_error_state_gain[1] << ','
                  << fit.initial_error_state_gain[2] << ','
                  << fit.initial_error_state_gain[3] << ','
                  << fit.remaining_error_pressure_tlm_norm << ','
                  << fit.remaining_error_flow_tlm_norm << ','
                  << fit.final_pressure_residual_norm << ','
                  << fit.final_flow_residual_norm << ','
                  << fit.remaining_error_pressure_cosine << ','
                  << fit.remaining_error_flow_cosine << ','
                  << fit.remaining_error_weak_mode.eigenvalue_over_scale << ','
                  << fit.remaining_error_weak_mode.eigenvector_residual_over_scale << ','
                  << fit.remaining_error_weak_mode.remaining_error_projection << ','
                  << fit.remaining_error_weak_mode.observation_gain << '\n';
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
