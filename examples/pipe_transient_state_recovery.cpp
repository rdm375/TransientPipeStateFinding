// SPDX-License-Identifier: AGPL-3.0-only
#include "pipe_state/initializer_seed.hpp"
#include "pipe_state/simulator.hpp"
#include "pipe_state/steady_state.hpp"

#include "asdole/adaptive.hpp"
#include "asdole/matrix_free_differentiation.hpp"
#include "asdole/matrix_free_observations.hpp"
#include "asdole/inverse.hpp"
#include "thermomodel/methane_caloric.hpp"
#include "thermomodel/peng_robinson.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double final_time = 7200.0;
constexpr double transient_prehistory_time = 300.0;
constexpr double transient_analysis_time = 600.0;
constexpr double transient_prehistory_flow = 102.0;
constexpr double pressure_sigma_pa = 1000.0;
constexpr double inlet_flow_sigma_kg_s = 1.0;
constexpr double theta = 0.65;
constexpr int maximum_cg_iterations = 6;

struct ObservationRecord {
    double time{};
    double outlet_pressure{};
    double inlet_flow{};
};

struct ForwardRun {
    pipe_state::Trajectory trajectory;
    std::vector<asdole::Vector> scaled_states;
    std::size_t accepted_steps{};
    std::size_t rejected_steps{};
    double minimum_step{std::numeric_limits<double>::infinity()};
    double maximum_step{};
};

double dot(std::span<const double> a, std::span<const double> b)
{
    if (a.size() != b.size()) throw std::invalid_argument("dot-product size mismatch");
    double result = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) result += a[i] * b[i];
    return result;
}

double norm(std::span<const double> value)
{
    return std::sqrt(dot(value, value));
}

ForwardRun simulate_state(
    const pipe_state::IsothermalPipeModel& model,
    std::span<const double> scaled_initial,
    double outlet_flow,
    double duration = final_time)
{
    asdole::AdaptiveOptions adaptive_options;
    adaptive_options.absolute_tolerance = 1.0e-8;
    adaptive_options.relative_tolerance = 1.0e-6;
    adaptive_options.maximum_step = 60.0;
    const asdole::StepSizeController controller(theta, adaptive_options);
    const auto rhs = [&model, outlet_flow](auto state, auto value) {
        model.scaled_rhs(state, value, outlet_flow);
    };
    const auto jacobian = [&model, outlet_flow](auto state, auto direction, auto value) {
        model.scaled_jacobian_action(state, direction, value, outlet_flow);
    };
    asdole::GmresOptions linear_options;
    linear_options.relative_tolerance = 1.0e-11;
    linear_options.absolute_tolerance = 1.0e-13;
    const asdole::MatrixFreeStepper stepper(rhs, jacobian, theta, linear_options);

    ForwardRun run;
    asdole::Vector state(scaled_initial.begin(), scaled_initial.end());
    run.trajectory.times.push_back(0.0);
    run.trajectory.states.push_back(model.unscale_state(state));
    run.scaled_states.push_back(state);
    double time = 0.0;
    double h = 0.1;
    std::size_t attempts = 0;
    while (time < duration) {
        if (++attempts > 100000)
            throw std::runtime_error("adaptive pipe transient exceeded attempt limit");
        const double remaining = duration - time;
        h = std::min(h, remaining);
        const auto trial = stepper.step(state, h);
        const auto decision = controller.assess(state, trial.step, h);
        if (decision.accept) {
            state = trial.step.state;
            time = h == remaining ? duration : time + h;
            run.trajectory.times.push_back(time);
            run.trajectory.states.push_back(model.unscale_state(state));
            run.scaled_states.push_back(state);
            run.trajectory.linear_iterations += trial.linear_iterations;
            run.trajectory.maximum_linear_residual = std::max(
                run.trajectory.maximum_linear_residual,
                trial.maximum_linear_residual);
            ++run.accepted_steps;
            run.minimum_step = std::min(run.minimum_step, h);
            run.maximum_step = std::max(run.maximum_step, h);
        } else {
            ++run.rejected_steps;
        }
        if (!decision.accept && h <= adaptive_options.minimum_step * (1.0 + 1.0e-12))
            throw std::runtime_error("adaptive pipe transient reached minimum step after rejection");
        h = decision.next_step;
    }
    return run;
}

pipe_state::PressureFlowState seed_profile(
    const pipe_state::Configuration& configuration,
    const thermomodel::Model& eos)
{
    return pipe_state::make_isothermal_initializer_seed(configuration, eos).pressure_flow;
}

std::vector<ObservationRecord> observe(
    const ForwardRun& run,
    const pipe_state::IsothermalPipeModel& model)
{
    std::vector<ObservationRecord> observations;
    observations.reserve(run.trajectory.states.size());
    for (std::size_t k = 0; k < run.trajectory.states.size(); ++k) {
        const auto decoded = model.decode(run.trajectory.states[k]);
        observations.push_back({run.trajectory.times[k],
                                decoded.pressure.back(), decoded.flow.front()});
    }
    return observations;
}

std::vector<double> time_weights(std::span<const double> times)
{
    if (times.size() < 2) throw std::invalid_argument("need at least two observation times");
    // The records are discrete sensor samples, not quadrature points for a
    // continuous-time integral. Give each recorded time equal statistical
    // weight so the initial transient measurements are not suppressed.
    return std::vector<double>(times.size(), 1.0 / static_cast<double>(times.size()));
}

double objective_from_residual(
    std::span<const double> residual,
    std::span<const asdole::ParameterObservationSample> samples)
{
    if (residual.size() != samples.size())
        throw std::invalid_argument("residual and observation sample counts differ");
    double value = 0.0;
    std::size_t offset = 0;
    for (const auto& sample : samples) {
        const auto block = residual.subspan(offset,
            sample.observation.observation_dimension);
        const auto precision = sample.precision_apply
            ? sample.precision_apply(block)
            : asdole::Vector(block.begin(), block.end());
        value += 0.5 * sample.quadrature_weight * dot(block, precision);
        offset += block.size();
    }
    return value;
}

double evaluate_objective(
    const pipe_state::IsothermalPipeModel& model,
    std::span<const double> scaled_initial,
    double outlet_flow,
    std::span<const ObservationRecord> data,
    std::span<const double> weights,
    double duration = final_time)
{
    const auto run = simulate_state(model, scaled_initial, outlet_flow, duration);
    const auto prediction = observe(run, model);
    double objective = 0.0;
    for (std::size_t k = 0; k < prediction.size(); ++k) {
        const double pressure_residual =
            prediction[k].outlet_pressure - data[k].outlet_pressure;
        const double flow_residual = prediction[k].inlet_flow - data[k].inlet_flow;
        objective += 0.5 * weights[k] *
            (pressure_residual * pressure_residual /
                 (pressure_sigma_pa * pressure_sigma_pa) +
             flow_residual * flow_residual /
                 (inlet_flow_sigma_kg_s * inlet_flow_sigma_kg_s));
    }
    return objective;
}

std::vector<asdole::ParameterObservationSample> make_observation_samples(
    const pipe_state::IsothermalPipeModel& model,
    const ForwardRun& run,
    const std::vector<double>& weights)
{
    const std::size_t n = model.configuration().cells;
    std::vector<asdole::ParameterObservationSample> samples;
    samples.reserve(2 * run.trajectory.states.size());
    for (std::size_t k = 0; k < run.trajectory.states.size(); ++k) {
        const auto pressure_gradient = model.scaled_pressure_observation_gradient(
            run.scaled_states[k], n);
        asdole::LinearObservationOperator outlet_pressure{
            model.state_size(), 1,
            [pressure_gradient](std::span<const double> direction) {
                return asdole::Vector{dot(pressure_gradient, direction)};
            },
            [pressure_gradient](std::span<const double> cotangent) {
                asdole::Vector result = pressure_gradient;
                for (double& value : result) value *= cotangent[0];
                return result;
            }};
        samples.push_back({k, std::move(outlet_pressure), weights[k],
            [](std::span<const double> residual) {
                return asdole::Vector{residual[0] /
                    (pressure_sigma_pa * pressure_sigma_pa)};
            }, {}, {}});

        const std::size_t inlet_flow_index = n;
        const double flow_scale = model.configuration().flow_state_scale;
        asdole::LinearObservationOperator inlet_flow{
            model.state_size(), 1,
            [inlet_flow_index, flow_scale](std::span<const double> direction) {
                return asdole::Vector{flow_scale * direction[inlet_flow_index]};
            },
            [inlet_flow_index, flow_scale, dimension = model.state_size()]
            (std::span<const double> cotangent) {
                asdole::Vector result(dimension, 0.0);
                result[inlet_flow_index] = flow_scale * cotangent[0];
                return result;
            }};
        samples.push_back({k, std::move(inlet_flow), weights[k],
            [](std::span<const double> residual) {
                return asdole::Vector{residual[0] /
                    (inlet_flow_sigma_kg_s * inlet_flow_sigma_kg_s)};
            }, {}, {}});
    }
    return samples;
}

struct Linearization {
    double objective{};
    asdole::Vector gradient;
    asdole::Vector residual;
    asdole::Vector direction;
    int cg_iterations{};
    double cg_relative_residual{};
    double adjoint_defect{};
};

Linearization linearize(
    const pipe_state::IsothermalPipeModel& model,
    std::span<const double> scaled_initial,
    double outlet_flow,
    std::span<const ObservationRecord> data,
    std::span<const double> weights,
    double damping,
    double duration = final_time)
{
    auto run = simulate_state(model, scaled_initial, outlet_flow, duration);
    const std::size_t node_count = run.trajectory.states.size();
    if (data.size() != node_count || weights.size() != node_count)
        throw std::invalid_argument("observation history does not match the time grid");

    std::vector<double> step_sizes(node_count - 1);
    for (std::size_t k = 0; k < step_sizes.size(); ++k)
        step_sizes[k] = run.trajectory.times[k + 1] - run.trajectory.times[k];
    const auto rhs = [&model, outlet_flow](auto state, auto value) {
        model.scaled_rhs(state, value, outlet_flow);
    };
    const auto jacobian = [&model, outlet_flow](auto state, auto direction, auto value) {
        model.scaled_jacobian_action(state, direction, value, outlet_flow);
    };
    asdole::GmresOptions linear_options;
    linear_options.relative_tolerance = 1.0e-11;
    linear_options.absolute_tolerance = 1.0e-13;
    const asdole::MatrixFreeStepper stepper(rhs, jacobian, theta, linear_options);
    asdole::MatrixFreeDerivativeActions derivatives{
        [&model, outlet_flow](auto state, auto cotangent, auto value) {
            model.scaled_jacobian_transpose_action(
                state, cotangent, value, outlet_flow);
        },
        [&model, outlet_flow](auto state, auto direction, auto vector, auto value) {
            model.scaled_jacobian_directional_action(
                state, direction, vector, value, outlet_flow);
        },
        [&model, outlet_flow](auto state, auto left, auto right) {
            return model.scaled_hessian_bilinear_pullback(
                state, left, right, outlet_flow);
        }};
    const asdole::MatrixFreeTrajectoryLinearization trajectory(
        stepper, std::move(derivatives), run.scaled_states, std::move(step_sizes));
    const auto samples = make_observation_samples(model, run,
        std::vector<double>(weights.begin(), weights.end()));

    asdole::MatrixFreeParameterDerivativeActions no_direct_parameters{
        [dimension = model.state_size()](auto, auto) {
            return asdole::Vector(dimension, 0.0);
        },
        [](auto, auto, auto, auto output) {
            std::fill(output.begin(), output.end(), 0.0);
        },
        [dimension = model.state_size()](auto, auto) {
            return asdole::Vector(dimension, 0.0);
        },
        [dimension = model.state_size()](auto, auto, auto) {
            return asdole::Vector(dimension, 0.0);
        }};
    const std::size_t dimension = model.state_size();
    asdole::MatrixFreeParameterObservationSensitivityOperator sensitivity(
        trajectory, dimension,
        [dimension](std::span<const double> direction) {
            return asdole::Vector(direction.begin(), direction.end());
        },
        [dimension](std::span<const double> cotangent) {
            if (cotangent.size() != dimension)
                throw std::invalid_argument("initial-state adjoint has wrong dimension");
            return asdole::Vector(cotangent.begin(), cotangent.end());
        }, std::move(no_direct_parameters), samples);

    const auto predictions = observe(run, model);
    asdole::Vector residual;
    residual.reserve(2 * node_count);
    for (std::size_t k = 0; k < node_count; ++k) {
        residual.push_back(predictions[k].outlet_pressure - data[k].outlet_pressure);
        residual.push_back(predictions[k].inlet_flow - data[k].inlet_flow);
    }
    const double objective = objective_from_residual(residual, samples);
    const auto gradient = sensitivity.weighted_transpose_apply(residual);

    asdole::Vector test_direction(dimension), test_cotangent(sensitivity.output_dimension());
    for (std::size_t i = 0; i < test_direction.size(); ++i)
        test_direction[i] = std::sin(0.17 * static_cast<double>(i + 1));
    for (std::size_t i = 0; i < test_cotangent.size(); ++i)
        test_cotangent[i] = std::cos(0.11 * static_cast<double>(i + 1));
    const auto observation_tangent = sensitivity.apply(test_direction);
    const auto observation_pullback = sensitivity.transpose_apply(test_cotangent);
    const double adjoint_left = dot(observation_tangent, test_cotangent);
    const double adjoint_right = dot(test_direction, observation_pullback);
    const double adjoint_defect = std::abs(adjoint_left - adjoint_right) /
        std::max({1.0, std::abs(adjoint_left), std::abs(adjoint_right)});

    if (norm(gradient) <= 1.0e-12)
        return {objective, gradient, std::move(residual),
                asdole::Vector(dimension, 0.0), 0, 0.0, adjoint_defect};

    // Solve (S^T W S + damping I) delta = -gradient by CG. This keeps the
    // initial-state inverse matrix-free in the control space.
    asdole::Vector direction(dimension, 0.0);
    asdole::Vector rhs_cg(dimension);
    for (std::size_t i = 0; i < dimension; ++i) rhs_cg[i] = -gradient[i];
    asdole::Vector residual_cg = rhs_cg;
    asdole::Vector search = residual_cg;
    double residual_square = dot(residual_cg, residual_cg);
    const double initial_residual_norm = std::sqrt(residual_square);
    int cg_iterations = 0;
    for (; cg_iterations < maximum_cg_iterations && residual_square > 0.0;
         ++cg_iterations) {
        auto image = sensitivity.weighted_gram_action(search);
        for (std::size_t i = 0; i < dimension; ++i) image[i] += damping * search[i];
        const double curvature = dot(search, image);
        if (!(curvature > 0.0) || !std::isfinite(curvature)) break;
        const double alpha = residual_square / curvature;
        for (std::size_t i = 0; i < dimension; ++i) {
            direction[i] += alpha * search[i];
            residual_cg[i] -= alpha * image[i];
        }
        const double next_square = dot(residual_cg, residual_cg);
        if (std::sqrt(next_square) <= 0.1 * std::max(initial_residual_norm, 1.0e-30)) {
            residual_square = next_square;
            ++cg_iterations;
            break;
        }
        const double beta = next_square / residual_square;
        for (std::size_t i = 0; i < dimension; ++i)
            search[i] = residual_cg[i] + beta * search[i];
        residual_square = next_square;
    }
    const double cg_relative_residual = initial_residual_norm > 0.0
        ? std::sqrt(residual_square) / initial_residual_norm : 0.0;
    return {objective, gradient, std::move(residual), std::move(direction),
            cg_iterations, cg_relative_residual, adjoint_defect};
}

} // namespace

int main(int argc, char** argv)
{
    try {
        std::size_t cells = 100;
        bool transient_smoke = false;
        if (argc == 2 && std::string(argv[1]) == "--transient-smoke") {
            transient_smoke = true;
        } else if (argc == 3 && std::string(argv[1]) == "--cells") {
            cells = static_cast<std::size_t>(std::stoul(argv[2]));
        } else if (argc != 1) {
            throw std::invalid_argument(
                "usage: pipe_transient_state_recovery [--cells N | --transient-smoke]");
        }
        pipe_state::Configuration truth_configuration;
        // Use the full standard 100-cell pipe mesh by default. A smaller mesh
        // remains available for quick local checks with --cells.
        truth_configuration.cells = cells;
        thermomodel::PengRobinson methane(
            thermomodel::make_methane_nasa_low_cp());
        pipe_state::IsothermalPipeModel truth_model(truth_configuration, methane);

        // Truth initial state: Newton-correct the upstream initializer, then
        // leave the boundary conditions fixed for the full two-hour run.
        const auto truth_seed = seed_profile(truth_configuration, methane);
        const auto truth_steady = pipe_state::solve_steady_state(
            truth_model, truth_model.encode(truth_seed), {1.0e-12, 100});
        const auto truth_scaled = truth_model.scale_state(truth_steady.conserved_state);
        const double analysis_duration = transient_smoke
            ? transient_analysis_time : final_time;
        asdole::Vector analysis_initial = truth_scaled;
        if (transient_smoke) {
            const auto prehistory = simulate_state(
                truth_model, truth_scaled, transient_prehistory_flow,
                transient_prehistory_time);
            analysis_initial = prehistory.scaled_states.back();
        }
        const auto truth_run = simulate_state(
            truth_model, analysis_initial, truth_configuration.outlet_mass_flow,
            analysis_duration);
        const auto data = observe(truth_run, truth_model);
        if (transient_smoke) {
            double maximum_transient_drift = 0.0;
            for (const auto& state : truth_run.scaled_states)
                for (std::size_t i = 0; i < state.size(); ++i)
                    maximum_transient_drift = std::max(maximum_transient_drift,
                        std::abs(state[i] - analysis_initial[i]));

            const bool finite_observations = std::all_of(
                data.begin(), data.end(), [](const ObservationRecord& sample) {
                    return std::isfinite(sample.outlet_pressure) &&
                           std::isfinite(sample.inlet_flow);
                });
            if (truth_run.accepted_steps == 0 || !finite_observations ||
                maximum_transient_drift <= 1.0e-7 ||
                std::abs(analysis_duration -
                         truth_run.trajectory.times.back()) > 1.0e-8)
                throw std::runtime_error("transient forward smoke check failed");

            asdole::Vector initial_offset(analysis_initial.size());
            for (std::size_t i = 0; i < initial_offset.size(); ++i)
                initial_offset[i] = analysis_initial[i] - truth_scaled[i];

            std::cout << std::setprecision(12)
                      << "cells,prehistory_s,prehistory_flow_kg_s,"
                         "analysis_horizon_s,accepted_steps,rejected_steps,"
                         "observation_nodes,initial_offset_from_newton,"
                         "max_scaled_transient_drift\\n"
                      << truth_configuration.cells << ','
                      << transient_prehistory_time << ','
                      << transient_prehistory_flow << ','
                      << truth_run.trajectory.times.back() << ','
                      << truth_run.accepted_steps << ','
                      << truth_run.rejected_steps << ',' << data.size() << ','
                      << norm(initial_offset) /
                         std::max(1.0e-30, norm(truth_scaled)) << ','
                      << maximum_transient_drift << '\\n';
            return 0;
        }
        const auto weights = time_weights(truth_run.trajectory.times);

        // Smoke-test the exact Newton truth as the estimator start. Since the
        // observations come from this same trajectory, the least-squares
        // residual and adjoint gradient should vanish and optimization should
        // terminate before taking a Gauss-Newton step.
        Linearization local;
        const auto linearizer = [&](std::span<const double> parameters) {
            local = linearize(
                truth_model, parameters, truth_configuration.outlet_mass_flow,
                data, weights, 1.0e-3, analysis_duration);
            asdole::DenseMatrix gauss_newton(parameters.size(), parameters.size());
            return asdole::LeastSquaresLinearization{
                local.objective, local.gradient, std::move(gauss_newton)};
        };
        const auto objective = [&](std::span<const double> parameters) {
            return evaluate_objective(
                truth_model, parameters, truth_configuration.outlet_mass_flow,
                data, weights, analysis_duration);
        };
        const auto inverse = asdole::damped_gauss_newton(
            linearizer, objective, analysis_initial);
        const auto& estimate = inverse.parameters;
        double maximum_scaled_drift = 0.0;
        for (const auto& state : truth_run.scaled_states)
            for (std::size_t i = 0; i < state.size(); ++i)
                maximum_scaled_drift = std::max(
                    maximum_scaled_drift, std::abs(state[i] - analysis_initial[i]));

        const double gradient_norm = inverse.gradient_norm;
        asdole::Vector state_difference(estimate.size());
        for (std::size_t i = 0; i < estimate.size(); ++i)
            state_difference[i] = estimate[i] - analysis_initial[i];
        const double state_error = norm(state_difference) /
            std::max(1.0e-30, norm(analysis_initial));
        const bool immediate_stop = inverse.converged && inverse.iterations == 0 &&
            gradient_norm <= 1.0e-12 && inverse.objective <= 1.0e-20;
        const bool trajectory_check = transient_smoke
            ? maximum_scaled_drift > 1.0e-7
            : maximum_scaled_drift <= 1.0e-6;
        if (std::abs(analysis_duration - truth_run.trajectory.times.back()) > 1.0e-8 ||
            !immediate_stop || local.adjoint_defect > 1.0e-7 ||
            !trajectory_check) {
            std::cerr << "smoke diagnostics: final_time="
                      << truth_run.trajectory.times.back()
                      << " accepted_steps=" << truth_run.accepted_steps
                      << " rejected_steps=" << truth_run.rejected_steps
                      << " Newton_residual=" << truth_steady.scaled_residual
                      << " objective=" << inverse.objective
                      << " gradient_norm=" << gradient_norm
                      << " optimizer_iterations=" << inverse.iterations
                      << " converged=" << inverse.converged
                      << " adjoint_defect=" << local.adjoint_defect
                      << " max_scaled_drift=" << maximum_scaled_drift << '\n';
            throw std::runtime_error(transient_smoke
                ? "transient adjoint smoke check failed"
                : "two-hour steady-state/adjoint smoke check failed");
        }

        std::cout << std::setprecision(12)
                  << "cells,initial_state_dimension,observation_nodes,horizon_s,"
                     "accepted_steps,rejected_steps,minimum_step_s,maximum_step_s,"
                     "newton_scaled_residual,max_scaled_state_drift,"
                     "least_squares_objective,adjoint_gradient_norm,"
                     "adjoint_dot_defect,optimizer_iterations,"
                     "initial_state_relative_error,initial_offset_from_newton,"
                     "transient_smoke\n"
                  << truth_configuration.cells << ',' << truth_model.state_size() << ','
                  << data.size() << ',' << truth_run.trajectory.times.back() << ','
                  << truth_run.accepted_steps << ',' << truth_run.rejected_steps << ','
                  << truth_run.minimum_step << ',' << truth_run.maximum_step << ','
                  << truth_steady.scaled_residual << ',' << maximum_scaled_drift << ','
                  << inverse.objective << ',' << gradient_norm << ','
                  << local.adjoint_defect << ',' << inverse.iterations << ','
                  << state_error << ','
                  << (transient_smoke ? 1 : 0) << '\n';
    } catch (const std::exception& error) {
        std::cerr << "pipe_two_hour_steady_state_smoke: "
                  << error.what() << '\n';
        return 1;
    }
    return 0;
}
