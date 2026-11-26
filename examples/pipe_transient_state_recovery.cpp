// SPDX-License-Identifier: AGPL-3.0-only
#include "pipe_state/simulator.hpp"
#include "pipe_state/steady_state.hpp"

#include "asdole/matrix_free_differentiation.hpp"
#include "thermomodel/methane_caloric.hpp"
#include "thermomodel/peng_robinson.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

struct RunResult {
    pipe_state::PressureFlowState initial_steady;
    std::vector<double> conserved_initial;
    pipe_state::Trajectory trajectory;
};

RunResult run_case(
    pipe_state::Configuration configuration,
    const thermomodel::Model& eos,
    double transient_outlet_flow,
    const pipe_state::PressureFlowState* warm_start = nullptr)
{
    pipe_state::IsothermalPipeModel model(configuration, eos);
    pipe_state::PressureFlowState seed_profile;
    if (warm_start) {
        seed_profile = *warm_start;
    } else {
        seed_profile.pressure.resize(configuration.cells + 1);
        for (std::size_t node = 0; node <= configuration.cells; ++node) {
            const double fraction = static_cast<double>(node) /
                                    static_cast<double>(configuration.cells);
            seed_profile.pressure[node] = configuration.inlet_pressure *
                (1.0 - 0.25 * fraction);
        }
    }
    seed_profile.flow.assign(configuration.cells, configuration.outlet_mass_flow);
    const auto steady = pipe_state::solve_steady_state(
        model, model.encode(seed_profile), {1.0e-10, 100});
    const std::vector<pipe_state::BoundarySegment> segments{
        {0.5, 0.1, transient_outlet_flow},
    };
    asdole::GmresOptions linear_options;
    linear_options.relative_tolerance = 1.0e-12;
    linear_options.absolute_tolerance = 1.0e-14;
    auto trajectory = pipe_state::simulate(
        model, steady.conserved_state, segments, 0.65, linear_options);
    return {steady.pressure_flow, steady.conserved_state, std::move(trajectory)};
}

double dot(std::span<const double> a, std::span<const double> b)
{
    if (a.size() != b.size()) throw std::invalid_argument("dot-product size mismatch");
    double value = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) value += a[i] * b[i];
    return value;
}

struct Evaluation {
    double residual{};
    double gradient{};
    double sensitivity{};
    double adjoint_defect{};
    double steady_tangent_fd_error{};
    double hessian_pullback_defect{};
    double hessian_action_fd_error{};
    RunResult run;
};

double relative_error(std::span<const double> value,
                      std::span<const double> reference)
{
    double error2 = 0.0;
    double reference2 = 0.0;
    for (std::size_t i = 0; i < value.size(); ++i) {
        const double error = value[i] - reference[i];
        error2 += error * error;
        reference2 += reference[i] * reference[i];
    }
    return std::sqrt(error2) / std::max(1.0e-30, std::sqrt(reference2));
}

std::vector<double> steady_state_at_flow(
    double flow,
    const pipe_state::Configuration& base_configuration,
    const thermomodel::Model& eos,
    const pipe_state::PressureFlowState& warm_start)
{
    auto configuration = base_configuration;
    configuration.outlet_mass_flow = flow;
    pipe_state::IsothermalPipeModel model(configuration, eos);
    auto seed = warm_start;
    seed.flow.assign(configuration.cells, flow);
    return pipe_state::solve_steady_state(
        model, model.encode(seed), {1.0e-10, 100}).conserved_state;
}

Evaluation evaluate_candidate(
    double initial_flow,
    double observed_pressure,
    const pipe_state::Configuration& base_configuration,
    const thermomodel::Model& eos,
    double transient_outlet_flow,
    const pipe_state::PressureFlowState& warm_start,
    bool check_initial_tangent)
{
    auto configuration = base_configuration;
    configuration.outlet_mass_flow = initial_flow;
    auto run = run_case(configuration, eos, transient_outlet_flow, &warm_start);
    pipe_state::IsothermalPipeModel model(configuration, eos);

    std::vector<asdole::Vector> scaled_states;
    scaled_states.reserve(run.trajectory.states.size());
    for (const auto& state : run.trajectory.states)
        scaled_states.push_back(model.scale_state(state));
    std::vector<double> step_sizes(run.trajectory.times.size() - 1, 0.1);

    const auto rhs = [&model, transient_outlet_flow](
        std::span<const double> state, std::span<double> value) {
        model.scaled_rhs(state, value, transient_outlet_flow);
    };
    const auto jacobian = [&model, transient_outlet_flow](
        std::span<const double> state, std::span<const double> direction,
        std::span<double> value) {
        model.scaled_jacobian_action(state, direction, value, transient_outlet_flow);
    };
    asdole::GmresOptions linear_options;
    linear_options.relative_tolerance = 1.0e-12;
    linear_options.absolute_tolerance = 1.0e-14;
    const asdole::MatrixFreeStepper stepper(rhs, jacobian, 0.65, linear_options);

    asdole::MatrixFreeDerivativeActions derivatives{
        [&model, transient_outlet_flow](auto state, auto cotangent, auto value) {
            model.scaled_jacobian_transpose_action(
                state, cotangent, value, transient_outlet_flow);
        },
        [&model, transient_outlet_flow](auto state, auto direction, auto vector, auto value) {
            model.scaled_jacobian_directional_action(
                state, direction, vector, value, transient_outlet_flow);
        },
        [&model, transient_outlet_flow](auto state, auto left, auto right) {
            return model.scaled_hessian_bilinear_pullback(
                state, left, right, transient_outlet_flow);
        }};
    const asdole::MatrixFreeTrajectoryLinearization linearization(
        stepper, std::move(derivatives), scaled_states, std::move(step_sizes));

    const std::size_t outlet_node = configuration.cells;
    const double predicted_pressure = model.decode(
        run.trajectory.states.back()).pressure.back();
    const double residual = predicted_pressure - observed_pressure;
    const auto observation_gradient = model.scaled_pressure_observation_gradient(
        scaled_states.back(), outlet_node);
    const auto initial_adjoint = linearization.pullback_to_initial(
        observation_gradient);
    const auto initial_tangent = model.steady_flow_tangent(run.conserved_initial);
    const auto final_tangent = linearization.apply(
        initial_tangent, linearization.step_count());
    const double sensitivity = dot(observation_gradient, final_tangent);
    const double adjoint_sensitivity = dot(initial_adjoint, initial_tangent);
    const double adjoint_defect = std::abs(adjoint_sensitivity - sensitivity) /
        std::max({1.0, std::abs(adjoint_sensitivity), std::abs(sensitivity)});

    double steady_tangent_fd_error = 0.0;
    if (check_initial_tangent) {
        constexpr double flow_epsilon = 1.0e-2;
        const auto plus = steady_state_at_flow(
            initial_flow + flow_epsilon, base_configuration, eos, warm_start);
        const auto minus = steady_state_at_flow(
            initial_flow - flow_epsilon, base_configuration, eos, warm_start);
        const auto plus_scaled = model.scale_state(plus);
        const auto minus_scaled = model.scale_state(minus);
        std::vector<double> finite_difference(initial_tangent.size());
        for (std::size_t i = 0; i < finite_difference.size(); ++i)
            finite_difference[i] = (plus_scaled[i] - minus_scaled[i]) /
                                   (2.0 * flow_epsilon);
        steady_tangent_fd_error = relative_error(initial_tangent, finite_difference);
        if (steady_tangent_fd_error > 2.0e-5)
            throw std::runtime_error("steady-profile tangent check failed");
    }

    // Check the state-Hessian callbacks against each other and against a
    // directional difference of the analytic Jacobian action.
    const auto& y = scaled_states.front();
    asdole::Vector direction(y.size()), vector(y.size()), left(y.size());
    for (std::size_t i = 0; i < y.size(); ++i) {
        const double k = static_cast<double>(i + 1);
        direction[i] = std::sin(0.17 * k);
        vector[i] = std::cos(0.13 * k);
        left[i] = std::sin(0.11 * k + 0.3);
    }
    asdole::Vector directional(y.size(), 0.0);
    model.scaled_jacobian_directional_action(
        y, direction, vector, directional, transient_outlet_flow);
    const auto hessian_pullback = model.scaled_hessian_bilinear_pullback(
        y, left, vector, transient_outlet_flow);
    const double hessian_left = dot(left, directional);
    const double hessian_right = dot(hessian_pullback, direction);
    const double hessian_pullback_defect =
        std::abs(hessian_left - hessian_right) /
        std::max({1.0, std::abs(hessian_left), std::abs(hessian_right)});

    constexpr double epsilon = 1.0e-5;
    auto y_plus = y;
    auto y_minus = y;
    for (std::size_t i = 0; i < y.size(); ++i) {
        y_plus[i] += epsilon * direction[i];
        y_minus[i] -= epsilon * direction[i];
    }
    asdole::Vector jacobian_plus(y.size(), 0.0), jacobian_minus(y.size(), 0.0);
    model.scaled_jacobian_action(y_plus, vector, jacobian_plus, transient_outlet_flow);
    model.scaled_jacobian_action(y_minus, vector, jacobian_minus, transient_outlet_flow);
    asdole::Vector finite_difference(y.size());
    for (std::size_t i = 0; i < y.size(); ++i)
        finite_difference[i] = (jacobian_plus[i] - jacobian_minus[i]) /
                               (2.0 * epsilon);
    const double hessian_action_fd_error = relative_error(directional, finite_difference);

    if (adjoint_defect > 2.0e-7 || hessian_pullback_defect > 2.0e-10 ||
        hessian_action_fd_error > 2.0e-5)
        throw std::runtime_error("pipe TLM/adjoint derivative consistency check failed");

    const double gradient = residual * adjoint_sensitivity;
    return {residual, gradient, sensitivity, adjoint_defect,
            steady_tangent_fd_error,
            hessian_pullback_defect, hessian_action_fd_error, std::move(run)};
}

} // namespace

int main()
{
    try {
        pipe_state::Configuration truth_configuration;
        thermomodel::PengRobinson methane(
            thermomodel::make_methane_nasa_low_cp());
        const double imposed_transient_flow =
            1.02 * truth_configuration.outlet_mass_flow;
        const auto truth = run_case(
            truth_configuration, methane, imposed_transient_flow);
        pipe_state::IsothermalPipeModel truth_model(truth_configuration, methane);
        const double observed_outlet_pressure = truth_model.decode(
            truth.trajectory.states.back()).pressure.back();

        // One scalar parameter describes the initial steady-profile family.
        // The objective gradient is obtained by the ASDoLE discrete adjoint;
        // the Gauss-Newton curvature uses its matching tangent action.
        double recovered_flow = 96.0;
        Evaluation evaluation{};
        double steady_tangent_fd_error = 0.0;
        bool converged = false;
        for (int iteration = 0; iteration < 8; ++iteration) {
            evaluation = evaluate_candidate(
                recovered_flow, observed_outlet_pressure, truth_configuration,
                methane, imposed_transient_flow, truth.initial_steady,
                iteration == 0);
            if (iteration == 0)
                steady_tangent_fd_error = evaluation.steady_tangent_fd_error;
            if (std::abs(evaluation.residual) <= 0.1) {
                converged = true;
                break;
            }
            if (!(std::isfinite(evaluation.sensitivity) &&
                  std::abs(evaluation.sensitivity) > 1.0e-12))
                throw std::runtime_error("adjoint recovery sensitivity is singular");
            const double gauss_newton_step = evaluation.gradient /
                (evaluation.sensitivity * evaluation.sensitivity);
            recovered_flow = std::clamp(
                recovered_flow - gauss_newton_step, 90.0, 110.0);
        }
        if (!converged)
            throw std::runtime_error("adjoint initial-flow recovery did not converge");
        evaluation.steady_tangent_fd_error = steady_tangent_fd_error;

        const auto& recovered = evaluation.run;
        double max_initial_pressure_error = 0.0;
        for (std::size_t node = 0; node < truth.initial_steady.pressure.size(); ++node)
            max_initial_pressure_error = std::max(max_initial_pressure_error,
                std::abs(recovered.initial_steady.pressure[node] -
                         truth.initial_steady.pressure[node]));
        double max_initial_flow_error = 0.0;
        for (std::size_t face = 0; face < truth.initial_steady.flow.size(); ++face)
            max_initial_flow_error = std::max(max_initial_flow_error,
                std::abs(recovered.initial_steady.flow[face] -
                         truth.initial_steady.flow[face]));

        constexpr double flow_tolerance = 1.0e-5;
        constexpr double pressure_tolerance = 1.0;
        if (std::abs(recovered_flow - truth_configuration.outlet_mass_flow) >
                flow_tolerance || max_initial_pressure_error > pressure_tolerance ||
            max_initial_flow_error > flow_tolerance)
            throw std::runtime_error("adjoint recovery exceeded initial-state tolerances");

        std::cout << std::setprecision(12)
                  << "truth_initial_flow_kg_s,recovered_initial_flow_kg_s,"
                     "max_initial_pressure_error_Pa,max_initial_flow_error_kg_s,"
                     "observed_transient_outlet_pressure_Pa,final_residual_Pa,"
                     "adjoint_gradient,dy_dflow,adjoint_defect,"
                     "steady_tangent_fd_error,hessian_pullback_defect,"
                     "hessian_action_fd_error\n"
                  << truth_configuration.outlet_mass_flow << ',' << recovered_flow << ','
                  << max_initial_pressure_error << ',' << max_initial_flow_error << ','
                  << observed_outlet_pressure << ',' << evaluation.residual << ','
                  << evaluation.gradient << ',' << evaluation.sensitivity << ','
                  << evaluation.adjoint_defect << ','
                  << evaluation.steady_tangent_fd_error << ','
                  << evaluation.hessian_pullback_defect << ','
                  << evaluation.hessian_action_fd_error << '\n';
    } catch (const std::exception& error) {
        std::cerr << "pipe_transient_state_recovery_regression: "
                  << error.what() << '\n';
        return 1;
    }
    return 0;
}
