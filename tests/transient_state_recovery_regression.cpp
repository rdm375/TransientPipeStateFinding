// SPDX-License-Identifier: AGPL-3.0-only
#include "pipe_state/initializer_seed.hpp"
#include "pipe_state/simulator.hpp"
#include "pipe_state/steady_state.hpp"

#include "thermomodel/methane_caloric.hpp"
#include "thermomodel/peng_robinson.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

struct RunResult {
    pipe_state::PressureFlowState initial_steady;
    pipe_state::PressureFlowState transient_end;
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
        const auto seed =
            pipe_state::make_isothermal_initializer_seed(configuration, eos);
        seed_profile = seed.pressure_flow;
    }

    seed_profile.flow.assign(configuration.cells, configuration.outlet_mass_flow);
    const auto steady = pipe_state::solve_steady_state(
        model, model.encode(seed_profile));

    const std::vector<pipe_state::BoundarySegment> segments{
        {0.5, 0.1, transient_outlet_flow},
    };
    const auto trajectory = pipe_state::simulate(
        model, steady.conserved_state, segments, 0.65);

    return {steady.pressure_flow, model.decode(trajectory.states.back())};
}

} // namespace

int main()
{
    try {
        pipe_state::Configuration truth_configuration;
        thermomodel::PengRobinson methane(
            thermomodel::make_methane_nasa_low_cp());
        const double transient_outlet_flow =
            1.02 * truth_configuration.outlet_mass_flow;

        const auto truth = run_case(
            truth_configuration, methane, transient_outlet_flow);
        const double observed_outlet_pressure =
            truth.transient_end.pressure.back();

        double lower_flow = 95.0;
        double upper_flow = 105.0;

        // Infer the initial steady flow from the outlet-pressure observation.
        // Trial profiles reuse truth pressures as warm starts, but use each
        // candidate flow and are corrected by the full pipe steady solver.
        const auto observation_residual = [&](double initial_flow) {
            auto configuration = truth_configuration;
            configuration.outlet_mass_flow = initial_flow;
            const auto candidate = run_case(
                configuration, methane, transient_outlet_flow,
                &truth.initial_steady);
            return candidate.transient_end.pressure.back() -
                   observed_outlet_pressure;
        };

        double residual_lower = observation_residual(lower_flow);
        double residual_upper = observation_residual(upper_flow);
        if (!(residual_lower > 0.0 && residual_upper < 0.0))
            throw std::runtime_error(
                "transient recovery bracket does not contain truth");

        double recovered_flow = 0.5 * (lower_flow + upper_flow);
        bool converged = false;
        for (int iteration = 0; iteration < 12; ++iteration) {
            double trial = lower_flow - residual_lower *
                (upper_flow - lower_flow) /
                (residual_upper - residual_lower);

            const double guard = 0.02 * (upper_flow - lower_flow);
            if (!(trial > lower_flow + guard && trial < upper_flow - guard))
                trial = 0.5 * (lower_flow + upper_flow);

            const double residual_trial = observation_residual(trial);
            std::cerr << "trial initial flow=" << trial
                      << " outlet pressure residual=" << residual_trial
                      << " Pa\n";
            recovered_flow = trial;
            if (std::abs(residual_trial) <= 0.1) {
                converged = true;
                break;
            }

            if (residual_trial > 0.0) {
                lower_flow = trial;
                residual_lower = residual_trial;
            } else {
                upper_flow = trial;
                residual_upper = residual_trial;
            }
        }

        if (!converged)
            throw std::runtime_error("transient flow recovery did not converge");

        auto recovered_configuration = truth_configuration;
        recovered_configuration.outlet_mass_flow = recovered_flow;
        const auto recovered = run_case(
            recovered_configuration, methane, transient_outlet_flow,
            &truth.initial_steady);

        double max_pressure_error = 0.0;
        for (std::size_t node = 0;
             node < truth.initial_steady.pressure.size(); ++node) {
            max_pressure_error = std::max(
                max_pressure_error,
                std::abs(recovered.initial_steady.pressure[node] -
                         truth.initial_steady.pressure[node]));
        }

        double max_flow_error = 0.0;
        for (std::size_t face = 0;
             face < truth.initial_steady.flow.size(); ++face) {
            max_flow_error = std::max(
                max_flow_error,
                std::abs(recovered.initial_steady.flow[face] -
                         truth.initial_steady.flow[face]));
        }

        constexpr double flow_tolerance = 1.0e-5; // kg/s
        constexpr double pressure_tolerance = 1.0; // Pa
        if (std::abs(recovered_flow -
                     truth_configuration.outlet_mass_flow) > flow_tolerance ||
            max_pressure_error > pressure_tolerance ||
            max_flow_error > flow_tolerance) {
            throw std::runtime_error(
                "transient recovery exceeded initial-state tolerances");
        }

        std::cout << std::setprecision(12)
                  << "truth_initial_flow_kg_s,recovered_initial_flow_kg_s,"
                     "max_initial_pressure_error_Pa,max_initial_flow_error_kg_s,"
                     "observed_transient_outlet_pressure_Pa\n"
                  << truth_configuration.outlet_mass_flow << ','
                  << recovered_flow << ','
                  << max_pressure_error << ','
                  << max_flow_error << ','
                  << observed_outlet_pressure << '\n';
    } catch (const std::exception& error) {
        std::cerr << "pipe_transient_state_recovery_regression: "
                  << error.what() << '\n';
        return 1;
    }

    return 0;
}
