// SPDX-License-Identifier: AGPL-3.0-only
#include "pipe_state/initializer_seed.hpp"
#include "pipe_state/steady_state.hpp"

#include "thermomodel/methane_caloric.hpp"
#include "thermomodel/peng_robinson.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {

pipe_state::PressureFlowState steady_profile(
    pipe_state::Configuration configuration,
    const thermomodel::Model& eos,
    const pipe_state::PressureFlowState* warm_start = nullptr)
{
    pipe_state::IsothermalPipeModel model(configuration, eos);
    pipe_state::PressureFlowState seed_profile;
    if (warm_start) {
        seed_profile = *warm_start;
    } else {
        const auto seed = pipe_state::make_isothermal_initializer_seed(configuration, eos);
        seed_profile = seed.pressure_flow;
    }
    seed_profile.flow.assign(configuration.cells, configuration.outlet_mass_flow);
    const auto steady = pipe_state::solve_steady_state(
        model, model.encode(seed_profile));
    return steady.pressure_flow;
}

} // namespace

int main()
{
    try {
        pipe_state::Configuration truth_configuration;
        thermomodel::PengRobinson methane(thermomodel::make_methane_nasa_low_cp());
        const auto truth = steady_profile(truth_configuration, methane);

        // Treat the prescribed steady flow as unknown. The outlet pressure is
        // the single observation used to recover it; the remaining pressure
        // nodes and all face flows validate the reconstructed state.
        const double observed_outlet_pressure = truth.pressure.back();
        double lower_flow = 50.0;
        double upper_flow = 150.0;

        auto outlet_residual = [&](double flow) {
            auto candidate_configuration = truth_configuration;
            candidate_configuration.outlet_mass_flow = flow;
            return steady_profile(candidate_configuration, methane, &truth)
                       .pressure.back() - observed_outlet_pressure;
        };

        double residual_lower = outlet_residual(lower_flow);
        double residual_upper = outlet_residual(upper_flow);
        if (!(residual_lower > 0.0 && residual_upper < 0.0)) {
            throw std::runtime_error("recovery flow bracket does not contain truth");
        }

        double recovered_flow = 0.5 * (lower_flow + upper_flow);
        bool converged = false;
        for (int iteration = 0; iteration < 16; ++iteration) {
            double trial = lower_flow - residual_lower *
                (upper_flow - lower_flow) / (residual_upper - residual_lower);
            const double guard = 0.02 * (upper_flow - lower_flow);
            if (!(trial > lower_flow + guard && trial < upper_flow - guard))
                trial = 0.5 * (lower_flow + upper_flow);

            const double residual_trial = outlet_residual(trial);
            recovered_flow = trial;
            if (std::abs(residual_trial) <= 1.0e-4) {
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
            throw std::runtime_error("scalar flow recovery did not converge");

        auto recovered_configuration = truth_configuration;
        recovered_configuration.outlet_mass_flow = recovered_flow;
        const auto recovered = steady_profile(recovered_configuration, methane);

        double maximum_pressure_error = 0.0;
        for (std::size_t node = 0; node < truth.pressure.size(); ++node) {
            maximum_pressure_error = std::max(
                maximum_pressure_error,
                std::abs(recovered.pressure[node] - truth.pressure[node]));
        }
        double maximum_flow_error = 0.0;
        for (std::size_t face = 0; face < truth.flow.size(); ++face) {
            maximum_flow_error = std::max(
                maximum_flow_error,
                std::abs(recovered.flow[face] - truth.flow[face]));
        }

        constexpr double flow_tolerance = 1.0e-6; // kg/s
        constexpr double pressure_tolerance = 1.0; // Pa
        if (std::abs(recovered_flow - truth_configuration.outlet_mass_flow) >
                flow_tolerance ||
            maximum_pressure_error > pressure_tolerance ||
            maximum_flow_error > flow_tolerance) {
            throw std::runtime_error("steady-state recovery exceeded regression tolerances");
        }

        std::cout << std::setprecision(12)
                  << "truth_flow_kg_s,recovered_flow_kg_s,max_pressure_error_Pa,"
                     "max_flow_error_kg_s\n"
                  << truth_configuration.outlet_mass_flow << ',' << recovered_flow << ','
                  << maximum_pressure_error << ',' << maximum_flow_error << '\n';
    } catch (const std::exception& error) {
        std::cerr << "pipe_steady_state_recovery_regression: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
