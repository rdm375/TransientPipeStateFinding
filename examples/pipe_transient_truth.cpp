// SPDX-License-Identifier: AGPL-3.0-only
#include "pipe_state/initializer_seed.hpp"
#include "pipe_state/simulator.hpp"
#include "pipe_state/steady_state.hpp"

#include "thermomodel/methane_caloric.hpp"
#include "thermomodel/peng_robinson.hpp"

#include <iomanip>
#include <iostream>
#include <vector>

int main()
{
    try {
        pipe_state::Configuration configuration;
        thermomodel::PengRobinson methane(thermomodel::make_methane_nasa_low_cp());
        pipe_state::IsothermalPipeModel model(configuration, methane);

        const auto seed_pressure_flow =
            pipe_state::make_isothermal_initializer_seed(configuration, methane);
        const auto seed = model.encode(seed_pressure_flow.pressure_flow);
        const auto steady = pipe_state::solve_steady_state(model, seed);

        // Known outlet-flow event, aligned to the segment boundary. This is
        // the synthetic truth trajectory for the first inverse example.
        const std::vector<pipe_state::BoundarySegment> events{
            {7.5, 0.25, configuration.outlet_mass_flow},
            {7.5, 0.25, 1.05 * configuration.outlet_mass_flow},
        };
        const auto trajectory = pipe_state::simulate(
            model, steady.conserved_state, events, 0.65);

        std::cout << "time_s,p_inlet_Pa,p_25km_Pa,p_50km_Pa,p_75km_Pa,p_outlet_Pa,"
                     "m_inlet_kg_s,m_outlet_face_kg_s\n";
        std::cout << std::setprecision(12);
        const std::size_t n = configuration.cells;
        const std::size_t indices[] = {0, n / 4, n / 2, 3 * n / 4, n};
        for (std::size_t k = 0; k < trajectory.states.size(); ++k) {
            const auto state = model.decode(trajectory.states[k]);
            std::cout << trajectory.times[k];
            for (std::size_t node : indices) std::cout << ',' << state.pressure[node];
            std::cout << ',' << state.flow.front() << ',' << state.flow.back() << '\n';
        }
        std::cerr << "initializer PR inlet Z="
                  << seed_pressure_flow.compressibility_factor
                  << " initializer Clamond friction factor="
                  << seed_pressure_flow.darcy_friction_factor
                  << " initializer Newton iterations="
                  << seed_pressure_flow.newton_iterations
                  << " initializer scaled residual="
                  << seed_pressure_flow.newton_scaled_residual
                  << " corrected steady scaled residual=" << steady.scaled_residual
                  << " scalar pressure iterations=" << steady.iterations
                  << " ASDoLE linear iterations=" << trajectory.linear_iterations
                  << " max scaled linear residual=" << trajectory.maximum_linear_residual
                  << '\n';
    } catch (const std::exception& error) {
        std::cerr << "pipe_transient_truth: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
