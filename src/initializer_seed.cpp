// SPDX-License-Identifier: AGPL-3.0-only
#include "pipe_state/initializer_seed.hpp"

#include "friction/friction.hpp"
#include "pipe/steady_initializers.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace pipe_state {

InitializerSeedResult make_isothermal_initializer_seed(
    const Configuration& c,
    const thermomodel::Model& eos)
{
    c.validate();
    if (!c.elevation_nodes.empty() &&
        std::any_of(c.elevation_nodes.begin(), c.elevation_nodes.end(),
                    [](double elevation) { return elevation != 0.0; }))
        throw std::invalid_argument("initializer seed adapter currently supports flat elevation only");

    pipe_init::Configuration seed_config;
    seed_config.cells = c.cells;
    seed_config.length = c.length;
    seed_config.diameter = c.diameter;
    seed_config.roughness = c.roughness;
    seed_config.viscosity = c.viscosity;
    seed_config.temperature = c.temperature;
    seed_config.inlet_pressure = c.inlet_pressure;
    seed_config.outlet_mass_flow = c.outlet_mass_flow;
    seed_config.hill_height = 0.0;
    const auto inlet_thermo = eos.evaluate_Tp(c.temperature, c.inlet_pressure);
    if (!inlet_thermo)
        throw std::domain_error("EOS(T,p) failed for initializer Z: " + inlet_thermo.message);
    if (!(inlet_thermo.value.Z > 0.0) || !std::isfinite(inlet_thermo.value.Z))
        throw std::domain_error("EOS returned an invalid compressibility factor for initializer");
    // The upstream Newton initializer accepts scalar Z. Use PR's value at the
    // known inlet boundary; the project-specific steady solve applies full PR
    // properties at every cell afterward.
    seed_config.compressibility = inlet_thermo.value.Z;
    double seed_friction_factor = 0.0;
    if (c.outlet_mass_flow != 0.0) {
        const double reynolds = std::abs(c.outlet_mass_flow) * c.diameter /
                                (c.area() * c.viscosity);
        seed_friction_factor = friction::darcy_friction_factor(
            reynolds, c.roughness / c.diameter,
            friction::Correlation::colebrook);
    }
    seed_config.friction_factor_override = seed_friction_factor;
    // Start Newton from the analytic pressure-squared profile, then solve the
    // initializer library's discrete steady equations for pressure and flow.
    const pipe_init::State initial_guess =
        pipe_init::analytical_pressure_squared(seed_config);
    const pipe_init::SolveInfo seed = pipe_init::newton_steady_state(
        seed_config, initial_guess);
    return {
        {seed.state.pressure, seed.state.flow},
        inlet_thermo.value.Z,
        seed_friction_factor,
        seed.iterations,
        seed.scaled_residual,
    };
}

} // namespace pipe_state
