// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "pipe_state/model.hpp"

namespace pipe_state {

struct InitializerSeedResult {
    PressureFlowState pressure_flow;
    double compressibility_factor{};
    double darcy_friction_factor{};
    std::size_t newton_iterations{};
    double newton_scaled_residual{};
};

// Uses the standalone initializer's Newton solve, seeded by its analytic
// pressure-squared profile. The returned constant-Z/Swamee-Jain solution is
// still refined by this model's EOS-specific solve before transient use.
[[nodiscard]] InitializerSeedResult make_isothermal_initializer_seed(
    const Configuration& configuration,
    const thermomodel::Model& eos);

} // namespace pipe_state
