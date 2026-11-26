// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "pipe_state/model.hpp"

#include <cstddef>
#include <vector>

namespace pipe_state {

struct SteadySolveOptions {
    double tolerance{1.0e-10};
    std::size_t maximum_iterations{100}; // safeguarded scalar pressure iterations per cell
};

struct SteadySolveResult {
    std::vector<double> conserved_state;
    PressureFlowState pressure_flow;
    std::size_t iterations{};
    double scaled_residual{};
};

// Marches pressure cell-by-cell with a safeguarded scalar solve, using the
// prescribed outlet flow and this model's own EOS and friction closures. The
// initializer's constant-Z/Swamee-Jain output is only an initial reference.
[[nodiscard]] SteadySolveResult solve_steady_state(
    const IsothermalPipeModel& model,
    std::vector<double> initial_state,
    const SteadySolveOptions& options = {});

} // namespace pipe_state
