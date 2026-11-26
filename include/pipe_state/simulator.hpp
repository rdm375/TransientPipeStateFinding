// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "asdole/matrix_free.hpp"
#include "pipe_state/model.hpp"

#include <cstddef>
#include <vector>

namespace pipe_state {

struct BoundarySegment {
    double duration{};
    double step_size{};
    double outlet_mass_flow{};
};

struct Trajectory {
    std::vector<double> times;
    std::vector<std::vector<double>> states;
    std::size_t linear_iterations{};
    double maximum_linear_residual{};
};

// Integrates the semidiscrete pipe model with the discrete ASDoLE map.
// Boundary changes are represented by segment boundaries; each segment must
// end exactly at an event time so the RHS is autonomous within each segment.
[[nodiscard]] Trajectory simulate(
    const IsothermalPipeModel& model,
    std::vector<double> initial_state,
    const std::vector<BoundarySegment>& segments,
    double theta = 0.65,
    asdole::GmresOptions linear_options = {});

} // namespace pipe_state
