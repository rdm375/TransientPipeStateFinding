// SPDX-License-Identifier: AGPL-3.0-only
#include "pipe_state/simulator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace pipe_state {

Trajectory simulate(
    const IsothermalPipeModel& model,
    std::vector<double> initial_state,
    const std::vector<BoundarySegment>& segments,
    double theta,
    asdole::GmresOptions linear_options)
{
    if (initial_state.size() != model.state_size())
        throw std::invalid_argument("initial state dimension does not match pipe model");
    if (segments.empty()) throw std::invalid_argument("at least one boundary segment is required");

    Trajectory result;
    std::vector<double> scaled_state = model.scale_state(initial_state);
    result.times.push_back(0.0);
    result.states.push_back(std::move(initial_state));
    double time = 0.0;
    for (const auto& segment : segments) {
        if (!std::isfinite(segment.duration) || segment.duration <= 0.0 ||
            !std::isfinite(segment.step_size) || segment.step_size <= 0.0 ||
            !std::isfinite(segment.outlet_mass_flow))
            throw std::invalid_argument("boundary segment values must be finite and positive where required");
        const double quotient = segment.duration / segment.step_size;
        const auto step_count = static_cast<std::size_t>(std::llround(quotient));
        const double represented_duration = static_cast<double>(step_count) * segment.step_size;
        if (step_count == 0 ||
            std::abs(represented_duration - segment.duration) >
                64.0 * std::numeric_limits<double>::epsilon() *
                    std::max(1.0, std::abs(segment.duration)))
            throw std::invalid_argument("each segment duration must be an integer multiple of its step size");

        const asdole::RhsFunction rhs = [&model, outlet=segment.outlet_mass_flow](
            std::span<const double> state, std::span<double> derivative) {
            model.scaled_rhs(state, derivative, outlet);
        };
        const asdole::StateJacobianAction jacobian = [&model, outlet=segment.outlet_mass_flow](
            std::span<const double> state, std::span<const double> direction,
            std::span<double> image) {
            model.scaled_jacobian_action(state, direction, image, outlet);
        };
        const asdole::MatrixFreeStepper stepper(rhs, jacobian, theta, linear_options);
        for (std::size_t k = 0; k < step_count; ++k) {
            const auto step = stepper.step(scaled_state, segment.step_size);
            result.linear_iterations += step.linear_iterations;
            result.maximum_linear_residual = std::max(
                result.maximum_linear_residual, step.maximum_linear_residual);
            time += segment.step_size;
            result.times.push_back(time);
            scaled_state = step.step.state;
            result.states.push_back(model.unscale_state(scaled_state));
        }
    }
    return result;
}

} // namespace pipe_state
