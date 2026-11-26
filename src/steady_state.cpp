// SPDX-License-Identifier: AGPL-3.0-only
#include "pipe_state/steady_state.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pipe_state {
namespace {

double scaled_momentum_residual(
    const IsothermalPipeModel& model,
    std::size_t face,
    double p_left,
    double p_right,
    double mass_flow,
    double momentum_scale)
{
    return model.face_momentum_rhs(face, p_left, p_right, mass_flow) / momentum_scale;
}

} // namespace

SteadySolveResult solve_steady_state(
    const IsothermalPipeModel& model,
    std::vector<double> initial_state,
    const SteadySolveOptions& options)
{
    const auto& config = model.configuration();
    if (initial_state.size() != model.state_size() ||
        !(options.tolerance > 0.0) || !std::isfinite(options.tolerance) ||
        options.maximum_iterations == 0)
        throw std::invalid_argument("invalid steady solve state or options");

    const PressureFlowState seed = model.decode(initial_state);
    const thermomodel::Metadata eos = model.eos_metadata();
    if (!(eos.pmin > 0.0) || !(eos.pmax > eos.pmin) ||
        !std::isfinite(eos.pmin) || !std::isfinite(eos.pmax))
        throw std::invalid_argument("EOS must declare finite positive pressure bounds");

    const double momentum_scale = config.area() * config.inlet_pressure / config.dx();
    PressureFlowState steady;
    steady.pressure.resize(config.cells + 1);
    steady.pressure[0] = config.inlet_pressure;
    steady.flow.assign(config.cells, config.outlet_mass_flow);
    std::size_t total_iterations = 0;

    for (std::size_t face = 0; face < config.cells; ++face) {
        const double p_left = steady.pressure[face];
        const auto residual = [&](double p_right) {
            return scaled_momentum_residual(
                model, face, p_left, p_right, config.outlet_mass_flow,
                momentum_scale);
        };

        const double f_at_left = residual(p_left);
        double p_right{};
        if (std::abs(f_at_left) <= options.tolerance) {
            p_right = p_left;
        } else {
            double lower{};
            double upper{};
            double f_lower{};
            double f_upper{};

            if (f_at_left > 0.0) {
                // The root lies at a higher pressure (for example, a strong
                // downhill elevation change).
                lower = p_left;
                f_lower = f_at_left;
                upper = std::clamp(
                    std::max(seed.pressure[face + 1], p_left * 1.01),
                    eos.pmin, eos.pmax);
                f_upper = residual(upper);
                while (f_upper > 0.0 && upper < eos.pmax) {
                    const double expanded = std::max(upper * 1.5, upper + 1000.0);
                    upper = std::min(eos.pmax, expanded);
                    f_upper = residual(upper);
                }
            } else {
                // The root lies at a lower pressure for ordinary forward flow
                // and uphill elevation changes.
                upper = p_left;
                f_upper = f_at_left;
                lower = std::clamp(
                    std::min(seed.pressure[face + 1], p_left * 0.99),
                    eos.pmin, eos.pmax);
                f_lower = residual(lower);
                while (f_lower < 0.0 && lower > eos.pmin) {
                    lower = std::max(eos.pmin, lower * 0.5);
                    f_lower = residual(lower);
                }
            }

            if (!(f_lower >= 0.0 && f_upper <= 0.0)) {
                throw std::runtime_error(
                    "steady pressure root is not bracketed at cell " +
                    std::to_string(face) + " (scaled residuals " +
                    std::to_string(f_lower) + ", " +
                    std::to_string(f_upper) + ")");
            }

            bool converged = false;
            for (std::size_t iteration = 0;
                 iteration < options.maximum_iterations; ++iteration) {
                const double midpoint = 0.5 * (lower + upper);
                const double f_midpoint = residual(midpoint);
                ++total_iterations;
                if (std::abs(f_midpoint) <= options.tolerance ||
                    upper - lower <= 16.0 * std::numeric_limits<double>::epsilon() *
                                         std::max(1.0, std::abs(midpoint))) {
                    p_right = midpoint;
                    converged = true;
                    break;
                }
                if (f_midpoint > 0.0) {
                    lower = midpoint;
                    f_lower = f_midpoint;
                } else {
                    upper = midpoint;
                    f_upper = f_midpoint;
                }
            }
            if (!converged)
                throw std::runtime_error(
                    "steady pressure solve did not converge at cell " +
                    std::to_string(face));
        }
        steady.pressure[face + 1] = p_right;
    }

    std::vector<double> conserved = model.encode(steady);
    const std::vector<double> scaled = model.scale_state(conserved);
    std::vector<double> final_residual(model.state_size(), 0.0);
    model.scaled_rhs(scaled, final_residual, config.outlet_mass_flow);
    double scaled_norm = 0.0;
    for (double value : final_residual)
        scaled_norm = std::max(scaled_norm, std::abs(value));
    // Encoding the pressure root as conserved mass and decoding it through the
    // EOS adds a small round-trip residual; allow 100 solver tolerances while
    // still rejecting profiles that fail the full-model balance check.
    if (scaled_norm > 100.0 * options.tolerance) {
        std::ostringstream message;
        message << std::scientific << std::setprecision(8)
                << "steady profile failed the complete model residual check: "
                << scaled_norm;
        throw std::runtime_error(message.str());
    }

    return {std::move(conserved), std::move(steady), total_iterations, scaled_norm};
}

} // namespace pipe_state
