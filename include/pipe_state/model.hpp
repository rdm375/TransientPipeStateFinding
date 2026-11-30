// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "thermomodel/derivatives.hpp"
#include "thermomodel/model.hpp"

#include <cstddef>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace pipe_state {

struct Configuration {
    std::size_t cells{100};
    double length{100'000.0};
    double diameter{0.6};
    double roughness{4.5e-5};
    double viscosity{1.1e-5};
    double temperature{288.15};
    double inlet_pressure{8.0e6};
    double outlet_mass_flow{100.0};
    double flow_state_scale{100.0};
    double gravity{9.80665};
    std::vector<double> elevation_nodes;

    [[nodiscard]] double area() const;
    [[nodiscard]] double dx() const;
    [[nodiscard]] double control_volume(std::size_t pressure_node) const;
    [[nodiscard]] double elevation(std::size_t pressure_node) const;
    void validate() const;
};

// Conserved state layout: [M_1, ..., M_N, m_(1/2), ..., m_(N-1/2)].
// M_i is mass in the pressure-node control volume (kg); m_j is face flow (kg/s).
// Node 0 pressure is prescribed and is not an optimization/dynamic variable.
struct PressureFlowState {
    std::vector<double> pressure; // N+1 nodal pressures, Pa
    std::vector<double> flow;     // N internal face flows, kg/s
};

class IsothermalPipeModel {
public:
    class CachedStateDerivatives {
    public:
        void jacobian_action(
            std::span<const double> scaled_direction,
            std::span<double> scaled_result) const;
        void jacobian_transpose_action(
            std::span<const double> scaled_cotangent,
            std::span<double> scaled_result) const;
        void jacobian_directional_action(
            std::span<const double> scaled_direction,
            std::span<const double> scaled_vector,
            std::span<double> scaled_result) const;
        [[nodiscard]] std::vector<double> hessian_bilinear_pullback(
            std::span<const double> scaled_left,
            std::span<const double> scaled_right) const;

    private:
        friend class IsothermalPipeModel;
        struct Data;
        explicit CachedStateDerivatives(std::shared_ptr<const Data> data)
            : data_(std::move(data)) {}
        std::shared_ptr<const Data> data_;
    };

    IsothermalPipeModel(Configuration configuration,
                        const thermomodel::Model& eos);

    [[nodiscard]] const Configuration& configuration() const noexcept { return config_; }
    [[nodiscard]] thermomodel::Metadata eos_metadata() const;
    [[nodiscard]] std::size_t state_size() const noexcept { return 2 * config_.cells; }

    // Converts pressure/flow data to conserved mass/flow coordinates using the
    // selected EOS. The inlet pressure in the input must match the boundary.
    [[nodiscard]] std::vector<double> encode(const PressureFlowState& state) const;
    [[nodiscard]] PressureFlowState decode(std::span<const double> state) const;
    [[nodiscard]] std::vector<double> scale_state(std::span<const double> physical_state) const;
    [[nodiscard]] std::vector<double> unscale_state(std::span<const double> scaled_state) const;

    // Semidiscrete autonomous RHS for a time interval with fixed outlet flow.
    // Change the boundary value at event times and split the integration there.
    void rhs(std::span<const double> state,
             std::span<double> derivative,
             double outlet_mass_flow) const;

    // Momentum RHS for one face at a supplied endpoint-pressure pair. This is
    // the scalar residual used to construct the matching steady initializer.
    [[nodiscard]] double face_momentum_rhs(std::size_t face,
                                          double pressure_left,
                                          double pressure_right,
                                          double mass_flow) const;

    // Analytic Jacobian-vector product of rhs with respect to the conserved
    // state. The outlet boundary value is held fixed in this action.
    void jacobian_action(std::span<const double> state,
                         std::span<const double> direction,
                         std::span<double> result,
                         double outlet_mass_flow) const;

    // Similarity-scaled callbacks for Krylov integration. These preserve the
    // same physical RHS and Jacobian while keeping masses and flows O(1).
    void scaled_rhs(std::span<const double> scaled_state,
                    std::span<double> scaled_derivative,
                    double outlet_mass_flow) const;
    void scaled_jacobian_action(std::span<const double> scaled_state,
                                std::span<const double> scaled_direction,
                                std::span<double> scaled_result,
                                double outlet_mass_flow) const;

    // Exact derivative actions for ASDoLE's discrete trajectory linearization.
    // The second-order callbacks currently require the Peng-Robinson EOS and
    // Colebrook friction used by the standard methane case.
    void scaled_jacobian_transpose_action(std::span<const double> scaled_state,
                                          std::span<const double> scaled_cotangent,
                                          std::span<double> scaled_result,
                                          double outlet_mass_flow) const;
    void scaled_jacobian_directional_action(
        std::span<const double> scaled_state,
        std::span<const double> scaled_direction,
        std::span<const double> scaled_vector,
        std::span<double> scaled_result,
        double outlet_mass_flow) const;
    [[nodiscard]] std::vector<double> scaled_hessian_bilinear_pullback(
        std::span<const double> scaled_state,
        std::span<const double> scaled_left,
        std::span<const double> scaled_right,
        double outlet_mass_flow) const;

    // Prepare state-dependent EOS/friction derivative data once, then reuse
    // it across all tangent and adjoint directions at this frozen state.
    [[nodiscard]] CachedStateDerivatives cache_state_derivatives(
        std::span<const double> scaled_state,
        double outlet_mass_flow) const;

    // Derivative of the corrected steady profile with respect to its prescribed
    // flow, in scaled conserved coordinates.
    [[nodiscard]] std::vector<double> steady_flow_tangent(
        std::span<const double> conserved_state) const;
    [[nodiscard]] std::vector<double> scaled_pressure_observation_gradient(
        std::span<const double> scaled_state,
        std::size_t pressure_node) const;

private:
    struct ThermoPoint {
        double pressure{};
        double density{};
        double drho_dp{};
        double d2rho_dp2{};
    };

    [[nodiscard]] ThermoPoint at_pressure(double pressure) const;
    [[nodiscard]] ThermoPoint at_density(double density) const;
    void decode_thermo(std::span<const double> state,
                       std::vector<ThermoPoint>& nodal,
                       std::vector<ThermoPoint>& faces) const;
    void check_state(std::span<const double> state) const;

    Configuration config_;
    const thermomodel::Model& eos_;
    const thermomodel::DifferentiableModel* eos_derivatives_{};
    std::vector<double> state_scales_;
};

} // namespace pipe_state
