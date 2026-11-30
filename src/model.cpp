// SPDX-License-Identifier: AGPL-3.0-only
#include "pipe_state/model.hpp"

#include "friction/analytic_derivatives.hpp"
#include "friction/friction.hpp"
#include "thermomodel/peng_robinson.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

namespace pipe_state {
namespace {

void require_finite(double value, const char* what)
{
    if (!std::isfinite(value)) throw std::invalid_argument(std::string(what) + " must be finite");
}

double momentum_rhs_with_density(
    const Configuration& c,
    std::size_t face,
    double pressure_left,
    double pressure_right,
    double mass_flow,
    double density)
{
    const double pressure_gradient = (pressure_right - pressure_left) / c.dx();
    const double elevation_gradient =
        (c.elevation(face + 1) - c.elevation(face)) / c.dx();
    double drag = 0.0;
    if (mass_flow != 0.0) {
        const double reynolds = std::abs(mass_flow) * c.diameter /
                                (c.area() * c.viscosity);
        const double f = friction::darcy_friction_factor(
            reynolds, c.roughness / c.diameter,
            friction::Correlation::colebrook);
        drag = f * mass_flow * std::abs(mass_flow) /
               (2.0 * c.diameter * c.area() * density);
    }
    return -c.area() * pressure_gradient
        - c.area() * density * c.gravity * elevation_gradient - drag;
}

struct FrictionDerivatives {
    double value{};
    double first{};
    double second{};
};

FrictionDerivatives colebrook_derivatives(double reynolds, double roughness)
{
    const double transition_tolerance =
        64.0 * std::numeric_limits<double>::epsilon() * reynolds;
    if (std::abs(reynolds - 2000.0) <= transition_tolerance ||
        std::abs(reynolds - 2300.0) <= transition_tolerance)
        throw std::domain_error(
            "Colebrook second derivative is undefined at a regime-blend boundary");
    if (reynolds < 2000.0)
        return {64.0 / reynolds, -64.0 / (reynolds * reynolds),
                128.0 / (reynolds * reynolds * reynolds)};

    const auto first = friction::analytic::darcy_friction_factor(
        reynolds, roughness, friction::Correlation::colebrook);
    double second_turbulent = 0.0;
    const auto turbulent = friction::analytic::detail::turbulent(
        reynolds, roughness, friction::Correlation::colebrook);
    {
        const double f = turbulent.value;
        const double y = 1.0 / std::sqrt(f);
        const double a = roughness / 3.7;
        constexpr double d = 2.51;
        constexpr double c = 2.0 / 2.3025850929940456840179914546843642;
        const double s = a + d * y / reynolds;
        const double fy = 1.0 + c * d / (reynolds * s);
        const double fr = -c * d * y / (reynolds * reynolds * s);
        const double yp = -fr / fy;
        const double fyy = -c * d * d /
            (reynolds * reynolds * s * s);
        const double fyr = c * d * (-1.0 / (reynolds * reynolds * s) +
            d * y / (reynolds * reynolds * reynolds * s * s));
        const double frr = 2.0 * c * d * y /
            (reynolds * reynolds * reynolds * s) -
            c * d * d * y * y /
                (reynolds * reynolds * reynolds * reynolds * s * s);
        const double ypp = -(frr + 2.0 * fyr * yp + fyy * yp * yp) / fy;
        second_turbulent = 6.0 * yp * yp / (y * y * y * y) -
                           2.0 * ypp / (y * y * y);
    }
    if (reynolds >= 2300.0)
        return {first.value, first.d_reynolds, second_turbulent};

    // The turbulent branch is blended into the laminar branch with the same
    // cubic smoothstep as FrictionLibraryCpp20.
    const double width = 300.0;
    const double t = (reynolds - 2000.0) / width;
    const double w = t * t * (3.0 - 2.0 * t);
    const double wp = 6.0 * t * (1.0 - t) / width;
    const double wpp = 6.0 * (1.0 - 2.0 * t) / (width * width);
    const double fl = 64.0 / reynolds;
    const double flp = -64.0 / (reynolds * reynolds);
    const double flpp = 128.0 / (reynolds * reynolds * reynolds);
    const double ft = turbulent.value;
    const double ftp = turbulent.d_reynolds;
    const double fpp = (1.0 - w) * flpp + w * second_turbulent +
        2.0 * wp * (ftp - flp) + wpp * (ft - fl);
    return {first.value, first.d_reynolds, fpp};
}

struct FlowDragDerivatives {
    double value{};
    double first{};
    double second{};
};

FlowDragDerivatives flow_drag_derivatives(const Configuration& c, double flow)
{
    if (flow == 0.0)
        return {0.0, 64.0 * c.area() * c.viscosity / c.diameter, 0.0};
    const double k = c.diameter / (c.area() * c.viscosity);
    const double re = std::abs(flow) * k;
    const auto f = colebrook_derivatives(re, c.roughness / c.diameter);
    const double q = std::abs(flow);
    const double sign = std::copysign(1.0, flow);
    const double value = f.value * flow * std::abs(flow);
    const double first = f.first * k * q * q + 2.0 * f.value * q;
    const double second = sign * (f.second * k * k * q * q +
        4.0 * f.first * k * q + 2.0 * f.value);
    return {value, first, second};
}

struct FaceGradient {
    double left_mass{};
    double right_mass{};
    double flow{};
    double left_pressure{};
    double right_pressure{};
};

FaceGradient face_gradient(const Configuration& c, std::size_t face,
                           double flow, double rho, double drho_dp,
                           double left_dp_dmass, double right_dp_dmass)
{
    const double dz = c.elevation(face + 1) - c.elevation(face);
    const double drag_scale = 1.0 / (2.0 * c.diameter * c.area());
    const auto drag = flow_drag_derivatives(c, flow);
    const double density_derivative = -c.area() * c.gravity * dz / c.dx() +
        drag_scale * drag.value / (rho * rho);
    const double pressure_scale = -c.area() / c.dx();
    const double left_p = -pressure_scale + 0.5 * drho_dp * density_derivative;
    const double right_p = pressure_scale + 0.5 * drho_dp * density_derivative;
    return {left_p * left_dp_dmass, right_p * right_dp_dmass,
            -drag_scale * drag.first / rho, left_p, right_p};
}

using LocalHessian = std::array<std::array<double, 3>, 3>;

LocalHessian face_hessian(const Configuration& c, std::size_t face, double flow,
                          double rho, double drho_dp, double d2rho_dp2,
                          double left_dp_dmass, double left_d2p_dmass2,
                          double right_dp_dmass, double right_d2p_dmass2)
{
    LocalHessian h{};
    const double dz = c.elevation(face + 1) - c.elevation(face);
    const double drag_scale = 1.0 / (2.0 * c.diameter * c.area());
    const auto drag = flow_drag_derivatives(c, flow);
    const double h_qq = -c.area() * c.gravity * dz / c.dx() * d2rho_dp2 +
        drag_scale * drag.value * (d2rho_dp2 / (rho * rho) -
            2.0 * drho_dp * drho_dp / (rho * rho * rho));
    const double h_qm = drag_scale * drag.first * drho_dp / (rho * rho);
    const double h_mm = -drag_scale * drag.second / rho;
    const double h_ll = 0.25 * h_qq;
    const double h_lr = 0.25 * h_qq;
    const double h_rr = 0.25 * h_qq;
    const double h_lm = 0.5 * h_qm;
    const double h_rm = 0.5 * h_qm;

    h[0][0] = h_ll * left_dp_dmass * left_dp_dmass;
    h[1][1] = h_rr * right_dp_dmass * right_dp_dmass;
    h[0][1] = h[1][0] = h_lr * left_dp_dmass * right_dp_dmass;
    h[0][2] = h[2][0] = h_lm * left_dp_dmass;
    h[1][2] = h[2][1] = h_rm * right_dp_dmass;
    h[2][2] = h_mm;
    // Chain rule for p(M): F_p * d²p/dM².
    const double pressure_scale = -c.area() / c.dx();
    const double density_part = -c.area() * c.gravity * dz / c.dx() +
        drag_scale * drag.value / (rho * rho);
    const double f_left_p = -pressure_scale + 0.5 * drho_dp * density_part;
    const double f_right_p = pressure_scale + 0.5 * drho_dp * density_part;
    h[0][0] += f_left_p * left_d2p_dmass2;
    h[1][1] += f_right_p * right_d2p_dmass2;
    return h;
}

} // namespace

struct IsothermalPipeModel::CachedStateDerivatives::Data {
    std::size_t cells{};
    std::vector<double> state_scales;
    std::vector<FaceGradient> face_gradients;
    std::vector<LocalHessian> face_hessians;
};

double Configuration::area() const
{
    return std::numbers::pi * diameter * diameter / 4.0;
}

double Configuration::dx() const
{
    return length / static_cast<double>(cells);
}

double Configuration::control_volume(std::size_t pressure_node) const
{
    if (pressure_node == 0 || pressure_node > cells)
        throw std::out_of_range("dynamic pressure node must be in [1, cells]");
    const double weight = pressure_node == cells ? 0.5 : 1.0;
    return area() * dx() * weight;
}

double Configuration::elevation(std::size_t pressure_node) const
{
    if (pressure_node > cells) throw std::out_of_range("pressure node is outside the pipe grid");
    if (elevation_nodes.empty()) return 0.0;
    return elevation_nodes.at(pressure_node);
}

void Configuration::validate() const
{
    if (cells < 2 || !std::isfinite(length) || length <= 0.0 ||
        !std::isfinite(diameter) || diameter <= 0.0 ||
        !std::isfinite(roughness) || roughness < 0.0 ||
        !std::isfinite(viscosity) || viscosity <= 0.0 ||
        !std::isfinite(temperature) || temperature <= 0.0 ||
        !std::isfinite(inlet_pressure) || inlet_pressure <= 0.0 ||
        !std::isfinite(outlet_mass_flow) ||
        !std::isfinite(flow_state_scale) || flow_state_scale <= 0.0 ||
        !std::isfinite(gravity) || gravity < 0.0) {
        throw std::invalid_argument("invalid pipe configuration");
    }
    if (!elevation_nodes.empty()) {
        if (elevation_nodes.size() != cells + 1)
            throw std::invalid_argument("elevation_nodes must have cells + 1 entries");
        for (double z : elevation_nodes) require_finite(z, "elevation");
    }
    if (roughness / diameter >= 3.7)
        throw std::invalid_argument("relative roughness must be less than 3.7");
}

IsothermalPipeModel::IsothermalPipeModel(
    Configuration configuration,
    const thermomodel::Model& eos)
    : config_(std::move(configuration)), eos_(eos),
      eos_derivatives_(dynamic_cast<const thermomodel::DifferentiableModel*>(&eos))
{
    config_.validate();
    if (!eos_derivatives_)
        throw std::invalid_argument("pipe state finding requires a differentiable EOS");
    const auto inlet = at_pressure(config_.inlet_pressure);
    state_scales_.resize(state_size());
    for (std::size_t node = 1; node <= config_.cells; ++node)
        state_scales_[node - 1] = config_.control_volume(node) * inlet.density;
    const double flow_scale = config_.flow_state_scale;
    for (std::size_t face = 0; face < config_.cells; ++face)
        state_scales_[config_.cells + face] = flow_scale;
}

thermomodel::Metadata IsothermalPipeModel::eos_metadata() const
{
    return eos_.metadata();
}

IsothermalPipeModel::ThermoPoint IsothermalPipeModel::at_pressure(double pressure) const
{
    const auto state = eos_.evaluate_Tp(config_.temperature, pressure);
    if (!state) throw std::domain_error("EOS(T,p) failed: " + state.message);
    const auto deriv = eos_derivatives_->derivatives_Tp(config_.temperature, pressure);
    if (!deriv) throw std::domain_error("EOS derivatives(T,p) failed: " + deriv.message);
    if (!(state.value.rho > 0.0) || !(deriv.value.drho_dp_T > 0.0) ||
        !std::isfinite(state.value.rho) || !std::isfinite(deriv.value.drho_dp_T))
        throw std::domain_error("EOS returned inadmissible density or isothermal compressibility");
    double d2rho_dp2 = 0.0;
    if (const auto* pr = dynamic_cast<const thermomodel::PengRobinson*>(&eos_)) {
        const auto& parameters = pr->parameters();
        constexpr double ru = 8.31446261815324;
        constexpr double omega_a = 0.45723552892138218938;
        constexpr double omega_b = 0.07779607390388845597;
        const double gas_constant = ru / parameters.molar_mass;
        const double a0 = omega_a * gas_constant * gas_constant *
            parameters.Tc * parameters.Tc / parameters.pc;
        const double b = omega_b * gas_constant * parameters.Tc / parameters.pc;
        const double kappa = 0.37464 + 1.54226 * parameters.acentric -
            0.26992 * parameters.acentric * parameters.acentric;
        const double root_t = std::sqrt(config_.temperature / parameters.Tc);
        const double alpha_factor = 1.0 + kappa * (1.0 - root_t);
        const double attraction = a0 * alpha_factor * alpha_factor;
        const double volume = 1.0 / state.value.rho;
        const double denominator = volume * volume + 2.0 * b * volume - b * b;
        const double denominator_p = 2.0 * (volume + b);
        const double p_v = -gas_constant * config_.temperature /
                ((volume - b) * (volume - b)) +
            attraction * denominator_p / (denominator * denominator);
        const double p_vv = 2.0 * gas_constant * config_.temperature /
                ((volume - b) * (volume - b) * (volume - b)) +
            attraction * (2.0 / (denominator * denominator) -
                2.0 * denominator_p * denominator_p /
                    (denominator * denominator * denominator));
        d2rho_dp2 = 2.0 / (volume * volume * volume * p_v * p_v) +
            p_vv / (volume * volume * p_v * p_v * p_v);
    }
    return {pressure, state.value.rho, deriv.value.drho_dp_T, d2rho_dp2};
}

IsothermalPipeModel::ThermoPoint IsothermalPipeModel::at_density(double density) const
{
    if (!(density > 0.0) || !std::isfinite(density))
        throw std::domain_error("control-volume density must be finite and positive");
    const auto state = eos_.evaluate_Trho(config_.temperature, density);
    if (!state) throw std::domain_error("EOS(T,rho) failed: " + state.message);
    return at_pressure(state.value.p);
}

void IsothermalPipeModel::check_state(std::span<const double> state) const
{
    if (state.size() != state_size()) throw std::invalid_argument("pipe state has the wrong size");
}

std::vector<double> IsothermalPipeModel::encode(const PressureFlowState& state) const
{
    const std::size_t n = config_.cells;
    if (state.pressure.size() != n + 1 || state.flow.size() != n)
        throw std::invalid_argument("pressure/flow dimensions do not match the pipe grid");
    const double inlet_tolerance = 32.0 * std::numeric_limits<double>::epsilon() *
                                   config_.inlet_pressure;
    if (!std::isfinite(state.pressure[0]) ||
        std::abs(state.pressure[0] - config_.inlet_pressure) > inlet_tolerance)
        throw std::invalid_argument("pressure[0] must equal the prescribed inlet pressure");
    std::vector<double> encoded(2 * n, 0.0);
    for (std::size_t node = 1; node <= n; ++node) {
        const auto point = at_pressure(state.pressure[node]);
        encoded[node - 1] = config_.control_volume(node) * point.density;
    }
    for (std::size_t face = 0; face < n; ++face) {
        require_finite(state.flow[face], "mass flow");
        encoded[n + face] = state.flow[face];
    }
    return encoded;
}

void IsothermalPipeModel::decode_thermo(
    std::span<const double> state,
    std::vector<ThermoPoint>& nodal,
    std::vector<ThermoPoint>& faces) const
{
    check_state(state);
    const std::size_t n = config_.cells;
    nodal.resize(n + 1);
    faces.resize(n);
    nodal[0] = at_pressure(config_.inlet_pressure);
    for (std::size_t node = 1; node <= n; ++node) {
        const double density = state[node - 1] / config_.control_volume(node);
        nodal[node] = at_density(density);
    }
    for (std::size_t face = 0; face < n; ++face) {
        const double pressure = 0.5 * (nodal[face].pressure + nodal[face + 1].pressure);
        faces[face] = at_pressure(pressure);
    }
}

IsothermalPipeModel::CachedStateDerivatives
IsothermalPipeModel::cache_state_derivatives(
    std::span<const double> scaled_state,
    double outlet_mass_flow) const
{
    check_state(scaled_state);
    if (!dynamic_cast<const thermomodel::PengRobinson*>(&eos_))
        throw std::logic_error("exact pipe Hessian actions currently require Peng-Robinson");
    require_finite(outlet_mass_flow, "outlet mass flow");

    const std::size_t n = config_.cells;
    const auto physical = unscale_state(scaled_state);
    std::vector<ThermoPoint> nodal, faces;
    decode_thermo(physical, nodal, faces);

    auto data = std::make_shared<CachedStateDerivatives::Data>();
    data->cells = n;
    data->state_scales = state_scales_;
    data->face_gradients.resize(n);
    data->face_hessians.resize(n);
    for (std::size_t face = 0; face < n; ++face) {
        const double left_a = face == 0 ? 0.0 :
            1.0 / (config_.control_volume(face) * nodal[face].drho_dp);
        const double right_a =
            1.0 / (config_.control_volume(face + 1) * nodal[face + 1].drho_dp);
        const double left_b = face == 0 ? 0.0 :
            -nodal[face].d2rho_dp2 /
                (config_.control_volume(face) * config_.control_volume(face) *
                 nodal[face].drho_dp * nodal[face].drho_dp * nodal[face].drho_dp);
        const double right_b = -nodal[face + 1].d2rho_dp2 /
            (config_.control_volume(face + 1) * config_.control_volume(face + 1) *
             nodal[face + 1].drho_dp * nodal[face + 1].drho_dp *
             nodal[face + 1].drho_dp);
        data->face_gradients[face] = face_gradient(
            config_, face, physical[n + face], faces[face].density,
            faces[face].drho_dp, left_a, right_a);
        data->face_hessians[face] = face_hessian(
            config_, face, physical[n + face], faces[face].density,
            faces[face].drho_dp, faces[face].d2rho_dp2,
            left_a, left_b, right_a, right_b);
    }
    return CachedStateDerivatives(std::move(data));
}

PressureFlowState IsothermalPipeModel::decode(std::span<const double> state) const
{
    std::vector<ThermoPoint> nodal, faces;
    decode_thermo(state, nodal, faces);
    PressureFlowState result;
    result.pressure.resize(config_.cells + 1);
    result.flow.resize(config_.cells);
    for (std::size_t node = 0; node <= config_.cells; ++node)
        result.pressure[node] = nodal[node].pressure;
    for (std::size_t face = 0; face < config_.cells; ++face)
        result.flow[face] = state[config_.cells + face];
    return result;
}

double IsothermalPipeModel::face_momentum_rhs(
    std::size_t face,
    double pressure_left,
    double pressure_right,
    double mass_flow) const
{
    if (face >= config_.cells) throw std::out_of_range("momentum face is outside the pipe grid");
    require_finite(mass_flow, "mass flow");
    if (!(pressure_left > 0.0) || !(pressure_right > 0.0) ||
        !std::isfinite(pressure_left) || !std::isfinite(pressure_right))
        throw std::invalid_argument("face pressures must be finite and positive");
    const double density = at_pressure(0.5 * (pressure_left + pressure_right)).density;
    return momentum_rhs_with_density(
        config_, face, pressure_left, pressure_right, mass_flow, density);
}

std::vector<double> IsothermalPipeModel::scale_state(
    std::span<const double> physical_state) const
{
    check_state(physical_state);
    std::vector<double> result(state_size());
    for (std::size_t i = 0; i < state_size(); ++i)
        result[i] = physical_state[i] / state_scales_[i];
    return result;
}

std::vector<double> IsothermalPipeModel::unscale_state(
    std::span<const double> scaled_state) const
{
    check_state(scaled_state);
    std::vector<double> result(state_size());
    for (std::size_t i = 0; i < state_size(); ++i)
        result[i] = scaled_state[i] * state_scales_[i];
    return result;
}

void IsothermalPipeModel::rhs(
    std::span<const double> state,
    std::span<double> derivative,
    double outlet_mass_flow) const
{
    check_state(state);
    if (derivative.size() != state_size()) throw std::invalid_argument("RHS output has the wrong size");
    require_finite(outlet_mass_flow, "outlet mass flow");
    const std::size_t n = config_.cells;
    std::vector<ThermoPoint> nodal, faces;
    decode_thermo(state, nodal, faces);

    // Exact finite-volume mass balance in conserved mass coordinates.
    for (std::size_t node = 1; node < n; ++node)
        derivative[node - 1] = state[n + node - 1] - state[n + node];
    derivative[n - 1] = state[n + n - 1] - outlet_mass_flow;

    // Low-Mach momentum balance on each staggered face. The EOS is evaluated
    // at the arithmetic face pressure; friction uses Re=|m|D/(A mu).
    for (std::size_t face = 0; face < n; ++face) {
        const double flow = state[n + face];
        derivative[n + face] = momentum_rhs_with_density(
            config_, face, nodal[face].pressure, nodal[face + 1].pressure,
            flow, faces[face].density);
    }
}

void IsothermalPipeModel::jacobian_action(
    std::span<const double> state,
    std::span<const double> direction,
    std::span<double> result,
    double outlet_mass_flow) const
{
    check_state(state);
    check_state(direction);
    if (result.size() != state_size()) throw std::invalid_argument("Jacobian output has the wrong size");
    require_finite(outlet_mass_flow, "outlet mass flow");
    const std::size_t n = config_.cells;
    std::vector<ThermoPoint> nodal, faces;
    decode_thermo(state, nodal, faces);
    std::vector<double> dp_dmass(n + 1, 0.0);
    for (std::size_t node = 1; node <= n; ++node) {
        dp_dmass[node] = 1.0 /
            (config_.control_volume(node) * nodal[node].drho_dp);
    }

    // Continuity rows: dM_i/dt depends only on adjacent face flows.
    for (std::size_t node = 1; node < n; ++node)
        result[node - 1] = direction[n + node - 1] - direction[n + node];
    result[n - 1] = direction[n + n - 1];

    for (std::size_t face = 0; face < n; ++face) {
        const double flow = state[n + face];
        const double rho = faces[face].density;
        const double drho_dp = faces[face].drho_dp;
        const double dz = config_.elevation(face + 1) - config_.elevation(face);
        double ddrag_dflow = 0.0;
        double ddrag_drho = 0.0;
        if (flow == 0.0) {
            // Exact laminar limit of f*m*|m|/(2 D A rho) as m tends to zero.
            ddrag_dflow = 32.0 * config_.viscosity /
                          (config_.diameter * config_.diameter * rho);
        } else {
            const double reynolds = std::abs(flow) * config_.diameter /
                                    (config_.area() * config_.viscosity);
            const auto friction = friction::analytic::darcy_friction_factor(
                reynolds, config_.roughness / config_.diameter,
                friction::Correlation::colebrook);
            const double dRe_dflow = std::copysign(
                config_.diameter / (config_.area() * config_.viscosity), flow);
            const double numerator = flow * std::abs(flow);
            const double denominator = 2.0 * config_.diameter * config_.area();
            ddrag_dflow = (friction.d_reynolds * dRe_dflow * numerator +
                           2.0 * friction.value * std::abs(flow)) /
                          (denominator * rho);
            ddrag_drho = -friction.value * numerator /
                         (denominator * rho * rho);
        }
        const double drhs_drho =
            -config_.area() * config_.gravity * dz / config_.dx() - ddrag_drho;
        const double pressure_scale = -config_.area() / config_.dx();
        double action = -ddrag_dflow * direction[n + face];

        const std::size_t left_node = face;
        const std::size_t right_node = face + 1;
        if (left_node > 0) {
            const double d_rho_face_d_mass =
                0.5 * drho_dp * dp_dmass[left_node];
            action += (pressure_scale * -dp_dmass[left_node] +
                       drhs_drho * d_rho_face_d_mass) * direction[left_node - 1];
        }
        const double d_rho_face_d_mass =
            0.5 * drho_dp * dp_dmass[right_node];
        action += (pressure_scale * dp_dmass[right_node] +
                   drhs_drho * d_rho_face_d_mass) * direction[right_node - 1];
        result[n + face] = action;
    }
}

void IsothermalPipeModel::scaled_rhs(
    std::span<const double> scaled_state,
    std::span<double> scaled_derivative,
    double outlet_mass_flow) const
{
    check_state(scaled_state);
    if (scaled_derivative.size() != state_size())
        throw std::invalid_argument("scaled RHS output has the wrong size");
    const auto physical = unscale_state(scaled_state);
    std::vector<double> physical_derivative(state_size(), 0.0);
    rhs(physical, physical_derivative, outlet_mass_flow);
    for (std::size_t i = 0; i < state_size(); ++i)
        scaled_derivative[i] = physical_derivative[i] / state_scales_[i];
}

void IsothermalPipeModel::scaled_jacobian_action(
    std::span<const double> scaled_state,
    std::span<const double> scaled_direction,
    std::span<double> scaled_result,
    double outlet_mass_flow) const
{
    check_state(scaled_state);
    check_state(scaled_direction);
    if (scaled_result.size() != state_size())
        throw std::invalid_argument("scaled Jacobian output has the wrong size");
    const auto physical_state = unscale_state(scaled_state);
    std::vector<double> physical_direction(state_size());
    std::vector<double> physical_result(state_size(), 0.0);
    for (std::size_t i = 0; i < state_size(); ++i)
        physical_direction[i] = scaled_direction[i] * state_scales_[i];
    jacobian_action(physical_state, physical_direction, physical_result, outlet_mass_flow);
    for (std::size_t i = 0; i < state_size(); ++i)
        scaled_result[i] = physical_result[i] / state_scales_[i];
}

void IsothermalPipeModel::scaled_jacobian_transpose_action(
    std::span<const double> scaled_state,
    std::span<const double> scaled_cotangent,
    std::span<double> scaled_result,
    double outlet_mass_flow) const
{
    check_state(scaled_state);
    check_state(scaled_cotangent);
    check_state(scaled_result);
    require_finite(outlet_mass_flow, "outlet mass flow");
    const std::size_t n = config_.cells;
    const auto physical = unscale_state(scaled_state);
    std::vector<double> physical_cotangent(state_size());
    for (std::size_t i = 0; i < state_size(); ++i)
        physical_cotangent[i] = scaled_cotangent[i] / state_scales_[i];
    std::vector<ThermoPoint> nodal, faces;
    decode_thermo(physical, nodal, faces);
    std::fill(scaled_result.begin(), scaled_result.end(), 0.0);

    // Continuity block transpose.
    for (std::size_t node = 1; node < n; ++node) {
        const double cot = physical_cotangent[node - 1];
        scaled_result[n + node - 1] += cot * state_scales_[n + node - 1];
        scaled_result[n + node] -= cot * state_scales_[n + node];
    }
    scaled_result[n + n - 1] +=
        physical_cotangent[n - 1] * state_scales_[n + n - 1];

    for (std::size_t face = 0; face < n; ++face) {
        const double left_a = face == 0 ? 0.0 :
            1.0 / (config_.control_volume(face) * nodal[face].drho_dp);
        const double right_a =
            1.0 / (config_.control_volume(face + 1) * nodal[face + 1].drho_dp);
        const auto grad = face_gradient(config_, face, physical[n + face],
            faces[face].density, faces[face].drho_dp,
            left_a, right_a);
        const double cot = physical_cotangent[n + face];
        if (face > 0) scaled_result[face - 1] += cot * grad.left_mass * state_scales_[face - 1];
        scaled_result[face] += cot * grad.right_mass * state_scales_[face];
        scaled_result[n + face] += cot * grad.flow * state_scales_[n + face];
    }
}

void IsothermalPipeModel::CachedStateDerivatives::jacobian_action(
    std::span<const double> scaled_direction,
    std::span<double> scaled_result) const
{
    if (!data_) throw std::logic_error("cached pipe derivatives are empty");
    const std::size_t n = data_->cells;
    const std::size_t dimension = 2 * n;
    if (scaled_direction.size() != dimension || scaled_result.size() != dimension)
        throw std::invalid_argument("cached pipe Jacobian action dimensions differ");
    std::fill(scaled_result.begin(), scaled_result.end(), 0.0);

    for (std::size_t node = 1; node < n; ++node) {
        const std::size_t row = node - 1;
        scaled_result[row] = (
            scaled_direction[n + node - 1] * data_->state_scales[n + node - 1] -
            scaled_direction[n + node] * data_->state_scales[n + node]) /
            data_->state_scales[row];
    }
    scaled_result[n - 1] = scaled_direction[2 * n - 1] *
        data_->state_scales[2 * n - 1] / data_->state_scales[n - 1];

    for (std::size_t face = 0; face < n; ++face) {
        const auto& grad = data_->face_gradients[face];
        double action = grad.right_mass * scaled_direction[face] *
            data_->state_scales[face] + grad.flow * scaled_direction[n + face] *
            data_->state_scales[n + face];
        if (face > 0)
            action += grad.left_mass * scaled_direction[face - 1] *
                data_->state_scales[face - 1];
        scaled_result[n + face] = action / data_->state_scales[n + face];
    }
}

void IsothermalPipeModel::CachedStateDerivatives::jacobian_transpose_action(
    std::span<const double> scaled_cotangent,
    std::span<double> scaled_result) const
{
    if (!data_) throw std::logic_error("cached pipe derivatives are empty");
    const std::size_t n = data_->cells;
    const std::size_t dimension = 2 * n;
    if (scaled_cotangent.size() != dimension || scaled_result.size() != dimension)
        throw std::invalid_argument("cached pipe transposed Jacobian dimensions differ");
    std::fill(scaled_result.begin(), scaled_result.end(), 0.0);

    for (std::size_t node = 1; node < n; ++node) {
        const double cotangent = scaled_cotangent[node - 1] /
            data_->state_scales[node - 1];
        scaled_result[n + node - 1] += cotangent *
            data_->state_scales[n + node - 1];
        scaled_result[n + node] -= cotangent * data_->state_scales[n + node];
    }
    const double final_cotangent = scaled_cotangent[n - 1] /
        data_->state_scales[n - 1];
    scaled_result[2 * n - 1] += final_cotangent * data_->state_scales[2 * n - 1];

    for (std::size_t face = 0; face < n; ++face) {
        const auto& grad = data_->face_gradients[face];
        const double cotangent = scaled_cotangent[n + face] /
            data_->state_scales[n + face];
        if (face > 0)
            scaled_result[face - 1] += cotangent * grad.left_mass *
                data_->state_scales[face - 1];
        scaled_result[face] += cotangent * grad.right_mass *
            data_->state_scales[face];
        scaled_result[n + face] += cotangent * grad.flow *
            data_->state_scales[n + face];
    }
}

void IsothermalPipeModel::CachedStateDerivatives::jacobian_directional_action(
    std::span<const double> scaled_direction,
    std::span<const double> scaled_vector,
    std::span<double> scaled_result) const
{
    if (!data_) throw std::logic_error("cached pipe derivatives are empty");
    const std::size_t n = data_->cells;
    const std::size_t dimension = 2 * n;
    if (scaled_direction.size() != dimension || scaled_vector.size() != dimension ||
        scaled_result.size() != dimension)
        throw std::invalid_argument("cached pipe Hessian action dimensions differ");

    std::vector<double> direction(dimension), vector(dimension), image(dimension, 0.0);
    for (std::size_t i = 0; i < dimension; ++i) {
        direction[i] = scaled_direction[i] * data_->state_scales[i];
        vector[i] = scaled_vector[i] * data_->state_scales[i];
    }
    for (std::size_t face = 0; face < n; ++face) {
        const auto& h = data_->face_hessians[face];
        const std::array<double, 3> v{
            face == 0 ? 0.0 : vector[face - 1], vector[face], vector[n + face]};
        const std::array<double, 3> d{
            face == 0 ? 0.0 : direction[face - 1], direction[face], direction[n + face]};
        double action = 0.0;
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j)
                action += h[i][j] * d[j] * v[i];
        image[n + face] = action;
    }
    for (std::size_t i = 0; i < dimension; ++i)
        scaled_result[i] = image[i] / data_->state_scales[i];
}

std::vector<double>
IsothermalPipeModel::CachedStateDerivatives::hessian_bilinear_pullback(
    std::span<const double> scaled_left,
    std::span<const double> scaled_right) const
{
    if (!data_) throw std::logic_error("cached pipe derivatives are empty");
    const std::size_t n = data_->cells;
    const std::size_t dimension = 2 * n;
    if (scaled_left.size() != dimension || scaled_right.size() != dimension)
        throw std::invalid_argument("cached pipe Hessian pullback dimensions differ");

    std::vector<double> result(dimension, 0.0);
    for (std::size_t face = 0; face < n; ++face) {
        const auto& h = data_->face_hessians[face];
        const double left = scaled_left[n + face] / data_->state_scales[n + face];
        const std::array<double, 3> right{
            face == 0 ? 0.0 : scaled_right[face - 1] * data_->state_scales[face - 1],
            scaled_right[face] * data_->state_scales[face],
            scaled_right[n + face] * data_->state_scales[n + face]};
        const std::array<std::size_t, 3> index{
            face == 0 ? 0 : face - 1, face, n + face};
        for (std::size_t i = face == 0 ? 1 : 0; i < 3; ++i) {
            double value = 0.0;
            for (std::size_t j = 0; j < 3; ++j)
                value += h[i][j] * right[j];
            result[index[i]] += left * value * data_->state_scales[index[i]];
        }
    }
    return result;
}

void IsothermalPipeModel::scaled_jacobian_directional_action(
    std::span<const double> scaled_state,
    std::span<const double> scaled_direction,
    std::span<const double> scaled_vector,
    std::span<double> scaled_result,
    double outlet_mass_flow) const
{
    check_state(scaled_state);
    check_state(scaled_direction);
    check_state(scaled_vector);
    check_state(scaled_result);
    if (!dynamic_cast<const thermomodel::PengRobinson*>(&eos_))
        throw std::logic_error("exact pipe Hessian actions currently require Peng-Robinson");
    require_finite(outlet_mass_flow, "outlet mass flow");
    const std::size_t n = config_.cells;
    const auto physical = unscale_state(scaled_state);
    std::vector<double> direction(state_size()), vector(state_size()), image(state_size(), 0.0);
    for (std::size_t i = 0; i < state_size(); ++i) {
        direction[i] = scaled_direction[i] * state_scales_[i];
        vector[i] = scaled_vector[i] * state_scales_[i];
    }
    std::vector<ThermoPoint> nodal, faces;
    decode_thermo(physical, nodal, faces);
    for (std::size_t face = 0; face < n; ++face) {
        const double left_a = face == 0 ? 0.0 :
            1.0 / (config_.control_volume(face) * nodal[face].drho_dp);
        const double right_a =
            1.0 / (config_.control_volume(face + 1) * nodal[face + 1].drho_dp);
        const double left_b = face == 0 ? 0.0 :
            -nodal[face].d2rho_dp2 /
                (config_.control_volume(face) * config_.control_volume(face) *
                 nodal[face].drho_dp * nodal[face].drho_dp * nodal[face].drho_dp);
        const double right_b = -nodal[face + 1].d2rho_dp2 /
            (config_.control_volume(face + 1) * config_.control_volume(face + 1) *
             nodal[face + 1].drho_dp * nodal[face + 1].drho_dp * nodal[face + 1].drho_dp);
        const auto h = face_hessian(config_, face, physical[n + face],
            faces[face].density, faces[face].drho_dp, faces[face].d2rho_dp2,
            left_a, left_b, right_a, right_b);
        const std::array<double, 3> v{
            face == 0 ? 0.0 : vector[face - 1], vector[face], vector[n + face]};
        const std::array<double, 3> d{
            face == 0 ? 0.0 : direction[face - 1], direction[face], direction[n + face]};
        double action = 0.0;
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j)
                action += h[i][j] * d[j] * v[i];
        image[n + face] = action;
    }
    for (std::size_t i = 0; i < state_size(); ++i)
        scaled_result[i] = image[i] / state_scales_[i];
}

std::vector<double> IsothermalPipeModel::scaled_hessian_bilinear_pullback(
    std::span<const double> scaled_state,
    std::span<const double> scaled_left,
    std::span<const double> scaled_right,
    double outlet_mass_flow) const
{
    check_state(scaled_state);
    check_state(scaled_left);
    check_state(scaled_right);
    if (!dynamic_cast<const thermomodel::PengRobinson*>(&eos_))
        throw std::logic_error("exact pipe Hessian actions currently require Peng-Robinson");
    require_finite(outlet_mass_flow, "outlet mass flow");
    const std::size_t n = config_.cells;
    const auto physical = unscale_state(scaled_state);
    std::vector<ThermoPoint> nodal, faces;
    decode_thermo(physical, nodal, faces);
    std::vector<double> result(state_size(), 0.0);
    for (std::size_t face = 0; face < n; ++face) {
        const double left_a = face == 0 ? 0.0 :
            1.0 / (config_.control_volume(face) * nodal[face].drho_dp);
        const double right_a =
            1.0 / (config_.control_volume(face + 1) * nodal[face + 1].drho_dp);
        const double left_b = face == 0 ? 0.0 :
            -nodal[face].d2rho_dp2 /
                (config_.control_volume(face) * config_.control_volume(face) *
                 nodal[face].drho_dp * nodal[face].drho_dp * nodal[face].drho_dp);
        const double right_b = -nodal[face + 1].d2rho_dp2 /
            (config_.control_volume(face + 1) * config_.control_volume(face + 1) *
             nodal[face + 1].drho_dp * nodal[face + 1].drho_dp * nodal[face + 1].drho_dp);
        const auto h = face_hessian(config_, face, physical[n + face],
            faces[face].density, faces[face].drho_dp, faces[face].d2rho_dp2,
            left_a, left_b, right_a, right_b);
        const double left = scaled_left[n + face] / state_scales_[n + face];
        const std::array<double, 3> right{
            face == 0 ? 0.0 : scaled_right[face - 1] * state_scales_[face - 1],
            scaled_right[face] * state_scales_[face],
            scaled_right[n + face] * state_scales_[n + face]};
        const std::array<std::size_t, 3> index{
            face == 0 ? 0 : face - 1, face, n + face};
        for (std::size_t i = (face == 0 ? 1 : 0); i < 3; ++i) {
            double value = 0.0;
            for (std::size_t j = 0; j < 3; ++j) value += h[i][j] * right[j];
            result[index[i]] += left * value * state_scales_[index[i]];
        }
    }
    return result;
}

std::vector<double> IsothermalPipeModel::steady_flow_tangent(
    std::span<const double> conserved_state) const
{
    check_state(conserved_state);
    if (!dynamic_cast<const thermomodel::PengRobinson*>(&eos_))
        throw std::logic_error("exact steady tangent currently requires Peng-Robinson");
    const std::size_t n = config_.cells;
    const auto state = decode(conserved_state);
    std::vector<double> dp_dflow(n + 1, 0.0);
    std::vector<double> result(state_size(), 0.0);
    std::vector<ThermoPoint> nodal, faces;
    decode_thermo(conserved_state, nodal, faces);
    for (std::size_t face = 0; face < n; ++face) {
        const double left_a = face == 0 ? 0.0 :
            1.0 / (config_.control_volume(face) * nodal[face].drho_dp);
        const double right_a = 1.0 /
            (config_.control_volume(face + 1) * nodal[face + 1].drho_dp);
        const auto grad = face_gradient(config_, face, state.flow[face],
            faces[face].density, faces[face].drho_dp, left_a, right_a);
        if (std::abs(grad.right_pressure) < 1.0e-30)
            throw std::runtime_error("steady profile flow tangent is singular");
        dp_dflow[face + 1] = -(grad.left_pressure * dp_dflow[face] + grad.flow) /
                             grad.right_pressure;
    }
    for (std::size_t node = 1; node <= n; ++node)
        result[node - 1] = config_.control_volume(node) * nodal[node].drho_dp *
                           dp_dflow[node];
    for (std::size_t face = 0; face < n; ++face) result[n + face] = 1.0;
    for (std::size_t i = 0; i < state_size(); ++i) result[i] /= state_scales_[i];
    return result;
}

std::vector<double> IsothermalPipeModel::scaled_pressure_observation_gradient(
    std::span<const double> scaled_state,
    std::size_t pressure_node) const
{
    check_state(scaled_state);
    if (pressure_node == 0 || pressure_node > config_.cells)
        throw std::out_of_range("pressure observation node must be in [1, cells]");
    const auto physical = unscale_state(scaled_state);
    const double density = physical[pressure_node - 1] /
                           config_.control_volume(pressure_node);
    const auto point = at_density(density);
    std::vector<double> gradient(state_size(), 0.0);
    gradient[pressure_node - 1] = state_scales_[pressure_node - 1] /
        (config_.control_volume(pressure_node) * point.drho_dp);
    return gradient;
}

} // namespace pipe_state
