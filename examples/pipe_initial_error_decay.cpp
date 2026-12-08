// SPDX-License-Identifier: AGPL-3.0-only
#include "pipe_state/initializer_seed.hpp"
#include "pipe_state/model.hpp"
#include "pipe_state/steady_state.hpp"

#include "asdole/adaptive.hpp"
#include "asdole/matrix_free_differentiation.hpp"
#include "thermomodel/methane_caloric.hpp"
#include "thermomodel/peng_robinson.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double theta = 0.65;
constexpr double nominal_flow_kg_s = 100.0;
constexpr double prehistory_flow_kg_s = 102.0;
constexpr double prehistory_duration_s = 300.0;

asdole::GmresOptions linear_options()
{
    asdole::GmresOptions options;
    options.relative_tolerance = 1.0e-11;
    options.absolute_tolerance = 1.0e-13;
    return options;
}

asdole::MatrixFreeStepper make_stepper(
    const pipe_state::IsothermalPipeModel& model, double outlet_flow)
{
    const auto rhs = [&model, outlet_flow](auto state, auto value) {
        model.scaled_rhs(state, value, outlet_flow);
    };
    const auto jacobian = [&model, outlet_flow](auto state, auto direction, auto value) {
        model.scaled_jacobian_action(state, direction, value, outlet_flow);
    };
    return asdole::MatrixFreeStepper(rhs, jacobian, theta, linear_options());
}

struct Trajectory {
    std::vector<double> times;
    std::vector<double> step_sizes;
    std::vector<asdole::Vector> states;
    std::size_t accepted_steps{};
    std::size_t rejected_steps{};
};

Trajectory make_prehistory(
    const pipe_state::IsothermalPipeModel& model,
    std::span<const double> initial_state)
{
    asdole::AdaptiveOptions options;
    options.absolute_tolerance = 1.0e-8;
    options.relative_tolerance = 1.0e-6;
    options.maximum_step = 60.0;
    const asdole::StepSizeController controller(theta, options);

    Trajectory trajectory;
    asdole::Vector state(initial_state.begin(), initial_state.end());
    trajectory.times.push_back(0.0);
    trajectory.states.push_back(state);
    auto stepper = make_stepper(model, prehistory_flow_kg_s);
    double time = 0.0;
    double h = 0.1;
    std::size_t attempts = 0;
    while (time < prehistory_duration_s) {
        if (++attempts > 100'000)
            throw std::runtime_error("prehistory exceeded the step-attempt limit");
        const double remaining = prehistory_duration_s - time;
        h = std::min(h, remaining);
        const auto trial = stepper.step(state, h);
        const auto decision = controller.assess(state, trial.step, h);
        if (decision.accept) {
            state = trial.step.state;
            time = h == remaining ? prehistory_duration_s : time + h;
            trajectory.times.push_back(time);
            trajectory.step_sizes.push_back(h);
            trajectory.states.push_back(state);
            ++trajectory.accepted_steps;
        } else {
            ++trajectory.rejected_steps;
        }
        if (!decision.accept && h <= options.minimum_step * (1.0 + 1.0e-12))
            throw std::runtime_error("prehistory reached the minimum time step");
        h = decision.next_step;
    }
    return trajectory;
}

struct TrajectoryPair {
    Trajectory perturbed;
    Trajectory nominal;
};

TrajectoryPair integrate_common_grid(
    const pipe_state::IsothermalPipeModel& model,
    std::span<const double> perturbed_initial,
    std::span<const double> nominal_initial,
    double horizon_s)
{
    asdole::AdaptiveOptions options;
    options.absolute_tolerance = 1.0e-8;
    options.relative_tolerance = 1.0e-6;
    options.maximum_step = 60.0;
    const asdole::StepSizeController controller(theta, options);

    TrajectoryPair pair;
    asdole::Vector perturbed(perturbed_initial.begin(), perturbed_initial.end());
    asdole::Vector nominal(nominal_initial.begin(), nominal_initial.end());
    pair.perturbed.times.push_back(0.0);
    pair.nominal.times.push_back(0.0);
    pair.perturbed.states.push_back(perturbed);
    pair.nominal.states.push_back(nominal);
    auto stepper = make_stepper(model, nominal_flow_kg_s);
    double time = 0.0;
    double h = 0.1;
    std::size_t attempts = 0;
    while (time < horizon_s) {
        if (++attempts > 100'000)
            throw std::runtime_error("analysis run exceeded the step-attempt limit");
        const double remaining = horizon_s - time;
        h = std::min(h, remaining);
        const auto perturbed_trial = stepper.step(perturbed, h);
        const auto nominal_trial = stepper.step(nominal, h);
        const auto perturbed_decision =
            controller.assess(perturbed, perturbed_trial.step, h);
        const auto nominal_decision =
            controller.assess(nominal, nominal_trial.step, h);
        if (perturbed_decision.accept && nominal_decision.accept) {
            perturbed = perturbed_trial.step.state;
            nominal = nominal_trial.step.state;
            time = h == remaining ? horizon_s : time + h;
            pair.perturbed.times.push_back(time);
            pair.nominal.times.push_back(time);
            pair.perturbed.step_sizes.push_back(h);
            pair.nominal.step_sizes.push_back(h);
            pair.perturbed.states.push_back(perturbed);
            pair.nominal.states.push_back(nominal);
            ++pair.perturbed.accepted_steps;
            ++pair.nominal.accepted_steps;
        } else {
            ++pair.perturbed.rejected_steps;
            ++pair.nominal.rejected_steps;
            if (h <= options.minimum_step * (1.0 + 1.0e-12))
                throw std::runtime_error("analysis run reached the minimum time step");
        }
        h = std::min(perturbed_decision.next_step, nominal_decision.next_step);
    }
    return pair;
}

asdole::Vector load_scaled_state(const std::filesystem::path& path,
                                 std::size_t expected_size)
{
    std::ifstream input(path);
    if (!input) throw std::runtime_error("could not open recovered state: " + path.string());
    asdole::Vector state;
    double value = 0.0;
    while (input >> value) {
        if (!std::isfinite(value))
            throw std::runtime_error("recovered state contains a nonfinite value");
        state.push_back(value);
    }
    if (!input.eof()) throw std::runtime_error("could not parse recovered-state file");
    if (state.size() != expected_size)
        throw std::runtime_error("recovered-state vector has " +
            std::to_string(state.size()) + " entries; expected " +
            std::to_string(expected_size));
    return state;
}

struct ErrorRow {
    double time_s{};
    double pressure_rms_pa{};
    double pressure_max_pa{};
    double flow_rms_kg_s{};
    double flow_max_kg_s{};
};

std::vector<ErrorRow> compare_trajectories(
    const pipe_state::IsothermalPipeModel& model,
    const Trajectory& perturbed,
    const Trajectory& nominal)
{
    if (perturbed.times.size() != nominal.times.size() ||
        perturbed.states.size() != nominal.states.size())
        throw std::invalid_argument("trajectory grids do not match");
    const std::size_t cells = model.configuration().cells;
    std::vector<ErrorRow> rows;
    rows.reserve(perturbed.times.size());
    for (std::size_t k = 0; k < perturbed.times.size(); ++k) {
        const auto p = model.decode(model.unscale_state(perturbed.states[k]));
        const auto q = model.decode(model.unscale_state(nominal.states[k]));
        double p2 = 0.0, pmax = 0.0, m2 = 0.0, mmax = 0.0;
        // The inlet pressure is imposed identically, so compare the N dynamic
        // pressure nodes and all N internal face flows.
        for (std::size_t i = 1; i <= cells; ++i) {
            const double error = std::abs(p.pressure[i] - q.pressure[i]);
            p2 += error * error;
            pmax = std::max(pmax, error);
        }
        for (std::size_t i = 0; i < cells; ++i) {
            const double error = std::abs(p.flow[i] - q.flow[i]);
            m2 += error * error;
            mmax = std::max(mmax, error);
        }
        rows.push_back({perturbed.times[k], std::sqrt(p2 / cells), pmax,
                        std::sqrt(m2 / cells), mmax});
    }
    return rows;
}

double sustained_crossing(
    const std::vector<ErrorRow>& rows,
    double pressure_tolerance_pa,
    double flow_tolerance_kg_s)
{
    std::vector<bool> below(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i)
        below[i] = rows[i].pressure_max_pa <= pressure_tolerance_pa &&
                    rows[i].flow_max_kg_s <= flow_tolerance_kg_s;
    bool suffix_below = true;
    std::size_t first = rows.size();
    for (std::size_t i = rows.size(); i-- > 0;) {
        suffix_below = suffix_below && below[i];
        if (suffix_below) first = i;
    }
    return first == rows.size() ? std::numeric_limits<double>::quiet_NaN()
                                : rows[first].time_s;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        std::size_t cells = 100;
        double horizon_s = 1800.0;
        double pressure_tolerance_pa = 1000.0;
        double flow_tolerance_kg_s = 1.0;
        std::filesystem::path csv_path = "results/pipe-initial-error-decay.csv";
        std::filesystem::path recovered_state_path;
        for (int arg = 1; arg < argc; ++arg) {
            const std::string option = argv[arg];
            if (option == "--cells" && arg + 1 < argc)
                cells = static_cast<std::size_t>(std::stoul(argv[++arg]));
            else if (option == "--horizon-s" && arg + 1 < argc)
                horizon_s = std::stod(argv[++arg]);
            else if (option == "--pressure-tolerance-pa" && arg + 1 < argc)
                pressure_tolerance_pa = std::stod(argv[++arg]);
            else if (option == "--flow-tolerance-kg-s" && arg + 1 < argc)
                flow_tolerance_kg_s = std::stod(argv[++arg]);
            else if (option == "--csv" && arg + 1 < argc)
                csv_path = argv[++arg];
            else if (option == "--recovered-state" && arg + 1 < argc)
                recovered_state_path = argv[++arg];
            else
                throw std::invalid_argument(
                    "usage: pipe_initial_error_decay [--cells N] [--horizon-s S] "
                    "[--pressure-tolerance-pa PA] [--flow-tolerance-kg-s KG_S] "
                    "[--csv PATH] [--recovered-state PATH]");
        }
        if (cells == 0 || !std::isfinite(horizon_s) || horizon_s <= 0.0 ||
            !std::isfinite(pressure_tolerance_pa) || pressure_tolerance_pa <= 0.0 ||
            !std::isfinite(flow_tolerance_kg_s) || flow_tolerance_kg_s <= 0.0)
            throw std::invalid_argument("cells, horizon, and tolerances must be positive");

        pipe_state::Configuration configuration;
        configuration.cells = cells;
        configuration.outlet_mass_flow = nominal_flow_kg_s;
        thermomodel::PengRobinson methane(
            thermomodel::make_methane_nasa_low_cp());
        pipe_state::IsothermalPipeModel model(configuration, methane);
        const auto seed = pipe_state::make_isothermal_initializer_seed(
            configuration, methane);
        const auto steady = pipe_state::solve_steady_state(
            model, model.encode(seed.pressure_flow), {1.0e-12, 100});
        const auto newton_state = model.scale_state(steady.conserved_state);

        std::cerr << "generating a " << prehistory_duration_s
                  << " s reference prehistory at " << prehistory_flow_kg_s
                  << " kg/s\n";
        const auto prehistory = make_prehistory(model, newton_state);
        std::cerr << "prehistory accepted_steps=" << prehistory.accepted_steps
                  << " rejected_steps=" << prehistory.rejected_steps << '\n';

        asdole::Vector candidate_initial;
        asdole::Vector reference_initial;
        if (recovered_state_path.empty()) {
            candidate_initial = prehistory.states.back();
            reference_initial = newton_state;
            std::cerr << "comparing prehistory state against the Newton state\n";
        } else {
            candidate_initial = load_scaled_state(recovered_state_path, model.state_size());
            reference_initial = prehistory.states.back();
            std::cerr << "comparing optimizer state against the known prehistory truth\n";
        }

        // Adapt a shared grid against both trajectories so the comparison has
        // equal time nodes and both solutions meet the same local error target.
        const auto pair = integrate_common_grid(
            model, candidate_initial, reference_initial, horizon_s);
        const auto errors = compare_trajectories(model, pair.perturbed, pair.nominal);
        const double forgotten_at = sustained_crossing(
            errors, pressure_tolerance_pa, flow_tolerance_kg_s);

        if (!csv_path.parent_path().empty())
            std::filesystem::create_directories(csv_path.parent_path());
        std::ofstream csv(csv_path);
        if (!csv) throw std::runtime_error("could not open CSV output path");
        csv << "time_s,pressure_rms_error_Pa,pressure_max_error_Pa,"
               "flow_rms_error_kg_s,flow_max_error_kg_s,"
               "pressure_tolerance_Pa,flow_tolerance_kg_s,below_both_tolerances\n"
            << std::setprecision(12);
        for (const auto& row : errors) {
            const bool below = row.pressure_max_pa <= pressure_tolerance_pa &&
                               row.flow_max_kg_s <= flow_tolerance_kg_s;
            csv << row.time_s << ',' << row.pressure_rms_pa << ','
                << row.pressure_max_pa << ',' << row.flow_rms_kg_s << ','
                << row.flow_max_kg_s << ',' << pressure_tolerance_pa << ','
                << flow_tolerance_kg_s << ',' << (below ? 1 : 0) << '\n';
        }
        if (!csv) throw std::runtime_error("failed while writing CSV output");

        std::cout << std::setprecision(12)
                  << "cells=" << cells << " horizon_s=" << horizon_s
                  << " pressure_tolerance_Pa=" << pressure_tolerance_pa
                  << " flow_tolerance_kg_s=" << flow_tolerance_kg_s << '\n'
                  << "comparison=" << (recovered_state_path.empty()
                        ? "prehistory_vs_newton" : "optimizer_vs_pre_history_truth") << '\n'
                  << "analysis_accepted_steps=" << pair.perturbed.accepted_steps
                  << " analysis_rejected_steps=" << pair.perturbed.rejected_steps << '\n'
                  << "initial_pressure_max_error_Pa=" << errors.front().pressure_max_pa
                  << " initial_flow_max_error_kg_s=" << errors.front().flow_max_kg_s << '\n'
                  << "final_pressure_max_error_Pa=" << errors.back().pressure_max_pa
                  << " final_flow_max_error_kg_s=" << errors.back().flow_max_kg_s << '\n';
        if (std::isfinite(forgotten_at))
            std::cout << "first_sustained_below_both_tolerances_s=" << forgotten_at << '\n';
        else
            std::cout << "first_sustained_below_both_tolerances_s=not reached\n";
        std::cout << "error_history_csv=" << csv_path.string() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "pipe_initial_error_decay: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
