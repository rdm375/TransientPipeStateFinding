# Transient Pipe State Finding

This project is the domain-specific transient pipe model and state estimator
built around the ASDoLE analysis machinery, ThermoGPU thermodynamics, the
friction library, and the steady initializer.

## First milestone

The first model is one isothermal methane pipe, 100 km long with 100 cells,
0.6 m diameter, 45 μm roughness, 288.15 K, methane viscosity 1.1×10⁻⁵ Pa·s,
and flat elevation. The scalar Peng–Robinson EOS supplies density and its
isothermal pressure derivative. The Clamond solution of Colebrook–White
supplies the Darcy friction factor. Boundary data are 8 MPa inlet pressure
and 100 kg/s outlet flow unless a scenario overrides them.

The standalone initializer first builds an analytical pressure-squared
profile, then solves its discrete steady equations with Newton. Its scalar Z
is calculated by Peng–Robinson at the known inlet temperature and pressure;
the Newton initializer uses that value throughout its seed calculation. Its
friction factor is calculated with the same Clamond solution of Colebrook–White
used by the pipe model. This project then refines the profile against its own
cellwise Peng–Robinson and Colebrook steady residual before using it as a
transient initial condition.
The Newton initializer gives us a reusable
pressure/flow initialization structure to extend when thermal states are
added; temperature-profile initialization will require adding thermal
unknowns and energy equations to that solve. The example reports the
initializer's Newton iteration count and scaled residual separately from the
EOS-specific steady correction diagnostics.

## Conserved coordinates

The dynamic state is stored mass in pressure-node control volumes plus the
staggered face flows:

```text
x = [M_1, ..., M_N, m_(1/2), ..., m_(N-1/2)]
```

Pressure is recovered by inverting the selected EOS at the density implied by
each control-volume mass. This avoids replacing real-gas storage with
`rho = p/(Z R T)` for a fixed Z, and makes the continuity update a direct mass
balance. See [`docs/model-formulation.md`](docs/model-formulation.md) for the
equations, grid, boundary convention, and Jacobian action.

## Dependencies

Configure with local source checkouts of ThermoGPU and FrictionLibraryCpp20:

```sh
cmake -S . -B build \
  -DTHERMOGPU_SOURCE_DIR=/path/to/ThermoGPU \
  -DFRICTION_SOURCE_DIR=/path/to/FrictionLibraryCpp20 \
  -DASDOLE_SOURCE_DIR=/path/to/ASDoLE-Observability \
  -DPIPE_INITIALIZERS_SOURCE_DIR=/path/to/PipeSteadyStateInitializers
cmake --build build --parallel
./build/pipe_transient_truth > standard-transient.csv
```

The optimized four-hour recovery target also uses the cached-stage overload in
`ASDoLE-Observability/include/asdole/matrix_free_differentiation.hpp`. Apply
the companion ASDoLE patch to that checkout before building this target.

The steady-state recovery regression hides the outlet flow, uses only the
outlet-pressure observation to infer it, and checks the reconstructed full
steady profile against the known state:

```sh
cmake --build build --target pipe_steady_state_recovery_regression --parallel
ctest --test-dir build -R pipe_steady_state_recovery_regression --output-on-failure
```

The expected EOS construction is:

```cpp
#include "thermomodel/methane_caloric.hpp"
#include "thermomodel/peng_robinson.hpp"

thermomodel::PengRobinson methane(thermomodel::make_methane_nasa_low_cp());
pipe_state::IsothermalPipeModel model(configuration, methane);
```

`pipe_transient_truth` uses the Newton initializer for a seed, solves the
Peng–Robinson/Colebrook steady equations cell by cell, and writes a 15-second
ASDoLE transient with a known outlet-flow step to CSV. The deterministic
two-hour steady-state/adjoint smoke test is runnable with:

```sh
cmake --build build --target pipe_transient_state_recovery --parallel
./build/pipe_transient_state_recovery
```

The smoke test defaults to the standard 100-cell mesh; pass `--cells N` for a
smaller quick check. It retains the 100 km pipe geometry and simulates 7200
seconds. ASDoLE's adaptive step-size controller chooses accepted time steps
from the step-doubling error estimate, with a 60-second maximum step. Newton
corrects the steady profile, which is then simulated under unchanged
inlet-pressure and outlet-flow boundaries.
The estimator starts at that same Newton state. This is deliberately the
zero-residual sanity case: its observations match exactly, its adjoint
objective gradient should vanish, and optimization should stop before a
Gauss–Newton update.

The objective uses outlet pressure and inlet mass flow, with equal weight per
record and separate pressure/flow scales. Inlet pressure and outlet mass flow
are prescribed boundary inputs, so they add no independent state information.
The matrix-free observation sensitivity operator checks the discrete TLM and
adjoint dot identity using the accepted adaptive time grid. This smoke test
verifies the steady trajectory, exact fit, zero gradient, and immediate
optimizer stopping; it does not test recovery from a perturbed initial state.

The transient recovery derivative path supports standard pure-methane
Peng–Robinson and Colebrook friction, including the second-order actions used
by the discrete adjoint. Other EOS models need a second pressure-density
derivative contract before using this exact adjoint path. The flow-state
scaling remains fixed by `Configuration::flow_state_scale`.

CTest runs this smoke test:

```sh
ctest --test-dir build -R pipe_two_hour_steady_state_smoke \
  --output-on-failure --timeout 90
```

The next regression adds transient forward dynamics without changing the
steady test. It starts from the same corrected Newton profile, runs a
deterministic 300-second prehistory at 102 kg/s, then returns the outlet flow
to 100 kg/s for a 600-second adaptive analysis window. The resulting initial
analysis state is unsteady and distinct from the Newton state. This test checks
that the state evolves and the observations remain finite, using the full
100-cell mesh and ASDoLE's adaptive step-size controller. It deliberately
leaves adjoint evaluation to the steady smoke test; recovery from the Newton
profile is the next state-finding milestone.

```sh
ctest --test-dir build -R pipe_transient_adjoint_smoke \
  --output-on-failure --timeout 90
```

The four-hour transient recovery regression is a separate target and uses
the full 100-cell standard mesh by default. It performs one full-horizon fit
of the initial state from all four hours of outlet-pressure and inlet-flow
observations sampled every 15 seconds. The truth initial state comes from a
deterministic one-hour 102 kg/s prehistory; the optimizer starts from the
nominal 100 kg/s Newton steady profile. The adaptive integration grid is
frozen for optimization, and observations between its nodes use
piecewise-linear state interpolation included in the discrete adjoint.
Recovered-state errors at four transient times are reported as diagnostics.
Pass `--cells 20` for a quicker coarse-grid check. The CTest timeout is one
hour. The adjoint gradient drives a limited-memory BFGS search, and the
trajectory linearization reuses cached primal stages.

```sh
cmake --build build --target pipe_four_hour_transient_state_recovery --parallel
ctest --test-dir build -R pipe_four_hour_transient_state_recovery_regression \
  --output-on-failure --timeout 3600
```

## ASDoLE functionality audit

See [docs/asdole-functionality-audit.md](docs/asdole-functionality-audit.md) for the module-by-module mapping from ASDoLE-Observability to this pipe example, including current scope and follow-on work.

## License

The project is licensed under AGPL-3.0-only. See [LICENSE](LICENSE).
