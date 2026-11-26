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
ASDoLE transient with a known outlet-flow step to CSV. The transient state
recovery example is runnable with:

```sh
cmake --build build --target pipe_transient_state_recovery --parallel
./build/pipe_transient_state_recovery
```

This synthetic inverse case observes only the transient outlet pressure and
recovers the unknown initial steady flow. The state objective gradient is
pulled back through ASDoLE's discrete trajectory adjoint; the steady-profile
flow direction comes from implicit differentiation of the cellwise momentum
balance. A matching trajectory tangent supplies the scalar Gauss–Newton
curvature. The example reports the tangent/adjoint dot defect and checks the
analytic pipe Hessian action against a directional difference of the Jacobian.
The transient recovery case currently supports the standard pure-methane
Peng–Robinson EOS and Colebrook friction closure, for which the second-order
actions are implemented analytically. Other EOS models need a second
pressure-density derivative contract before they can use this exact adjoint
path. The flow-state scaling is fixed by `Configuration::flow_state_scale`, so
changing the unknown initial flow does not change coordinates during inversion.

CTest runs this same recovery example:

```sh
ctest --test-dir build -R pipe_transient_state_recovery_regression \
  --output-on-failure --timeout 60
```

## License

The project is licensed under AGPL-3.0-only. See [LICENSE](LICENSE).
