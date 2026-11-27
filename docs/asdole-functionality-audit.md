# ASDoLE functionality audit for transient pipe state finding

## Current two-hour smoke test

The test obtains a steady pipe profile from the Newton-based initializer and
the pipe model's steady correction, then integrates it for 7200 seconds with
constant boundary inputs. It uses the same state as the optimizer start and
generates observations from that same trajectory. Therefore the residual and
objective gradient should be zero, and the optimizer should stop before any
state update. This is an intentional zero-residual smoke test, not a state
recovery demonstration.

The recorded outputs are outlet pressure and inlet mass flow. Inlet pressure
and outlet mass flow are prescribed boundary inputs in this model and do not
provide independent information about the initial state. Synthetic records
are noise-free; the pressure and flow scales only set the residual units.

## ASDoLE functionality exercised

| ASDoLE capability | Use in the smoke test |
| --- | --- |
| Matrix-free theta stepper | Integrates the steady state over the accepted adaptive two-hour grid. |
| Matrix-free trajectory linearization | Differentiates the same accepted discrete steps used for the forward trajectory. |
| Discrete TLM and adjoint | Forms the observation sensitivity actions and checks their dot-product identity. |
| Matrix-free observation sensitivity | Combines pressure and inlet-flow observations without assembling a trajectory Jacobian. |
| Objective gradient | Pulls the weighted residual back to the initial state; at the exact truth start it should be zero. |
| Damped Gauss–Newton | Invoked at the exact truth state and verified to converge at iteration zero without a state update. |

The smoke test defaults to the full standard 100-cell mesh (200 state
coordinates) and accepts `--cells N` for smaller quick checks. It uses
ASDoLE's `StepSizeController` with the matrix-free ASDoLE stepper. The
controller accepts or rejects each trial using its step-doubling error
estimate; the test records the accepted times and supplies that same grid to
the trajectory TLM and adjoint. The maximum step is 60 seconds.

## Available for later recovery work

| ASDoLE capability | Follow-on use |
| --- | --- |
| `inverse.hpp` damped Gauss–Newton updates | Exercise nontrivial updates after adding controlled noise to observations while retaining the deterministic truth state as the initial guess. |
| `analysis.hpp` and `observations.hpp` | Compute full sensitivity rank and singular values to determine whether end observations identify the initial state. |
| `adaptive.hpp` | Choose and accept time steps from the step-doubling error estimate, capped at 60 seconds. |
| `covariance.hpp` | Add prior and measurement uncertainty and quantify posterior state uncertainty. |
| `contraction.hpp` and `regional_contraction.hpp` | Interpret transient amplification and damping of initial-state errors. |
| `interval_dual.hpp` | Bound sensitivities and uncertainty for supported models. |

The next recovery experiment should keep the initial guess deterministic and
exact while adding controlled noise to observation data, then report the
sensitivity rank/conditioning. That separates observation-noise robustness
from initial-guess sensitivity.

The exact second-order pipe derivative path remains limited to the standard
pure-methane Peng–Robinson EOS and Colebrook friction closure.
