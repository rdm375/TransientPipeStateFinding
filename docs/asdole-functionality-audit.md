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
| Matrix-free theta stepper | Integrates the steady state over a fixed nonuniform two-hour grid. |
| Matrix-free trajectory linearization | Differentiates the same discrete map used for the forward trajectory. |
| Discrete TLM and adjoint | Forms the observation sensitivity actions and checks their dot-product identity. |
| Matrix-free observation sensitivity | Combines pressure and inlet-flow observations without assembling a trajectory Jacobian. |
| Objective gradient | Pulls the weighted residual back to the initial state; at the exact truth start it should be zero. |
| Damped Gauss–Newton | Invoked at the exact truth state and verified to converge at iteration zero without a state update. |

The regression defaults to 20 cells for runtime and accepts `--cells 100` for
the standard mesh. The default smoke case has 40 state coordinates; the
100-cell version has 200.

## Available for later recovery work

| ASDoLE capability | Follow-on use |
| --- | --- |
| `inverse.hpp` damped Gauss–Newton updates | Exercise nontrivial updates after introducing a deliberately different initial guess. The current smoke case verifies only zero-step termination. |
| `analysis.hpp` and `observations.hpp` | Compute full sensitivity rank and singular values to determine whether end observations identify the initial state. |
| `adaptive.hpp` | Refine the integration mesh around fast initial transients while keeping observation times aligned. |
| `covariance.hpp` | Add prior and measurement uncertainty and quantify posterior state uncertainty. |
| `contraction.hpp` and `regional_contraction.hpp` | Interpret transient amplification and damping of initial-state errors. |
| `interval_dual.hpp` | Bound sensitivities and uncertainty for supported models. |

The next recovery experiment should perturb the initial state
deterministically, keep the truth state only for generating observations and
computing errors, and report the sensitivity rank/conditioning. This avoids
random seeds and keeps the smoke test separate from the harder inverse
problem.

The exact second-order pipe derivative path remains limited to the standard
pure-methane Peng–Robinson EOS and Colebrook friction closure.
