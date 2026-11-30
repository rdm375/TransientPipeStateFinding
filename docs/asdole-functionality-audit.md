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

## Deterministic transient forward smoke

`pipe_transient_forward_smoke` keeps the same 100-cell pipe and adaptive
stepper but creates a nonsteady analysis initial state. It starts at the
corrected 100 kg/s Newton profile, simulates a 300-second prehistory at
102 kg/s, then analyzes the 600-second relaxation after returning the outlet
flow to 100 kg/s. The test requires a visibly changing trajectory and finite
outlet pressure/inlet flow observations. It is a forward-model regression,
not yet a transient-state recovery or adjoint test. The next state-finding
milestone will use the Newton profile as the initial guess and the generated
transient observations as data.

## First transient state-recovery experiment

`pipe_short_transient_state_recovery` makes that next step on a bounded
600-second window. The truth initial state comes from a 300-second, 102 kg/s
prehistory; the optimizer begins from the 100 kg/s Newton profile. The
100-cell analysis trajectory uses a fixed 100 kg/s outlet-flow boundary and
synthetic outlet-pressure/inlet-flow observations every three seconds. A
single adjoint-gradient update is attempted. The result reports observation
objective reduction, gradient checks, and initial/interior state errors.
This short experiment evaluates the first update; it does not claim unique or
complete recovery of the 200-coordinate initial state.

## Direct SVD, numerical rank, and unresolved-error dynamics

The short transient fit now forms the whitened observation Jacobian directly.
For initial scaled-state perturbations `dx0`, the discrete trajectory TLM maps
`dx0` to the sampled outlet-pressure and inlet-flow perturbations. Each sample
row is multiplied by the square root of its quadrature weight and divided by
its observation scale, producing

`A = W^(1/2) J`, with `H = A^T A`.

A one-sided Jacobi SVD orthogonalizes the columns of `A` directly instead of
forming `H`. This avoids squaring the condition number. The example computes
all state-dimension singular triplets (200 on the standard mesh) and writes
the complete spectrum, weakest first, to
`results/short-transient-singular-spectrum.csv` by default. Pass
`--spectrum-csv PATH` to select another path.

For every triplet `(sigma, u, v)`, the output checks both equations:

- left residual: `rL = A v - sigma u`
- right residual: `rR = A^T u - sigma v`

`relative_triplet_residual = max(norm(rL), norm(rR)) / sigma` measures
accuracy relative to that singular value. It becomes very large when `sigma`
is near zero, even if the triplet is backward accurate at the scale of the
whole matrix. The sidecar also reports
`backward_triplet_error = max(norm(rL), norm(rR)) / sigma_max` so those two
cases are visible separately.

The estimated numerical-rank threshold is

`tau = max(max(m,n) * machine_epsilon, 2 * max_j(backward_triplet_error_j))`.

A mode is marked unresolved when `sigma_j / sigma_max <= tau`. This is an
explicit, conservative diagnostic threshold based on the measured triplet
backward errors and the dimension-scaled roundoff floor; it is not a physical
observability cutoff. Inspect the full spectrum near `tau` for a gap. If there
is no clear gap, report rank as threshold-dependent rather than as a unique
property of the data.

Let `e0` be the difference between the recovered initial state and the truth
state. The code projects it onto the complete unresolved right-singular
subspace, `e_unres = sum_j(v_j^T e0) v_j` over unresolved modes. The summary
row reports `norm(e_unres)/norm(e0)` and the sidecar reports each mode's
individual absolute projection fraction. This aggregate projection is more
meaningful than interpreting individual vectors in a tightly clustered
near-null spectrum, where their basis can rotate without changing the
subspace.

The TLM then propagates `e_unres` along the recovered trajectory. At each
anchor time it reports the gain

`g(t) = norm(Phi(t,0) e_unres) / norm(e_unres)`.

A gain below one indicates contraction of this component over that interval;
a gain above one indicates amplification. This is local linearized error
dynamics. It is distinct from observability: the SVD asks which initial-state
directions affect the observations, while the TLM gain asks how a chosen state
error component evolves. The subspace projection and its TLM gain should be
read together.

### Preliminary result from the three-mode report

The first three singular values were about `1.5e-16`, with ratios to the
largest around `8e-21`. Their relative triplet residuals were millions, while
their backward errors were around `1e-14`. These values are below the
resolution suggested by the matrix-scale residual: they are numerical
null-space candidates, not individually resolved weak modes. The remaining
state error projected only `0.00205` onto those three vectors. That is about
0.205% of its norm, so those three candidates do not explain most of the
remaining error. The full spectrum and full unresolved-subspace projection
are needed to determine whether a larger nullspace does.

That run also reported `max_iterations` after one accepted update, so it does
not characterize a converged least-squares solution. The singular analysis is
local to the final trajectory of that one-update fit.

## Further analysis to add

| ASDoLE capability | Follow-on use |
| --- | --- |
| `covariance.hpp` | Add prior and measurement uncertainty and quantify posterior state uncertainty. |
| `contraction.hpp` and `regional_contraction.hpp` | Compare local transient amplification/damping with the TLM gains for the unresolved subspace. |
| `interval_dual.hpp` | Bound sensitivities and uncertainty for supported models. |

The next recovery extension should add controlled noise to observation data
while keeping the same deterministic Newton initial guess. Compare the fitted
state uncertainty with the deterministic full-spectrum and unresolved-error
baseline.

The exact second-order pipe derivative path remains limited to the standard
pure-methane Peng–Robinson EOS and Colebrook friction closure.

## Four-hour full-horizon transient state recovery

The regression now estimates one full initial state over the complete four-hour
observation window. The truth state at `t_0` is generated by a deterministic
one-hour 102 kg/s prehistory from the nominal Newton profile; the optimizer
starts from that nominal 100 kg/s profile. No random initial-state perturbation
or observation noise is added.

The analysis boundary schedule is 100 kg/s for hour one, 102 kg/s for hour
two, then 100 kg/s through hour four. Outlet pressure and inlet flow are
sampled every 15 seconds independently of ASDoLE's adaptive integration
steps. Samples between accepted trajectory nodes use piecewise-linear state
interpolation, whose derivative is included in the TLM and adjoint.

One limited-memory BFGS fit updates `x_0` from the full observation history.
The recovered trajectory is compared with truth at 4500, 6300, 8100, and
10800 seconds. The test reports fit status, objectives, gradient norms,
evaluation counts, initial and anchor state errors, an adjoint dot defect, and
a directional finite-difference gradient check. State error is diagnostic;
full weighted sensitivity rank and conditioning are follow-on analyses.

The currently configured scales, 1000 Pa for pressure and 1 kg/s for flow,
are measurement-weighting assumptions rather than verified sensor
uncertainties. Pressure measurement accuracy determines covariance weights;
TLM and adjoint sensitivities characterize observability and the effect of
measurement errors on the recovered state. These should be analyzed
separately.
