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
synthetic outlet-pressure/inlet-flow observations every three seconds. The
adjoint-gradient optimizer permits up to 100 updates by default, stopping
early when its relative gradient criterion is met or the line search fails.
Use `--max-iterations N` to change that ceiling. The result reports observation
objective reduction, gradient checks, and initial/interior state errors. It
does not claim unique or complete recovery of the 200-coordinate
initial state.

## Low-rank linearized batch Kalman smoother

The short transient executable now adds a fixed-interval smoother update at
the Newton background. It uses ten smooth modes (up to five pressure-mass and
five face-flow modes) to represent the prior covariance in scaled conserved
coordinates. The mode amplitudes use the same relative prior standard
deviation configured for the window-adequacy calculation. Only outlet
pressure and inlet flow observations are assimilated.

The discrete TLM maps each prior mode through the full nonlinear transient
trajectory, and the observation residual and mode responses are whitened by
the configured pressure and flow scales. The posterior mean is obtained from
an identity-plus-information solve in the small mode space; no dense
200-by-200 covariance or 1202-by-1202 observation covariance is formed. The
example reports prior/posterior data objectives, initial-state error against
synthetic truth, and distance from the batch-adjoint estimate.

This is a one-update linearized batch smoother for the initial state. The
executable also includes a sequential ensemble Kalman filter and an
augmented-initial-state ensemble smoother, described below. The Fourier mode
basis is a pilot prior structure, so its rank and shapes should be varied
before drawing conclusions about a physical covariance.

## Sequential ensemble Kalman filter and initial-state smoother

The same transient example also propagates a deterministic ensemble and
assimilates each observation sequentially with an ensemble transform Kalman
filter (ETKF). It uses the same ten pressure/flow prior modes and boundary-only
outlet-pressure and inlet-flow observations as the batch smoother. The
rank-10 covariance is represented by 21 symmetric ensemble members; no
dense covariance over the 200 state coordinates is formed.

The initial state is carried as an augmented ensemble variable during every
filter analysis. Each boundary observation therefore updates both the
current state estimate and the ensemble of possible initial states, yielding
a smoothed estimate of the initial condition after the final observation.
This is an initial-state ensemble smoother, not a backward RTS pass that
reconstructs a smoothed state at every time point. The log reports the initial
error after only the first observation, the final smoothed initial-state
error, its distance from the batch-adjoint result, the boundary-data
objective, and the final filtered-state error.

By default, the ensemble forecast advances once per observation interval,
splitting at known flow-pulse edges. Pass `--filter-substeps 1,2,4` to run a
forecast-grid refinement sweep for all three substep counts after one batch
optimization. This keeps the prior, ensemble, observations, and batch fit
fixed while varying only the filter forecast resolution. The synthetic truth
is generated on an adaptive grid, so the forecast has a different integration
grid from the truth and reference batch trajectory. The filter assumes
independent Gaussian measurement errors with the configured pressure and flow
scales and adds no process noise. Treat the result as a structural comparison,
not yet a calibrated uncertainty estimate.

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

## Choosing an observation-window length

The short-transient example now reports a window-adequacy profile. It asks
whether the pressure and flow records at the pipe ends, collected from t=0
through each candidate horizon, would reduce uncertainty in the internal
cell-mass and flow coordinates under a stated linear-Gaussian prior and
measurement model.

Let J_T be the weighted, noise-whitened sensitivity of all observations up
to time T with respect to the initial state. Let D be a diagonal matrix of
prior standard deviations for the initial state. The calculation forms

    C_T = (I + D^T J_T^T J_T D)^-1.

C_T is the posterior covariance in prior-standard-deviation coordinates for
the locally linear model. The CSV reports the RMS posterior standard
deviation divided by the prior standard deviation for all coordinates, for
cell-mass coordinates, and for flow coordinates. It also reports the fraction
of coordinates in each group whose posterior standard deviation falls below a
chosen fraction of its prior value.

The defaults are a 1% relative prior standard deviation around the Newton
initial state, a target posterior standard deviation of 50% of prior, and a
90% coordinate-coverage target in both groups. The first sampled horizon where
both the mass and flow coverage targets are met is reported as the minimum
adequate window under those assumptions. Checkpoints default to 60 seconds;
the final horizon is always included. These are explicit starting criteria,
not universal definitions of observability. Set them from expected
initial-state uncertainty, sensor uncertainty, and the state accuracy needed
for the application.

The noise scales currently used to whiten the observations are 1000 Pa and
1 kg/s; they remain assumptions until verified against instrumentation. The
prior is expressed relative to the Newton state in the model's scaled
conserved coordinates. Therefore the adequacy horizon is conditional on both
the measurement and prior scales. The machine-precision rank from the direct
SVD answers a different question: whether a direction is numerically
distinguishable at all. The posterior metric asks whether the available data
reduce uncertainty enough for a selected estimation target.

Candidate windows are nested prefixes of one forward trajectory. In a fixed
linearization, adding observations adds positive-semidefinite information, so
the posterior covariance cannot increase. The configured boundary-flow pulse
at 601–1201 seconds also changes the trajectory dynamics; when running beyond
600 seconds, improvements after that time reflect both a longer window and
the additional known transient excitation. The run can be extended with
--horizon-s, and the profile checkpoint interval and adequacy assumptions
can be changed on the command line:

    ./build/pipe_short_transient_state_recovery \
      --horizon-s 1800 \
      --window-step-s 60 \
      --prior-relative-sigma 0.01 \
      --target-relative-std 0.5 \
      --target-state-coverage 0.9 \
      --window-adequacy-csv results/window-adequacy-1800s.csv

The resulting window profile is local to the fitted trajectory and uses the
current observation sensitivity. The optimizer permits up to 100 updates by
default; a `max_iterations` status means the configured limit was reached and is not a
final-converged-estimator guarantee. The first reported adequate window is
the earliest tested checkpoint, not a continuous-time optimum. Inspect the
full profile before choosing a production data window.

## Sensitivity-informed generalized Tikhonov experiment

The optimizer now supports a background penalty targeted at weakly observed
initial-state combinations. Let `x_b` be the Newton steady-state profile and
let `D` contain the configured prior standard deviations. At the Newton
trajectory, the example forms the noise-whitened observation Jacobian in
prior-scaled coordinates, `A_D = W^(1/2) J D`, and computes its direct
one-sided Jacobi SVD. The right singular vectors with posterior standard
deviation ratio above the configured target are classified as weak. With the
default target ratio 0.5, this means `sigma <= sqrt(3)` because the linear
posterior ratio is `1 / sqrt(1 + sigma^2)`.

The added term is

    J_reg(x) = (lambda / 2) ||V_w^T D^-1 (x - x_b)||^2,

where `V_w` contains those weak right singular vectors. It is a generalized
Tikhonov penalty: it holds poorly observed combinations near the Newton
background while allowing the observations to move well-observed directions.
The penalty basis is computed once at the Newton trajectory and held fixed
throughout optimization. Its adjoint contribution is added to the data
gradient, the line-search objective, and the finite-difference gradient
check. The CSV reports regularization objective components and the number of
penalized modes. The default strength is `lambda=1`; set it to zero to recover
the unregularized fit.

Compare matched runs using the same horizon and data:

    ./build/pipe_short_transient_state_recovery \
      --weak-mode-regularization 0 \
      --spectrum-csv results/unregularized-spectrum.csv

    ./build/pipe_short_transient_state_recovery \
      --weak-mode-regularization 1 \
      --spectrum-csv results/weak-mode-tikhonov-spectrum.csv

The output reports state error and TLM gain at 150, 300, 450, 600, 900, 1200,
1500, and 1800 seconds. Anchors beyond a shorter requested horizon are
written as `nan`. The optimizer limit can be set with `--max-iterations N`;
the default is 100, extending the previous 16-update ceiling.

Compare `initial_data_objective`/`final_data_objective`, the regularization
objective, recovered initial-state error, and anchor-time state errors. The
total objective includes data plus regularization. A lower total objective
does not by itself mean lower error to truth: this synthetic experiment knows
the truth only for evaluation, while a real estimator does not. The penalty
expresses confidence in the Newton background; it cannot manufacture
information in an unobservable direction, and a biased background can make
the recovered truth worse. The one-sided SVD and optimization are costly on
the full mesh, but are retained here as a transparent reference experiment.

The prior-scaled covariance uses a positive-definite identity-plus-information
factorization, so unresolved observation directions remain represented as
prior uncertainty rather than being assigned zero uncertainty or inverted
through tiny singular values. This makes the window metric stable in the
presence of the numerical nullspace seen in the full-spectrum report.
Coordinate coverage is based on marginal cell-mass and flow variances; it can
hide a poorly determined correlated combination. Read it with the full
singular spectrum and unresolved-subspace diagnostics, which expose such
combinations.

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
