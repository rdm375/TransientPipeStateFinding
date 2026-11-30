# Four-hour full-horizon state recovery experiment

## Keep the existing steady smoke regression

Keep `pipe_two_hour_steady_state_smoke` unchanged as the deterministic
zero-residual regression. It checks the Newton steady profile, two-hour
constant-boundary run, TLM/adjoint wiring, and immediate optimizer stopping
from the exact answer.

## Deterministic transient truth

Use the standard 100 km methane pipe and 100-cell mesh. First compute the
nominal 100 kg/s Newton steady profile. From that profile, simulate a
deterministic one-hour prehistory at 102 kg/s and take its terminal state as
the true state at analysis time `t_0`. This makes the true initial state
physically generated and distinct from the Newton profile used as the
optimizer's starting guess, without adding random perturbations or observation
noise.

From `t_0` through `t_f = t_0 + 4 h`, keep inlet pressure fixed and apply:

| Analysis interval | Outlet flow |
| --- | ---: |
| 0–1 h | 100 kg/s |
| 1–2 h | 102 kg/s |
| 2–4 h | 100 kg/s |

Generate noise-free outlet-pressure and inlet-flow records every 15 seconds.
The adaptive stepper chooses its integration steps independently. Evaluate a
record between accepted nodes by piecewise-linear interpolation of the
scaled state; include that observation map in both the TLM and discrete
adjoint. Freeze the accepted truth grid while fitting.

## One full-horizon inverse problem

Optimize one control: the full scaled initial state `x_0` at `t_0`. Initialize
the optimizer with the nominal Newton steady profile. For each iterate, run
the complete four-hour forward simulation, evaluate the residuals at all fixed
observation times, apply the discrete adjoint backward to get the objective
gradient, then update `x_0` with limited-memory BFGS and a safeguarded line
search. Do not solve separate inverse problems at the four reporting anchors.
After convergence, propagate the recovered `x_0` once and compare its state
with truth at 4500, 6300, 8100, and 10800 seconds.

Use a sampled-data least-squares objective with measurement-precision
weighting:

```text
J(x_0) = 1/2 sum_k [ (p_out_model(t_k) - p_out_obs(t_k))^2 / sigma_p^2
                   + (m_in_model(t_k) - m_in_obs(t_k))^2 / sigma_m^2 ]
```

The current `sigma_p = 1000 Pa` and `sigma_m = 1 kg/s` are explicit
weighting assumptions, not validated sensor specifications. Do not apply
additional time-quadrature weights to these sampled records. The Newton state
is the starting guess; it is not a prior penalty unless one is deliberately
added as a separate modeling assumption.

## Sensitivity and recovery diagnostics

Report the initial and final objective and gradient norm, optimizer status,
iteration/evaluation counts, initial Newton-guess error against the generated
truth, recovered `x_0` error, and state errors at the four transient anchors.
Check the adjoint dot identity and compare the adjoint directional gradient
with a finite-difference objective derivative. If the fit converges, use the
TLM/costate tooling to assess observability and conditioning; state error alone
or objective reduction does not establish that the whole pipe state is
recoverable.

To validate pressure versus flow influence, keep sensor accuracy and model
sensitivity separate. Sensor covariance sets the least-squares weights. The
TLM measures output sensitivity to the initial state, and adjoints can
measure how a one-standard-deviation observation perturbation changes the
recovered state or a selected engineering quantity. Use scaled,
uncertainty-weighted sensitivities for comparisons across pressure and flow
units.

## Regression behavior

`pipe_four_hour_transient_state_recovery_regression` runs the single full
100-cell fit and allows up to one hour in CTest. It fails if the optimizer
exhausts its iteration limit, the line search fails, the fit does not reduce
the objective, or derivative checks fail. `--cells 20` is available for a
quicker coarse-grid development run. Full weighted sensitivity rank and
conditioning remain a follow-on report after successful convergence.
