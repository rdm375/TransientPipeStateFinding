# Numerical methods for transient state finding

This note connects the pipe equations to the time integrator, sensitivity
calculation, and initial-state optimizer used by the examples. The full
semidiscrete equations and boundary conventions are in
[model-formulation.md](model-formulation.md). The
[ASDoLE functionality audit](asdole-functionality-audit.md) records the
scope and results of the current experiments.

## 1. Semidiscrete pipe dynamics

For \(N\) cells, the model has \(2N\) dynamic coordinates:

\[
x = (M_1,\ldots,M_N,m_0,\ldots,m_{N-1}),
\]

where \(M_i\) is mass in a pressure-node control volume and \(m_j\) is
mass flow at a staggered face. Inlet pressure \(p_0\) and outlet flow
\(m_{\mathrm{out}}(t)\) are prescribed boundary data. The inlet half-cell
has no dynamic storage; the outlet half-cell does.

The EOS decodes each stored mass to density and pressure:

\[
\rho_i=M_i/V_i, \qquad p_i=p(T,\rho_i),
\]

where \(V_i=A w_i\Delta x\), including the half-volume weight at the
outlet. Continuity is therefore a direct balance of conserved mass:

\[
\dot M_i=m_{i-1}-m_i \quad (i<N), \qquad
\dot M_N=m_{N-1}-m_{\mathrm{out}}.
\]

Summing the equations cancels internal face flows and gives
\(d(\sum_i M_i)/dt=m_0-m_{\mathrm{out}}\), a useful sign and conservation
check.

Each face flow follows the reduced low-Mach momentum balance:

\[
\dot m_j =
-A\frac{p_{j+1}-p_j}{\Delta x}
-A\rho_{f,j}g\frac{z_{j+1}-z_j}{\Delta x}
-\frac{f_jm_j|m_j|}{2D A\rho_{f,j}}.
\]

Face density is evaluated at the arithmetic mean pressure. The Darcy factor
uses the all-regime Colebrook correlation: laminar friction at low Reynolds
number and Clamond's Colebrook–White solution in turbulent flow, with the
library's smooth transition. The current model is isothermal, single-phase
methane, with fixed viscosity and no convective momentum flux.

## 2. Scaling and forward integration

Mass and flow coordinates have different magnitudes. For Krylov operations
the implementation uses fixed diagonal scaling \(y=S^{-1}x\), giving
\(\dot y=S^{-1}F(Sy,u)\) and scaled Jacobian action
\(S^{-1}J(Sy,u)S\). Mass scales are based on inlet-density control-volume
masses; the configured flow scale stays fixed during an initial-state fit so
the optimizer coordinates do not change with the estimate.

Within an interval of constant outlet flow, ASDoLE advances the system with
the implicit theta method:

\[
x_{n+1}=x_n+h[(1-\theta)F(x_n,u)+\theta F(x_{n+1},u)].
\]

The recovery examples use \(\theta=0.65\). The stepper uses matrix-free
Jacobian actions and GMRES linear solves; it does not assemble a dense pipe
Jacobian. A boundary-flow event splits the integration into segments so the
boundary value is constant within each segment.

For truth generation, the adaptive controller compares one full step with
two half steps to estimate local error. It accepts or rejects the trial and
selects the next step subject to minimum and maximum step sizes. The two-hour
and four-hour examples cap the step at 60 s. Their accepted grids are
nonuniform.

## 3. Discrete tangent and adjoint

The estimator differentiates the discrete trajectory that generated the
observations. The pipe model provides analytic Jacobian-vector and
Jacobian-transpose actions, plus directional Jacobian and Hessian-bilinear
actions used by ASDoLE's discrete trajectory differentiation. These use
Peng–Robinson isothermal density derivatives and analytic Colebrook friction
derivatives. State-dependent thermodynamic and friction data can be cached
while primal step stages are reused.

The discrete tangent linear model (TLM) propagates an initial perturbation
\(\delta x_0\) forward to observation perturbations. The discrete adjoint
pulls observation residuals backward to a gradient with respect to \(x_0\).
The pair is checked with

\[
\langle J_{obs}v,w\rangle=\langle v,J_{obs}^{T}w\rangle.
\]

A separate directional finite-difference check compares the adjoint
objective gradient with a perturbed objective value.

For the four-hour fit, an adaptive grid is generated from the truth run and
then frozen while candidate initial states are evaluated. This avoids
differentiating changes in accept/reject decisions. Observations between
integration nodes use piecewise-linear state interpolation, and that
interpolation is included in the TLM and adjoint. The frozen grid is a
derivative/optimization choice; the time steps remain nonuniform.

## 4. Objective and initial-state optimization

The recovery examples minimize weighted least squares over the initial
conserved state. The four-hour objective uses outlet pressure and inlet flow:

\[
\Phi(x_0)=\frac12\sum_k w_k
\left[
\left(\frac{p_{out,k}(x_0)-p_{out,k}^{obs}}{1000\,\mathrm{Pa}}\right)^2+
\left(\frac{m_{in,k}(x_0)-m_{in,k}^{obs}}{1\,\mathrm{kg/s}}\right)^2
\right].
\]

These scales define residual units and relative weights; they are assumptions
until tied to instrument uncertainty. Inlet pressure and outlet flow are
prescribed inputs, so treating them as independent observations would count
boundary data twice. The adjoint supplies the gradient. The four-hour
example uses limited-memory BFGS with a backtracking line search.

The synthetic four-hour truth starts from a one-hour higher-flow prehistory,
while the optimizer starts from the nominal Newton steady profile. This is a
perturbed-state experiment. The two-hour steady smoke test instead starts
from the exact generating state and checks the zero-residual, zero-gradient
path; it does not demonstrate recovery from a perturbed state.

## 5. Observability and regularization

A good fit does not imply that every initial coordinate is uniquely
determined. The short-window analysis forms the whitened observation
sensitivity \(A=W^{1/2}J_{obs}\) and computes its spectrum directly with
one-sided Jacobi SVD. It avoids forming \(J_{obs}^TJ_{obs}\), which would
square the condition number. Weak or unresolved right-singular directions
are initial mass/flow combinations with little distinguishable effect on
the available endpoint data.

Window adequacy adds a stated prior covariance and reports posterior
uncertainty under those assumptions. The generalized Tikhonov experiment
penalizes selected weak directions toward the Newton background. These answer
different questions: SVD diagnoses sensitivity, covariance quantifies
uncertainty under a prior/noise model, and regularization expresses a
preference for a background. A penalty cannot create measurement information
and can bias the estimate if the background is wrong. See the audit for
thresholds, options, and detailed interpretation.

## 6. Checks, limits, and implementation map

The examples check the encoded steady state against the complete scaled RHS,
the discrete TLM/adjoint dot identity, and the objective gradient against a
directional finite difference. Recovery examples report objective reduction
and state errors at selected times; truth-state errors are available only
because these are synthetic experiments. Singular-triplet residuals help
distinguish resolved weak sensitivities from values below numerical
resolution.

The exact second-order derivative path currently supports pure-methane
Peng–Robinson and Colebrook. It rejects states at the 2000 and 2300 Reynolds
number blend boundaries, where the implemented second derivative is
undefined. Other EOS models need a corresponding second pressure-density
derivative contract. The model remains isothermal and single-phase; thermal
states require energy balances and a matching thermodynamic derivative model.

| Concern | Main implementation |
| --- | --- |
| State encoding, EOS decode, RHS, derivative actions | include/pipe_state/model.hpp; src/model.cpp |
| Fixed-step segmented integration | include/pipe_state/simulator.hpp; src/simulator.cpp |
| Steady pressure-profile correction | src/steady_state.cpp |
| Four-hour frozen-grid fit and L-BFGS | examples/pipe_four_hour_transient_state_recovery.cpp |
| Short-window SVD and regularization | examples/pipe_short_transient_state_recovery.cpp |
| Equations and grid/boundaries | model-formulation.md |
| Experiments and current scope | asdole-functionality-audit.md |
