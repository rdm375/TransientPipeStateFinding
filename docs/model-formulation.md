# Isothermal real-gas pipe model

## Grid and state

Use \(N\) pipe cells over length \(L\), with \(\Delta x=L/N\). Pressure nodes
are \(i=0,\ldots,N\); face flow \(m_j\) is located halfway between pressure
nodes \(j\) and \(j+1\). The inlet pressure \(p_0\) is prescribed. Dynamic
unknowns are the stored masses \(M_i\) for nodes \(i=1,\ldots,N\) and the
face flows \(m_j\), for a total of \(2N\) scalar states.

Control-volume weights are \(w_i=1\) for \(1\le i<N\) and \(w_N=1/2\).
Thus

\[
M_i=A\,w_i\,\Delta x\,\rho(p_i,T),\qquad A=\frac{\pi D^2}{4}.
\]

The inlet half-cell has fixed \(p_0,T\), so its stored mass is constant and is
not a dynamic variable. The outlet half-cell storage is retained. Pressure is
recovered from \(M_i/(A w_i\Delta x)\) with ThermoGPU's `evaluate_Trho`.

For Krylov solves, the physical state is similarity-scaled by reference
control-volume mass at inlet density and by a configured reference flow. The
transformed RHS and Jacobian preserve the same physical map while avoiding
mixing large mass coordinates with much smaller flow coordinates.
The flow scale is an explicit configuration value and remains fixed while an
initial-flow estimate changes; otherwise the scaled coordinates themselves
would vary with the parameter being estimated.

## Mass balance

For an interior pressure node and the outlet half-cell, respectively,

\[
\dot M_i=m_{i-1}-m_i,\quad 1\le i<N,
\qquad
\dot M_N=m_{N-1}-m_{\mathrm{out}}(t).
\]

Summing the equations gives

\[
\frac{d}{dt}\sum_{i=1}^{N}M_i=m_0-m_{\mathrm{out}}(t),
\]

so internal face flows cancel exactly. The inlet boundary flow is (m_0),
consistent with the fixed-pressure inlet half-cell having no mass accumulation.

## Low-Mach momentum balance

This first slice retains the same reduced momentum model as the initializer;
it omits convective momentum flux. At face \(j\), use midpoint pressure
\(p_{f,j}=(p_j+p_{j+1})/2\) and evaluate the EOS at ((T,p_{f,j})) to get
\(\rho_{f,j}\). The semidiscrete equation is

\[
\dot m_j=-\frac{A}{\Delta x}(p_{j+1}-p_j)
-A\rho_{f,j}g\frac{z_{j+1}-z_j}{\Delta x}
-\frac{f_j}{2D A\rho_{f,j}}m_j|m_j|.
\]

The Reynolds number is

\[
\mathrm{Re}_j=\frac{|m_j|D}{A\mu},
\]

and relative roughness is \(\epsilon/D\). The library's all-regime Colebrook
correlation uses \(64/\mathrm{Re}\) in laminar flow and Clamond's solution of
Colebrook–White in turbulent flow, with its documented smooth transition.
At \(m=0\), evaluate the continuous laminar limit of the drag directly.

## Peng–Robinson storage derivative

If pressure were the dynamic storage coordinate, the exact isothermal mass
equation would contain

\[
A w_i\Delta x\left(\frac{\partial\rho}{\partial p}\right)_T\dot p_i
=m_{i-1}-m_i.
\]

For Peng–Robinson, this derivative is pressure- and temperature-dependent;
it is not \(1/(Z R_s T)\) when \(Z\) varies with pressure. The implementation
stores (M_i) instead, so this storage law is enforced by construction. The
analytic Jacobian action converts a mass perturbation to pressure using

\[
\frac{\partial p_i}{\partial M_i}
=\frac{1}{A w_i\Delta x\,(\partial\rho/\partial p)_T},
\]

with ThermoGPU's isothermal derivative. Face-density derivatives use the same
EOS derivative at the face pressure. This supplies ASDoLE's (Jv) without
finite-differencing the EOS or freezing compressibility.

The discrete ASDoLE adjoint also differentiates the state-dependent Jacobian
in the step map. The standard Peng–Robinson methane case therefore evaluates
the second isothermal density derivative from the implicit PR pressure-volume
relation, and combines it with the analytic second derivative of the
Colebrook friction closure. These actions provide the Jacobian transpose,
directional Jacobian derivative, and Hessian bilinear pullback without forming
a dense Hessian. Other EOS models must provide the corresponding second
pressure-density derivative before using this adjoint implementation.
The Colebrook second derivative is not defined exactly at the correlation's
2000 and 2300 Reynolds-number blend boundaries; the current exact adjoint
rejects those states rather than silently selecting a one-sided Hessian.

## Time-dependent boundaries and integration

The RHS accepts the outlet flow for the current interval. Represent a known
piecewise-constant event history by splitting the integration at event times
and updating that boundary value between segments. Every segment then uses the
same autonomous RHS and Jacobian action.

ASDoLE must integrate this conserved-coordinate RHS. Pressure observations are
obtained by decoding \(M_i\to\rho_i\to p_i\); their TLM uses the same
\(\partial p/\partial M\) relation. The estimator should differentiate the
actual ASDoLE step map, not a separate continuous approximation.

## Model limits for the first case

- Isothermal, single-phase methane; no heat transfer or composition change.
- Single straight pipe; flat elevation initially, with node elevation supported.
- Low-Mach momentum equation without convective momentum flux.
- Prescribed inlet pressure and outlet-flow history.
- Real-gas density from Peng–Robinson; fixed viscosity supplied by the case.
- No claim of equivalence to a production simulator until its boundary,
  momentum, EOS, and friction discretizations are compared directly.
