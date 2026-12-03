# Pre-registration v2 — Wholeness & Separation, decisive step
Locked: 2026-12-03 (Asia/Jerusalem), BEFORE any holdout data. Supersedes PREREG_v1 H1 (v1 used a0 ∝ H with a
LCDM background, which this derivation shows is not derivable from the model). Any change => v3, restart.

## Minimal closed model (from the two principles only)
- Field: psi = (phi/sqrt2) e^{i theta}; L = 1/2 |d psi|^2 - U(phi) on an FRW background with scale factor a, 1+z = 1/a.
- Separation axis: s = ln(u), u = phi^2/v^2 (s = 0 is the base).
- Principle A (attraction to the base): U has its minimum at a nonzero density v^2.
  Minimal form: U = (lam/4)(phi^2 - v^2)^2.
- Principle B (angular momentum from symmetry breaking): global U(1) is spontaneously broken. This gives a
  conserved charge Q = a^3 phi^2 thetadot and quantized circulation (vortex lines).

## Derived (necessary consequences)
1. Charge conservation a^3 phi^2 thetadot = const (Noether).
2. Quantized vortex lines carry the angular momentum (verified numerically v1-v4: convergent, lines persist, drift but do not exit at 5%).
3. In the adiabatic regime thetadot^2 = lam(phi^2 - v^2), so u*sqrt(u-1) ∝ (1+z)^3.
4. For ANY U = lam*phi^n: thetadot ∝ (1+z)^{3(n-2)/(n+2)}. A self-dominated condensate can never give thetadot ∝ H.

## NOT derived (assumptions / free parameters)
- A0: a0 ∝ thetadot (the link between the field and galaxy dynamics). No equation couples psi to baryons.
- The coupling of psi to rulers and clocks. Hence the expansion history CANNOT be derived; "inside expansion =
  outside contraction" has no equation yet.
- kappa = a0/(cH0) = A*sqrt(lam(u0-1))*v/H0 with unknown coupling A. kappa = 1/2pi is NOT derived.
- u0 (today's state) is free, but the prediction below holds for ALL u0.
- The adiabatic regime (thetadot >> H) is assumed.

## Locked prediction (one test)
R(z) = a0(z)/a0(0) satisfies (1+z) <= R <= (1+z)^3 for every u0 (derive_v2.py).
At z = 2: 3 <= R <= 27. Competitors: MOND R = 1. LCDM has no universal a0.

## Holdout data and locked method
- Data: rotation curves at 1.5 <= z <= 2.5 published AFTER 2026-12-03 (JWST/ALMA/ERIS IFU). >= 10 galaxies.
- Already-seen data, excluded and labelled survey only: SPARC, MUSE-DARK 2026, Genzel et al. 2017/2020 via Milgrom 2017.
- Cuts: inclination > 30 deg; v/sigma > 3; asymmetric-drift correction from the measured sigma; spatially resolved
  (beam smearing modelled); >= 3 points per galaxy with g_bar < 1e-9 m/s^2.
- Baryons: stellar M/L from SED with a 0.2 dex prior (marginalized); gas from CO/dust with a factor-2 prior (marginalized).
- Fit: nu(y) = 1/(1-exp(-sqrt(y))), one global a0(z), per-galaxy nuisance parameters. a0(0) = 1.13e-10 m/s^2
  (SPARC survey, frozen) with a 0.1 dex systematic. Report R with 68% and 95% intervals.
- Validity gate: RAR scatter at z <= 0.25 dex. Otherwise the result is INCONCLUSIVE (no universal a0 => LCDM-like).

## Decision table
| Outcome (95% interval of R at z~2) | Meaning | Required action |
|---|---|---|
| inside [3, 27] and excludes 1 | supported; MOND (const a0) excluded | lock the next test (z~1 vs z~3 consistency) |
| consistent with 1, upper limit < 3 | minimal model REFUTED (A0 or U) | stop; no re-tuning of U or A0 in this version |
| 1 < R < 3 (excludes 1 and 3) | refuted as locked; a softer U is not allowed post hoc | record failure; any new U = v3 + new holdout |
| R > 27 | refuted | record failure |
| scatter > 0.25 dex or too few low-acceleration points | INCONCLUSIVE | wait for data; no conclusion |

## Bias controls
Baryonic mass errors (M/L, gas), pressure support, beam smearing, inclination, selection toward high-acceleration
galaxies, and feedback (only relevant to LCDM's lack of a universal a0) are handled by the cuts and marginalization
above. Known risk: z~2 disks are baryon-dominated (Genzel 2017). In a large-a0 world that is a strain, and the model
may already be in trouble. It is to be checked as SURVEY only, AFTER this lock.
