"""PREREG_v3 run: does the minimal model U=(lam/4)(phi^2-v^2)^2 give an expansion history?
Units: tau=H0 t, phi in sqrt(3)M_p, energy in rho_crit0. Independent variable N=ln a."""
import numpy as np, json, sys, time
from scipy.integrate import solve_ivp

Ob, Orad, Om_L = 0.0493, 9.1e-5, 0.315
Opsi0 = 1 - Ob - Orad
ZL = np.array([0.3, 0.51, 0.71, 0.93, 1.32, 1.49, 2.33]); ZE = 1100.0
NI = np.log(1e-4)
def E_lcdm(z): return np.sqrt(Orad*(1+z)**4 + Om_L*(1+z)**3 + (1-Om_L-Orad))
NEVAL = np.sort(np.concatenate([-np.log1p(ZL), [-np.log1p(ZE)], [0.0]]))

def run(mu, v, frot, phi_i, rtol=1e-8):
    lam = mu**2/(2*v**2)
    U = lambda p: lam/4*(p*p-v*v)**2
    ai = np.exp(NI)
    Ui = U(phi_i)
    th_i = np.sqrt(2*frot*Ui/((1-frot)*phi_i**2)) if frot > 0 else 0.0
    q = ai**3*phi_i**2*th_i
    def rho(N, p, pi):
        a = np.exp(N); thd = q/(a**3*p*p) if q else 0.0
        return 0.5*pi*pi + 0.5*p*p*thd*thd + U(p), thd
    def f(N, y):
        p, pi = y; a = np.exp(N)
        r, thd = rho(N, p, pi)
        E = np.sqrt(Orad/a**4 + Ob/a**3 + r)
        return [pi/E, (-3*E*pi + p*thd*thd - lam*p*(p*p-v*v))/E]
    s = solve_ivp(f, (NI, 0.0), [phi_i, 0.0], method='DOP853', rtol=rtol, atol=1e-12,
                  t_eval=NEVAL, max_step=0.05)
    if not s.success or s.y.shape[1] != len(NEVAL): return None
    out = {}
    for N, p, pi in zip(s.t, s.y[0], s.y[1]):
        a = np.exp(N); r, _ = rho(N, p, pi)
        out[round(float(N), 6)] = (np.sqrt(Orad/a**4 + Ob/a**3 + r), r)
    return out

def score(out):
    E1, r1 = out[0.0]
    late = max(abs(out[round(float(-np.log1p(z)), 6)][0]/E_lcdm(z) - 1) for z in ZL)
    early = abs(out[round(float(-np.log1p(ZE)), 6)][0]/E_lcdm(ZE) - 1)
    return late, early, r1

def shoot(mu, v, frot):
    """find phi_i with rho_psi(a=1)=Opsi0; return list of roots' scores"""
    grid = v*np.logspace(-3, 3, 37)
    vals = []
    for g in grid:
        o = run(mu, v, frot, g)
        vals.append(np.nan if o is None else o[0.0][1] - Opsi0)
    roots = []
    for k in range(len(grid)-1):
        f1, f2 = vals[k], vals[k+1]
        if np.isfinite(f1) and np.isfinite(f2) and f1*f2 < 0:
            lo, hi, flo = grid[k], grid[k+1], f1
            for _ in range(40):
                mid = np.sqrt(lo*hi); o = run(mu, v, frot, mid)
                if o is None: break
                fm = o[0.0][1] - Opsi0
                if fm*flo < 0: hi = mid
                else: lo, flo = mid, fm
            o = run(mu, v, frot, np.sqrt(lo*hi))
            if o is not None:
                late, early, r1 = score(o)
                roots.append(dict(phi_i=float(np.sqrt(lo*hi)), late=float(late), early=float(early),
                                  closure=float(r1-Opsi0)))
    return roots, [float(x) for x in vals]

if __name__ == '__main__':
    res = {}
    # ---- controls ----
    # C1: LCDM pipeline: E from (Lambda + CDM) must match E_lcdm
    o = {round(float(N), 6): (np.sqrt(Orad*np.exp(-4*N)+Om_L*np.exp(-3*N)+(1-Om_L-Orad)), 0) for N in NEVAL}
    l, e, _ = score(o); res['C1'] = dict(late=l, early=e, ok=bool(l <= .03 and e <= .10))
    # C2: mu=300 small radial oscillation about v behaves like matter (w avg ~ 0)
    mu, v = 300.0, 0.1; lam = mu**2/(2*v**2)
    def f2(t, y):  # field alone in fixed matter background a ~ t^(2/3) (H = 2/(3t))
        p, pi = y; H = 2/(3*t)
        return [pi, -3*H*pi - lam*p*(p*p-v*v)]
    s = solve_ivp(f2, (1.0, 3.0), [v*1.01, 0.0], method='DOP853', rtol=1e-10, atol=1e-14, max_step=1e-3)
    p, pi = s.y; Uv = lam/4*(p*p-v*v)**2
    w = np.trapezoid(0.5*pi*pi-Uv, s.t)/np.trapezoid(0.5*pi*pi+Uv, s.t)
    res['C2'] = dict(w_avg=float(w), ok=bool(abs(w) <= 0.05))
    print('controls', res['C1'], res['C2'], flush=True)
    # ---- scan ----
    scan = []; t0 = time.time()
    for mu in [0.01, 0.1, 0.3, 1, 3, 10, 30, 100, 1000]:
        for v in [0.01, 0.1, 0.3, 1, 3]:
            for frot in [0.0, 0.5, 0.9]:
                roots, _ = shoot(mu, v, frot)
                best = min(roots, key=lambda r: max(r['late']/.03, r['early']/.10)) if roots else None
                scan.append(dict(mu=mu, v=v, frot=frot, n_roots=len(roots), best=best,
                                 passed=bool(best and best['late'] <= .03 and best['early'] <= .10)))
                print(mu, v, frot, len(roots), best and (round(best['late'], 3), round(best['early'], 3)),
                      f'{time.time()-t0:.0f}s', flush=True)
    res['scan'] = scan
    # C3: convergence on the best root of first point that has a root
    for sres in scan:
        if sres['best']:
            b = sres['best']
            o8 = run(sres['mu'], sres['v'], sres['frot'], b['phi_i'], 1e-8)
            o10 = run(sres['mu'], sres['v'], sres['frot'], b['phi_i'], 1e-10)
            d = abs(score(o8)[0]-score(o10)[0])
            res['C3'] = dict(point=[sres['mu'], sres['v'], sres['frot']], dlate=float(d), ok=bool(d < 1e-3)); break
    res['n_points'] = len(scan); res['n_with_roots'] = sum(s['n_roots'] > 0 for s in scan)
    res['n_passed'] = sum(s['passed'] for s in scan)
    json.dump(res, open('cosmo_v3_results.json', 'w'), indent=1)
    print('SUMMARY', res.get('C3'), res['n_points'], res['n_with_roots'], res['n_passed'])
