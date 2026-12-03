"""v1 core. 3D rotating condensate (Gross-Pitaevskii) - convergence & stability checks.
Pre-set criteria (written BEFORE running):
  CONVERGED : energy differs < 0.5% between the two finest grids AND same vortex count.
  STABLE    : after real-time evolution with 1% noise: |dE/E| < 1e-3, |dLz/Lz| < 1e-2, vortex count unchanged.
Runs on GPU with PyTorch (Colab), falls back to NumPy on CPU.
Usage in Colab:  !python field3d.py          (quick local test: python field3d.py quick)
"""
import sys, json, time, math
QUICK = len(sys.argv) > 1 and sys.argv[1] == 'quick'
try:
    import torch
    DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
    xp = torch; C = torch.complex64; R_ = torch.float32
    fftn = lambda a: torch.fft.fftn(a); ifftn = lambda a: torch.fft.ifftn(a)
    def arr(a, dt=None): return torch.as_tensor(a, device=DEV, dtype=dt)
    num = lambda t: float(t.real.item()) if torch.is_complex(t) else float(t.item())
    angle = torch.angle; absv = torch.abs; npy = lambda t: t.detach().cpu().numpy()
except ImportError:
    import numpy as np
    DEV = 'cpu(numpy)'; xp = np; C = np.complex64; R_ = np.float32
    fftn = np.fft.fftn; ifftn = np.fft.ifftn
    def arr(a, dt=None): return np.asarray(a, dtype=dt)
    num = lambda t: float(np.real(t)); angle = np.angle; absv = np.abs; npy = lambda t: t
import numpy as np

G, OM, LBOX = 1500.0, 0.6, 14.0     # interaction, rotation rate, box size (trap units)

def grid(N):
    x = np.linspace(-LBOX/2, LBOX/2, N, endpoint=False).astype(np.float32); dx = float(x[1]-x[0])
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    k = (2*np.pi*np.fft.fftfreq(N, dx)).astype(np.float32)
    KX, KY, KZ = np.meshgrid(k, k, k, indexing='ij')
    g = dict(N=N, dx=dx, X=arr(X), Y=arr(Y), Z=arr(Z), KX=arr(KX), KY=arr(KY), K2=arr(KX**2+KY**2+KZ**2),
             V=arr(0.5*(X**2+Y**2+Z**2)))
    # same physical seed for every grid: 6 vortex lines along z at fixed positions
    rng = np.random.default_rng(1); pts = rng.uniform(-2.5, 2.5, (6, 2))
    ph = sum(np.arctan2(Y-b, X-a) for a, b in pts)
    psi0 = np.exp(-(X**2+Y**2+Z**2)/12)*np.exp(1j*ph)
    g['psi0'] = arr(psi0.astype(np.complex64)); return g

def norm(p, g): return p/xp.sqrt(xp.sum(absv(p)**2)*g['dx']**3)

def parts(p, g):
    pk = fftn(p)
    lap = ifftn(-g['K2']*pk); dxp = ifftn(1j*g['KX']*pk); dyp = ifftn(1j*g['KY']*pk)
    Lzp = -1j*(g['X']*dyp - g['Y']*dxp)
    return lap, Lzp

def H(p, g):
    lap, Lzp = parts(p, g)
    return -0.5*lap + g['V']*p + G*absv(p)**2*p - OM*Lzp

def energy_Lz(p, g):
    lap, Lzp = parts(p, g); d3 = g['dx']**3; c = xp.conj(p)
    E = xp.sum(c*(-0.5*lap + g['V']*p + 0.5*G*absv(p)**2*p - OM*Lzp))*d3
    Lz = xp.sum(c*Lzp)*d3
    return num(E), num(Lz)

def vortex_count(p, g):
    """count vortex lines piercing the z=0 plane inside 80% of Thomas-Fermi radius"""
    N = g['N']; ph = npy(angle(p[:, :, N//2]))
    w = lambda a: (a+np.pi) % (2*np.pi)-np.pi
    s = (w(np.roll(ph, -1, 0)-ph)+w(np.roll(np.roll(ph, -1, 0), -1, 1)-np.roll(ph, -1, 0))
         + w(np.roll(ph, -1, 1)-np.roll(np.roll(ph, -1, 0), -1, 1))+w(ph-np.roll(ph, -1, 1)))/(2*np.pi)
    X = npy(g['X'][:, :, N//2]); Y = npy(g['Y'][:, :, N//2])
    mu_tf = 0.5*(15*G/(4*np.pi))**0.4; Rtf = np.sqrt(2*mu_tf)
    inside = (X**2+Y**2) < (0.8*Rtf)**2
    return int((np.abs(s[inside]) > 0.5).sum())

def ground_state(g, dt=0.002, tmax=40.0, tol=1e-7):
    p = norm(g['psi0'], g); Eold = 1e9; steps = int(tmax/dt)
    for i in range(steps):
        r = p - dt*(H(p, g) + 0.5*ifftn(-g['K2']*fftn(p)))
        p = norm(ifftn(fftn(r)/(1+0.5*dt*g['K2'])), g)
        if i % 200 == 199:
            E, _ = energy_Lz(p, g)
            if not math.isfinite(E): return p, False, i+1
            if abs(E-Eold) < tol*abs(E): return p, True, i+1
            Eold = E
    return p, False, steps

def rk4_real(p, g, dt, T):
    f = lambda q: -1j*H(q, g)
    for _ in range(int(T/dt)):
        k1 = f(p); k2 = f(p+0.5*dt*k1); k3 = f(p+0.5*dt*k2); k4 = f(p+dt*k3)
        p = p+dt/6*(k1+2*k2+2*k3+k4)
    return p




# ===================== v4 tool: full-cloud 3D vortex-line detector =====================
def wrapd(a): return (a+np.pi) % (2*np.pi)-np.pi
def line_detector(ph, rho, x, rel=0.05, minpts=8):
    """ph, rho: numpy 3D arrays (phase, density); x: 1D coords. Returns list of lines with
    npts, mean radius from z-axis, tilt from z-axis (deg), z-extent."""
    dx = x[1]-x[0]; n_ = len(x); k = 2*np.pi*np.fft.fftfreq(n_, dx)
    KX, KY, KZ = np.meshgrid(k, k, k, indexing='ij'); sig = 0.6
    rs = np.real(np.fft.ifftn(np.fft.fftn(rho)*np.exp(-0.5*sig**2*(KX**2+KY**2+KZ**2))))  # cloud envelope, cores smoothed away
    m = rs > rel*rs.max(); pts = []
    for ax in range(3):                       # plaquettes normal to axis ax
        a, b = [i for i in range(3) if i != ax]
        p = ph
        s = (wrapd(np.roll(p, -1, a)-p) + wrapd(np.roll(np.roll(p, -1, a), -1, b)-np.roll(p, -1, a))
             + wrapd(np.roll(p, -1, b)-np.roll(np.roll(p, -1, a), -1, b)) + wrapd(p-np.roll(p, -1, b)))/(2*np.pi)
        mm = m & np.roll(m, -1, a) & np.roll(m, -1, b) & np.roll(np.roll(m, -1, a), -1, b)
        idx = np.argwhere((np.abs(s) > 0.25) & mm)
        for i, j, k in idx:
            c = np.array([2*i, 2*j, 2*k]); c[a] += 1; c[b] += 1   # doubled-grid centre of plaquette
            pts.append(tuple(c))
    pts = list(set(pts)); n = len(pts); parent = list(range(n)); where = {p: q for q, p in enumerate(pts)}
    def f(u):
        while parent[u] != u: parent[u] = parent[parent[u]]; u = parent[u]
        return u
    off = [(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3) if (i, j, k) != (0, 0, 0)]
    for q, p in enumerate(pts):
        for o in off:
            r = where.get((p[0]+o[0], p[1]+o[1], p[2]+o[2]))
            if r is not None: parent[f(q)] = f(r)
    groups = {}
    for q in range(n): groups.setdefault(f(q), []).append(pts[q])
    lines = []
    for g in groups.values():
        if len(g) < minpts: continue
        P = np.array(g, float)/2*dx + x[0]
        cen = P.mean(0); u, sv, vt = np.linalg.svd(P-cen); d = vt[0]
        tilt = float(np.degrees(np.arccos(min(1.0, abs(d[2])))))
        near0 = np.abs(P[:, 2]) < 1.5*dx
        zc = [float(P[near0, 0].mean()), float(P[near0, 1].mean())] if near0.any() else None
        lines.append(dict(npts=len(g), d=[float(v) for v in d], zc=zc, r0=(float(np.hypot(*zc)) if zc else None), r=float(np.hypot(cen[0], cen[1])), tilt=round(tilt, 1), cx=round(float(cen[0]),2), cy=round(float(cen[1]),2), z0=round(float(P[:,2].min()),2), z1=round(float(P[:,2].max()),2),
                          zext=float(P[:, 2].max()-P[:, 2].min())))
    # merge collinear fragments of one line (known limitation: occasional 1-2 layer gaps; root cause not found)
    merged = True
    while merged:
        merged = False
        for i in range(len(lines)):
            for j in range(i+1, len(lines)):
                A, B = lines[i], lines[j]
                da = np.array(A['d']); db = np.array(B['d'])
                ang = np.degrees(np.arccos(min(1.0, abs(float(da@db)))))
                ca = np.array([A['cx'], A['cy'], (A['z0']+A['z1'])/2]); cb = np.array([B['cx'], B['cy'], (B['z0']+B['z1'])/2])
                w_ = cb-ca; off_axis = np.linalg.norm(w_-(w_@da)*da)
                no_overlap = A['z1'] < B['z0'] or B['z1'] < A['z0']
                gap = max(A['z0'], B['z0']) - min(A['z1'], B['z1'])
                if off_axis < 0.3 and ang < 10 and no_overlap and gap < 0.6:
                    w = A['npts']+B['npts']
                    lines[i] = dict(npts=w, r=(A['r']*A['npts']+B['r']*B['npts'])/w, tilt=max(A['tilt'], B['tilt']),
                                    cx=round((A['cx']*A['npts']+B['cx']*B['npts'])/w, 2), cy=round((A['cy']*A['npts']+B['cy']*B['npts'])/w, 2),
                                    z0=min(A['z0'], B['z0']), z1=max(A['z1'], B['z1']), zext=max(A['z1'], B['z1'])-min(A['z0'], B['z0']), merged=True,
                                    d=A['d'] if A['npts'] >= B['npts'] else B['d'], zc=A['zc'] or B['zc'], r0=A['r0'] if A['r0'] is not None else B['r0'])
                    del lines[j]; merged = True; break
            if merged: break
    return sorted(lines, key=lambda L: L['r'])

# ===================== v4 main, revised after independent review (pre-registered before any v4 run) =====================
V4_PLAN = """v4 (revised after independent review). Same physics/seed/dt rule/kicks as v3; T=70, checkpoints every 10;
 verdicts use t<=50 only (t=60,70 recorded to see persistence, not used for verdicts).
 STEP 0 EDGE CHECK on the real ground state: imprint one extra line at r=4.3, 4.6, 4.9 (angle far from others);
        detector must find base+1 lines. Largest passing radius = R_ok (detector trusted only inside R_ok).
 STEP 1 BASELINE: full-cloud count of ground state must be 6, and control must be 6 at every checkpoint.
        Otherwise RESULT=DETECTOR_FAIL, no interpretation.
 STEP 2 for each kick run: t* = first checkpoint (t<=50) where old z=0 count < 6. If none -> NO_DROP.
   Tilt noise floor = max tilt seen in the control (tf). 'Missing line' = a line whose z=0 crossing r0 is None
   or > 0.8*R_TF (i.e. invisible to the old counter).
   EXITED  : full count < 6 at t* AND stays < 6 at all later checkpoints <=50 AND at t*-10 the line nearest the
             edge (max r0) had r0 <= R_ok (so the detector could see it) -> real loss.
             If count < 6 but those conditions fail -> EXITED_OR_DETECTOR_LOSS.
   DRIFTED : full count == 6 at t* AND a missing line exists with r0 > 0.8*R_TF and tilt <= tf+5.
   TILTED  : full count == 6 at t* AND a missing line exists with r0 None, or tilt > tf+5.
             Precedence: DRIFTED is checked before TILTED.
   OTHER   : anything else (e.g. 7 lines).
 Reproduction of v3 counts is REPORTED, not a gate (GPU float32 non-determinism).
 Known limitation: lines that physically touch merge into one, which would lower the count (relevant to EXITED)."""
N = 24 if QUICK else 96
g = grid(N); p, conv, it = ground_state(g, tmax=4.0 if QUICK else 40.0)
X, Y, Z = g['X'], g['Y'], g['Z']; L = LBOX; xs = np.linspace(-LBOX/2, LBOX/2, N, endpoint=False)
kmax = np.pi/g['dx']; Rmax = LBOX/2*np.sqrt(3)
mu_tf = 0.5*(15*G/(4*np.pi))**0.4; Rtf = float(np.sqrt(2*mu_tf))
T, CH, TV = (3.5, 0.5, 2.5) if QUICK else (70.0, 10.0, 50.0)
def snap(q):
    qn = npy(q); return line_detector(np.angle(qn), np.abs(qn)**2, xs)
res = {'N': N, 'Rtf': Rtf, 'plan': V4_PLAN}
# STEP 0 edge check
base = snap(p); res['gs_lines'] = base
used = [np.arctan2(l['zc'][1], l['zc'][0]) for l in base if l['zc']] or [0.0]
cand = np.linspace(-np.pi, np.pi, 72, endpoint=False)
ang = float(cand[np.argmax([min(abs((c-u+np.pi) % (2*np.pi)-np.pi) for u in used) for c in cand])])
edge = {}
for R in (4.3, 4.6, 4.9):
    x0, y0 = R*math.cos(ang), R*math.sin(ang); d = xp.sqrt((X-x0)**2+(Y-y0)**2)
    q = p*d/xp.sqrt(d**2+0.0625)*xp.exp(1j*xp.atan2(Y-y0, X-x0)) if DEV != 'cpu(numpy)' else p*d/xp.sqrt(d**2+0.0625)*xp.exp(1j*xp.arctan2(Y-y0, X-x0))
    edge[R] = len(snap(q)) == len(base)+1
R_ok = max([R for R, v in edge.items() if v], default=0.0)
res['edge_check'] = {str(k): v for k, v in edge.items()}; res['R_ok'] = R_ok
print('ground-state lines:', len(base), ' edge check:', edge, ' R_ok =', R_ok, flush=True)
runs = {}
for name, a in (('control', 0.0), ('kick 5%', 0.05), ('kick 10%', 0.10)):
    q = p if a == 0 else norm(p*(1+a*xp.cos(2*math.pi*X/L)*xp.cos(2*math.pi*Y/L))*xp.exp(1j*a*X*Y), g)
    pmax = float(npy(absv(q)**2).max())
    dt = 2.0/(0.5*3*kmax**2 + 0.5*Rmax**2 + G*pmax + OM*Rmax*kmax*np.sqrt(2))
    old = [vortex_count(q, g)]; full = [snap(q)]
    for k in range(int(round(T/CH))):
        q = rk4_real(q, g, dt, CH); old.append(vortex_count(q, g)); full.append(snap(q))
        print(name, 't=', round((k+1)*CH, 1), 'old_z0=', old[-1], 'full=', len(full[-1]),
              [(round(l['r0'], 2) if l['r0'] is not None else None, l['tilt']) for l in full[-1]], flush=True)
    runs[name] = dict(old=old, full=full, counts=[len(f) for f in full])
res['runs'] = runs
nv = int(round(TV/CH))+1   # checkpoints used for verdicts (t<=TV)
ok_base = len(base) == 6 and all(c == 6 for c in runs['control']['counts'][:nv])
res['BASELINE_OK'] = bool(ok_base)
tf = max(l['tilt'] for f in runs['control']['full'][:nv] for l in f) if ok_base else None; res['tilt_floor'] = tf
exp = {'control': [6]*6, 'kick 5%': [6, 6, 6, 6, 6, 5], 'kick 10%': [6, 6, 6, 6, 5, 5]}
res['v3_reproduced'] = {k: runs[k]['old'][:nv] == v for k, v in exp.items()}
print('BASELINE_OK:', ok_base, ' tilt floor:', tf, ' v3 reproduced:', res['v3_reproduced'], flush=True)
for name in ('kick 5%', 'kick 10%'):
    r = runs[name]
    if not ok_base: r['VERDICT'] = 'DETECTOR_FAIL'
    else:
        drops = [j for j in range(nv) if r['old'][j] < 6]
        if not drops: r['VERDICT'] = 'NO_DROP'
        else:
            i = drops[0]; r['t_star'] = i*CH; F = r['full'][i]
            missing = [l for l in F if l['r0'] is None or l['r0'] > 0.8*Rtf]
            if len(F) < 6:
                prev = r['full'][i-1]; edge_r = max((l['r0'] or 0) for l in prev)
                stays = all(c < 6 for c in r['counts'][i:nv])
                r['VERDICT'] = 'EXITED' if (stays and edge_r <= R_ok) else 'EXITED_OR_DETECTOR_LOSS'
            elif len(F) == 6 and any(l['r0'] is not None and l['r0'] > 0.8*Rtf and l['tilt'] <= tf+5 for l in missing):
                r['VERDICT'] = 'DRIFTED'
            elif len(F) == 6 and any(l['r0'] is None or l['tilt'] > tf+5 for l in missing):
                r['VERDICT'] = 'TILTED'
            else: r['VERDICT'] = 'OTHER'
    r['STABLE_v4'] = bool(all(c == 6 for c in r['counts'][:nv]))
    print(name, 'VERDICT:', r['VERDICT'], ' t*:', r.get('t_star'), ' STABLE_v4:', r['STABLE_v4'],
          ' full counts:', r['counts'], ' old:', r['old'], flush=True)
json.dump(res, open('field3d_v4_results.json', 'w'), indent=1, default=str); print('saved field3d_v4_results.json')
