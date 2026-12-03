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



# ===================== v3 (pre-registered 2026-12-03, before any v3 run) =====================
V3_CRITERIA = """v3 criteria, fixed before running:
 grid 96^3, ground state as v1/v2, real-time RK4 at dt0 (v2 showed dt0 adequate), T=50 (~8 trap periods),
 checkpoints every 10 time units.
 CONTROL : unperturbed ground state.
 KICKS   : a=0.05 and a=0.10: psi*(1+a*cos(2pi x/L)cos(2pi y/L))*exp(i*a*x*y), renormalised.
 STABLE(a): |dE_kick - dE_ctrl| < 1e-3 at T=50 AND |Lz(T)-Lz(0)|/Lz(0) < 1e-2
            AND vortex count == 6 at EVERY checkpoint (bounded, no vortex lost or created)."""
N = 24 if QUICK else 96
g = grid(N); p, conv, it = ground_state(g, tmax=4.0 if QUICK else 40.0)
X, Y = g['X'], g['Y']; L = LBOX
kmax = np.pi/g['dx']; Rmax = LBOX/2*np.sqrt(3)
T, CH = (2.0, 0.5) if QUICK else (50.0, 10.0)
res = {'N': N, 'T': T, 'criteria': V3_CRITERIA, 'runs': {}}
starts = [('control', 0.0), ('kick 5%', 0.05), ('kick 10%', 0.10)]
for name, a in starts:
    q = p if a == 0 else norm(p*(1+a*xp.cos(2*math.pi*X/L)*xp.cos(2*math.pi*Y/L))*xp.exp(1j*a*X*Y), g)
    pmax = float(npy(absv(q)**2).max())
    dt = 2.0/(0.5*3*kmax**2 + 0.5*Rmax**2 + G*pmax + OM*Rmax*kmax*np.sqrt(2))
    E0, L0 = energy_Lz(q, g); counts = [vortex_count(q, g)]; t0 = time.time()
    for k in range(int(round(T/CH))):
        q = rk4_real(q, g, dt, CH); counts.append(vortex_count(q, g))
        E1, L1 = energy_Lz(q, g)
        print(name, 't=', round((k+1)*CH, 1), 'dE=', (E1-E0)/abs(E0), 'dLz=', (L1-L0)/abs(L0), 'vortices=', counts[-1], flush=True)
    res['runs'][name] = dict(a=a, dt=dt, E0=E0, E1=E1, dE=(E1-E0)/abs(E0), Lz0=L0, Lz1=L1, dLz=(L1-L0)/abs(L0),
                             counts=counts, norm=num(xp.sum(absv(q)**2))*g['dx']**3, sec=round(time.time()-t0, 1))
c = res['runs']['control']['dE']
for name in ('kick 5%', 'kick 10%'):
    r = res['runs'][name]; r['excess'] = r['dE']-c
    r['STABLE'] = bool(abs(r['excess']) < 1e-3 and abs(r['dLz']) < 1e-2 and all(v == 6 for v in r['counts']))
    print(name, 'excess dE=', r['excess'], 'dLz=', r['dLz'], 'counts=', r['counts'], 'STABLE:', r['STABLE'], flush=True)
json.dump(res, open('field3d_v3_results.json', 'w'), indent=1); print('saved field3d_v3_results.json')
