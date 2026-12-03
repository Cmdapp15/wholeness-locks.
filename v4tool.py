import numpy as np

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
