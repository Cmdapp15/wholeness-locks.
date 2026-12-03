"""Mock-data test of the SPARC pipeline: known truth -> same fit as real data.
Truths: MOND-like (a0 const; identical to our model at z=0), LCDM (NFW+abundance matching), no-DM."""
import glob,os,numpy as np
C=1e6/3.0857e19; G=4.30091e-6  # kpc (km/s)^2 / Msun
nu=lambda y:1/(1-np.exp(-np.sqrt(np.maximum(y,1e-12))))
gals=[]
for f in sorted(glob.glob('/home/claude/sparc_dl/ltg/*_rotmod.dat')):
    a=np.loadtxt(f,comments='#')
    if a.ndim==1 or len(a)<3: continue
    R,V,eV,Vg,Vd,Vb=a[:,:6].T; m=(R>0)&(V>0)
    gals.append((R[m],V[m],eV[m],Vg[m],Vd[m],Vb[m]))
# ---------- pipeline (same as rar.py + deep.py) ----------
def pipeline(data):
    gb,go=[],[]
    for R,V,eV,Vg,Vd,Vb in data:
        m=(eV/V<0.1); vb2=np.abs(Vg)*Vg+0.5*Vd**2+0.7*Vb**2; m&=vb2>0
        if m.sum()<3: continue
        gb+=list(vb2[m]/R[m]*C); go+=list(V[m]**2/R[m]*C)
    gb,go=np.array(gb),np.array(go)
    grid=np.linspace(0.1e-10,8e-10,791)
    s=[np.sqrt(np.mean((np.log10(go)-np.log10(gb*nu(gb/t)))**2)) for t in grid]
    i=int(np.argmin(s)); lg,lo=np.log10(gb),np.log10(go); d=lg<-11.0
    slope=np.polyfit(lg[d],lo[d],1)[0] if d.sum()>20 else np.nan
    return grid[i],s[i],slope
# ---------- LCDM halo: Moster+13 SHMR, Dutton&Maccio14 c(M) ----------
def mstar_of_mh(Mh): N,M1,b,g=0.0351,10**11.59,1.376,0.608; return Mh*2*N/((Mh/M1)**-b+(Mh/M1)**g)
lMh=np.linspace(9,15,601); lMs=np.log10(mstar_of_mh(10**lMh))
def vnfw2(R,Mh,c):
    rho_c=1.36e2  # Msun/kpc^3 (h=0.7)
    r200=(3*Mh/(4*np.pi*200*rho_c))**(1/3); rs=r200/c; x=R/rs
    f=lambda u:np.log(1+u)-u/(1+u)
    return G*Mh*f(x)/f(c)/R
def mock(truth,rng,a0=1.2e-10):
    out=[]
    for R,V,eV,Vg,Vd,Vb in gals:
        Y=0.5*10**rng.normal(0,0.1)                       # true M/L scatter
        vb2=np.abs(Vg)*Vg+Y*Vd**2+1.4*Y*Vb**2
        gb=np.maximum(vb2,1e-3)/R*C
        if truth=='mond': vt2=gb*nu(gb/a0)*R/C
        elif truth=='nodm': vt2=np.maximum(vb2,1e-3)
        else:
            Mb=max(vb2[-1],1.0)*R[-1]/G                   # baryonic mass inside last point
            lmh=np.interp(np.log10(Mb),lMs,lMh)+rng.normal(0,0.15)
            Mh=10**lmh; c=10**(0.905-0.101*(lmh-np.log10(1e12/0.7))+rng.normal(0,0.11))
            vt2=np.maximum(vb2,0)+vnfw2(R,Mh,c)
        k=10**rng.normal(0,0.04)                          # inclination/distance systematics per galaxy
        Vobs=np.sqrt(np.maximum(vt2,1e-3))*k+rng.normal(0,1,len(R))*eV
        out.append((R,np.abs(Vobs)+1e-3,eV,Vg,Vd,Vb))
    return out
real=pipeline(gals); print(f'REAL SPARC : a0={real[0]:.2e} rms={real[1]:.3f} slope={real[2]:.3f}')
rng=np.random.default_rng(42)
for t in ('mond','lcdm','nodm'):
    r=np.array([pipeline(mock(t,rng)) for _ in range(20)])
    m,s=r.mean(0),r.std(0)
    print(f'{t:5s} x20: a0={m[0]:.2e}±{s[0]:.1e} rms={m[1]:.3f}±{s[1]:.3f} slope={m[2]:.3f}±{s[2]:.3f}')
