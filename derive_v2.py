"""Minimal model from the two principles, no data used.
 psi=(phi/sqrt2)e^{i theta}; U = (lam/4)(phi^2-v^2)^2  (Principle A: preferred base density v^2 != 0;
 Principle B: U(1) spontaneously broken -> conserved charge + quantized vortices).
 Adiabatic/large-charge regime: thetadot^2 = U'(phi)/phi = lam (phi^2 - v^2).  Charge: a^3 phi^2 thetadot = Q.
 With u = phi^2/v^2:  u*sqrt(u-1) ∝ a^-3 = (1+z)^3.  Assumption A0: a0 ∝ thetadot.
 => R(z) = a0(z)/a0(0) = sqrt((u(z)-1)/(u0-1)); only free parameter: u0 (state today)."""
import numpy as np
def u_of(c):                     # solve u*sqrt(u-1)=c, u>1 (monotonic)
    lo,hi=1.0,1.0+max(10.0,c**(2/3)*4)
    for _ in range(200):
        m=(lo+hi)/2; (lo,hi)=(m,hi) if m*np.sqrt(m-1)<c else (lo,m)
    return (lo+hi)/2
for z in (1.0,2.0):
    Rs=[]
    for u0 in np.concatenate([1+np.logspace(-6,-1,6),[1.5,2,5,20,1e3,1e6]]):
        c0=u0*np.sqrt(u0-1); u=u_of(c0*(1+z)**3); R=np.sqrt((u-1)/(u0-1)); Rs.append(R)
        print(f'z={z} u0-1={u0-1:9.2e}  R={R:7.3f}')
    print(f'  z={z}: R range over all u0 = [{min(Rs):.3f}, {max(Rs):.3f}]   (1+z)={1+z}, (1+z)^3={(1+z)**3}')
