"""Validate the line detector on synthetic clouds with KNOWN answers. Pass criteria fixed here:
count exact in every case; tilted case: max tilt in [15,25] deg; edge case: max r within 0.25 of 3.8."""
import numpy as np, json, sys
from v4tool import line_detector
N=int(sys.argv[1]) if len(sys.argv)>1 else 96; L=14.0
x=np.linspace(-L/2,L/2,N,endpoint=False); X,Y,Z=np.meshgrid(x,x,x,indexing='ij')
G=1500.0; mu=0.5*(15*G/(4*np.pi))**0.4; Rtf=np.sqrt(2*mu)
rho0=np.maximum(np.maximum(mu-0.5*(X**2+Y**2+Z**2),0)/G, 1e-5*mu/G)  # realistic: never exactly zero
base=[(1.6*np.cos(t),1.6*np.sin(t)) for t in np.linspace(0,2*np.pi,6,endpoint=False)]
def cloud(lines,xi=0.25):
    psi=np.sqrt(rho0).astype(complex)
    for fx in lines:
        x0,y0=fx(Z); dX=X-x0; dY=Y-y0; d=np.hypot(dX,dY)
        psi*= d/np.sqrt(d**2+xi**2)*np.exp(1j*np.arctan2(dY,dX))
    return psi
st=lambda a,b:(lambda z:(a+0*z,b+0*z))
cases={
 'A 6 straight':([st(*p) for p in base],6),
 'B 5 straight':([st(*p) for p in base[:5]],5),
 'C one tilted 20deg':([st(*p) for p in base[:5]]+[lambda z:(base[5][0]+z*np.tan(np.radians(20))*base[5][0]/1.6,base[5][1]+z*np.tan(np.radians(20))*base[5][1]/1.6)],6),
 'D one bent':([st(*p) for p in base[:5]]+[lambda z:(base[5][0]+0.6*np.sin(z/1.5),base[5][1]+0*z)],6),
 'E one near edge r=3.8':([st(*p) for p in base[:5]]+[st(3.8,0.0)],6),
 'F one outside r=5.5':([st(*p) for p in base[:5]]+[st(5.5,0.0)],5),
}
ok=True; out={}
for name,(ls,want) in cases.items():
    p=cloud(ls); res=line_detector(np.angle(p),abs(p)**2,x)
    n=len(res); good=(n==want)
    if name.startswith('C'): good&= 15<=max(l['tilt'] for l in res)<=25
    if name.startswith('E'): good&= abs(max(l['r'] for l in res)-3.8)<0.25
    ok&=good; out[name]=dict(found=n,want=want,pass_=bool(good),lines=[(round(l['r'],2),l['tilt'],l['npts']) for l in res])
    print(name,'found',n,'want',want,'PASS' if good else 'FAIL',[(round(l['r'],2),l['tilt']) for l in res])
print('TOOL VALID:',ok); json.dump(out,open('v4_validation.json','w'),indent=1)
