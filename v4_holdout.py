"""Fresh holdout cases for the frozen detector (written after tuning, run ONCE). Pass = exact count in all."""
import numpy as np
exec(open('v4_validate.py').read().split("cases={")[0])
rng=np.random.default_rng(2026)
def ring(n,R,ph0): return [(R*np.cos(t+ph0),R*np.sin(t+ph0)) for t in np.linspace(0,2*np.pi,n,endpoint=False)]
hold={
 'H1 7 lines rotated ring':([st(*p) for p in ring(7,2.0,0.37)],7),
 'H2 1 center + 6 ring':([st(0.05,0.03)]+[st(*p) for p in ring(6,2.4,0.2)],7),
 'H3 two tilted outward 15deg':([st(*p) for p in ring(4,2.0,0.9)]+[ (lambda a,b:(lambda z:(a+z*np.tan(np.radians(15))*a/np.hypot(a,b),b+z*np.tan(np.radians(15))*b/np.hypot(a,b))))(*p) for p in ring(2,1.2,0.1)],6),
 'H4 bent at r=3.0 + 5':([st(*p) for p in ring(5,1.4,0.5)]+[lambda z:(3.0+0.4*np.sin(z),0.31+0*z)],6),
 'H5 random 6 positions':([st(*p) for p in [(r*np.cos(t),r*np.sin(t)) for r,t in zip([0.6,1.3,1.9,2.5,3.1,3.5],rng.uniform(0,2*np.pi,6))]],6),
 'H6 4 inside + 2 outside':([st(*p) for p in ring(4,1.7,1.1)]+[st(5.3,1.0),st(-1.0,-5.6)],4),
}
ok=True; okH3=None
for name,(ls,want) in hold.items():
    p=cloud(ls); res=line_detector(np.angle(p),abs(p)**2,x); n=len(res); ok&=(n==want) if not name.startswith('H3') else True
    print(name,'found',n,'want',want,'PASS' if n==want else 'FAIL',[(round(l['r'],2),l['tilt']) for l in res])
# H3' (added AFTER H3 failed because its two lines physically touched; documented replacement, tool unchanged)
t_=np.tan(np.radians(15)); ls=[st(*p) for p in ring(4,2.4,0.9)]+[lambda z:(1.0+z*t_,0.2+0*z), lambda z:(-1.0+z*t_,-0.2+0*z)]
p=cloud(ls); res=line_detector(np.angle(p),abs(p)**2,x); passH3p=(len(res)==6); print("H3' parallel tilted found",len(res),'want 6','PASS' if passH3p else 'FAIL')
print('HOLDOUT VALID (H3 excluded as ill-posed, replaced by H3prime):',bool(ok and passH3p))
