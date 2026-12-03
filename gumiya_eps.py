# גומייה + עט: שדה שמתנודד סביב v (חומר אפל) + מתח קבוע eps (העט)
# זמן ריצה: כ-2 שניות. צריך רק numpy. מריץ אוטומטית שני מצבים: עם העט ובלי העט.
import numpy as np

MU  = 3000.0         # כמה כבד השדה (ביחידות H0). כבד = מתנודד מהר
Ob, Orad, Oc = 0.0493, 9.1e-5, 0.266   # בריונים, קרינה, חלק "החומר האפל" של השדה

for EPS in [0.685, 0.0]:      # עם העט / בלי העט
    a_i = 0.01
    d   = np.sqrt(2*Oc/a_i**3)/MU      # משרעת התחלתית של הגומייה סביב v
    p   = 0.0                          # מהירות התחלתית
    lna = np.log(a_i)

    def E_of(lna, d, p):
        a = np.exp(lna)
        rho_field = 0.5*p*p + 0.5*MU**2*d*d      # גומייה: תנועה + מתיחה
        return np.sqrt(Orad/a**4 + Ob/a**3 + rho_field + EPS)

    def deriv(y):
        lna, d, p = y
        E = E_of(lna, d, p)
        return np.array([E, p, -3*E*p - MU**2*d])

    y, dt, rows = np.array([lna, d, p]), 2e-5, []
    targets = sorted(np.log(1/(1+np.array([2.33, 1.49, 1.32, 0.93, 0.71, 0.51, 0.3, 0.0]))))
    k = 0
    while k < len(targets):
        k1 = deriv(y); k2 = deriv(y+dt/2*k1); k3 = deriv(y+dt/2*k2); k4 = deriv(y+dt*k3)
        y = y + dt/6*(k1+2*k2+2*k3+k4)
        while k < len(targets) and y[0] >= targets[k]:
            rows.append((np.exp(-targets[k])-1, E_of(*y))); k += 1

    E0 = rows[-1][1]
    print(f"EPS={EPS}  MU={MU}   E(z=0)={E0:.3f}  (צריך להיות קרוב ל-1)")
    print(" z     E_model   E_LCDM   סטייה")
    for z, E in rows:
        EL = np.sqrt(Orad*(1+z)**4 + 0.315*(1+z)**3 + 0.685)
        print(f"{z:4.2f}  {E/E0:8.3f}  {EL:8.3f}  {100*(E/E0/EL-1):+6.1f}%")
    print()
