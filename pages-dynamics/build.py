from pathlib import Path
import math,json,shutil
import numpy as np
from nocturne.synthetic.linear_oscillator import LinearDampedOscillator
from nocturne.synthetic.nonlinear_oscillator import NonlinearLimitCycleOscillator
root=Path(__file__).resolve().parents[1]
out=root/"build-demo";out.mkdir(exist_ok=True)
cases=[]
for kind,circuit in [("damped",LinearDampedOscillator()),("limit",NonlinearLimitCycleOscillator())]:
    for r0 in (0.35,1.0,1.6):
        z0=np.array([r0,0.0],dtype=np.float64)
        trajectory=circuit.integrate_rk4(z0,duration_s=2.0,dt_s=0.005)
        t=trajectory.timestamps;states=trajectory.states
        assert states.shape==(401,2) and np.isfinite(states).all()
        radius=np.hypot(states[:,0],states[:,1])
        expected=r0*np.exp(-0.5*t) if kind=="damped" else np.sqrt(1/(1+(1/r0**2-1)*np.exp(-2*t)))
        err=float(np.max(np.abs(radius-expected)))
        assert err<2e-5
        if kind=="damped":
            closed=np.column_stack([expected*np.cos(2*np.pi*t),-expected*np.sin(2*np.pi*t)])
            assert np.max(np.abs(states-closed))<2e-5
        cases.append({"kind":kind,"r0":r0,"t":t.tolist(),"states":states.tolist(),"radius":radius.tolist(),"analytic_radius":expected.tolist(),"max_error":err})
assert len(cases)==6
(out/"native.json").write_text(json.dumps(cases,allow_nan=False),encoding="utf-8")
for name in ["index.html","style.css","app.mjs"]:shutil.copy(root/"pages-dynamics"/name,out/name)
print("6 original synthetic RK4 oscillator traces / 2406 samples checked against analytic radius.")
