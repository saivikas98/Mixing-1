import numpy as np
from mixing_extensions import rotor_stator_gap_estimate,mixing_time_from_field
r=rotor_stator_gap_estimate(.096,.0025,3000,1000,.5,200,.036)
assert abs(r['couette_shear_s']-(np.pi*.096*3000/60)/.0025)<1e-9
assert r['power_equivalent_shear_s']>0
V=np.ones((5,6))*.001
u=np.zeros_like(V);w=np.zeros_like(V)
res=mixing_time_from_field(u,w,V,.5,.6,1e-3,max_time_s=500,n_samples=60)
assert res['mass_error']<1e-9
assert np.all(np.diff(res['cv'])<=1e-8)
assert res['reached']
no=mixing_time_from_field(u,w,V,.5,.6,0.,max_time_s=20,n_samples=4)
assert no['t_mix_s'] is None and no['mass_error']<1e-12
print('PASS Couette shear, power estimate, conservative mixing, diffusion decay, and no-mixing case')
