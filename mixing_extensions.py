"""Fast physics-informed subgrid rotor-stator and conservative tracer model."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply


def rotor_stator_gap_estimate(diameter_m, gap_m, rpm, density, viscosity_pa_s,
                              gap_power_w=None, wetted_height_m=None):
    """Couette shear estimate with an optional power-limited bound.
    Gap stress and viscous heating are model estimates, not resolved CFD.
    """
    if diameter_m <= 0 or gap_m <= 0 or density <= 0 or viscosity_pa_s <= 0 or rpm < 0:
        raise ValueError('Positive geometry/properties and nonnegative RPM required')
    radius = diameter_m/2
    omega = 2*np.pi*rpm/60
    tip = omega*radius
    gamma_couette = tip/gap_m
    stress = viscosity_pa_s*gamma_couette
    gap_volume = np.pi*diameter_m*gap_m*wetted_height_m if wetted_height_m and wetted_height_m>0 else None
    dissipation_w = viscosity_pa_s*gamma_couette**2*gap_volume if gap_volume else None
    gamma_power = None
    if gap_power_w is not None and gap_volume is not None:
        if gap_power_w < 0: raise ValueError('Power cannot be negative')
        gamma_power = np.sqrt(gap_power_w/(viscosity_pa_s*gap_volume))
    return dict(tip_speed_m_s=tip, couette_shear_s=gamma_couette,
                shear_stress_pa=stress, nominal_gap_volume_m3=gap_volume,
                couette_gap_power_w=dissipation_w,
                power_equivalent_shear_s=gamma_power,
                interpretation='Couette kinematic estimate; power-equivalent is independent budget check, not a correction factor')


def power_rheology_dispersion(eps_w_kg, shear_s, temperature_k, rho, tau_y_pa,
                              consistency_pa_sn, flow_index, activation_j_mol=0.,
                              reference_k=298.15, mixing_length_m=0.01,
                              turbulent_schmidt=0.7, coefficient=0.09,
                              molecular_diffusivity=1e-10):
    """Power-driven local dispersion with shear-dependent Herschel-Bulkley viscosity.

    u' = (C_eps * eps * ell)^(1/3), nu_t = u' * ell / 3,
    D_t = nu_t/Sc_t * Re_t/(1+Re_t) * (tau_visc/(tau_visc+tau_y)).
    Both damping terms are engineering closures, not universal correlations.
    Calibration coefficient must be fitted to mixing-time data.
    """
    eps=np.asarray(eps_w_kg,float);gamma=np.asarray(shear_s,float)
    T=np.asarray(temperature_k,float)
    if not (eps.shape==gamma.shape==T.shape):raise ValueError('Field shapes must match')
    if any(x<=0 for x in (rho,consistency_pa_sn,flow_index,reference_k,mixing_length_m,turbulent_schmidt,coefficient)) or tau_y_pa<0 or molecular_diffusivity<0:
        raise ValueError('Invalid rheology/dispersion inputs')
    if np.any(eps<0) or np.any(gamma<0) or np.any(T<=0):raise ValueError('Negative energy, shear or temperature')
    arrh=np.exp(np.clip((activation_j_mol/8.3144626)*(1/np.maximum(T,1.)-1/reference_k),-20,20))
    g=np.maximum(gamma,1e-4)
    tau_y=tau_y_pa*arrh
    viscous_stress=consistency_pa_sn*arrh*g**flow_index
    mu=(tau_y*(1-np.exp(-100*g))+viscous_stress)/g
    nu=mu/rho
    up=(coefficient*np.maximum(eps,0)*mixing_length_m)**(1/3)
    nu_t=up*mixing_length_m/3
    re_t=up*mixing_length_m/np.maximum(nu,1e-15)
    re_damping=re_t/(1+re_t)
    yield_damping=viscous_stress/(viscous_stress+tau_y+1e-30)
    d_t=nu_t/turbulent_schmidt*re_damping*yield_damping
    return {'D_eff':d_t+molecular_diffusivity,'D_turb':d_t,
            'mu_app':mu,'Re_t':re_t,'yield_damping':yield_damping,
            'u_fluct':up}


def mixing_time_from_field(ur, uz, volumes, radius_m, height_m, diffusivity_m2_s,
                           threshold=0.05, max_time_s=3600., n_samples=90,
                           injection=None):
    """Mass-conservative finite-volume passive-tracer transport on axisymmetric rings.
    Upwind advection + symmetric face diffusion; impermeable outer boundaries.
    Returns t95 when max |c/c_mean-1| <= 0.05 and trajectory diagnostics.
    The input flow is a *fixed* 2.5D velocity field, not time-resolved 3D CFD.
    """
    ur=np.asarray(ur,dtype=float); uz=np.asarray(uz,dtype=float)
    V=np.asarray(volumes,dtype=float)
    if ur.shape!=uz.shape or V.shape!=ur.shape or ur.ndim!=2 or min(ur.shape)<2:
        raise ValueError('Velocity and volume shapes must match and have at least 2 cells per axis')
    D=np.asarray(diffusivity_m2_s,dtype=float)
    if D.ndim==0: D=np.full_like(V,float(D))
    if D.shape!=V.shape: raise ValueError('Diffusivity must be scalar or match cell grid')
    if np.any(V<=0) or not np.all(np.isfinite(V)) or np.any(D<0) or not np.all(np.isfinite(D)) or radius_m<=0 or height_m<=0:
        raise ValueError('Invalid volumes, dimensions or diffusivity')
    if not 0<threshold<1 or max_time_s<=0 or n_samples<2: raise ValueError('Invalid threshold/time')
    nr,nz=V.shape;dr=radius_m/nr;dz=height_m/nz
    re=np.linspace(0,radius_m,nr+1)
    rows=[];cols=[];vals=[]
    def transfer(a,b,flux,diff):
        # Mass dynamics dm_a/dt = -(F+K)c_a + K*c_b for F>=0,
        # dm_b/dt = (F+K)c_a - K*c_b. Column sums exactly zero.
        va=V.ravel()[a];vb=V.ravel()[b]
        if flux>=0: qab=flux+diff;qba=diff
        else: qab=diff;qba=-flux+diff
        for i,j,x in ((a,a,-qab/va),(b,a,qab/va),(a,b,qba/vb),(b,b,-qba/vb)):
            rows.append(i);cols.append(j);vals.append(x)
    for i in range(nr):
        for j in range(nz):
            a=i*nz+j
            if i+1<nr:
                b=(i+1)*nz+j;area=2*np.pi*re[i+1]*dz
                vel=0.5*(ur[i,j]+ur[i+1,j]);transfer(a,b,vel*area,(2*D[i,j]*D[i+1,j]/max(D[i,j]+D[i+1,j],1e-30))*area/dr)
            if j+1<nz:
                b=i*nz+j+1;area=np.pi*(re[i+1]**2-re[i]**2)
                vel=0.5*(uz[i,j]+uz[i,j+1]);transfer(a,b,vel*area,(2*D[i,j]*D[i,j+1]/max(D[i,j]+D[i,j+1],1e-30))*area/dz)
    from scipy.sparse import csr_matrix
    A=coo_matrix((vals,(rows,cols)),shape=(nr*nz,nr*nz)).tocsr()
    inj=(nr//2,0) if injection is None else tuple(injection)
    if not (0<=inj[0]<nr and 0<=inj[1]<nz):raise ValueError('Invalid injection cell')
    mass=np.zeros(nr*nz);mass[inj[0]*nz+inj[1]]=1.
    mean=1./np.sum(V)
    times=np.linspace(0,max_time_s,n_samples)
    # Multiple evaluations in one Krylov exponential call; preserves positivity
    # and conservation for this Metzler generator.
    traj=expm_multiply(A,mass,start=0,stop=max_time_s,num=n_samples,endpoint=True)
    conc=traj/V.ravel()[None,:]
    deviation=np.max(np.abs(conc/mean-1),axis=1)
    cv=np.sqrt(np.sum(V.ravel()[None,:]*(conc-mean)**2,axis=1)/np.sum(V))/mean
    mass_error=np.max(np.abs(np.sum(traj,axis=1)-1.))
    hits=np.where(deviation<=threshold)[0]
    t_mix=float(times[hits[0]]) if len(hits) else None
    return dict(t_mix_s=t_mix, times_s=times, max_relative_deviation=deviation,
                cv=cv, mass_error=float(mass_error), reached=t_mix is not None,
                threshold=threshold, injection_cell=inj)
