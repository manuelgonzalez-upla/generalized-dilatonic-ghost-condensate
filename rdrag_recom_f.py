import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid, quad
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
import astropy.constants as const
import astropy.units as u
from astropy.cosmology import FlatLambdaCDM

#constants

k_B     = const.k_B.si.value
h_P     = const.h.si.value
c       = const.c.si.value
sigma_T = const.sigma_T.si.value
m_e     = const.m_e.si.value
m_H     = const.m_p.si.value + const.m_e.si.value      # masa del átomo de H
a_R     = (4.0 * const.sigma_sb / const.c).si.value    # constante de radiación
G_N     = const.G.si.value
Mpc     = u.Mpc.to(u.m)
KMS_MPC_TO_SI = 1.0e3 / Mpc                            # [km/s/Mpc] -> [1/s]

# Integral de r_drag: numérica hasta Z_UP y cola analítica más allá
# (era de radiación: H ∝ (1+z)^2, c_s ≈ c/sqrt(3) constante).
Z_UP = 1.0e7

#cosmology

class Cosmology:
    """H(z) y n_H(z).

    n_H(z) siempre se obtiene de (Ob0, H0, Yp): rho_crit0 = 3 H0^2/(8 pi G),
    con las mismas constantes de astropy (idéntico a astro.critical_density0).
    Para H(z):
      - si Hz_ext is None -> se usa astropy.FlatLambdaCDM (fotones + neutrinos incl.).
      - si se pasa Hz_ext -> función externa H(z) EN km/s/Mpc (se convierte a 1/s).
        Debe aceptar z escalar y array (el resto del código la llama vectorizada).
    El objeto astropy se crea solo si se necesita (Hz_ext None o acceso a .astro):
    construirlo cuesta ~0.1 s por llamada y con Hz_ext no se usa.
    """
    def __init__(self, H0=67, Om0=0.3, Ob0=0.05, Yp=0.24, T0=2.728, Neff=3.046,
                 Hz_ext=None):
        self._H0, self._Om0, self._Ob0, self._Neff = H0, Om0, Ob0, Neff
        self._astro = None
        self.T0, self.Yp = T0, Yp
        self.f_He = Yp / (4.0*(1.0-Yp))                       # n_He/n_H
        rho_crit0 = 3.0*(H0*KMS_MPC_TO_SI)**2/(8.0*np.pi*G_N)  # [kg/m^3]
        rho_b0 = Ob0*rho_crit0
        self.nH0 = (1.0-Yp)*rho_b0/m_H
        self._Hz_ext = Hz_ext

    @property
    def astro(self):
        if self._astro is None:
            self._astro = FlatLambdaCDM(H0=self._H0, Om0=self._Om0, Ob0=self._Ob0,
                                        Tcmb0=self.T0, Neff=self._Neff)
        return self._astro

    def H(self, z):
        if self._Hz_ext is None:
            return self.astro.H(z).to(1/u.s).value          # [1/s]
        # H(z) externa en km/s/Mpc -> 1/s; robusto a escalar/array
        za = np.asarray(z, dtype=float)
        try:
            H_kms = np.asarray(self._Hz_ext(za), dtype=float)
            if H_kms.shape != za.shape:
                raise ValueError
        except Exception:
            H_kms = np.array([float(self._Hz_ext(zz)) for zz in np.atleast_1d(za)]
                             ).reshape(za.shape)
        H_si = H_kms * KMS_MPC_TO_SI
        return H_si if za.ndim else float(H_si)

    def nH(self, z): return self.nH0*(1.0+z)**3



#example parameters

# ─────────── Parámetros ΛCDM de entrada (edítalos aquí) ───────────
H0   = 75.0     # Constante de Hubble hoy               [km/s/Mpc]
Om0  = 0.45     # Ω_{m,0} : materia total (CDM + bariones)
Ob0  = 0.05     # Ω_{b,0} : bariones
Yp   = 0.24     # Fracción de masa primordial de helio
T0   = 2.728    # Temperatura del CMB hoy               [K]
Neff = 3.046    # Número efectivo de neutrinos relativistas

cosmo = Cosmology(H0=H0, Om0=Om0, Ob0=Ob0, Yp=Yp, T0=T0, Neff=Neff)


# ── Recom3: recombinación con física CLASS/RECFAST v1.5 (autocontenida) ──
# Las constantes FÍSICAS fundamentales (c, k_B, h_P, m_e, m_H, sigma_T, a_R)
# provienen de astropy (definidas arriba). Sólo los DATOS ATÓMICOS/espectroscópicos
# de RECFAST (que astropy no tiene) se definen aquí. Incluye el fix del producto
# finito K_He·n_He1 (evita inf·0 = NaN cuando la fracción neutra de He es 0 en la CI).
def make_recom3():
    # ── Datos atómicos (RECFAST) ──
    not4 = 3.9715                    # razón de masas m_He / m_H
    # números de onda (m^-1)
    L_H_ion=1.096787737e7; L_H_alpha=8.225916453e6
    L_He1_ion=1.98310772e7; L_He_2s=1.66277434e7; L_He_2p=1.71134891e7
    L_He_2Pt=1.690871466e7; L_He_2St=1.5985597526e7; L_He2St_ion=3.8454693845e6
    lambda_H2p=1./L_H_alpha; lambda_HeI21p=1./L_He_2p
    # Einstein A (s^-1) y secciones eficaces
    Lambda_H=8.2245809; Lambda_He=51.3; A2P_s=1.798287e9; A2P_t=177.58
    sigma_He_2Ps=1.436289e-22; sigma_He_2Pt=1.484872e-22
    # parámetros de las tasas de recombinación (ajustes)
    a_PPB,b_PPB,cc_PPB,d_PPB=4.309,-0.6166,0.6703,0.5300
    a_VF=10.**(-16.744); b_VF=0.711; T_0=10.**(0.477121); T_1=10.**(5.114)
    a_trip=10.**(-16.306); b_trip=0.761
    # combinaciones (usan c, k_B, h_P, m_e de astropy)
    CR=2.*np.pi*(m_e/h_P)*(k_B/h_P)
    CK=lambda_H2p**3/(8.*np.pi); CK_He=lambda_HeI21p**3/(8.*np.pi)
    CDB=h_P*c*(L_H_ion-L_H_alpha)/k_B; CL=h_P*c*L_H_alpha/k_B
    CDB_He=h_P*c*(L_He1_ion-L_He_2s)/k_B; CL_He=h_P*c*L_He_2s/k_B
    CL_Het=h_P*c*L_He_2St/k_B; CDB_He2s2p=h_P*c*(L_He_2p-L_He_2s)/k_B
    fudge_H=1.14-0.015; fudge_He=0.86
    AGauss1,zGauss1,wGauss1=-0.14,7.28,0.18
    AGauss2,zGauss2,wGauss2=0.079,6.73,0.33
    x_H_trigger2=0.985; x_He_trigger2=0.99; x_He_trigger_sm=5.0e-9
    x_H_limit_KHe=0.9999999; x_H_limit_CfHet=0.99999
    max_exp_boltz=680.0; z_switch_late=800.0

    def _saha_pref(T,nH): return (2.*np.pi*m_e*k_B*T/h_P**2)**1.5/nH
    def x_p_saha_H(T,nH):
        A=_saha_pref(T,nH)*np.exp(-h_P*c*L_H_ion/(k_B*T))
        return 2.*A/(np.sqrt(A*A+4.*A)+A)

    def alpha_H(TM):
        t=TM/1.0e4
        return 1.0e-19*a_PPB*t**b_PPB/(1.0+cc_PPB*t**d_PPB)
    def alpha_HeI(TM):
        s0=np.sqrt(TM/T_0); s1=np.sqrt(TM/T_1)
        return a_VF/(s0*(1.0+s0)**(1.0-b_VF)*(1.0+s1)**(1.0+b_VF))
    def alpha_HeI_trip(TM):
        s0=np.sqrt(TM/T_0); s1=np.sqrt(TM/T_1)
        return a_trip/(s0*(1.0+s0)**(1.0-b_trip)*(1.0+s1)**(1.0+b_trip))

    def dx_H_dz(x_H,x_e,nH,z,Hz,TM,TR):
        Rdown=alpha_H(TM)
        Rup=Rdown*(CR*TM)**1.5*np.exp(-CDB/TM)
        K=CK/Hz
        K*=(1.0+AGauss1*np.exp(-((np.log(1.0+z)-zGauss1)/wGauss1)**2)
              +AGauss2*np.exp(-((np.log(1.0+z)-zGauss2)/wGauss2)**2))
        n1s=1.0-x_H
        if x_H<x_H_trigger2 or z<z_switch_late:
            denom=(1.0/fudge_H+K*Lambda_H*nH*n1s/fudge_H+K*Rup*nH*n1s)
            C=(1.0+K*Lambda_H*nH*n1s)/denom
        else:
            C=1.0
        return (x_e*x_H*nH*Rdown-Rup*n1s*np.exp(-CL/TM))*C/(Hz*(1.0+z))

    def dx_He_dz(x_He,x_e,x_H,nH,z,Hz,TM,TR,f_He):
        if x_He<x_He_trigger_sm: return 0.0
        Rdown_He=alpha_HeI(TM)
        Rup_He=4.0*Rdown_He*(CR*TM)**1.5*np.exp(-CDB_He/TM)
        xHe1=max(f_He-x_He,0.0)   # fracción neutra de He I (adimensional, >=0)
        nHe1=xHe1*nH              # densidad, sólo para Sobolev / K_He
        if x_He<x_He_trigger2:
            tauHe_s=A2P_s*CK_He*3.0*nHe1/Hz
            pHe_s=(1.0-np.exp(-tauHe_s))/tauHe_s if tauHe_s>1e-30 else 1.0
            denomK=A2P_s*pHe_s
            if x_H<x_H_limit_KHe and (1.0-x_H)>0.0:
                v_D=np.sqrt(2.0*k_B*TM/(m_H*not4*c**2))
                Doppler=c*L_He_2p*v_D
                gamma=(3.0*A2P_s*xHe1*c**2
                       /(np.sqrt(np.pi)*sigma_He_2Ps*8.0*np.pi*Doppler*(1.0-x_H))
                       /(c*L_He_2p)**2)
                denomK=A2P_s*pHe_s+A2P_s/(1.0+0.36*gamma**fudge_He)
            KHe_nHe1=1.0/(denomK*3.0)
        else:
            KHe_nHe1=(CK_He/Hz)*nHe1
        # triplete 2^3S
        Rdown_t=alpha_HeI_trip(TM)
        Rup_t=Rdown_t*np.exp(-h_P*c*L_He2St_ion/(k_B*TM))*(CR*TM)**1.5*4.0/3.0
        tauHe_t=A2P_t*nHe1*3.0/(8.0*np.pi*Hz*L_He_2Pt**3)
        pHe_t=(1.0-np.exp(-tauHe_t))/tauHe_t if tauHe_t>1e-30 else 1.0
        CL_PSt=h_P*c*(L_He_2Pt-L_He_2St)/k_B
        if x_H>=x_H_limit_CfHet or (1.0-x_H)<=0.0:
            CfHe_t=A2P_t*pHe_t*np.exp(-CL_PSt/TM)
        else:
            v_D=np.sqrt(2.0*k_B*TM/(m_H*not4*c**2))
            Doppler=c*L_He_2Pt*v_D
            gamma_t=(3.0*A2P_t*xHe1*c**2
                     /(np.sqrt(np.pi)*sigma_He_2Pt*8.0*np.pi*Doppler*(1.0-x_H))
                     /(c*L_He_2Pt)**2)
            CfHe_t=(A2P_t*pHe_t+A2P_t/(1.0+0.66*gamma_t**0.9)/3.0)*np.exp(-CL_PSt/TM)
        _dt=Rup_t+CfHe_t
        CfHe_t=CfHe_t/_dt if (np.isfinite(_dt) and _dt>0.0) else 0.0
        He_Boltz=np.exp(min(CDB_He2s2p/TM,max_exp_boltz))
        C_He=((1.0+KHe_nHe1*Lambda_He*He_Boltz)
              /(1.0+KHe_nHe1*(Lambda_He+Rup_He)*He_Boltz))
        dxHe=(x_e*x_He*nH*Rdown_He-Rup_He*xHe1*np.exp(-CL_He/TM))*C_He/(Hz*(1.0+z))
        if nHe1>0 and (Rup_t+CfHe_t)>0:
            dxHe+=(x_e*x_He*nH*Rdown_t-xHe1*3.0*Rup_t*np.exp(-CL_Het/TM))*CfHe_t/(Hz*(1.0+z))
        return dxHe

    def rhs(z,y,cosmo):
        x_p,x_HeII,TM=y
        x_e=x_p+x_HeII; TM=max(TM,1.0)
        Hz=cosmo.H(z); nH=cosmo.nH(z); f_He=cosmo.f_He
        TR=cosmo.T0*(1.0+z); zp1=1.0+z
        dxp=dx_H_dz(x_p,x_e,nH,z,Hz,TM,TR)
        dxHeII=dx_He_dz(x_HeII,x_e,x_p,nH,z,Hz,TM,TR,f_He)
        comp=(8.0*sigma_T*a_R*TR**4/(3.0*Hz*zp1*m_e*c)*x_e/(1.0+f_He+x_e)*(TM-TR))
        dTM=comp+2.0*TM/zp1
        return [dxp,dxHeII,dTM]

    def solve_recom3(cosmo,z_start=3500.0,z_end=10.0,n_out=3000):
        Ts=cosmo.T0*(1.0+z_start); nHs=cosmo.nH(z_start)
        y0=[x_p_saha_H(Ts,nHs),cosmo.f_He,Ts]
        zev=np.linspace(z_start,z_end,n_out)
        # rtol=1e-6: error en r_drag <= 8e-10 vs rtol=1e-11 (11 cosmologías
        # ΛCDM y Xn), ~2x más rápido que rtol=1e-8. Radau (no LSODA): el rhs de
        # RECFAST tiene conmutaciones discontinuas y LSODA falla.
        sol=solve_ivp(rhs,(z_start,z_end),y0,method="Radau",
                      t_eval=zev,args=(cosmo,),rtol=1e-6,atol=1e-11)
        if not sol.success: raise RuntimeError(sol.message)
        return dict(z=sol.t,x_p=sol.y[0],x_HeII=sol.y[1],
                    x_e=sol.y[0]+sol.y[1],T_M=sol.y[2],cosmo=cosmo)
    return solve_recom3

solve_recom3 = make_recom3()

# z_drag and r_drag (comoving) from recombination history

def R_baryon(z, cosmo):
    """R_b = 3 rho_b / (4 rho_gamma)."""
    rho_b0 = cosmo.nH0*m_H/(1.0 - cosmo.Yp)
    rho_g0 = a_R*cosmo.T0**4/c**2
    return (3.0*rho_b0/(4.0*rho_g0))/(1.0 + z)

def sound_speed_baryon_photon(z, cosmo):
    Rb = R_baryon(z, cosmo)
    return c/np.sqrt(3.0*(1.0 + Rb))

def compute_zdrag_rdrag(res):
    cosmo = res["cosmo"]
    z_rec  = res["z"][::-1]          # orden ascendente para interpolar
    xe_rec = res["x_e"][::-1]
    xe_interp = PchipInterpolator(z_rec, xe_rec, extrapolate=False)

    def xe_of_z(z):
        z_clip = np.clip(np.asarray(z), z_rec[0], z_rec[-1])
        return xe_interp(z_clip)

    def dtau_drag_dz(z):
        ne = xe_of_z(z)*cosmo.nH(z)
        return c*sigma_T*ne/((1.0 + z)*cosmo.H(z)*R_baryon(z, cosmo))

    # tau_drag(z) = int_0^z dtau/dz dz  (acumulada)
    z_grid = np.unique(np.concatenate([np.linspace(0.0, z_rec[0], 200), z_rec]))
    tau_grid = cumulative_trapezoid(dtau_drag_dz(z_grid), z_grid, initial=0.0)
    tau_interp = PchipInterpolator(z_grid, tau_grid)

    z_drag = brentq(lambda zz: tau_interp(zz) - 1.0, z_rec[0], z_rec[-1])

    # r_drag = int_zdrag^inf c_s/H dz
    integrand = lambda zz: sound_speed_baryon_photon(zz, cosmo)/cosmo.H(zz)
    r_drag_m, _ = quad(integrand, z_drag, Z_UP, epsrel=1e-7, limit=500)
    # Cola z > Z_UP (antes se omitía: ~0.027 Mpc = 1.8e-4 de r_drag). En la era
    # de radiación H ∝ (1+z)^2 y c_s ≈ cte (R ~ 1e-4), así que
    # int_{Z_UP}^inf c_s/H dz = c_s(Z_UP)/H(Z_UP) * (1+Z_UP).
    # Verificado: difiere de la integral numérica hasta 1e8 (+cola) en 1e-4 de la
    # cola, es decir ~2e-8 de r_drag.
    r_drag_m += integrand(Z_UP)*(1.0 + Z_UP)
    return z_drag, r_drag_m/Mpc

# ── Interfaz compatible con rdrag_class.r_drag(omega_m, H0, wb) ──
# omega_m = Omega_m,0 (materia total, adim.), H0 en km/s/Mpc,
# wb = omega_b = Omega_b h^2 (densidad física de bariones).
# Hz (opcional): función H(z) EN km/s/Mpc, p.ej.
#     Hz = lambda z: H0 * cosmology_lcdm.h_of_z(z, param_lcdm)
#   Si se pasa, se usa esa H(z) en toda la recombinación (background),
#   convertida internamente a 1/s. n_H(z) sigue saliendo de (wb, H0).
#   Si Hz=None -> H(z) de astropy FlatLambdaCDM (como antes).
# Devuelve r_drag en Mpc (comóvil), igual que CLASS rs_drag().
def r_drag(omega_m, H0, wb, Hz=None, Tcmb=2.7255, Neff=3.046, Yp=0.24,
           z_start=3500.0, z_end=10.0, n_out=3000):
    h   = H0 / 100.0
    Ob0 = wb / h**2                       # Omega_b,0 = omega_b / h^2
    cosmo = Cosmology(H0=H0, Om0=omega_m, Ob0=Ob0, Yp=Yp, T0=Tcmb, Neff=Neff,
                      Hz_ext=Hz)
    res = solve_recom3(cosmo, z_start=z_start, z_end=z_end, n_out=n_out)
    _z_drag, r_drag_mpc = compute_zdrag_rdrag(res)
    return r_drag_mpc


if __name__ == "__main__":
    print("r_drag (astropy) =", r_drag(omega_m=0.3153, H0=67.36, wb=0.02237), "Mpc")