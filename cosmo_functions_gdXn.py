"""
Ghost condensate dilatónico generalizado (gd_Xn) con interacción DE–DM y bariones dinámicos.

Este archivo SOLO define la física. Toda la numérica (integración, salvaguardas,
H(z), D_M, extensión al futuro) está en dynsys_gd.py.

    L = α X + α_n(φ) X^n − V(φ),     X = φ̇²/2,
    V = V0 e^{−λκφ},   α_n = α_0n e^{σκφ},   n > 1

Variables (N = ln a):
    x = κφ̇/(√6 H)          y = κ√V/(√3 H)
    u = κ√α_n (φ̇/√2)^n/(√3 H)     (u² = κ² α_n X^n/(3H²))
    e = κ√ρ_r/(√3 H)        (Ω_r = e²)
    b = κ√ρ_b/(√3 H)        (Ω_b = b², bariones: se conservan, como en el modelo PC)

    Ω_DE = α x² + (2n−1) u² + y²         p_DE/(3H²/κ²) = α x² + u² − y²
    Ω_m  = 1 − Ω_DE − Ω_r                (DM + bariones)
    Ω_dm = Ω_m − b²                       (la interacción actúa SOLO sobre la DM)

Interacción (ρ̇_dm + 3Hρ_dm = Q, la energía sale del campo si Q > 0; ρ̇_b + 3Hρ_b = 0), qmodel:
    0 : Q = 0
    1 : Q = β κ ρ_dm φ̇       Q̂ ≡ κ²Q/(3H³) = √6 β x Ω_dm
    2 : Q = 3 β H ρ_dm        Q̂ = 3 β Ω_dm

Ecuaciones (ε = Ḣ/H², A = φ̈/(Hφ̇)):
    ε  = −(3/2)(1 + αx² + u² − y² + e²/3)
    A  = [−6(αx² + n u²) − √6 x((2n−1)σu² − λy²) − Q̂] / (2D),   D = αx² + n(2n−1)u²
    x' = x(A − ε),   y' = y(−√(3/2) λ x − ε),   u' = u(√(3/2) σ x + nA − ε)
    e' = e(−2 − ε),  b' = b(−3/2 − ε)

Condición inicial de b: no se muestrea. calibrar_IC_gd la fija desde e0 y ω_b (bar_ic):
    b_i = e_i sqrt(ω_b / (ω_r (1+z_i)))   ->   Ω_b0 = ω_b/h²  (el mismo ω_b de r_drag, CMB y BBN)

Estabilidad (k-essence P(X,φ), Ecs. (2.6)–(2.7) del paper):
    sin ghost:   P_X + 2X P_XX = D/x² > 0
    c_s² = P_X/(P_X + 2X P_XX) = (αx² + n u²)/D ≥ 0

    cosmo_params = [H0, mb0, x0, y0, u0, e0, b0, n, alpha, beta, lambda, sigma, qmodel]
    STATE        = [x, y, u, e, b]   condiciones iniciales x0, y0, u0, e0, b0 en z_i = 1e8
"""
import numpy as np
from .dynsys_gd import DynamicalModel

PARAMS = ['H0', 'mb0', 'x0', 'y0', 'u0', 'e0', 'b0',
          'n', 'alpha', 'beta', 'lambda', 'sigma', 'qmodel']
STATE = ['x', 'y', 'u', 'e', 'b']

_SQRT6 = np.sqrt(6.0)
_SQRT32 = np.sqrt(1.5)

# Tolerancias de las condiciones físicas impuestas durante la integración.
# Gn = D/(|α|x² + n(2n−1)u²) ∈ [−1, 1] es la condición sin ghost normalizada (D ~ x² ~ 1e-24 en z_i,
# así que una cota absoluta en D no sirve).
TOL_G, TOL_CS, TOL_OM = 1e-8, 1e-7, 1e-9
ATOL_REL, ATOL_MAX = 1e-8, 1e-22


def ATOL(Y0):
    """atol por componente: min(1e-22, 1e-8·|Y0_i|) (1e-22 si Y0_i = 0), como en fQphi v2."""
    a = np.abs(np.asarray(Y0, float))
    return np.where(a > 0.0, np.minimum(ATOL_MAX, ATOL_REL*a), ATOL_MAX)


def _aux(Y, p):
    """Cantidades comunes (vectorizado, sin if sobre el estado)."""
    x, y, u, e, b = Y
    n, a = p['n'], p['alpha']
    beta, lam, sig, q = p['beta'], p['lambda'], p['sigma'], p['qmodel']
    x2, y2, u2, e2, b2 = x*x, y*y, u*u, e*e, b*b
    OmDE = a*x2 + (2.0*n - 1.0)*u2 + y2
    Om = 1.0 - OmDE - e2                      # DM + bariones
    Odm = Om - b2                             # solo DM
    D = a*x2 + n*(2.0*n - 1.0)*u2            # x² (P_X + 2X P_XX)
    PXx = a*x2 + n*u2                         # x² P_X
    Qhat = beta*Odm*(_SQRT6*x*(q == 1) + 3.0*(q == 2))
    eps = -1.5*(1.0 + a*x2 + u2 - y2 + e2/3.0)
    A = (-6.0*PXx - _SQRT6*x*((2.0*n - 1.0)*sig*u2 - lam*y2) - Qhat)/(2.0*D)
    return dict(x=x, y=y, u=u, e=e, b=b, x2=x2, u2=u2, e2=e2, b2=b2, OmDE=OmDE, Om=Om, Odm=Odm,
                D=D, PXx=PXx, Qhat=Qhat, eps=eps, A=A)


def rhs(Y, p):
    """dY/dN con N = ln a. Vale para escalares y arrays."""
    q = _aux(Y, p)
    x, y, u, e, b, A, eps = q['x'], q['y'], q['u'], q['e'], q['b'], q['A'], q['eps']
    n, lam, sig = p['n'], p['lambda'], p['sigma']
    dx = x*(A - eps)
    dy = y*(-_SQRT32*lam*x - eps)
    du = u*(_SQRT32*sig*x + n*A - eps)
    de = e*(-2.0 - eps)
    db = b*(-1.5 - eps)
    return [dx, dy, du, de, db]


def Omega_DE(Y, p):
    x, y, u = Y[0], Y[1], Y[2]
    return p['alpha']*x*x + (2.0*p['n'] - 1.0)*u*u + y*y


def Omega_r(Y, p):
    return Y[3]*Y[3]


def Omega_b(Y, p):
    return Y[4]*Y[4]


def epsilon(Y, p):
    """ε = Ḣ/H²."""
    return _aux(Y, p)['eps']


def w_tot(Y, p):
    """w_eff = −1 − 2ε/3."""
    return -1.0 - 2.0*_aux(Y, p)['eps']/3.0


def w_DE(Y, p):
    x, y, u = Y[0], Y[1], Y[2]
    return (p['alpha']*x*x + u*u - y*y)/Omega_DE(Y, p)


def physical_conditions(Y, p):
    """Gn (sin ghost normalizado), c_s², Ω_m, Ω_dm, Ω_b, Ω_r. Para gráficos y análisis."""
    q = _aux(Y, p)
    norm = abs(p['alpha'])*q['x2'] + p['n']*(2.0*p['n'] - 1.0)*q['u2']
    return dict(Gn=q['D']/norm, cs2=q['PXx']/q['D'], Om=q['Om'], Odm=q['Odm'], Ob=q['b2'], Or=q['e2'])


# --- salvaguardas ---
def check_params(p):
    return (p['n'] > 1.0) and (p['qmodel'] in (0, 1, 2)) and (p['alpha'] != 0.0 or p['u0'] > 0.0)


def admissible(Y, p):
    """
    Condiciones físicas en cada paso del integrador (si falla alguna se aborta y la Theory
    devuelve logp = −inf):  sin ghost (Gn > 0),  c_s² ≥ 0,  0 ≤ Ω_dm,  Ω_m ≤ 1,  Ω_r ≤ 1.
    """
    q = _aux(Y, p)
    norm = abs(p['alpha'])*q['x2'] + p['n']*(2.0*p['n'] - 1.0)*q['u2']
    with np.errstate(divide='ignore', invalid='ignore'):
        Gn = q['D']/norm
        cs2 = q['PXx']/q['D']
    return bool((Gn > TOL_G) & (cs2 >= -TOL_CS)
                & (q['Odm'] >= -TOL_OM) & (q['Om'] <= 1.0 + TOL_OM)
                & (q['e2'] <= 1.0 + TOL_OM))


# Derivados hoy (z = 0). Firma f(Y, p), Y = estado hoy.
DERIVED = {
    'weff0': lambda Y, p: w_tot(Y, p),
    'wDE0':  lambda Y, p: w_DE(Y, p),
    'cs20':  lambda Y, p: _aux(Y, p)['PXx']/_aux(Y, p)['D'],
    'Omb0':  lambda Y, p: Omega_b(Y, p),
}

# Derivados sobre la trayectoria: la Theory evalúa la solución en Z = linspace(0, Z0, n_traj).
Z_REC = np.log10(1.0 + 1089.9)          # recombinación


def _Zgrid(Y):
    return np.linspace(0.0, model.Z0, Y.shape[1])


def _at_rec(Y, val):
    return float(np.interp(Z_REC, _Zgrid(Y), val))


def _dwm_rec(Y, p):
    """ρ_m(z*)/[ρ_m0 (1+z*)³] − 1 (DM + bariones): cuánta materia movió la interacción entre z* y hoy.
    Con β = 0 es 0. Los priors del CMB suponen ω_m(z*) = ω_m0."""
    q = _aux(Y, p)
    Z = _Zgrid(Y)
    E2 = q['e2'][0]*(10.0**Z)**4/q['e2']               # E² = Ω_r0 (1+z)⁴ / Ω_r(z)
    r = q['Om']*E2/(q['Om'][0]*(10.0**Z)**3)
    return float(np.interp(Z_REC, Z, r)) - 1.0


def _gn(Y, p):
    q = _aux(Y, p)
    return q['D']/(abs(p['alpha'])*q['x2'] + p['n']*(2.0*p['n'] - 1.0)*q['u2'])


def _Om0_rec(Y, p):
    """Ω_m0 'efectivo' de la recombinación: ρ_m(z*)/[ρ_c0 (1+z*)³] = Ω_m0 (1 + dwm_rec).
    Es el Ω_m que usa el CMB comprimido (z*_HS, r_s de Chen y R dependen de ω_m en z*):
    en el yaml, CMBDistancePriors con omegam_name: Om0_rec. Con β = 0 coincide con Ω_m0."""
    q = _aux(Y, p)
    return float(q['Om'][0]*(1.0 + _dwm_rec(Y, p)))


DERIVED_TRAJ = {
    'Gnmin':    lambda Y, p: float(np.min(_gn(Y, p))),
    'cs2min':   lambda Y, p: float(np.min(_aux(Y, p)['PXx']/_aux(Y, p)['D'])),
    'OmDE_rec': lambda Y, p: _at_rec(Y, _aux(Y, p)['OmDE']),     # cota CMB: Ω_e ≲ 0.0036
    'dwm_rec':  _dwm_rec,
    'Om0_rec':  _Om0_rec,
}


model = DynamicalModel(
    PARAMS, STATE, rhs, Omega_DE, Omega_r,
    w_tot=w_tot, w_DE=w_DE,
    rad_ic='e0',                 # radiación inicial: la calibra calibrar_IC_gd
    bar_ic='b0',                 # bariones: b0 desde e0 y ω_b (como el modelo PC)
    admissible=admissible,
    check_params=check_params,
    atol=ATOL,
    name='gdXn_dilatonic_gc')

model.export(globals())
