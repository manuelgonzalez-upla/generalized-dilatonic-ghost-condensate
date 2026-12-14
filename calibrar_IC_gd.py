"""
calibrar_IC_gd.py — calibrar_IC del kit + bariones dinámicos (bar_ic), como en el modelo PC.
Archivo nuevo: no reemplaza calibrar_IC.py. Lo usa cobaya_theory_gd.py.
"""
import numpy as np

from .cosmo_functions_lcdm_z3 import omega_r_from


def OmR0_std(H0, Tcmb=2.7255, Neff=3.046):
    """Ω_r0 estándar (fotones + neutrinos sin masa), la misma radiación que ΛCDM (lcdm_z3)."""
    return omega_r_from(H0, Tcmb, Neff)


def b_from_e0(e0, cosmo_params, model, ombh2, Tcmb=2.7255, Neff=3.046):
    """
    Condición inicial de los bariones, b_i (Ω_b = b²), desde la radiación inicial e_i.

    Bariones (∝ a^-3) y radiación (∝ a^-4) se conservan por separado si la interacción actúa
    solo sobre la DM. En el cociente se cancela H:
        b²/e² = ρ_b/ρ_r = (ω_b/ω_r) a   ->   b_i = e_i sqrt( ω_b / (ω_r (1+z_i)) ).
    ω_r = Ω_r0 h² depende solo de Tcmb y Neff (no de H0), así que con e_i calibrado
    (Ω_r0 = Ω_r0_std) se obtiene Ω_b0 = ω_b/h² sin root-finding adicional.
    """
    H0 = cosmo_params[model.H0_INDEX]
    omrh2 = OmR0_std(H0, Tcmb, Neff)*(H0/100.0)**2
    return e0*np.sqrt(ombh2/(omrh2*10.0**model.Z0))


def calibrar_IC(cosmo_params, model=None, Tcmb=2.7255, Neff=3.046, ombh2=None,
                tol=1e-7, maxiter=15, return_sol=False):
    """
    Calibra la radiación inicial e0 para que Ω_r0 = Ω_r0 estándar. Si el modelo declara
    bariones dinámicos (bar_ic, p.ej. 'b0'), fija además b0 desde e0 y ω_b (b_from_e0) en cada
    iteración, de modo que Ω_b0 = ω_b/h².

    cosmo_params : vector de parámetros del modelo. Los valores de e0 (y b0) se ignoran y no
                   se modifican en la entrada.
    model        : DynamicalModel (o módulo que lo exporte) con rad_ic.
    ombh2        : ω_b. Obligatorio si el modelo declara bar_ic; es el mismo que usa r_drag.

    Devuelve:
      return_sol=False -> e0                      (np.nan si falla)
      return_sol=True  -> (params_cal, dyn_sol)   ((None, None) si falla)

    Método: secante en q, con e0 = sqrt((1 - D_i)/(1 + e^{-q}/(1+z_i))), D_i = Ω_DE(z_i), que
    deja 1 - e0² - D_i para la materia (DM + bariones). Ver calibrar_IC.py del kit.
    """
    m = model
    if getattr(m, 'E0_INDEX', None) is None:
        raise ValueError("el modelo no define rad_ic (parámetro de radiación inicial)")
    iB = getattr(m, 'B0_INDEX', None)
    if iB is not None and ombh2 is None:
        raise ValueError("el modelo tiene bariones dinámicos (bar_ic): calibrar_IC necesita ombh2")
    fail = (None, None) if return_sol else np.nan

    p = list(cosmo_params)
    H0 = p[m.H0_INDEX]
    target = OmR0_std(H0, Tcmb, Neff)
    D_i = float(m.OmDE(m.initial_state(p), p))
    if not (D_i < 1.0) or not (target > 0.0):
        return fail
    zi1 = 10.0**m.Z0

    def run(q):
        p[m.E0_INDEX] = np.sqrt((1.0 - D_i)/(1.0 + np.exp(-q)/zi1))
        if iB is not None:
            p[iB] = b_from_e0(p[m.E0_INDEX], p, m, ombh2, Tcmb, Neff)
        ds = m.solve_num(p)
        if ds is None:
            return None, np.nan, np.nan
        OmR0 = m.OmR(ds.sol0, p)
        Om0 = 1.0 - m.OmDE(ds.sol0, p) - OmR0
        if not (np.isfinite(OmR0) and OmR0 > 0.0):
            return None, np.nan, np.nan
        return ds, np.log(OmR0/target), Om0

    def done(ds):
        return (list(p), ds) if return_sol else p[m.E0_INDEX]

    q0 = np.log(target/0.3)
    ds, f0, Om0 = run(q0)
    n = 1
    if not np.isfinite(f0):
        return fail
    if abs(f0) < tol:
        return done(ds)
    if not (Om0 > 0.0):
        return fail
    q1 = np.log(target/Om0)
    while n < maxiter:
        ds, f1, Om0 = run(q1)
        n += 1
        if not np.isfinite(f1):
            q1 = 0.5*(q0 + q1)
            continue
        if abs(f1) < tol:
            return done(ds)
        if f1 == f0:
            return fail
        q0, q1, f0 = q1, q1 - f1*(q1 - q0)/(f1 - f0), f1
    return fail
