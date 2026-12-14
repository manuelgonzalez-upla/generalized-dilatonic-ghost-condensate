"""
cobaya_theory_gd.py — Theory de Cobaya para gd_Xn. Archivo nuevo: no reemplaza cobaya_theory.py ni
cobaya_theory_v2.py. Es la DynSysTheory del kit con lo que ya tienes repartido en otras carpetas:

  * bariones dinámicos (bar_ic, como PC): b0 no se pide a Cobaya; lo fija calibrar_IC_gd desde e0 y
    el MISMO ombh2 que usa r_drag, y se publica como derivado;
  * DERIVED      = {'nombre': f(Y, p)}  del módulo del modelo, evaluados hoy (como f(Q,φ));
  * DERIVED_TRAJ = {'nombre': f(Y, p)}  evaluados en Z = linspace(0, Z0, n_traj) (como f(Q,φ) v2).
    Todos se guardan siempre en all_derived, así una likelihood los puede pedir (p.ej. el CMB pide
    Om0_rec) aunque want_derived sea False.

Incluye LCDMTheory (misma radiación, mismo r_drag) para que ΛCDM use exactamente este archivo.

    theory:
      cosmo_manu_n.cobaya_theory_gd.DynSysTheory:
        model: cosmo_manu_n.cosmo_functions_gdXn
        rename: {lam: lambda, npow: n}
        placeholders: {mb0: 0.0}
"""
import importlib

import numpy as np
from cobaya.theory import Theory

from .calibrar_IC_gd import calibrar_IC
from . import rdrag_recom_f

C_KMS = 299792.458


def _scalar_safe(z):
    # Las likelihoods de Cobaya (BAO) llaman con z escalar y esperan forma (1,)
    return np.atleast_1d(np.asarray(z, dtype=float))


class _BackgroundInterface:
    def get_param(self, p):
        return self.current_state['all_derived'][p]

    def get_Hubble(self, z, units='km/s/Mpc'):
        H = self.current_state['H_sol'](_scalar_safe(z))
        if units == 'km/s/Mpc':
            return H
        if units == '1/Mpc':
            return H/C_KMS
        raise ValueError(f"unidades no soportadas: {units}")

    def get_comoving_radial_distance(self, z):
        return self.current_state['DM_sol'](_scalar_safe(z))

    def get_angular_diameter_distance(self, z):
        z = _scalar_safe(z)
        return self.current_state['DM_sol'](z)/(1.0 + z)


class DynSysTheory(_BackgroundInterface, Theory):
    model: str = 'cosmo_manu_n.cosmo_functions_gdXn'
    rename: dict = {}
    placeholders: dict = {}
    calibrate_radiation: bool = True
    Tcmb: float = 2.7255
    Neff: float = 3.046
    Yp: float = 0.24
    ombh2_name: str = 'ombh2'
    n_traj: int = 400

    # ------------------------------------------------------------------ setup
    def initialize(self):
        self.m = importlib.import_module(self.model) if isinstance(self.model, str) else self.model
        PARAMS = list(self.m.PARAMS)
        unknown = [k for k in list(self.rename.values()) + list(self.placeholders) if k not in PARAMS]
        if unknown:
            raise ValueError(f"{self.model}: {unknown} no están en PARAMS = {PARAMS}")

        self._rad_name = PARAMS[self.m.E0_INDEX] if self.m.E0_INDEX is not None else None
        if self.calibrate_radiation and self._rad_name is None:
            raise ValueError(f"{self.model}: calibrate_radiation requiere rad_ic en el modelo")
        iB = getattr(self.m, 'B0_INDEX', None)
        self._bar_name = PARAMS[iB] if iB is not None else None
        if self._bar_name and not self.calibrate_radiation:
            raise ValueError(f"{self.model}: bariones dinámicos (bar_ic) requieren calibrate_radiation")

        to_cobaya = {v: k for k, v in self.rename.items()}
        skip = set(self.placeholders)
        if self.calibrate_radiation:
            skip.add(self._rad_name)
        if self._bar_name:
            skip.add(self._bar_name)
        self._inputs = [(to_cobaya.get(k, k), i) for i, k in enumerate(PARAMS) if k not in skip]
        self._fixed = [(PARAMS.index(k), float(v)) for k, v in self.placeholders.items()]
        if self.calibrate_radiation:
            self._fixed.append((self.m.E0_INDEX, 0.0))       # valor ignorado: lo fija calibrar_IC
        if self._bar_name:
            self._fixed.append((iB, 0.0))                     # ídem para b0
        self._n = len(PARAMS)
        self._need_rdrag = False
        self._model_derived = dict(getattr(self.m, 'DERIVED', None) or {})
        self._model_derived_traj = dict(getattr(self.m, 'DERIVED_TRAJ', None) or {})
        self._Z_traj = np.linspace(0.0, self.m.Z0, int(self.n_traj))

    def get_can_support_params(self):
        return [n for n, _ in self._inputs] + [self.ombh2_name]

    def get_can_provide(self):
        return ['Hubble', 'angular_diameter_distance', 'comoving_radial_distance']

    def get_can_provide_params(self):
        derived = ['Om0', 'OmDE0', 'OmR0', 'rdrag']
        derived += [k for k in (self._rad_name, self._bar_name) if k]
        derived += list(self._model_derived) + list(self._model_derived_traj)
        return derived

    def must_provide(self, **requirements):
        for k, v in requirements.items():
            if k in ('Hubble', 'angular_diameter_distance', 'comoving_radial_distance'):
                z = np.atleast_1d((v or {}).get('z', [0.0]))
                lim = self.m.ZMAX_H if k == 'Hubble' else self.m.ZMAX_DM
                if z.max() > lim:
                    raise ValueError(f"{k}: se pide z = {z.max():g} > {lim:g} (máximo del modelo)")
            elif k == 'rdrag':
                self._need_rdrag = True
        return {}

    def get_requirements(self):
        return {}

    # ------------------------------------------------------------------ cálculo
    def _cosmo_params(self, params):
        p = [0.0]*self._n
        for name, i in self._inputs:
            p[i] = params[name]
        for i, v in self._fixed:
            p[i] = v
        return p

    def calculate(self, state, want_derived=True, **params):
        m = self.m
        p = self._cosmo_params(params)
        ombh2 = params.get(self.ombh2_name)

        # 0) calibración de la radiación inicial (y de b0, si hay bariones dinámicos)
        if self.calibrate_radiation:
            p, dyn_sol = calibrar_IC(p, model=m, Tcmb=self.Tcmb, Neff=self.Neff,
                                     ombh2=ombh2, return_sol=True)
        else:
            dyn_sol = m.solve_num(p)
        if dyn_sol is None:
            return False

        # 1) H(z) y D_M(z)
        H_sol, DM_sol = m.build_background(p, dyn_sol)
        if H_sol is None:
            return False

        OmDE0 = float(m.OmDE(dyn_sol.sol0, p))
        OmR0 = float(m.OmR(dyn_sol.sol0, p))
        Om0 = 1.0 - OmDE0 - OmR0

        # 2) r_drag con la H(z) del modelo (solo si alguna likelihood la pide)
        rdrag = np.nan
        if self._need_rdrag:
            rdrag = rdrag_recom_f.r_drag(Om0, p[m.H0_INDEX], ombh2, Hz=H_sol,
                                         Tcmb=self.Tcmb, Neff=self.Neff, Yp=self.Yp)
            if not np.isfinite(rdrag):
                return False

        state['H_sol'], state['DM_sol'] = H_sol, DM_sol
        state['cosmo_params'] = p
        derived = {'Om0': Om0, 'OmDE0': OmDE0, 'OmR0': OmR0, 'rdrag': rdrag}
        if self.calibrate_radiation:
            derived[self._rad_name] = p[m.E0_INDEX]
        if self._bar_name:
            derived[self._bar_name] = p[m.B0_INDEX]
        if self._model_derived or self._model_derived_traj:
            pd = m.params_dict(p)
            Y0 = np.asarray(dyn_sol.sol0, float)
            for k, f in self._model_derived.items():
                derived[k] = float(f(Y0, pd))
            if self._model_derived_traj:
                Yt = np.asarray(dyn_sol(self._Z_traj), float)
                for k, f in self._model_derived_traj.items():
                    derived[k] = float(f(Yt, pd))
        state['all_derived'] = derived
        if want_derived:
            state['derived'] = dict(derived)


class LCDMTheory(_BackgroundInterface, Theory):
    """ΛCDM plano con la misma radiación (lcdm_z3) y el mismo r_drag que DynSysTheory."""
    Tcmb: float = 2.7255
    Neff: float = 3.046
    Yp: float = 0.24
    ombh2_name: str = 'ombh2'

    def initialize(self):
        from . import cosmo_functions_lcdm_z3 as lcdm
        self.lcdm = lcdm
        self._need_rdrag = False

    def get_can_support_params(self):
        return ['H0', 'Om0', self.ombh2_name]

    def get_can_provide(self):
        return ['Hubble', 'angular_diameter_distance', 'comoving_radial_distance']

    def get_can_provide_params(self):
        return ['OmR0', 'OmL0', 'rdrag']

    def must_provide(self, **requirements):
        if 'rdrag' in requirements:
            self._need_rdrag = True
        return {}

    def calculate(self, state, want_derived=True, **params):
        lcdm = self.lcdm
        H0, Om0 = params['H0'], params['Om0']
        cp = [H0, 0.0, Om0]
        OmR0 = lcdm.omega_r_from(H0, self.Tcmb, self.Neff)
        if not (0.0 < Om0 < 1.0 - OmR0):
            return False

        def H_sol(z):
            return H0*lcdm.h_of_z(np.asarray(z, float), cp, Tcmb=self.Tcmb, Neff=self.Neff)

        DM_sol = lcdm.get_DM_solution(cp, Tcmb=self.Tcmb, Neff=self.Neff)
        if DM_sol is None:
            return False
        rdrag = np.nan
        if self._need_rdrag:
            rdrag = rdrag_recom_f.r_drag(Om0, H0, params[self.ombh2_name], Hz=H_sol,
                                         Tcmb=self.Tcmb, Neff=self.Neff, Yp=self.Yp)
            if not np.isfinite(rdrag):
                return False
        state['H_sol'], state['DM_sol'] = H_sol, DM_sol
        derived = {'OmR0': OmR0, 'OmL0': 1.0 - Om0 - OmR0, 'rdrag': rdrag}
        state['all_derived'] = derived
        if want_derived:
            state['derived'] = dict(derived)
