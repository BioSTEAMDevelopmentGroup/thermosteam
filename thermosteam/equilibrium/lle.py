# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2023, Yoel Cortes-Pena <yoelcortes@gmail.com>
# 
# This module is under the UIUC open-source license. See 
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
"""
from numba import njit
from ..utils import Cache
from .equilibrium import Equilibrium
from ..exceptions import NoEquilibrium
from .binary_phase_fraction import phase_fraction
from .tangential_plane_stability import lle_tangential_plane_analysis
from scipy.optimize import shgo, differential_evolution
import flexsolve as flx
import numpy as np

__all__ = ('LLE', 'LLECache')

# Note: Functions that take an activity coefficient function (f_gamma) have
# non-jitted versions (with a "_py" suffix) for activity coefficients that
# require python objects (i.e., do not implement f and args).

@njit(cache=True)
def gibbs_free_energy_of_liquid(mol_L, xgamma):
    xgamma[xgamma <= 0] = 1
    g_mix = (mol_L * np.log(xgamma)).sum()
    return g_mix

def lle_objective_function_py(mol_L, mol, T, f_gamma, gamma_args):
    mol_l = mol - mol_L
    total_mol_l = mol_l.sum()
    if total_mol_l == 0.:
        g_mix_l = 0.
    else:
        x = mol_l / total_mol_l
        xgamma_l = x * f_gamma(x, T, *gamma_args)
        g_mix_l = gibbs_free_energy_of_liquid(mol_l, xgamma_l)
    total_mol_L = mol_L.sum()
    if total_mol_L == 0.:
        g_mix_L = 0.
    else:
        x = mol_L / total_mol_L
        xgamma_L = x * f_gamma(x, T, *gamma_args)
        g_mix_L = gibbs_free_energy_of_liquid(mol_L, xgamma_L)
    g_mix = g_mix_l + g_mix_L
    return g_mix

lle_objective_function = njit(cache=True)(lle_objective_function_py)

def psuedo_equilibrium_inner_loop_py(logKgammay, z, T, n, f_gamma, gamma_args, phi):
    logKgammay_new = logKgammay.copy()
    K = np.exp(logKgammay[:n])
    x = z/(1. + phi * (K - 1.))
    x[x < 0] = 1e-64
    x = x / x.sum()
    gammay = logKgammay[n:]
    gammay[gammay < 0] = 1e-64
    gammax = f_gamma(x, T, *gamma_args)
    K = gammax / gammay 
    y = K * x
    y /= y.sum()
    gammay = f_gamma(y, T, *gamma_args)
    K = gammax / gammay
    logKgammay_new[:n] = np.log(K)
    logKgammay_new[n:] = gammay
    return logKgammay_new

psuedo_equilibrium_inner_loop = njit(cache=True)(psuedo_equilibrium_inner_loop_py)

def pseudo_equilibrium_outer_loop(logKgammayphi, z, T, n, f_gamma, gamma_args, inner_loop_options):
    logKgammayphi_new = logKgammayphi.copy()
    logKgammay = logKgammayphi[:-1]
    phi = logKgammayphi[-1]
    args=(z, T, n, f_gamma, gamma_args)
    if gamma_args == (): # Must be a Python object
        inner_loop = psuedo_equilibrium_inner_loop_py
    else:
        inner_loop = psuedo_equilibrium_inner_loop
    logKgammay = flx.aitken(
        inner_loop, logKgammay,
        args=(*args, phi), **inner_loop_options,
    )
    K = np.exp(logKgammay[:n])
    try:
        phi = phase_fraction(z, K, phi)
    except (ZeroDivisionError, FloatingPointError):
        raise NoEquilibrium
    if np.isnan(phi): raise NoEquilibrium
    if phi > 1: phi = 1 - 1e-16
    if phi < 0: phi = 1e-16
    logKgammayphi_new[:-1] = logKgammay
    logKgammayphi_new[-1] = phi
    return logKgammayphi_new

def pseudo_equilibrium(K, phi, z, T, n, f_gamma, gamma_args, inner_loop_options, outer_loop_options):
    phi = phase_fraction(z, K, phi)
    try:
        x = z/(1. + phi * (K - 1.))
    except:
        x = np.ones(n)
    x /= x.sum()
    y = K * x
    logKgammayphi = np.zeros(2*n + 1)
    logKgammayphi[:n] = np.log(K)
    logKgammayphi[n:-1] = f_gamma(y, T, *gamma_args)
    logKgammayphi[-1] = phi
    try:
        logKgammayphi = flx.aitken(
            pseudo_equilibrium_outer_loop, logKgammayphi,
            args=(z, T, n, f_gamma, gamma_args, inner_loop_options),
            **outer_loop_options,
        )
    except NoEquilibrium:
        return z
    phi = logKgammayphi[-1]
    if 0 < phi < 1:
        K = np.exp(logKgammayphi[:n])
        return z/(1. + phi * (K - 1.)) * (1 - phi)
    else:
        return z

# Light weight
def _second_liquid_guess(gamma, z, y, T, P, npoints=25):
    # Given a trial phase `y` (e.g., from tangent plane stability analysis),
    # the conjugate phase must lie on the line from `y` through `z` (by mass
    # balance): x(t) = z + t * (z - y). Pick the point of minimum tangent
    # plane distance along that line as the initial guess.
    d = z - y
    negative = d < 0.
    tmax = (z[negative] / -d[negative]).min() if negative.any() else 1e3
    logfz = np.log(z * gamma(z, T, P) + 1e-30)
    best_value = np.inf
    best_x = None
    best_t = None
    for t in tmax * np.linspace(0.02, 0.98, npoints):
        x = z + t * d
        x[x < 1e-64] = 1e-64
        x /= x.sum()
        value = np.dot(x, np.log(x * gamma(x, T, P) + 1e-30) - logfz)
        if value < best_value:
            best_value = value
            best_x = x
            best_t = t
    phi = best_t / (1. + best_t) # Fraction of feed in phase y
    return best_x, phi

def _solve_lle_from_candidate(gamma, z, y, T, P, activity_tol):
    # Return (x, y, phi), where phi is the fraction of z in y, or None if no
    # nontrivial solution is found from the trial phase y.
    y = y.copy() # Candidate may be a sample
    y[y < 1e-64] = 1e-64
    y /= y.sum()
    x, phi = _second_liquid_guess(gamma, z, y, T, P)
    guess = (x, y, phi)
    try:
        solution = _lle_successive_substitution(gamma, z, x, y, phi, T, P)
    except:
        # Includes trivial solutions; retry with pseudo-equilibrium method
        try: return _lle_pseudo_equilibrium(gamma, z, *guess, T, P)
        except: return None
    x, y, phi = solution
    # Refine with pseudo-equilibrium method if activities do not match
    if np.abs(x * gamma(x, T, P) - y * gamma(y, T, P)).max() > activity_tol:
        try: return _lle_pseudo_equilibrium(gamma, z, *solution, T, P)
        except:
            try: return _lle_pseudo_equilibrium(gamma, z, *guess, T, P)
            except: pass
    return solution

def solve_lle_phase(gamma, z, T, P, sample=None, activity_tol=1e-9, samples=None):
    """
    Return the composition and phase fraction of the dominant liquid phase
    at liquid-liquid equilibrium. If `z` is stable as a single liquid phase,
    `z` and 1 are returned. Trial compositions (`sample` or `samples`) are
    tried first as candidates for the second liquid.

    """
    z_total = z.sum()
    z = z / z_total
    if samples is None: samples = None if sample is None else (sample,)
    # A candidate may lead to liquids that are not at equilibrium; keep 
    # the liquids with the closest activities and stop once they match.
    solution = None
    error = np.inf
    for y in lle_tangential_plane_analysis(gamma, z, T, P, samples):
        candidate = _solve_lle_from_candidate(gamma, z, y, T, P, activity_tol)
        if candidate is None: continue
        x, y, phi = candidate
        candidate_error = np.abs(x * gamma(x, T, P) - y * gamma(y, T, P)).max()
        if candidate_error < error:
            solution = candidate
            error = candidate_error
        if error <= activity_tol: break
    if solution is None: return z, 1.
    x, y, phi = solution
    # Return the dominant phase for consistency
    ϕ = 1. - phi # Fraction of feed in phase x
    if ϕ < 0.5:
        w = z - ϕ * x
        w[w < 0.] = 0.
        x = w / w.sum()
        ϕ = 1. - ϕ
    return x, ϕ

def _lle_pseudo_equilibrium(gamma, z, x, y, phi, T, P):
    # Pseudo-equilibrium method, where phi is the fraction of z in y.
    # Raises NoEquilibrium if the result is trivial. 
    K = gamma(x, T, P) / gamma(y, T, P) # K = y / x
    K[K <= 0] = 1e-12
    mol = pseudo_equilibrium(
        K, phi, z, T, z.size, gamma.f, gamma.args,
        LLE.pseudo_equilibrium_inner_loop_options,
        LLE.pseudo_equilibrium_outer_loop_options,
    )
    total = mol.sum()
    if mol is z or not 0. < total < 1.:
        raise NoEquilibrium('trivial solution')
    x = mol / total
    phi = 1. - total
    y = (z - mol) / phi
    y[y < 0.] = 0.
    y /= y.sum()
    if np.abs(x - y).sum() < 1e-6: raise NoEquilibrium('trivial solution')
    return x, y, phi

def _lle_successive_substitution(gamma, z, x, y, phi, T, P,
                                 maxiter=200, tol=1e-12):
    # Successive substitution with Anderson acceleration on log(K),
    # where K = y / x = gamma(x) / gamma(y) and phi is the fraction of z in y.
    # If the iteration breaks down, the last valid guess is returned.
    # Raises NoEquilibrium only if the result is trivial.
    last = [x, y, phi]

    def update(logK):
        K = np.exp(logK)
        f = phase_fraction(z, K, last[2])
        if not 0. < f < 1.: raise NoEquilibrium('trivial solution')
        x = z / (1. + f * (K - 1.))
        y = K * x
        x /= x.sum()
        y /= y.sum()
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise NoEquilibrium('invalid composition')
        last[:] = x, y, f
        return np.log(gamma(x, T, P) / gamma(y, T, P))

    logK = np.log(gamma(x, T, P) / gamma(y, T, P))
    logK = flx.anderson(update, logK, xtol=tol, rtol=0., maxiter=maxiter,
                        checkiter=False, checkconvergence=False)
    update(logK)
    x, y, f = last
    if np.abs(x - y).sum() < 1e-6: raise NoEquilibrium('trivial solution')
    return x, y, f

def solve_lle_mol(gamma, z, T, P, sample=None, phi=1):
    return solve_lle_phase(gamma, z, T, P, sample)[0]

def solve_lle_phases(lle, index, z, T, P):
    """
    Perform liquid-liquid equilibrium on composition `z` (of chemicals at
    `index`) using an LLE object. Return the composition of the dominant
    liquid, the composition of the other liquid, and the fraction of `z` in
    the dominant liquid. If `z` is a single liquid, the other liquid is None
    and the fraction is 1.

    """
    imol = lle.imol
    imol.empty()
    imol['l'][index] = z
    lle(T, P)
    a = imol['L'][index]
    b = imol['l'][index]
    A = a.sum()
    B = b.sum()
    if A < B: a, b, A, B = b, a, B, A
    if B <= 0.: return z / z.sum(), None, 1.
    return a / A, b / B, A / (A + B)


class LLE(Equilibrium, phases='lL'):
    """
    Create a LLE object that performs liquid-liquid equilibrium when called.
    The SHGO (simplicial homology global optimization) alogorithm [1]_ is used to find the 
    solution that globally minimizes the gibb's free energy of both phases.
        
    Parameters
    ----------
    imol=None : :class:`~thermosteam.indexer.MaterialIndexer`, optional
        Molar chemical phase data is stored here.
    thermal_condition=None : :class:`~thermosteam.ThermalCondition`, optional
        The temperature and pressure used in calculations are stored here.
    thermo=None : :class:`~thermosteam.Thermo`, optional
        Themodynamic property package for equilibrium calculations.
        Defaults to `thermosteam.settings.get_thermo()`.
    
    Examples
    --------
    >>> from thermosteam import indexer, equilibrium, settings
    >>> settings.set_thermo(['Water', 'Ethanol', 'Octane', 'Hexane'], cache=True)
    >>> imol = indexer.MolarFlowIndexer(
    ...             l=[('Water', 304), ('Ethanol', 30)],
    ...             L=[('Octane', 40), ('Hexane', 1)]
    ... )
    >>> lle = equilibrium.LLE(imol)
    >>> lle(T=360, top_chemical='Octane')
    >>> lle
    LLE(imol=MolarFlowIndexer(
            L=[('Water', 2.671), ('Ethanol', 2.284), ('Octane', 39.92), ('Hexane', 0.9885)],
            l=[('Water', 301.3), ('Ethanol', 27.72), ('Octane', 0.07884), ('Hexane', 0.01154)]),
        thermal_condition=ThermalCondition(T=360.00, P=101325))
    
    References
    ----------
    .. [1] Endres, SC, Sandrock, C, Focke, WW (2018) “A simplicial homology 
           algorithm for lipschitz optimisation”, Journal of Global Optimization.
    
    """
    __slots__ = ('mol_cache_tol',
                 'T_cache_tol',
                 'method',
                 'TPSA',
                 '_z_mol',
                 '_T',
                 '_lle_chemicals',
                 '_IDs',
                 '_K',
                 '_gamma_y',
                 '_phi'
    )
    default_method = 'pseudo equilibrium'
    shgo_options = dict(f_tol=1e-6, minimizer_kwargs=dict(f_tol=1e-6))
    differential_evolution_options = {'seed': 0,
                                      'popsize': 12,
                                      'tol': 1e-6}
    pseudo_equilibrium_outer_loop_options = dict(
        xtol=1e-12, rtol=1e-12, maxiter=100, checkiter=False, 
        checkconvergence=False, convergenceiter=10,
    )
    pseudo_equilibrium_inner_loop_options = dict(
        xtol=1e-9, rtol=1e-9, maxiter=20, checkiter=False,
        checkconvergence=False, convergenceiter=5,
    )
    #: Maximum absolute difference in molar composition from the last
    #: solved feed for reusing the last solution.
    default_mol_cache_tol = 1e-6
    #: Maximum absolute difference in temperature [K] from the last solved
    #: feed for reusing the last solution.
    default_T_cache_tol = 1e-3

    def __init__(self, imol=None, thermal_condition=None, thermo=None,
                 mol_cache_tol=None,
                 T_cache_tol=None,
                 method=None):
        super().__init__(imol, thermal_condition, thermo)
        self.mol_cache_tol = (
            self.default_mol_cache_tol
            if mol_cache_tol is None else
            mol_cache_tol
        )
        self.T_cache_tol = (
            self.default_T_cache_tol
            if T_cache_tol is None else
            T_cache_tol
        )
        self.method = self.default_method if method is None else method
        self._lle_chemicals = None
        self._K = None
        self._phi = None
    
    def __call__(self, T, P=None, top_chemical=None, update=True, use_cache=True):
        """
        Perform liquid-liquid equilibrium.

        Parameters
        ----------
        T : float
            Operating temperature [K].
        P : float, optional
            Operating pressure [Pa].
        top_chemical : str, optional
            Identifier of chemical that will be favored in the "LIQUID" phase.
        update : bool, optional
            Whether to update material flows, temperature and pressure. If False,
            returns the chemicals in liquid-liquid equilibrium, 
            partition coefficients, and phase fraction.
            
        """
        imol = self._imol
        if update:
            thermal_condition = self._thermal_condition
            thermal_condition.T = T
            if P: thermal_condition.P = P
        else:
            old_data = imol.data.copy()
        mol_lL, index, lle_chemicals = self.get_liquid_mol_data()
        F_mol = mol_lL.sum()
        N = mol_lL.size
        if not N: return 
        if top_chemical is None:
            top_chemical_index = mol_lL.argmax()
        else:
            for top_chemical_index, chemical in enumerate(lle_chemicals):
                if chemical.ID == top_chemical: break
            else:
                top_chemical_index = index[mol_lL.argmax()]
        if F_mol and len(lle_chemicals) > 1:
            z_mol = mol_lL / F_mol # Normalize first
            cache_hit = False
            if (use_cache and self._lle_chemicals == lle_chemicals):
                # Compare against the last state that was actually solved
                # (cache keys are not updated on hits to prevent drift).
                if (abs(T - self._T) < self.T_cache_tol
                    and np.abs(self._z_mol - z_mol).max() < self.mol_cache_tol):
                    cache_hit = True
                    K = self._K 
                    self._phi = phi = phase_fraction(z_mol, K, self._phi)
                    if phi >= 1.:
                        mol_L = z_mol
                    else:
                        y = z_mol * K / (phi * K + (1 - phi))
                        mol_L = y * phi
                else:
                    mol_L = self.solve_lle_liquid_mol(z_mol, T, lle_chemicals)
            else:
                self._K = None
                self._gamma_y = None
                self._phi = None
                mol_L = self.solve_lle_liquid_mol(z_mol, T, lle_chemicals)
            mol_l = z_mol - mol_L
            MW = self.chemicals.MW[index]
            mass_L = mol_L * MW
            mass_l = mol_l * MW
            ML = mass_L.sum()
            Ml = mass_l.sum()
            if ML and Ml:
                C_L = mass_L[top_chemical_index] / ML
                C_l = mass_l[top_chemical_index] / Ml
                if C_L < C_l: mol_l, mol_L = mol_L, mol_l
            elif Ml:
                mol_l, mol_L = mol_L, mol_l
            F_mol_l = mol_l.sum()
            F_mol_L = mol_L.sum()
            if not F_mol_L:
                mol_l, mol_L = mol_L, mol_l
                self._K = 1e16 * np.ones(N)
                self._gamma_y = np.ones(N)
                self._phi = 1.
            elif not F_mol_l:
                self._K = 1e16 * np.ones(N)
                self._gamma_y = np.ones(N)
                self._phi = 1.
            else:
                x_mol_l = mol_l / F_mol_l
                x_mol_L = mol_L / F_mol_L
                x_mol_l[x_mol_l < 1e-16] = 1e-16
                K = x_mol_L / x_mol_l
                gamma = self.thermo.Gamma(lle_chemicals)
                self._K = K
                self._gamma_y = gamma(x_mol_L, T)
                self._phi = F_mol_L / (F_mol_L + F_mol_l)
            self._lle_chemicals = lle_chemicals
            if not cache_hit:
                self._z_mol = z_mol
                self._T = T
            if not update: 
                imol.data[:] = old_data
                return self._lle_chemicals, self._K, self._gamma_y, self._phi
            imol['l'][index] = mol_l * F_mol
            imol['L'][index] = mol_L * F_mol
        elif not update: 
            mol_l = z_mol
            mol_L = np.zeros(N)
            MW = self.chemicals.MW[index]
            C_L = mol_L[top_chemical_index]
            C_l = mol_l[top_chemical_index]
            if C_L < C_l: mol_l, mol_L = mol_L, mol_l
            F_mol_L = mol_L.sum()
            if F_mol_L:
                K = 1e16 * np.ones(N)
                phi = 1.
            else:
                K = np.zeros(N)
                phi = 0.
            gamma_y = np.ones(N)
            imol.data[:] = old_data
            return lle_chemicals, K, gamma_y, phi
        
    def solve_lle_liquid_mol(self, z, T, lle_chemicals):
        gamma = self.thermo.Gamma(lle_chemicals)
        f_gamma = gamma.f
        gamma_args = gamma.args
        method = self.method
        n = z.size
        if method == 'pseudo equilibrium':
            if self._K is not None and 0 < self._phi < 1:
                K = self._K
                phi = self._phi
                x = z / (1. + phi * (K - 1.))
                x /= x.sum()
                y = x * K
                y /= y.sum()
                samples = [x, y]
            else:
                samples = ()
            # Cached liquid compositions are the first stability candidates
            x, ϕ = solve_lle_phase(gamma, z, T, 101325, samples=samples)
            return ϕ * x
        index = np.argmax(z * np.array([i.MW for i in lle_chemicals]))
        args = (z, T, f_gamma, gamma_args)
        if f_gamma is gamma:
            f = lle_objective_function_py
        else:
            f = lle_objective_function
        bounds = np.zeros([n, 2])
        bounds[:, 1] = z
        bounds[index, 1] = 0.5 * z[index] # Remove symmetry
        if method == 'shgo':
            result = shgo(
                f, bounds, args,
                options=self.shgo_options
            )
            if not result.success or (result.x == 0.).all():
                result = differential_evolution(
                    f, bounds, args,
                    **self.differential_evolution_options
                )
            return result.x
        elif method == 'differential evolution':
            result = differential_evolution(
                f, bounds, args,
                **self.differential_evolution_options
            )
            return result.x
        else:
            raise ValueError(f"invalid method {repr(method)}")
    
    def get_liquid_mol_data(self):
        # Get flow rates
        imol = self._imol
        imol['L'] = mol =  imol['l'] + imol['L']
        imol['l'] = 0
        index = self.chemicals.get_lle_indices(mol.nonzero_keys())
        mol = mol[index]
        chemicals = self.chemicals.tuple
        lle_chemicals = [chemicals[i] for i in index]
        return mol, index, lle_chemicals

class LLECache(Cache): load = LLE
del Cache, njit, Equilibrium
