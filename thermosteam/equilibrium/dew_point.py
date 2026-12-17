# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2023, Yoel Cortes-Pena <yoelcortes@gmail.com>
# 
# This module is under the UIUC open-source license. See 
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
"""
import numpy as np
import flexsolve as flx
from .. import functional as fn
from ..exceptions import InfeasibleRegion
from .._settings import settings
from .domain import vle_domain, pseudo_vapor_pressures
from .activity_coefficients import EOSActivityCoefficients
from .lle import LLE, solve_lle_phases
from .composition import solve_equilibrium_composition

__all__ = ('DewPoint',)

# %% Dew point values container

class DewPointValues:
    __slots__ = ('T', 'P', 'IDs', 'z', 'x', 'residual')
    
    def __init__(self, T, P, IDs, z, x, residual=0.):
        self.residual = residual
        self.T = T
        self.P = P
        self.IDs = IDs
        self.z = z
        self.x = x
        
    @property
    def y(self): return self.z
        
    def __repr__(self):
        return f"{type(self).__name__}(T={self.T:.2f}, P={self.P:.0f}, IDs={self.IDs}, z={self.z}, x={self.x})"


class ReactiveDewPointValues:
    __slots__ = ('T', 'P', 'IDs', 'z0', 'dz', 'y', 'x')
    
    def __init__(self, T, P, IDs, z0, dz, y, x):
        self.T = T
        self.P = P
        self.IDs = IDs
        self.z0 = z0
        self.dz = dz
        self.y = y
        self.x = x
        
    def __repr__(self):
        return f"{type(self).__name__}(T={self.T:.2f}, P={self.P:.0f}, IDs={self.IDs}, z0={self.z0}, dz={self.dz}, y={self.y}, x={self.x})"


# %% Dew point calculation

class DewPoint:
    """
    Create a DewPoint object that returns dew point values when called with a 
    composition and either a temperture (T) or pressure (P).
    
    Parameters
    ----------
    chemicals=None : Iterable[:class:`~thermosteam.Chemical`], optional
    
    thermo=None : :class:`~thermosteam.Thermo`, optional
    
    Examples
    --------
    >>> import thermosteam as tmo
    >>> chemicals = tmo.Chemicals(['Water', 'Ethanol'], cache=True)
    >>> tmo.settings.set_thermo(chemicals)
    >>> DP = tmo.equilibrium.DewPoint(chemicals)
    >>> # Solve for dew point at constant temperautre
    >>> molar_composition = (0.5, 0.5)
    >>> dp = DP(z=molar_composition, T=355)
    >>> dp
    DewPointValues(T=355.00, P=92008, IDs=('Water', 'Ethanol'), z=[0.5 0.5], x=[0.849 0.151])
    >>> # Note that the result is a DewPointValues object which contain all results as attibutes
    >>> (dp.T, round(dp.P), dp.IDs, dp.z, dp.x)
    (355, 92008, ('Water', 'Ethanol'), array([0.5, 0.5]), array([0.849, 0.151]))
    >>> # Solve for dew point at constant pressure
    >>> DP(z=molar_composition, P=2*101324)
    DewPointValues(T=376.25, P=202648, IDs=('Water', 'Ethanol'), z=[0.5 0.5], x=[0.83 0.17])

    """
    __slots__ = ('chemicals', 'phi_g', 'phi_l', 'gamma', 'IDs', 
                 'pcf', 'Psats', 'Tmin', 'Tmax', 'Pmin', 'Pmax',
                 'thermo', '_lle', '_lle_index', '_residual')
    _cached = {}
    maxiter = 50
    T_tol = 1e-9
    P_tol = 1e-3
    residual_tol = 1e-3 # Maximum error in sum of liquid composition
    lle_maxiter = 5 # Maximum attempts to find the stable liquid root
    Tmin_factor = 0.1
    Tmax_factor = 10
    Pmin_factor = 0.1 
    Pmax_factor = 10
    
    def __new__(cls, chemicals=None, thermo=None):
        thermo = settings.get_default_thermo(thermo)
        if chemicals is None:
            chemicals = thermo.chemicals.tuple
        else:
            chemicals = tuple(chemicals)
        key = (chemicals, thermo.Gamma, thermo.Phi, thermo.PCF)
        cached = cls._cached
        if key in cached:
            return cached[key]
        else:
            self = super().__new__(cls)
            self.IDs = tuple([i.ID for i in chemicals])
            if issubclass(thermo.Gamma, EOSActivityCoefficients): # Use phi-phi
                self.phi_l = thermo.Phi(chemicals, 'l')
                self.gamma = None
                # Vapor pressures are only initial guesses and bounds,
                # which must be realistic for supercritical chemicals
                self.Psats = Psats = pseudo_vapor_pressures(chemicals)
            else:
                self.phi_l = None
                self.gamma = thermo.Gamma(chemicals)
                self.Psats = Psats = [i.Psat for i in chemicals]
            self.phi_g = thermo.Phi(chemicals, 'g')
            self.pcf = thermo.PCF(chemicals)
            Tmin, Tmax = vle_domain(chemicals)
            self.Tmin = Tmin
            self.Tmax = Tmax
            self.Pmin = min([i(Tmin) for i in Psats])
            self.Pmax = max([i(Tmax) for i in Psats])
            self.chemicals = chemicals
            self.thermo = thermo
            self._lle = None
            cached[key] = self
            return self

    def _lle_phases(self, z, T, P):
        # Liquid-liquid equilibrium with an LLE object (created on first use)
        lle = self._lle
        if lle is None:
            self._lle = lle = LLE(thermo=self.thermo)
            self._lle_index = self.thermo.chemicals.indices(self.IDs)
        return solve_lle_phases(lle, self._lle_index, z, T, P)
    
    def _solve_x(self, x_g, T, P, x):
        gamma = self.gamma
        if gamma is None:
            return solve_equilibrium_composition(x, x_g, T, P, self.phi_l, ())
        else:
            return solve_equilibrium_composition(x, x_g, T, P, gamma.f, gamma.args)
    
    def _T_error_phi(self, T, P, z, x):
        if T <= 0: raise InfeasibleRegion('negative temperature')
        x_phi = self.phi_g(z, T, P) * z
        x[:] = self._solve_x(x_phi, T, P, x)
        return 1 - x.sum()
    
    def _T_error_gamma(self, T, P, z, zP, x):
        if T <= 0: raise InfeasibleRegion('negative temperature')
        Psats = np.array([i(T) for i in self.Psats])
        Psats[Psats < 1e-16] = 1e-16 # Prevent floating point error
        phi_g = self.phi_g(z, T, P)
        pcf = self.pcf(T, P, Psats)
        x_gamma = phi_g * zP / Psats / pcf
        x[:] = self._solve_x(x_gamma, T, P, x)
        return 1 - x.sum()
    
    def _T_error_reactive_gamma(self, T, P, z, dz, y, x, gas_conversion, scale):
        if T <= 0: raise InfeasibleRegion('negative temperature')
        dz[:] = gas_conversion(z, T, P, 'g', scale)
        y[:] = z + dz
        y[y <= 0.] = 1e-64 # Reactions cannot leave a negative amount
        y /= y.sum()
        Psats = np.array([i(T) for i in self.Psats])
        Psats[Psats < 1e-16] = 1e-16 # Prevent floating point error
        phi_g = self.phi_g(y, T, P)
        pcf = self.pcf(T, P, Psats)
        x_gamma = phi_g * y * P / Psats / pcf
        x[:] = self._solve_x(x_gamma, T, P, x)
        return 1 - x.sum()
    
    def _T_error_ideal(self, T, zP, x):
        Psats = np.array([i(T) for i in self.Psats])
        Psats[Psats < 1e-16] = 1e-16 # Prevent floating point error
        x[:] = zP / Psats
        return 1 - x.sum()
    
    def _P_error_phi(self, P, T, z, x):
        if P <= 0: raise InfeasibleRegion('negative pressure')
        x_phi = z * self.phi_g(z, T, P)
        x[:] = self._solve_x(x_phi, T, P, x)
        return 1 - x.sum()
    
    def _P_error_gamma(self, P, T, z, z_over_Psats, Psats, x):
        if P <= 0: raise InfeasibleRegion('negative pressure')
        x_gamma = z_over_Psats * P * self.phi_g(z, T, P) / self.pcf(T, P, Psats)
        x[:] = self._solve_x(x_gamma, T, P, x)
        return 1 - x.sum()
    
    def _P_error_reactive_gamma(self, P, T, Psats, z, dz, y, x, gas_conversion, scale):
        if P <= 0: raise InfeasibleRegion('negative pressure')
        dz[:] = gas_conversion(z, T, P, 'g', scale)
        y[:] = z + dz
        y[y <= 0.] = 1e-64 # Reactions cannot leave a negative amount
        y /= y.sum()
        x_gamma = y / Psats * P * self.phi_g(y, T, P) / self.pcf(T, P, Psats)
        x[:] = self._solve_x(x_gamma, T, P, x)
        return 1 - x.sum()
    
    def residual(self, T, P, z, x):
        # Sum of absolute residuals of the fugacity balances (liquid fugacity
        # with the normalized liquid composition minus vapor fugacity, 
        # divided by P) and the mass balance (unnormalized liquid composition).
        x_norm = x.copy()
        x_norm[x_norm < 1e-32] = 1e-32
        x_norm /= x_norm.sum()
        phi_g = self.phi_g(z, T, P)
        gamma = self.gamma
        if gamma is None:
            residuals = x_norm * self.phi_l(x_norm, T, P=P) - z * phi_g
        else:
            Psats = np.array([i(T) for i in self.Psats])
            Psats[Psats < 1e-16] = 1e-16 # Prevent floating point error
            pcf = self.pcf(T, P, Psats)
            gammas = gamma.f(x_norm, T, *gamma.args, P=P)
            residuals = x_norm * gammas * Psats * pcf / P - z * phi_g
        return np.abs(residuals).sum() + abs(1 - x.sum())
    
    def _Tx_ideal(self, zP):
        f = self._T_error_ideal
        Tmin = self.Tmin + 10.
        Tmax = self.Tmax - 10.
        x = zP.copy() 
        args = (zP, x)
        fmin = f(Tmin, *args)
        if fmin > 0.: return Tmin, x
        fmax = f(Tmax, *args)
        if fmax < 0.: return Tmax, x
        T = flx.IQ_interpolation(f, Tmin, Tmax, fmin, fmax, 
                                 None, self.T_tol, 5e-12, args,
                                 checkiter=False, checkbounds=False,
                                 maxiter=self.maxiter)
        return T, x
    
    def _Px_ideal(self, z_over_Psats):
        P = 1. / z_over_Psats.sum()
        x = z_over_Psats * P
        return P, x
    
    def _solve_T(self, f, args, x, T_guess0, T_guess1):
        try:
            T = flx.aitken_secant(f, T_guess0, T_guess1,
                                  self.T_tol, 5e-12, args,
                                  maxiter=self.maxiter,
                                  checkiter=False)
            # The secant method is not bounded and may converge to a root
            # outside the domain of vapor-liquid equilibrium (e.g., with an
            # equation of state, above the critical temperature of all chemicals)
            if not self.Tmin <= T <= self.Tmax:
                raise RuntimeError('dew point temperature is out of bounds')
        except (RuntimeError, InfeasibleRegion, FloatingPointError):
            Tmin = max(self.Tmin_factor * T_guess0, self.Tmin)
            Tmax = min(self.Tmax_factor * T_guess0, self.Tmax)
            # Hold the liquid compositions at the bounds in case the solver 
            # returns a bound without evaluating it again
            y_min = f(Tmin, *args)
            x_min = x.copy()
            y_max = f(Tmax, *args)
            x_max = x.copy()
            T = flx.IQ_interpolation(f, Tmin, Tmax, y_min, y_max,
                                     T_guess0, self.T_tol, 5e-12, args,
                                     checkiter=False, checkbounds=False,
                                     maxiter=self.maxiter)
            if T == Tmin: x[:] = x_min
            elif T == Tmax: x[:] = x_max
        return T

    def _solve_P(self, f, args, x, P_guess0, P_guess1):
        try:
            P = flx.aitken_secant(f, P_guess0, P_guess1, self.P_tol, 5e-12, args,
                                  checkiter=False, maxiter=self.maxiter)
        except (RuntimeError, InfeasibleRegion, FloatingPointError):
            Pmin = max(self.Pmin_factor * P_guess0, self.Pmin)
            Pmax = min(self.Pmax_factor * P_guess0, self.Pmax)
            # Hold the liquid compositions at the bounds in case the solver 
            # returns a bound without evaluating it again
            y_min = f(Pmin, *args)
            x_min = x.copy()
            y_max = f(Pmax, *args)
            x_max = x.copy()
            P = flx.IQ_interpolation(f, Pmin, Pmax, y_min, y_max,
                                     P_guess0, self.P_tol, 5e-12, args,
                                     checkiter=False, checkbounds=False,
                                     maxiter=self.maxiter)
            if P == Pmin: x[:] = x_min
            elif P == Pmax: x[:] = x_max
        return P

    # With liquid-liquid immiscibility, x * gamma(x) = f_vapor has multiple
    # roots. The dew point is the first liquid to form (highest T at given P;
    # lowest P at given T). The liquids from LLE of the vapor composition
    # (where no component is a trace) are guesses for these roots. Any root
    # that is an unstable liquid splits into two liquids (by LLE), each of
    # which is a guess for the root that forms first. So, the order is:
    # (1) LLE of the vapor composition, then (2) LLE of the current root
    # until it is a stable liquid. Only roots that form first by more than
    # the solver tolerance are accepted.

    def _solve_T_stable(self, f, args, z, x, T_guess0, T_guess1):
        solve_T = self._solve_T
        T_tol = self.T_tol
        residual = self.residual
        residual_tol = self.residual_tol
        lle_phases = self._lle_phases
        P = args[0]
        T_stable = solve_T(f, args, x, T_guess0, T_guess1)
        x_stable = x.copy()
        residual_stable = residual(T_stable, P, z, x)

        # LLE of the current root until it is a stable liquid
        for _ in range(self.lle_maxiter):
            xa, xb, _ = lle_phases(x_stable, T_stable, P)
            if xb is None: break
            done = True
            for x_trial in (xa, xb):
                x[:] = x_trial
                T_trial = solve_T(f, args, x, T_stable, T_stable + 1e-3)
                residual_trial = residual(T_trial, P, z, x)
                if T_trial > T_stable + T_tol and residual_trial < residual_tol:
                    T_stable = T_trial
                    x_stable = x.copy()
                    residual_stable = residual_trial
                    done = False
            if done: break
        x[:] = x_stable
        self._residual = residual_stable
        return T_stable

    def _solve_P_stable(self, f, args, z, x, P_guess0, P_guess1):
        solve_P = self._solve_P
        P_tol = self.P_tol
        residual = self.residual
        residual_tol = self.residual_tol
        lle_phases = self._lle_phases
        T = args[0]
        P_stable = solve_P(f, args, x, P_guess0, P_guess1)
        x_stable = x.copy()
        residual_stable = residual(T, P_stable, z, x)
        
        # LLE of the current root until it is a stable liquid
        for _ in range(self.lle_maxiter):
            xa, xb, _ = lle_phases(x_stable, T, P_stable)
            if xb is None: break
            done = True
            for x_trial in (xa, xb):
                x[:] = x_trial
                P_trial = solve_P(f, args, x, P_stable, P_stable + 1)
                residual_trial = residual(T, P_trial, z, x)
                if P_trial < P_stable - P_tol and residual_trial < residual_tol:
                    P_stable = P_trial
                    x_stable = x.copy()
                    residual_stable = residual_trial
                    done = False
            if done: break
        x[:] = x_stable
        self._residual = residual_stable
        return P_stable

    def __call__(self, z, *, T=None, P=None, gas_conversion=None, guess=None, lle=False):
        z = np.asarray(z, float)
        if T:
            if P: raise ValueError("may specify either T or P, not both")
            P, *args = self.solve_Px(z, T, gas_conversion, guess, lle)
        elif P:
            T, *args = self.solve_Tx(z, P, gas_conversion, guess, lle)
        else:
            raise ValueError("must specify either T or P")
        if gas_conversion:
            return ReactiveDewPointValues(T, P, self.IDs, z, *args)
        else:
            return DewPointValues(T, P, self.IDs, z, *args, residual=self._residual)
    
    def solve_Tx(self, z, P, gas_conversion=None, guess=None, lle=False, scale=None):
        """
        Dew point given composition and pressure.

        Parameters
        ----------
        z : ndarray
            Molar composition.
        P : float
            Pressure [Pa].

        Returns
        -------
        T : float
            Dew point temperature [K].
        x : numpy.ndarray
            Liquid phase molar composition.

        Examples
        --------
        >>> import thermosteam as tmo
        >>> import numpy as np
        >>> chemicals = tmo.Chemicals(['Water', 'Ethanol'], cache=True)
        >>> tmo.settings.set_thermo(chemicals)
        >>> DP = tmo.equilibrium.DewPoint(chemicals)
        >>> tmo.docround(DP.solve_Tx(z=np.array([0.5, 0.5]), P=101325))
        (357.4419, array([0.847, 0.153]))
        
        """
        positives = z > 0.
        N = positives.sum()
        if N == 0:
            raise ValueError('no positive components present')
        if N == 1:
            chemical = self.chemicals[fn.first_true_index(positives)]
            T = chemical.Tsat(P, check_validity=False) if P <= chemical.Pc else chemical.Tc
            x = z.copy()
            self._residual = 0.
            return T, fn.normalize(x)
        elif gas_conversion is None:
            z_norm = z/z.sum()
            zP = z_norm * P
            if guess is None:
                T_guess0, x = self._Tx_ideal(zP) 
                T_guess1 = T_guess0 + 1e-3
            else:
                T_guess0, x, T_guess1 = guess
            if self.gamma is None:
                f = self._T_error_phi
                args = (P, z_norm, x)
            else:
                f = self._T_error_gamma
                args = (P, z_norm, zP, x)
            if lle and self.gamma is not None:
                T = self._solve_T_stable(f, args, z_norm, x, T_guess0, T_guess1)
            else:
                T = self._solve_T(f, args, x, T_guess0, T_guess1)
                self._residual = self.residual(T, P, z_norm, x)
            return T, fn.normalize(x)
        else:
            if self.gamma is None:
                raise NotImplementedError('reactive phi-phi algorithm not implemented yet')
            else:
                f = self._T_error_reactive_gamma
            z_norm = z / z.sum()
            x = z_norm.copy()
            dz = z_norm.copy()
            zP = z * P
            T_guess, y = self._Tx_ideal(zP)
            args = (P, z_norm, dz, y, x, gas_conversion, scale)
            try:
                T = flx.aitken_secant(f, T_guess, T_guess + 1e-3,
                                      self.T_tol, 5e-12, args,
                                      checkiter=False)
            except RuntimeError:
                Tmin = max(self.Tmin_factor * T_guess, self.Tmin)
                Tmax = min(self.Tmax_factor * T_guess, self.Tmax)
                T = flx.IQ_interpolation(f, Tmin, Tmax,
                                         f(Tmin, *args), f(Tmax, *args),
                                         T_guess, self.T_tol, 5e-12, args, 
                                         checkiter=False, checkbounds=False)
            return T, dz, fn.normalize(y), x
    
    def solve_Px(self, z, T, gas_conversion=None, guess=None, lle=False, scale=None):
        """
        Dew point given composition and temperature.

        Parameters
        ----------
        z : ndarray
            Molar composition.
        T : float
            Temperature (K).
        
        Returns
        -------
        P : float
            Dew point pressure (Pa).
        x : ndarray
            Liquid phase molar composition.

        Examples
        --------
        >>> import thermosteam as tmo
        >>> import numpy as np
        >>> chemicals = tmo.Chemicals(['Water', 'Ethanol'], cache=True)
        >>> tmo.settings.set_thermo(chemicals)
        >>> DP = tmo.equilibrium.DewPoint(chemicals)
        >>> tmo.docround(DP.solve_Px(z=np.array([0.5, 0.5]), T=352.28))
        (82480.7311, array([0.851, 0.149]))
 
        """
        positives = z > 0.
        N = positives.sum()
        if N == 0:
            raise ValueError('no positive components present')
        if N == 1:
            chemical = self.chemicals[fn.first_true_index(z)]
            P = chemical.Psat(T) if T <= chemical.Tc else chemical.Pc
            x = z.copy()
            self._residual = 0.
            return P, fn.normalize(x)
        elif gas_conversion is None:
            z_norm = z / z.sum()
            Psats = np.array([i(T) for i in self.Psats], dtype=float)
            z_over_Psats = z_norm / Psats
            if guess is None:
                P_guess0, x = self._Px_ideal(z_over_Psats)
                P_guess1 = P_guess0 - 10
            else:
                P_guess0, x, P_guess1 = guess
            if self.gamma is None:
                f = self._P_error_phi
                args = (T, z_norm, x)
            else:
                args = (T, z_norm, z_over_Psats, Psats, x)
                f = self._P_error_gamma
            if lle and self.gamma is not None:
                P = self._solve_P_stable(f, args, z_norm, x, P_guess0, P_guess1)
            elif self.gamma is None:
                try:
                    P = flx.aitken_secant(f, P_guess0, P_guess1, self.P_tol, 5e-12, args,
                                          checkiter=False, maxiter=self.maxiter)
                except (RuntimeError, InfeasibleRegion, FloatingPointError):
                    # Ideal dew point
                    P, x = self._Px_ideal(z_over_Psats)
                else:
                    if not hasattr(self.phi_g.eos(z_norm, T, P), 'Z_g'): # The vapor root must exist at the dew point
                        P, x = self._Px_ideal(z_over_Psats) # Ideal dew point
                self._residual = self.residual(T, P, z_norm, x)
            else:
                P = self._solve_P(f, args, x, P_guess0, P_guess1)
                self._residual = self.residual(T, P, z_norm, x)
            return P, fn.normalize(x)
        else:
            if self.gamma is None:
                raise NotImplementedError('reactive phi-phi algorithm not implemented yet')
            else:
                f = self._P_error_reactive_gamma
            z_norm = z / z.sum()
            y = z_norm.copy()
            dz = z_norm.copy()
            Psats = np.array([i(T) for i in self.Psats], dtype=float)
            z_over_Psats = z / Psats
            P_guess, x = self._Px_ideal(z_over_Psats)
            args = (T, Psats, z_norm, dz, y, x, gas_conversion, scale)
            try:
                P = flx.aitken_secant(f, P_guess, P_guess-1, self.P_tol, 1e-9,
                                      args, checkiter=False)
            except RuntimeError:
                Pmin = max(self.Pmin_factor * P_guess, self.Pmin)
                Pmax = min(self.Pmax_factor * P_guess, self.Pmax)
                P = flx.IQ_interpolation(f, Pmin, Pmax,
                                         f(Pmin, *args), f(Pmax, *args),
                                         P_guess, self.P_tol, 5e-12, args,
                                         checkiter=False, checkbounds=False)
            return P, dz, fn.normalize(y), x
    
    def __repr__(self):
        chemicals = ", ".join([i.ID for i in self.chemicals])
        return f"{type(self).__name__}([{chemicals}])"
    
