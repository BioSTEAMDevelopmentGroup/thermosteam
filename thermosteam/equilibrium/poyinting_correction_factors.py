# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2023, Yoel Cortes-Pena <yoelcortes@gmail.com>
# 
# This module is under the UIUC open-source license. See 
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
"""
__all__ = ('PoyintingCorrectionFactors',
           'MockPoyintingCorrectionFactors',
           'IdealGasPoyintingCorrectionFactors',
           'HaydenOConnellPoyintingCorrectionFactors',
           'poyinting_correction_factor_classes')
from ..constants import R
from ..hayden_oconnell import HaydenOConnell
from numba import njit
import numpy as np

class PoyintingCorrectionFactors:
    """Abstract class for the estimation of Poyinting correction factors.
    Non-abstract subclasses should implement the following methods:
        
    __init__(self, chemicals: Iterable[:class:`~thermosteam.Chemical`]):
        Should use pure component data from chemicals to setup future 
        calculations of Poyinting correction factors.
    
    __call__(self, T: float, P: float):
        Should accept the temperature `T` (in Kelvin) and pressure `P` (in Pascal),
        and return an array of Poyinting correction factors.
    
    H(mixture, mol, T: float, P: float), S(...), Cn(...):
        Class methods that should return the pressure correction to the 
        enthalpy [J], entropy [J/K], and heat capacity [J/K] of a liquid 
        (consistent with the Poyinting correction factors), given the mixture 
        model that calls it. 
        
    """
    __slots__ = ()
    
    @property
    def chemicals(self):
        return self._chemicals
    @chemicals.setter
    def chemicals(self, chemicals):
        self._chemicals = tuple(chemicals)
    
    def __init__(self, chemicals):
        self.chemicals = chemicals
    
    def __reduce__(self):
        return type(self), (self.chemicals,)
    
    def __repr__(self):
        chemicals = ", ".join([i.ID for i in self.chemicals])
        return f"<{type(self).__name__}([{chemicals}])>"


class MockPoyintingCorrectionFactors(PoyintingCorrectionFactors):
    """Create a MockPoyintingCorrectionFactors object 
    that estimates all poyinting correction factors to be 1 when
    called with a temperature (K) and pressure (Pa).
    
    Parameters
    ----------
    
    chemicals : Iterable[:class:`~thermosteam.Chemical`]
    
    """
    __slots__ = ('_chemicals',)
    
    def __call__(self, T, P, Psats=None):
        return 1.

    @classmethod
    def H(cls, mixture, mol, T, P):
        return 0.

    @classmethod
    def S(cls, mixture, mol, T, P):
        return 0.

    @classmethod
    def Cn(cls, mixture, mol, T, P):
        return 0.


def liquid_volume_and_derivatives(V, T, P, dT=0.05):
    """
    Return the liquid volume [m^3/mol] and its first [m^3/mol/K] and second
    [m^3/mol/K^2] temperature derivatives at constant pressure using 
    five-point central differences with a fixed temperature step [K].
    """
    V_minus_2 = V(T - 2 * dT, P)
    V_minus_1 = V(T - dT, P)
    V_0 = V(T, P)
    V_plus_1 = V(T + dT, P)
    V_plus_2 = V(T + 2 * dT, P)
    dV_dT = (V_minus_2 - 8 * V_minus_1 + 8 * V_plus_1 - V_plus_2) / (12 * dT)
    d2V_dT2 = (16 * (V_minus_1 + V_plus_1) - V_minus_2 - V_plus_2 - 30 * V_0) / (12 * dT * dT)
    return V_0, dV_dT, d2V_dT2

@njit(cache=True)
def ideal_gas_poyinting_correction_factors(T, P, vls, Psats):
    dP = P - Psats
    dP[dP < 0.] = 0.
    return np.exp(vls / (R * T) * dP)

class IdealGasPoyintingCorrectionFactors(PoyintingCorrectionFactors):
    """Create an IdealGasPoyintingCorrectionFactors object that estimates 
    poyinting correction factors assuming ideal gas when called with 
    a temperature (K) and pressure (Pa).
    
    Parameters
    ----------
    
    chemicals : Iterable[:class:`~thermosteam.Chemical`]
    
    """
    __slots__ = ('_chemicals',)

    def __call__(self, T, P, Psats=None):
        vls = []
        chemicals = []
        index = []
        for i, chemical in enumerate(self._chemicals):
            try: vls.append(chemical.V('l', T, P))
            except: continue
            chemicals.append(chemical)
            index.append(i)
        vls = np.array(vls, dtype=float)
        if Psats is None:
            Psats = np.array([i.Psat(T) for i in chemicals], dtype=float)
        else:
            Psats = Psats[index]
        pcf = np.ones(len(self._chemicals))
        pcf[index] = ideal_gas_poyinting_correction_factors(T, P, vls, Psats)
        return pcf

    # The Poyinting correction adds V * (P - Psat) to the Gibbs free energy of
    # each liquid chemical (assuming an incompressible liquid) when P > Psat.

    @classmethod
    def H(cls, mixture, mol, T, P):
        """Return the pressure correction to the enthalpy of a liquid [J], (V - T * dV/dT) * (P - Psat)."""
        chemicals = mixture.chemicals
        H = 0.
        for i, n in mol.nonzero_items():
            chemical = chemicals[i]
            dP = P - chemical.Psat(T)
            if dP <= 0.: continue
            V, dV_dT, d2V_dT2 = liquid_volume_and_derivatives(chemical.V.l, T, P)
            H += n * (V - T * dV_dT) * dP
        return H

    @classmethod
    def S(cls, mixture, mol, T, P):
        """Return the pressure correction to the entropy of a liquid [J/K], -dV/dT * (P - Psat)."""
        chemicals = mixture.chemicals
        S = 0.
        for i, n in mol.nonzero_items():
            chemical = chemicals[i]
            dP = P - chemical.Psat(T)
            if dP <= 0.: continue
            V, dV_dT, d2V_dT2 = liquid_volume_and_derivatives(chemical.V.l, T, P)
            S -= n * dV_dT * dP
        return S

    @classmethod
    def Cn(cls, mixture, mol, T, P):
        """Return the pressure correction to the heat capacity of a liquid [J/K] (temperature derivative of the enthalpy correction)."""
        chemicals = mixture.chemicals
        Cn = 0.
        for i, n in mol.nonzero_items():
            chemical = chemicals[i]
            Psat = chemical.Psat
            dP = P - Psat(T)
            if dP <= 0.: continue
            V, dV_dT, d2V_dT2 = liquid_volume_and_derivatives(chemical.V.l, T, P)
            dPsat_dT = Psat.T_dependent_property_derivative(T)
            Cn -= n * (T * d2V_dT2 * dP + (V - T * dV_dT) * dPsat_dT)
        return Cn
        
class HaydenOConnellPoyintingCorrectionFactors(IdealGasPoyintingCorrectionFactors):
    """
    Create a HaydenOConnellPoyintingCorrectionFactors object that estimates 
    poyinting correction factors times the fugacity coefficients of the pure 
    saturated vapors when called with a temperature (K) and pressure (Pa). 
    
    The fugacity of a pure liquid at its vapor pressure is that of its 
    saturated vapor. When the vapor is not ideal (e.g., most molecules of 
    saturated acetic acid vapor are in dimers), this fugacity is well below 
    the vapor pressure. The fugacity coefficients are given by 
    the Hayden-O'Connell correlation (see 
    :class:`~thermosteam.equilibrium.HaydenOConnellFugacityCoefficients`), 
    with which this class should be used.
    
    Parameters
    ----------
    chemicals : Iterable[:class:`~thermosteam.Chemical`]
    
    Examples
    --------
    >>> import thermosteam as tmo
    >>> chemicals = tmo.Chemicals(['AceticAcid', 'Water'], cache=True)
    >>> PCF = tmo.equilibrium.HaydenOConnellPoyintingCorrectionFactors(chemicals)
    >>> PCF(390., 101325.)
    array([0.409, 0.979])
    
    """
    __slots__ = ('_chemicals', '_eos')
    
    def __call__(self, T, P, Psats=None):
        chemicals = self._chemicals
        if Psats is None: Psats = np.array([i.Psat(T) for i in chemicals], dtype=float)
        pcf = super().__call__(T, P, Psats)
        if not hasattr(self, '_eos'): self._eos = HaydenOConnell(**HaydenOConnell.parameters(chemicals)).pures()
        # There is no saturated vapor above the critical point, where
        # extrapolated vapor pressures are limited to the critical pressure
        return pcf * np.array([eos.to_TP(T, min(Psat, eos.Pcs[0])).phi_g for eos, Psat in zip(self._eos, Psats)])


poyinting_correction_factor_classes = [MockPoyintingCorrectionFactors, IdealGasPoyintingCorrectionFactors, 
                                       HaydenOConnellPoyintingCorrectionFactors]