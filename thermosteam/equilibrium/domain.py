# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2023, Yoel Cortes-Pena <yoelcortes@gmail.com>
# 
# This module is under the UIUC open-source license. See 
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
"""

from math import exp

__all__ = (
    'vle_domain',
    'PseudoVaporPressure',
    'pseudo_vapor_pressures',
)

Tmin_limit = 15.
Tmax_limit = 1000.

class PseudoVaporPressure:
    """
    Create a vapor pressure function that remains realistic above the
    critical temperature, where it is estimated with the Wilson correlation
    for K-values [1]_. Equations of state only use vapor pressures as
    initial guesses, which extrapolated vapor pressure models
    (e.g., ~1e17 Pa for H2 at 310 K) make useless.

    Parameters
    ----------
    chemical : ~thermosteam.Chemical
        Chemical with a critical temperature, critical pressure, and
        acentric factor.

    Examples
    --------
    >>> import thermosteam as tmo
    >>> from thermosteam.equilibrium import PseudoVaporPressure
    >>> H2 = tmo.Chemical('H2')
    >>> Psat = PseudoVaporPressure(H2)
    >>> round(Psat(310) / 1e5) # [bar]
    550

    References
    ----------
    .. [1] Wilson, G. M. A Modified Redlich-Kwong Equation of State,
       Application to General Physical Data Calculations. 65th National
       AIChE Meeting, Cleveland, OH, 1969.

    """
    __slots__ = ('Psat', 'Tc', 'Pc', 'omega')

    def __init__(self, chemical):
        self.Psat = chemical.Psat
        self.Tc = chemical.Tc
        self.Pc = chemical.Pc
        self.omega = chemical.omega

    def __call__(self, T):
        Tc = self.Tc
        if T < Tc: return self.Psat(T)
        return self.Pc * exp(5.373 * (1. + self.omega) * (1. - Tc / T))

def pseudo_vapor_pressures(chemicals):
    """
    Return vapor pressure functions of the given chemicals, using
    PseudoVaporPressure objects for chemicals with critical properties.

    """
    return [
        PseudoVaporPressure(i)
        if None not in (i.Tc, i.Pc, i.omega) else i.Psat
        for i in chemicals
    ]

def vle_domain(chemicals):
    """
    Return the minimum and maximum temperatures at which vapor-liquid equilibrium can
    be computed for given chemicals.

    Parameters
    ----------
    chemicals : Iterable[~thermosteam.Chemical]
        Chemicals in vapor-liquid equilibrium.

    Returns
    -------
    Tmin : float
        Minimum temperature [K].
    Tmax : float
        Maximum temperature [K].

    """
    Psats = [i.Psat for i in chemicals]
    Tmax_Psat = max([i.Tmax for i in Psats])
    Tmax = min(Tmax_Psat, Tmax_limit) - 1e-2
    
    Tmin_Psat = min([i.Tmin for i in Psats])
    Tmin = max(Tmin_Psat, Tmin_limit) + 1e-2
    
    return (Tmin, Tmax)