# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2023, Yoel Cortes-Pena <yoelcortes@gmail.com>
# 
# This module is under the UIUC open-source license. See 
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
"""
from .ideal import ideal
import thermosteam as tmo
from .interaction_parameters import get_kijs
from thermo import eos_mix
from ..exceptions import InfeasibleRegion
from ..hayden_oconnell import HaydenOConnell
import numpy as np

__all__ = ('FugacityCoefficients', 
           'IdealFugacityCoefficients',
           'EOSFugacityCoefficients',
           'HaydenOConnellFugacityCoefficients')


class FugacityCoefficients:
    """
    Abstract class for the estimation of fugacity coefficients. Non-abstract subclasses should implement the following methods:
        
    __init__(self, chemicals: Iterable[:class:`~thermosteam.Chemical`]):
        Should use pure component data from chemicals to setup future calculations of fugacity coefficients.
    
    __call__(self, y: 1d array, T: float, P:float):
        Should accept an array of vapor molar compositions `y`, temperature `T` (in Kelvin), and pressure `P` (in Pascal), and return an array of fugacity coefficients. Note that the molar compositions must be in the same order as the chemicals defined when creating the FugacityCoefficients object.
        
    """
    __slots__ = ()
    
    def __repr__(self):
        chemicals = ", ".join([i.ID for i in self.chemicals])
        return f"<{type(self).__name__}([{chemicals}])>"


@ideal
class IdealFugacityCoefficients(FugacityCoefficients):
    """
    Create an IdealFugacityCoefficients object that estimates all fugacity coefficients to be 1 when called with composition, temperature (K), and pressure (Pa).
    
    Parameters
    ----------
    chemicals : Iterable[:class:`~thermosteam.Chemical`]
    
    """
    __slots__ = ('_chemicals', '_phase')
    
    def __init__(self, chemicals, phase):
        self._chemicals = tuple(chemicals)
        if phase not in 'lg': 
            raise ValueError(f"phase must be either 'g' or 'l', not {phase:r!}")
        self._phase = phase
    
    @property
    def chemicals(self):
        """tuple[Chemical] All chemicals involved in the calculation of fugacity coefficients."""
        return self._chemicals

    @property
    def phase(self):
        """[str] Phase of fugacity coefficients."""
        return self._phase

    def __call__(self, y, T, P):
        return 1.


class EOSFugacityCoefficients(FugacityCoefficients):
    """
    Abstract class for estimating fugacity coefficients using a generic cubic equation of state 
    when called with composition, temperature (K), and pressure (Pa).
    
    Parameters
    ----------
    chemicals : Iterable[:class:`~thermosteam.Chemical`]
    
    """
    __slots__ = ('_chemicals', '_N_chemicals', '_eos', '_phase')
    EOS = None # type[EOSMIX] Subclasses must implement this attribute.
    cache = None # [dict] Subclasses must implement this attribute.
    chemsep_db = None # Optional[str] Name of chemsep data base for interaction parameters.
    
    def __new__(cls, chemicals, phase):
        chemicals = tuple(chemicals)
        cache = cls.cache
        key = chemicals, phase
        if key in cache:
            return cache[key]
        elif phase not in 'lg': 
            raise ValueError(f"phase must be either 'g' or 'l', not {phase:r!}")
        else:
            self = super().__new__(cls)
            self._chemicals = chemicals
            self._phase = phase
            self._N_chemicals = len(chemicals)
            cache[key] = self
            return self
    
    @classmethod
    def subclass(cls, EOS, name=None):
        if name is None: name = EOS.__name__.replace('MIX', '') + 'FugacityCoefficients'
        return type(name, (cls,), dict(EOS=EOS, cache={}))
    
    @property
    def chemicals(self):
        """tuple[Chemical] All chemicals involved in the calculation of fugacity coefficients."""
        return self._chemicals
    
    @property
    def phase(self):
        """[str] Phase of fugacity coefficients."""
        return self._phase
    
    def eos_parameters(self):
        # Return EOS parameters, which are independent of temperature, 
        # pressure, and composition
        data = tmo.ChemicalData(self.chemicals)
        if self.chemsep_db is None:
            kijs = None
        else:
            try:
                kijs = get_kijs(self.chemsep_db, self.chemicals)
            except:
                kijs = None
        return dict(Tcs=data.Tcs, Pcs=data.Pcs, omegas=data.omegas, kijs=kijs)
    
    def eos(self, zs, T, P):
        if zs.__class__ is np.ndarray: zs = [float(i) for i in zs]
        phase = self._phase
        if phase == 'g':
            only_g = True
            only_l = False
        else:
            only_g = False
            only_l = True
        try:
            self._eos = eos = self._eos.to_TP_zs_fast(
                T=T, P=P, zs=zs, 
                only_g=only_g, only_l=only_l, 
                full_alphas=False
            )
        except:
            self._eos = eos = self.EOS(
                T=T, P=P, zs=zs, only_g=only_g, only_l=only_l, 
                **self.eos_parameters()
            )
        return eos
    
    def __call__(self, x, T, P):
        eos = self.eos(x, T, P)
        Z = 'Z_g' if self._phase == 'g' else 'Z_l'
        if not hasattr(eos, Z): return np.ones(self._N_chemicals)
        return np.exp(eos.fugacity_coefficients(getattr(eos, Z)))
    f = __call__
    args = ()

class HaydenOConnellFugacityCoefficients(EOSFugacityCoefficients):
    """
    Create a HaydenOConnellFugacityCoefficients object that estimates 
    fugacity coefficients of a vapor using the Hayden-O'Connell correlation 
    for second virial coefficients [1]_ when called with composition, 
    temperature (K), and pressure (Pa). If any pair of chemicals is strongly 
    associating (e.g., carboxylic acids), the vapor follows the chemical 
    theory of dimerization [2]_ [3]_. Otherwise, it follows the virial 
    equation (see :mod:`~thermosteam.hayden_oconnell`). Fugacity coefficients 
    of liquids are not available (they are estimated to be 1).
    
    Association and solvation parameters are given by 
    :func:`~thermosteam.equilibrium.Hayden_OConnell_etas`.
    
    Parameters
    ----------
    chemicals : Iterable[:class:`~thermosteam.Chemical`]
    phase : str
        Either 'g' or 'l'.
    
    Attributes
    ----------
    association_threshold : float
        The vapor follows the chemical theory if any association or solvation 
        parameter is at least this value. Defaults to 4.5 (that of carboxylic 
        acids), as recommended in [1]_.
    
    Examples
    --------
    Acetic acid dimerizes in the vapor, which lowers its fugacity coefficient
    and raises that of water:
    
    >>> import thermosteam as tmo
    >>> chemicals = tmo.Chemicals(['AceticAcid', 'Water'], cache=True)
    >>> Phi = tmo.equilibrium.HaydenOConnellFugacityCoefficients(chemicals, 'g')
    >>> Phi([0.5, 0.5], 390., 101325.)
    array([0.448, 1.164])
    
    References
    ----------
    .. [1] Hayden, J. G.; O'Connell, J. P. A Generalized Method for Predicting 
       Second Virial Coefficients. Ind. Eng. Chem. Process Des. Dev. 1975, 
       14 (3), 209-216.
    .. [2] Nothnagel, K. H.; Abrams, D. S.; Prausnitz, J. M. Generalized 
       Correlation for Fugacity Coefficients in Mixtures at Moderate Pressures.
       Application of Chemical Theory of Vapor Imperfections. Ind. Eng. Chem. 
       Process Des. Dev. 1973, 12 (1), 25-35.
    .. [3] Prausnitz, J. M.; Anderson, T. F.; Grens, E. A.; Eckert, C. A.; 
       Hsieh, R.; O'Connell, J. P. Computer Calculations for Multicomponent 
       Vapor-Liquid and Liquid-Liquid Equilibria; Prentice-Hall: Englewood 
       Cliffs, NJ, 1980.
    
    """
    __slots__ = ()
    EOS = HaydenOConnell
    cache = {}
    association_threshold = 4.5
    
    def eos_parameters(self):
        return dict(
            **HaydenOConnell.parameters(self.chemicals), 
            association_threshold=self.association_threshold
        )


dct = globals()    
clsnames = []
fugacity_coefficient_classes = [] # Cubic equations of state
for name in ('PRMIX', 'SRKMIX', 'PR78MIX', 'VDWMIX', 'PRSVMIX',
             'PRSV2MIX', 'TWUPRMIX', 'TWUSRKMIX', 'APISRKMIX', 'IGMIX', 'RKMIX',
             'PRMIXTranslatedConsistent', 'PRMIXTranslatedPPJP', 'PRMIXTranslated',
             'SRKMIXTranslatedConsistent', 'PSRK', 'MSRKMIXTranslated',
             'SRKMIXTranslated'):
    cls = EOSFugacityCoefficients.subclass(getattr(eos_mix, name))
    clsname = cls.__name__
    clsnames.append(clsname)
    fugacity_coefficient_classes.append(cls)
    dct[clsname] = cls

dct['PRFugacityCoefficients'].chemsep_db = 'ChemSep PR'
dct['PR78FugacityCoefficients'].chemsep_db = 'ChemSep PR'
dct['SRKFugacityCoefficients'].chemsep_db = 'ChemSep SRK'
__all__ = (*__all__, *clsnames, 'fugacity_coefficient_classes')
del dct, clsnames
