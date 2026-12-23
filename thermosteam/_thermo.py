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
import thermosteam as tmo
from . import equilibrium as eq
from ._chemical import Chemical
from ._chemicals import Chemicals
from .mixture import (
    Mixture, IdealMixture, GibbsExcessMixture, EOSMixture,
    PR78Mixture, SRKMixture, VTPRMixture, UMRPRUMixture,
    HaydenOConnellMixture,
)
from .utils import read_only, cucumber

__all__ = (
    'Thermo', 'IdealThermo',
)

no_space_txt = str.maketrans("", "", "_ -")
def name(txt):
    return txt.lower().translate(no_space_txt).replace('modified', 'm')

activity_dct = {
    name('Ideal'): eq.IdealActivityCoefficients,
    name('Ideal gas'): eq.IdealActivityCoefficients,
    name('IG'): eq.IdealActivityCoefficients,
    name('UNIFAC'): eq.UNIFACActivityCoefficients,
    name('Dortmund-UNIFAC'): eq.ModifiedUNIFACActivityCoefficients,
    name('mUNIFAC'): eq.ModifiedUNIFACActivityCoefficients,
    name('UNIFAC2'): eq.UNIFAC2ActivityCoefficients,
    name('mUNIFAC2'): eq.ModifiedUNIFAC2ActivityCoefficients,
}
fugacity_dct = {
    name('Ideal'): eq.IdealFugacityCoefficients,
    name('Ideal gas'): eq.IdealFugacityCoefficients,
    name('IG'): eq.IdealFugacityCoefficients,
    name('Peng Robinson'): eq.PR78FugacityCoefficients,
    name('PR'): eq.PR78FugacityCoefficients,
    name('Soave-Redlich-Kwong'): eq.SRKFugacityCoefficients,
    name('SRK'): eq.SRKFugacityCoefficients,
    name('VTPR'): eq.VTPRFugacityCoefficients,
    name('UMR-PRU'): eq.UMRPRUFugacityCoefficients,
    name('Hayden-OConnell'): eq.HaydenOConnellFugacityCoefficients,
    name('HOC'): eq.HaydenOConnellFugacityCoefficients,
}
mixture_dct = {
    name('Ideal'): IdealMixture,
    name('Ideal gas'): IdealMixture,
    name('IG'): IdealMixture,
    name('Peng Robinson'): PR78Mixture,
    name('PR'): PR78Mixture,
    name('Soave-Redlich-Kwong'): SRKMixture,
    name('SRK'): SRKMixture,
    name('VTPR'): VTPRMixture,
    name('UMR-PRU'): UMRPRUMixture,
    name('Hayden-OConnell'): HaydenOConnellMixture,
    name('HOC'): HaydenOConnellMixture,
}
eos_activity_dct = { # Corresponding activity coefficients by EOS
    name('Ideal'): eq.IdealActivityCoefficients,
    name('Ideal gas'): eq.IdealActivityCoefficients,
    name('IG'): eq.IdealActivityCoefficients,
    name('Peng Robinson'): eq.PR78ActivityCoefficients,
    name('PR'): eq.PR78ActivityCoefficients,
    name('Soave-Redlich-Kwong'): eq.SRKActivityCoefficients,
    name('SRK'): eq.SRKActivityCoefficients,
    name('VTPR'): eq.VTPRActivityCoefficients,
    name('UMR-PRU'): eq.UMRPRUActivityCoefficients,
    name('Hayden-OConnell'): eq.ModifiedUNIFACActivityCoefficients,
    name('HOC'): eq.ModifiedUNIFACActivityCoefficients,
}

@cucumber # Just means you can pickle it
@read_only
class Thermo:
    """
    Create a custom thermodynamic property package.
    
    Parameters
    ----------
    chemicals : Iterable[:class:`~thermosteam.Chemical` or str]
        Pure component chemical data.
    mixture : :class:`~thermosteam.mixture.Mixture`, optional
        Calculates mixture properties.
    Gamma : :class:`~thermosteam.equilibrium.activity_coefficients.ActivityCoefficients` subclass, optional
        Class for computing activity coefficients.
    Phi : :class:`~thermosteam.equilibrium.fugacity_coefficients.FugacityCoefficients` subclass, optional
        Class for computing fugacity coefficients.
    PCF : :class:`~thermosteam.equilibrium.poyinting_correction_factors.PoyintingCorrectionFactors` subclass, optional
        Class for computing poynting correction factors.
    cache : bool, optional
        Whether or not to use cached chemicals.
    skip_checks : bool, optional
        Whether to skip checks for missing or invalid properties.
    db : str, optional
        Database to load any chemicals.
    pkg : str, optional
        Name of property package. Defaults to 'Dortmund-UNIFAC'. Activity
        coefficient models include 'UNIFAC', 'Dortmund-UNIFAC', 'UNIFAC2',
        and 'mUNIFAC2'. Equations of state include 'Peng Robinson', 
        'Soave-Redlich-Kwong', and the group contribution equations of state 
        'VTPR' (volume translated Peng-Robinson) and 'UMR-PRU' (universal 
        mixing rule Peng-Robinson UNIFAC). An equation of state for the gas 
        can be paired with an activity coefficient model for the liquid 
        (e.g., 'Peng Robinson | Dortmund-UNIFAC'). 'Hayden-OConnell' is an
        equation of state for vapors at low to moderate pressures, including
        those of carboxylic acids (which dimerize); it is always paired with 
        an activity coefficient model (e.g., 'Hayden-OConnell | UNIFAC'; 
        'Dortmund-UNIFAC' by default), the excess energies of which are 
        included in the liquid if the model is given.
    
    Examples
    --------
    Create a property package for water and ethanol:
    
    >>> import thermosteam as tmo
    >>> thermo = tmo.Thermo(['Ethanol', 'Water'], cache=True)
    >>> thermo.show() 
    Thermo(
        chemicals=CompiledChemicals([Ethanol, Water]),
        mixture=IdealMixture(...
            include_excess_energies=False
        ),
        Gamma=ModifiedUNIFACActivityCoefficients,
        Phi=IdealFugacityCoefficients,
        PCF=MockPoyintingCorrectionFactors
    )
    
    Note that the Dortmund-UNIFAC is the default activity coefficient model. 
    The ideal-equilibrium property package (which assumes a value of 1 for all
    activity coefficients) is also available:
        
    >>> ideal = thermo.ideal()
    >>> ideal.show()
    IdealThermo(
        chemicals=CompiledChemicals([Ethanol, Water]),
        mixture=IdealMixture(...
            include_excess_energies=False
        ),
    )
    
    Thermodynamic equilibrium results are affected by the choice of property package:
        
    >>> # Ideal
    >>> tmo.settings.set_thermo(ideal)
    >>> stream = tmo.Stream('stream', Water=100, Ethanol=100)
    >>> stream.vle(T=361, P=101325)
    >>> stream.show()
    MultiStream: stream
    phases: ('g', 'l'), T: 361 K, P: 101325 Pa
    flow (kmol/hr): (g) Ethanol  30
                        Water    16
                    (l) Ethanol  70
                        Water    84
    >>> # Modified Roult's law:                 
    >>> tmo.settings.set_thermo(thermo)
    >>> stream = tmo.Stream('stream', Water=100, Ethanol=100)
    >>> stream.vle(T=361, P=101325) 
    >>> stream.show()
    MultiStream: stream
    phases: ('g', 'l'), T: 361 K, P: 101325 Pa
    flow (kmol/hr): (g) Ethanol  100
                        Water    100
    
    Group contribution equations of state describe both phases with the
    same model, which extends to high pressures and supercritical gases:
    
    >>> VTPR = tmo.Thermo(['Ethanol', 'Water'], cache=True, pkg='VTPR')
    >>> VTPR.show()
    Thermo(
        chemicals=CompiledChemicals([Ethanol, Water]),
        mixture=VTPRMixture(
            eos_chemicals=[Ethanol, Water]
        ),
        Gamma=VTPRActivityCoefficients,
        Phi=VTPRFugacityCoefficients,
        PCF=MockPoyintingCorrectionFactors
    )
    >>> tmo.settings.set_thermo(VTPR)
    >>> stream = tmo.Stream('stream', Water=100, Ethanol=100)
    >>> stream.vle(V=0.5, P=101325)
    >>> stream.show()
    MultiStream: stream
    phases: ('g', 'l'), T: 354.34 K, P: 101325 Pa
    flow (kmol/hr): (g) Ethanol  60.5
                        Water    39.5
                    (l) Ethanol  39.5
                        Water    60.5
    
    Thermodynamic property packages are pickleable:
        
    >>> tmo.utils.save(thermo, "Ethanol-Water Property Package")
    >>> thermo = tmo.utils.load("Ethanol-Water Property Package")
    >>> thermo.show()
    Thermo(
        chemicals=CompiledChemicals([Ethanol, Water]),
        mixture=IdealMixture(...
            include_excess_energies=False
        ),
        Gamma=ModifiedUNIFACActivityCoefficients,
        Phi=IdealFugacityCoefficients,
        PCF=MockPoyintingCorrectionFactors
    )
    
    Attributes
    ----------
    chemicals : Chemicals or Iterable[str]
        Pure component chemical data.
    mixture : Mixture, optional
        Calculates mixture properties.
    Gamma : ActivityCoefficients subclass, optional
        Class for computing activity coefficients.
    Phi : FugacityCoefficients subclass, optional
        Class for computing fugacity coefficients.
    PCF : PoyntingCorrectionFactor subclass, optional
        Class for computing poynting correction factors.
    
    """
    __slots__ = ('chemicals', 'mixture', 'Gamma', 'Phi', 'PCF', '_ideal', '_original_thermo') 
    
    def __init__(self, chemicals, mixture=None,
                 Gamma=None,
                 Phi=None,
                 PCF=None,
                 cache=None,
                 skip_checks=False,
                 pkg=None,
                 db='default'):
        if not isinstance(chemicals, Chemicals): 
            chemicals = Chemicals(chemicals, cache, db=db)
        chemicals.compile(skip_checks=skip_checks)
        if mixture is not None and not isinstance(mixture, Mixture):
            raise ValueError(f"mixture must be a '{Mixture.__name__}' object")
        default_PCF = PCF is None
        if default_PCF: PCF = eq.MockPoyintingCorrectionFactors
        
        # Package selection and defaults
        if pkg is None: 
            # Original thermodynamic property package
            if mixture is None: mixture = IdealMixture.from_chemicals(chemicals)
            if Gamma is None: Gamma = eq.ModifiedUNIFACActivityCoefficients
            if Phi is None: Phi = eq.IdealFugacityCoefficients
        else:
            pkg = name(pkg)
            if '|' in pkg:
                eos, group = pkg.split('|')
                if eos in activity_dct: group, eos = eos, group    
            else:
                if pkg in activity_dct:
                    group = pkg
                    eos = None
                else:
                    group = None
                    eos = pkg
            if eos is None:
                if Phi is None: Phi = eq.IdealFugacityCoefficients
            elif eos in fugacity_dct:
                if Phi is None: Phi = fugacity_dct[eos]
                if mixture_dct[eos] is HaydenOConnellMixture:
                    # Fugacities of liquids include the fugacity coefficients of the pure saturated vapors,
                    # and energies of liquids include the excess energies of the activity coefficients given
                    if default_PCF: PCF = eq.HaydenOConnellPoyintingCorrectionFactors
                    if mixture is None: mixture = HaydenOConnellMixture.from_chemicals(chemicals, Gamma=Gamma or activity_dct.get(group))
                elif mixture is None: mixture = mixture_dct[eos].from_chemicals(chemicals)
            else:
                raise ValueError(
                    f"property package {pkg!r} not implemented; valid options include "
                     "'ideal gas', 'Peng Robinson', 'VTPR', 'UMR-PRU', 'Hayden-OConnell', "
                     "'Dortmund-UNIFAC', and 'Peng Robinson | Dortmund-UNIFAC'"
                )
            if Gamma is None:
                if group in activity_dct:
                    Gamma = activity_dct[group]
                    if mixture is None: mixture = GibbsExcessMixture.from_chemicals(chemicals, Gamma, PCF=PCF)
                else: # Activity coefficients corresponding to the EOS
                    Gamma = eos_activity_dct[eos]
            if mixture is None: 
                mixture = IdealMixture.from_chemicals(chemicals)
        
        issubtype = issubclass
        if not issubtype(Gamma, eq.ActivityCoefficients): # pragma: no cover
            raise ValueError(f"Gamma must be a '{eq.ActivityCoefficients.__name__}' subclass")
        if not issubtype(Phi, eq.FugacityCoefficients): # pragma: no cover
            raise ValueError(f"Phi must be a '{eq.FugacityCoefficients.__name__}' subclass")
        if not issubtype(PCF, eq.PoyintingCorrectionFactors): # pragma: no cover
            raise ValueError(f"PCF must be a '{eq.PoyintingCorrectionFactors.__name__}' subclass")
        
        setattr = object.__setattr__
        setattr(self, 'chemicals', chemicals)
        setattr(self, 'mixture', mixture)
        setattr(self, 'Gamma', Gamma)
        setattr(self, 'Phi', Phi)
        setattr(self, 'PCF', PCF)
        setattr(self, '_ideal', None)
        setattr(self, '_original_thermo', None)
    
    def __enter__(self):
        self._original_thermo = tmo.settings.get_thermo()
        tmo.settings.set_thermo(self)
        return self
    
    def __exit__(self):
        tmo.settings.set_thermo(self._original_thermo)
    
    def extended(self, chemicals):
        original_chemicals = self.chemicals
        return self.subset([
            *original_chemicals,
            *[i for i in chemicals if i.ID not in original_chemicals],
        ])
    
    def subset(self, chemicals):
        if chemicals is self.chemicals: return self
        isa = isinstance
        if not isa(chemicals, Chemicals): 
            chemicals = Chemicals([self.as_chemical(i) for i in chemicals])
        groups = [(name, index) for name, index in self.chemicals._index.items() 
                  if isa(index, list)]
        chemicals.compile(skip_checks=True)
        CASs = self.chemicals.CASs
        for name, index in groups:
            group_CASs = [CASs[i] for i in index]
            chemicals.define_group(name, [i for i in group_CASs if i in chemicals])
        if isa(self.mixture, EOSMixture):
            eos_chemicals = {chemical for _, chemical in self.mixture.eos_chemical_index.values()}
            eos_chemicals = [(i, chemical) for i, chemical in enumerate(chemicals) if chemical in eos_chemicals]
            mixture = self.mixture.from_chemicals(
                chemicals, {i: (k, chemical) for k, (i, chemical) in enumerate(eos_chemicals)},
                **self.mixture.options,
            )
        elif isa(self.mixture, GibbsExcessMixture):
            mixture = self.mixture.from_chemicals(chemicals, self.mixture.Gamma, PCF=self.mixture.PCF)
        else:
            mixture = self.mixture.from_chemicals(chemicals)
        cls = self.__class__
        new = cls.__new__(cls)
        setattr = object.__setattr__
        setattr(new, 'chemicals', chemicals)
        setattr(new, 'mixture', mixture)
        setattr(new, 'Gamma', self.Gamma)
        setattr(new, 'Phi', self.Phi)
        setattr(new, 'PCF', self.PCF)
        setattr(new, '_ideal', None)
        setattr(new, '_original_thermo', None)
        return new
    
    def fugacities(self, phase, chemicals):
        p = phase.lower()
        if p == 'g':
            return self.gas_fugacities(chemicals)
        elif p == 'l':
            return self.liquid_fugacities(chemicals)
        else:
            raise NotImplementedError(f'fugacities for phase {phase!r} not available')
    
    def gas_fugacities(self, chemicals):
        return eq.GasFugacities(chemicals, self)
    
    def liquid_fugacities(self, chemicals):
        return eq.LiquidFugacities(chemicals, self)
    
    def ideal(self):
        """Ideal thermodynamic property package."""
        ideal = self._ideal
        if not ideal: 
            ideal = IdealThermo.__new__(IdealThermo)
            setattr = object.__setattr__
            setattr(ideal, 'chemicals', self.chemicals)
            setattr(ideal, 'mixture', self.mixture)
            setattr(self, '_ideal', ideal)
            setattr(ideal, '_original_thermo', None)
        return ideal
    
    def as_chemical(self, chemical):
        """
        Return chemical as a Chemical object.

        Parameters
        ----------
        chemical : str or Chemical
            Name of chemical being retrieved.

        Examples
        --------
        >>> import thermosteam as tmo
        >>> thermo = tmo.Thermo(['Ethanol', 'Water'], cache=True)
        >>> thermo.as_chemical('Water') is thermo.chemicals.Water
        True
        >>> thermo.as_chemical('Octanol') # Chemical not defined, so it will be created
        Chemical('Octanol')
        
        """
        isa = isinstance
        if isa(chemical, str):
            chemical = self.chemicals[chemical] if chemical in self.chemicals else Chemical(chemical)
        elif not isa(chemical, Chemical): # pragma: no cover
            raise ValueError(f"cannot convert '{type(chemical).__name__}' object to chemical")
        return chemical
    
    def __repr__(self):
        return f"{type(self).__name__}(chemicals={self.chemicals}, mixture={self.mixture}, Gamma={self.Gamma.__name__}, Phi={self.Phi.__name__}, PCF={self.PCF.__name__})"
    
    def show(self):
        try:
            mixture_info = self.mixture._info().replace('\n', '\n    ')
        except: # pragma: no cover
            mixture_info = str(self.mixture)
        try:
            chemical_info = self.chemicals._info().replace('\n', '\n    ')
        except: # pragma: no cover
            chemical_info = str(self.chemicals)
        print(f"{type(self).__name__}(\n"
              f"    chemicals={chemical_info},\n"
              f"    mixture={mixture_info},\n"
              f"    Gamma={self.Gamma.__name__},\n"
              f"    Phi={self.Phi.__name__},\n"
              f"    PCF={self.PCF.__name__}\n"
               ")")
    _ipython_display_ = show
    

@cucumber # Just means you can pickle it
@read_only
class IdealThermo:
    """
    Create an ideal thermodynamic property package.
    
    Parameters
    ----------
    chemicals : Iterable[:class:`~thermosteam.Chemical` or str]
        Pure component chemical data.
    mixture : :class:`~thermosteam.mixture.Mixture`, optional
        Calculates mixture properties.
    cache : optional
        Whether or not to use cached chemicals.
    skip_checks : bool, optional
        Whether to skip checks for missing or invalid properties.
    
    Attributes
    ----------
    chemicals : Chemicals or Iterable[str]
        Pure component chemical data.
    mixture : Mixture, optional
        Calculates mixture properties.
        
    """
    __slots__ = ('chemicals', 'mixture', '_original_thermo') 
    
    Gamma = eq.IdealActivityCoefficients
    Phi = eq.IdealFugacityCoefficients
    PCF = eq.MockPoyintingCorrectionFactors
    as_chemical = Thermo.as_chemical
    __enter__ = Thermo.__enter__
    __exit__ = Thermo.__exit__
    
    def __init__(self, chemicals, mixture=None,
                 cache=None,
                 skip_checks=False):
        if not isinstance(chemicals, Chemicals): chemicals = Chemicals(chemicals, cache)
        if not mixture:
            mixture = Mixture.from_chemicals(chemicals)
        elif not isinstance(mixture, Mixture): # pragma: no cover
            raise ValueError(f"mixture must be a '{Mixture.__name__}' object")
        chemicals.compile(skip_checks=skip_checks)
        setattr = object.__setattr__
        setattr(self, 'chemicals', chemicals)
        setattr(self, 'mixture', mixture)
        setattr(self, '_original_thermo', None)
    
    def subset(self, chemicals):
        if chemicals is self.chemicals: return self
        isa = isinstance
        if not isa(chemicals, Chemicals): 
            chemicals = Chemicals([self.as_chemical(i) for i in chemicals])
        groups = [(name, index) for name, index in self.chemicals._index.items() 
                  if isinstance(index, list)]
        chemicals.compile(skip_checks=True)
        CASs = self.chemicals.CASs
        for name, index in groups:
            group_CASs = [CASs[i] for i in index]
            chemicals.define_group(name, [i for i in group_CASs if i in chemicals])
        cls = self.__class__
        new = cls.__new__(cls)
        setattr = object.__setattr__
        setattr(new, 'chemicals', chemicals)
        setattr(new, 'mixture', self.mixture.from_chemicals(chemicals))
        setattr(new, '_original_thermo', self._original_thermo)
        return new
    
    def ideal(self):
        """Ideal thermodynamic property package."""
        return self
    
    def __repr__(self):
        return f"{type(self).__name__}(chemicals={self.chemicals}, mixture={self.mixture})"
    
    def show(self):
        try:
            mixture_info = self.mixture._info().replace('\n', '\n    ')
        except: # pragma: no cover
            mixture_info = str(self.mixture)
        try:
            chemical_info = self.chemicals._info().replace('\n', '\n    ')
        except: # pragma: no cover
            chemical_info = str(self.chemicals)
        print(f"{type(self).__name__}(\n"
              f"    chemicals={chemical_info},\n"
              f"    mixture={mixture_info},\n"
               ")")
    _ipython_display_ = show


        