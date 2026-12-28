# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2025, Yoel Cortes-Pena <yoelcortes@gmail.com>
# 
# This module is under the UIUC open-source license. See 
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
"""
import flexsolve as flx
import thermosteam as tmo
import numpy as np
from math import exp
from fluids.constants import R
from thermosteam import functional as fn
from numpy.typing import NDArray
from thermo import eos_mix
from .. import units_of_measure as thermo_units
from ..free_energy import (
    liquid_extension_margin,
    liquid_extension_anchor_multicomponent,
    liquid_extension_departure,
    get_excess_energy,
    Gas_Enthalpy_Ref_Gas,
    Gas_Entropy_Ref_Gas,
    Excess_Gas_Enthalpy_Ref_Gas,
    Excess_Gas_Entropy_Ref_Gas,
)
from ..lee_kesler import LeeKesler
from ..hayden_oconnell import HaydenOConnell
from ..base import PhaseHandle, MockPhaseTHandle, MockPhaseTPHandle, SparseVector, sparse
from .ideal_mixture_model import (
    SinglePhaseIdealTMixtureModel,
    IdealTMixtureModel, 
    IdealTPMixtureModel, 
    IdealEntropyModel, 
    IdealHvapModel
)
from .mixing_rules import (
    ViscosityMixtureModel,
    ThermalConductivityMixtureModel,
    SurfaceTensionMixtureModel,
)
from .._chemicals import Chemical, CompiledChemicals, chemical_data_array
from ..equilibrium.poyinting_correction_factors import MockPoyintingCorrectionFactors
from ..equilibrium import gibbs_excess_eos

__all__ = ('Mixture', 'IdealMixture', 'GibbsExcessMixture', 'EOSMixture', 
           'EOSGibbsExcessMixture', 'HaydenOConnellMixture')


# %% Convenience for EOS

def get_departure_property(eos, free_energy, phase):
    name = f"{free_energy}_dep_{phase}"
    try: return getattr(eos, name)
    except: # Maybe identified closer to another phase near supercritical conditions (doesn't matter)
        name = f"{free_energy}_dep_g" if phase == 'l' else f"{free_energy}_dep_l"
        return getattr(eos, name)

# %% Functions for building mixture models

def get_phase_handles(chemicals, var):
    getfield = getattr
    isa = isinstance
    handles = []
    for chemical in chemicals:
        obj = getfield(chemical, var)
        if isa(obj, PhaseHandle):
            phase_handle = obj
        elif var == 'Cn':
            phase_handle = MockPhaseTHandle(var, obj)
        else:
            phase_handle = MockPhaseTPHandle(var, obj)
        handles.append(phase_handle)
    return handles

def create_mixture_model(chemicals, var, Model):
    return Model(get_phase_handles(chemicals, var), var)
    

# %% Energy balance

def iter_T_at_HP(T, H, H_model, phase, mol, P, Cn_model, Cn_cache):
    # Used to solve for temperature at given ethalpy 
    counter, Cn = Cn_cache
    if not counter % 5: Cn_cache[1] = Cn = Cn_model(phase, mol, T, P)
    Cn_cache[0] += 1
    return T + (H - H_model(phase, mol, T, P)) / Cn

def xiter_T_at_HP(T, H, H_model, phase_mol, P, Cn_model, Cn_cache):
    # Used to solve for temperature at given ethalpy 
    counter, Cn = Cn_cache
    if not counter % 5: Cn_cache[1] = Cn = Cn_model(phase_mol, T, P)
    Cn_cache[0] += 1
    return T + (H - H_model(phase_mol, T, P)) / Cn

def iter_T_at_SP(T, S, S_model, phase, mol, P, Cn_model, Cn_cache):
    # Used to solve for temperature at given entropy 
    counter, Cn = Cn_cache
    if not counter % 5: Cn_cache[1] = Cn = Cn_model(phase, mol, T, P)
    Cn_cache[0] += 1
    return T * exp((S - S_model(phase, mol, T, P)) / Cn)

def xiter_T_at_SP(T, S, S_model, phase_mol, P, Cn_model, Cn_cache):
    # Used to solve for temperature at given entropy 
    counter, Cn = Cn_cache
    if not counter % 5: Cn_cache[1] = Cn = Cn_model(phase_mol, T, P)
    Cn_cache[0] += 1
    return T * exp((S - S_model(phase_mol, T, P)) / Cn)

# %% Abstract mixture

stream_mixture_property_interface = {
    'H': ('H', True, False),
    'S': ('S', True, False),
    'C': ('Cn', True, False),
    'Hvap': ('epsilon', True, True),
    'h': ('H', False, False),
    's': ('S', False, False),
    'V': ('V', False, False),
    'Cn': ('Cn', False, False),
    'hvap': ('epsilon', False, True),
    'kappa': ('kappa', False, False),
    'mu': ('mu', False, False),
    'sigma': ('sigma', False, True),
    'epsilon': ('epsilon', False, True),
}

class Mixture:
    """
    Abstract class for estimating mixture properties.
    
    Abstract methods
    ----------------
    Cn(phase, mol, T) : float
        Molar isobaric heat capacity [J/mol/K].
    H(phase, mol, T) : float
        Enthalpy [J/mol].
    S(phase, mol, T, P) : float
        Entropy [J/mol].
    mu(phase, mol, T, P) : float
        Dynamic viscosity [Pa*s].
    V(phase, mol, T, P) : float
        Molar volume [m^3/mol].
    kappa(phase, mol, T, P) : float
        Thermal conductivity [W/m/K].
    Hvap(mol, T) : float
        Heat of vaporization [J/mol]
    sigma(mol, T, P) : float
        Surface tension [N/m].
    epsilon(mol, T, P) : float
        Relative permitivity [-]
    
    """
    MWs: NDArray[float] #: Component molecular weights [g/mol].
    maxiter = 20
    T_tol = 1e-6
    __slots__ = ()
    
    def __call__(self, 
            name, stream=None, *,
            mol=None, T=None, P=None,
            phase=None, phases=None,
        ):
        name, flow, nophase = stream_mixture_property_interface[name]
        if mol is None: mol = stream._imol.data
        else: mol = sparse(mol)
        total = mol.sum()
        if total == 0.:
            return 0. if flow else None
        else:
            if T is None: T = stream.T
            if P is None: P = stream.P
            composition = mol / total
            if mol.ndim == 2:
                if nophase:
                    calculate = getattr(self, name)
                    value = calculate(composition.sum(axis=0), T, P)
                else:
                    calculate = getattr(self, 'x' + name)
                    value = calculate(zip(phases or stream._imol._phases, composition), T, P)
            else:
                calculate = getattr(self, name)
                if nophase:
                    value = calculate(composition, T, P)
                else:
                    value = calculate(phase or stream._imol._phase, composition, T, P)
            return value * total if flow else value  
    
    def MW(self, mol):
        """Return molecular weight [g/mol] given molar array [mol]."""
        if mol.__class__ is not SparseVector: mol = SparseVector(mol)
        total_mol = mol.sum()
        return (self.MWs * mol).sum() / total_mol if total_mol else 0.
    
    def rho(self, phase, mol, T, P):
        """Mixture density [kg/m^3]"""
        MW = self.MW(mol)
        return fn.V_to_rho(self.V(phase, mol, T, P), MW) if MW else 0.
    
    def Cp(self, phase, mol, T):
        """Mixture isobaric heat capacity [J/g/K]"""
        MW = self.MW(mol)
        return self.Cn(phase, mol, T) / MW if MW else 0.
    
    def alpha(self, phase, mol, T, P):
        """Mixture thermal diffusivity [m^2/s]."""
        Cp = self.Cp(phase, mol, T)
        return fn.alpha(self.kappa(phase, mol, T, P), 
                        self.rho(phase, mol, T, P), 
                        Cp * 1000.) if Cp else 0.
    
    def nu(self, phase, mol, T, P):
        """Mixture kinematic viscosity [m^2/s]."""
        rho = self.rho(phase, mol, T, P)
        return fn.mu_to_nu(self.mu(phase, mol, T, P), 
                           rho) if rho else 0.
    
    def Pr(self, phase, mol, T, P):
        """Mixture Prandtl number [-]."""
        Cp = self.Cp(phase, mol, T)
        return fn.Pr(Cp * 1000.,
                     self.kappa(phase, mol, T, P), 
                     self.mu(phase, mol, T, P)) if Cp else 0.
    
    def xrho(self, phase_mol, T, P):
        """Multi-phase mixture density [kg/m3]."""
        return sum([self.rho(phase, mol, T, P) for phase, mol in phase_mol])
    
    def xCp(self, phase_mol, T):
        """Multi-phase mixture isobaric heat capacity [J/g/K]."""
        return sum([self.Cp(phase, mol, T) for phase, mol in phase_mol])
    
    def xalpha(self, phase_mol, T, P):
        """Multi-phase mixture thermal diffusivity [m^2/s]."""
        return sum([self.alpha(phase, mol, T, P) for phase, mol in phase_mol])
    
    def xnu(self, phase_mol, T, P):
        """Multi-phase mixture kinematic viscosity [m^2/s]."""
        return sum([self.nu(phase, mol, T, P) for phase, mol in phase_mol])
    
    def xPr(self, phase_mol, T, P):
        """Multi-phase mixture Prandtl number [-]."""
        return sum([self.Pr(phase, mol, T, P) for phase, mol in phase_mol])
    
    def get_property(self, name, units, *args, **kwargs):
        """
        Return property in requested units.

        Parameters
        ----------
        name : str
            Name of stream property.
        units : str
            Units of measure.
        *args, **kwargs :
            Phase, material and thermal condition.

        """
        value = getattr(self, name)(*args, **kwargs)
        units_dct = thermo_units.chemical_units_of_measure
        if name in units_dct:
            original_units = units_dct[name]
        else:
            raise ValueError(f"'{name}' is not thermodynamic property")
        return original_units.convert(value, units)
    
    def H(self, phase, mol, T, P):
        """Return enthalpy [J/mol]."""
        H = self._H(phase, mol, T, P)
        if self.include_excess_energies: H += self._H_excess(phase, mol, T, P)
        return H
    
    def S(self, phase, mol, T, P):
        """Return entropy in [J/mol/K]."""
        S = self._S(phase, mol, T, P)
        if self.include_excess_energies: S += self._S_excess(phase, mol, T, P)
        return S
    
    def solve_T_at_HP(self, phase, mol, H, T_guess, P):
        """Solve for temperature in Kelvin."""
        args = (H, self.H, phase, mol, P, self.Cn, [0, None])
        T = iter_T_at_HP(T_guess, *args)
        if abs(T - T_guess) < self.T_tol: return T
        T_guess = flx.aitken(iter_T_at_HP, T, self.T_tol, args, self.maxiter, checkiter=False)
        T = iter_T_at_HP(T_guess, *args)
        return (
            flx.secant(
                lambda T: self.H(phase, mol, T, P) - H,
                x0=T_guess, x1=T, xtol=self.T_tol, ytol=0.
            )
            if abs(T - T_guess) > self.T_tol else T
        )
        
    def xsolve_T_at_HP(self, phase_mol, H, T_guess, P):
        """Solve for temperature in Kelvin."""
        phase_mol = tuple(phase_mol)
        args = (H, self.xH, phase_mol, P, self.xCn, [0, None])
        T = xiter_T_at_HP(T_guess, *args)
        if abs(T - T_guess) < self.T_tol: return T
        T_guess = flx.aitken(xiter_T_at_HP, T, self.T_tol, args, self.maxiter, checkiter=False)
        T = xiter_T_at_HP(T_guess, *args)
        return (
            flx.secant(
                lambda T: self.xH(phase_mol, T, P) - H,
                x0=T_guess, x1=T, xtol=self.T_tol, ytol=0., checkiter=False
            )
            if abs(T - T_guess) > self.T_tol else T
        )
    
    def solve_T_at_SP(self, phase, mol, S, T_guess, P):
        """Solve for temperature in Kelvin."""
        args = (S, self.S, phase, mol, P, self.Cn, [0, None])
        T = iter_T_at_SP(T_guess, *args)
        if abs(T - T_guess) < self.T_tol: return T
        T_guess = flx.aitken(iter_T_at_SP, T, self.T_tol, args, self.maxiter, checkiter=False)
        T = iter_T_at_SP(T_guess, *args)
        return (
            flx.secant(
                lambda T: self.S(phase, mol, T, P) - S,
                x0=T_guess, x1=T, xtol=self.T_tol, ytol=0.
            )
            if abs(T - T_guess) > self.T_tol else T
        )
        
    def xsolve_T_at_SP(self, phase_mol, S, T_guess, P):
        """Solve for temperature in Kelvin."""
        phase_mol = tuple(phase_mol)
        args = (S, self.xS, phase_mol, P, self.xCn, [0, None])
        T = xiter_T_at_SP(T_guess, *args)
        if abs(T - T_guess) < self.T_tol: return T
        T_guess = flx.aitken(xiter_T_at_SP, T, self.T_tol, args, self.maxiter, checkiter=False)
        T = xiter_T_at_SP(T_guess, *args)
        return (
            flx.secant(
                lambda T: self.xS(phase_mol, T, P) - S,
                x0=T_guess, x1=T, xtol=self.T_tol, ytol=0.
            )
            if abs(T - T_guess) > self.T_tol else T
        )
    
    def xCn(self, phase_mol, T, P=None):
        """Multi-phase mixture molar isobaric heat capacity [J/mol/K]."""
        return sum([self.Cn(phase, mol, T, P) for phase, mol in phase_mol])
    
    def xH(self, phase_mol, T, P):
        """Multi-phase mixture enthalpy [J/mol]."""
        H = self.H
        H_total = sum([H(phase, mol, T, P) for phase, mol in phase_mol])
        return H_total
    
    def xS(self, phase_mol, T, P):
        """Multi-phase mixture entropy [J/mol/K]."""
        S = self.S
        S_total = sum([S(phase, mol, T, P) for phase, mol in phase_mol])
        return S_total
    
    def xV(self, phase_mol, T, P):
        """Multi-phase mixture molar volume [mol/m^3]."""
        return sum([self.V(phase, mol, T, P) for phase, mol in phase_mol])
    
    def xmu(self, phase_mol, T, P):
        """Multi-phase mixture hydrolic [Pa*s]."""
        # Mixing rules take normalized composition of each phase
        mu = self.mu
        value = 0.
        for phase, mol in phase_mol:
            total = mol.sum()
            if total: value += total * mu(phase, mol / total, T, P)
        return value

    def xkappa(self, phase_mol, T, P):
        """Multi-phase mixture thermal conductivity [W/m/K]."""
        # Mixing rules take normalized composition of each phase
        kappa = self.kappa
        value = 0.
        for phase, mol in phase_mol:
            total = mol.sum()
            if total: value += total * kappa(phase, mol / total, T, P)
        return value
        
    def __repr__(self):
        return f"{type(self).__name__}(...)"
    
    def _info(self):
        return (f"{type(self).__name__}(...)")
    
    def show(self):
        print(self._info())
    _ipython_display_ = show


# %% Ideal mixture

class IdealMixture(Mixture):
    """
    Create an Mixture object for estimating mixture properties.
    
    Parameters
    ----------
    Cn : function(phase, mol, T)
        Molar isobaric heat capacity mixture model [J/mol/K].
    H : function(phase, mol, T)
        Enthalpy mixture model [J/mol].
    S : function(phase, mol, T, P)
        Entropy mixture model [J/mol].
    H_excess : function(phase, mol, T, P)
        Excess enthalpy mixture model [J/mol].
    S_excess : function(phase, mol, T, P)
        Excess entropy mixture model [J/mol].
    mu : function(phase, mol, T, P)
        Dynamic viscosity mixture model [Pa*s].
    V : function(phase, mol, T, P)
        Molar volume mixture model [m^3/mol].
    kappa : function(phase, mol, T, P)
        Thermal conductivity mixture model [W/m/K].
    Hvap : function(mol, T)
        Heat of vaporization mixture model [J/mol]
    sigma : function(mol, T, P)
        Surface tension mixture model [N/m].
    epsilon : function(mol, T, P)
        Relative permitivity mixture model [-]
    MWs : 1d array[float]
        Component molecular weights [g/mol].
    include_excess_energies=False : bool
        Whether to include excess energies
        in enthalpy and entropy calculations.
    
    Notes
    -----
    Although the mixture models are on a molar basis, this is only if the molar
    data is normalized before the calculation (i.e. the `mol` parameter is 
    normalized before being passed to the model).
    
    See also
    --------
    IdealTMixtureModel
    IdealTPMixtureModel
    
    Attributes
    ----------
    include_excess_energies : bool
        Whether to include excess energies
        in enthalpy and entropy calculations.
    Cn(phase, mol, T) : 
        Mixture molar isobaric heat capacity [J/mol/K].
    mu(phase, mol, T, P) : 
        Mixture dynamic viscosity [Pa*s].
    V(phase, mol, T, P) : 
        Mixture molar volume [m^3/mol].
    kappa(phase, mol, T, P) : 
        Mixture thermal conductivity [W/m/K].
    Hvap(mol, T, P) : 
        Mixture heat of vaporization [J/mol]
    sigma(mol, T, P) : 
        Mixture surface tension [N/m].
    epsilon(mol, T, P) : 
        Mixture relative permitivity [-].
    MWs : 1d-array[float]
        Component molecular weights [g/mol].
    
    """
    __slots__ = (
        'include_excess_energies',
        'mu', 'V', 'kappa',
        'Hvap', 'sigma', 'epsilon',
        'MWs', '_eos', '_Cn', '_H', '_H_excess', '_S', '_S_excess',
        '_cache',
    )
    
    def __init__(self, Cn, H, S, H_excess, S_excess,
                 mu, V, kappa, Hvap, sigma, epsilon,
                 MWs, eos=None, include_excess_energies=False):
        self.include_excess_energies = include_excess_energies
        self.mu = mu
        self.V = V
        self.kappa = kappa
        self.Hvap = Hvap
        self.sigma = sigma
        self.epsilon = epsilon
        self.MWs = MWs
        self._eos = eos
        self._Cn = Cn
        self._H = H
        self._S = S
        self._H_excess = H_excess
        self._S_excess = S_excess
    
    def Cn(self, phase, mol, T, P=101325):
        Cn = self._Cn(phase, mol, T, P)
        if not self.include_excess_energies or phase == 's': return Cn
        if mol.__class__ is SparseVector: 
            items = mol.dct.items()
        else:
            items = [(i, j) for i, j in enumerate(mol) if j]
        eos = self._eos
        for i, j in items:
            eosi = eos[i].to_TP(T, P)
            Cn += get_departure_property(eosi, 'Cp', phase) * j
        return Cn
    
    @classmethod
    def from_chemicals(cls, chemicals, 
                       include_excess_energies=False, 
                       cache=True,
                       Gamma=None):
        """
        Create a Mixture object from chemical objects.
        
        Parameters
        ----------
        chemicals : Iterable[Chemical]
            For retrieving pure component chemical data.
        include_excess_energies=False : bool
            Whether to include excess energies in enthalpy and entropy calculations.
        rule : str, optional
            Mixing rule. Defaults to 'ideal'.
        cache : optional
            Whether or not to use cached chemicals and cache new chemicals. Defaults to True.
    
        See also
        --------
        :class:`~.mixture.Mixture`
        :class:`~.IdealMixtureModel`
    
        Examples
        --------
        Calculate enthalpy of evaporation for a water and ethanol mixture:
        
        >>> from thermosteam import IdealMixture
        >>> mixture = IdealMixture.from_chemicals(['Water', 'Ethanol'])
        >>> mixture.Hvap([0.2, 0.8], 350)
        39750.62

        Calculate density for a water and ethanol mixture in g/L:

        >>> from thermosteam import Mixture
        >>> mixture = IdealMixture.from_chemicals(['Water', 'Ethanol'])
        >>> mixture.get_property('rho', 'g/L', 'l', [0.2, 0.8], 350, 101325)
        754.23
        
        """
        isa = isinstance
        if isa(chemicals, CompiledChemicals):
            MWs = chemicals.MW
            chemicals = chemicals.tuple
        else:
            chemicals = [(i if isa(i, Chemical) else Chemical(i, cache=cache)) for i in chemicals]
            MWs = chemical_data_array(chemicals, 'MW')
        getfield = getattr
        Cn = create_mixture_model(chemicals, 'Cn', IdealTMixtureModel)
        H = create_mixture_model(chemicals, 'H', IdealTPMixtureModel)
        S = create_mixture_model(chemicals, 'S', IdealEntropyModel)
        H_excess = create_mixture_model(chemicals, 'H_excess', IdealTPMixtureModel)
        S_excess = create_mixture_model(chemicals, 'S_excess', IdealTPMixtureModel)
        mu = create_mixture_model(chemicals, 'mu', IdealTPMixtureModel)
        V = create_mixture_model(chemicals, 'V', IdealTPMixtureModel)
        kappa = create_mixture_model(chemicals, 'kappa', IdealTPMixtureModel)
        Hvap = IdealHvapModel(chemicals)
        sigma = SinglePhaseIdealTMixtureModel([getfield(i, 'sigma') for i in chemicals], 'sigma')
        epsilon = SinglePhaseIdealTMixtureModel([getfield(i, 'epsilon') for i in chemicals], 'epsilon')
        eos = [i.eos for i in chemicals]
        return cls(Cn, H, S, H_excess, S_excess,
                   mu, V, kappa, Hvap, sigma, 
                   epsilon, MWs, eos,
                   include_excess_energies)
    
    def __repr__(self):
        return f"{type(self).__name__}(..., include_excess_energies={self.include_excess_energies})"
    
    def _info(self):
        return (f"{type(self).__name__}(...\n"
                f"    include_excess_energies={self.include_excess_energies}\n"
                 ")")


# %% Gibbs excess mixture

class GibbsExcessMixture(Mixture):
    r"""
    Create a GibbsExcessMixture object for estimating mixture properties,
    accounting for the excess Gibbs free energy of mixing of liquids by
    means of an activity coefficient model. Liquid phase ('l' and 'L')
    enthalpies, entropies, and heat capacities include excess terms
    [1]_:

    .. math::

        g^E = RT \sum_i x_i \ln \gamma_i

        h^E = -RT^2 \sum_i x_i \frac{\partial \ln \gamma_i}{\partial T}

        s^E = \frac{h^E - g^E}{T}

        c_p^E = \frac{\partial h^E}{\partial T} = -R \sum_i x_i \left(
            2T \frac{\partial \ln \gamma_i}{\partial T}
            + T^2 \frac{\partial^2 \ln \gamma_i}{\partial T^2}
        \right)

    Temperature derivatives of activity coefficients are given by the
    activity coefficient model (`f_der_T` and `f_der2_T`). Pure component
    contributions, heats of vaporization, relative permitivities, and molar
    volumes (Amagat's law) are computed by molar weighting. Transport and
    interfacial properties are computed by the following mixing rules (see
    :mod:`~thermosteam.mixture.mixing_rules`):

    * Liquid viscosity: logarithmic molar mixing (Grunberg-Nissan).
    * Gas viscosity: Wilke.
    * Liquid thermal conductivity: Li (DIPPR 9I).
    * Gas thermal conductivity: Wassiljewa with Mason-Saxena coefficients.
    * Surface tension: Winterfeld, Scriven, and Davis.

    Parameters
    ----------
    chemicals : tuple[Chemical]
        Chemicals in the same order as molar data.
    Gamma : type[:class:`~thermosteam.equilibrium.activity_coefficients.ActivityCoefficients`]
        Activity coefficient model.
    Cn_ideal : function(phase, mol, T)
        Ideal molar isobaric heat capacity mixture model [J/mol/K].
    H_ideal : function(phase, mol, T)
        Ideal enthalpy mixture model [J/mol].
    S_ideal : function(phase, mol, T, P)
        Ideal entropy mixture model, including the ideal entropy of
        mixing [J/mol].
    mu : function(phase, mol, T, P)
        Dynamic viscosity mixture model [Pa*s].
    V : function(phase, mol, T, P)
        Molar volume mixture model [m^3/mol].
    kappa : function(phase, mol, T, P)
        Thermal conductivity mixture model [W/m/K].
    Hvap : function(mol, T)
        Heat of vaporization mixture model [J/mol]
    sigma : function(mol, T, P)
        Surface tension mixture model [N/m].
    epsilon : function(mol, T, P)
        Relative permitivity mixture model [-]
    MWs : 1d array[float]
        Component molecular weights [g/mol].
    PCF : type[:class:`~thermosteam.equilibrium.poyinting_correction_factors.PoyintingCorrectionFactors`], optional
        Poyinting correction factor model, which also gives the pressure
        correction to liquid enthalpy, entropy, and heat capacity.
        Defaults to no correction.

    Examples
    --------
    >>> import thermosteam as tmo
    >>> mixture = tmo.GibbsExcessMixture.from_chemicals(
    ...     ['Water', 'Ethanol'], tmo.equilibrium.ModifiedUNIFACActivityCoefficients
    ... )
    >>> mixture.H('l', [0.5, 0.5], 350, 101325) # Enthalpy [J]
    5363.0

    References
    ----------
    .. [1] Prausnitz, J. M.; Lichtenthaler, R. N.; de Azevedo, E. G.
       Molecular Thermodynamics of Fluid-Phase Equilibria, 3rd ed.;
       Prentice Hall: Upper Saddle River, NJ, 1999.

    """
    __slots__ = (
        'chemicals', 'Gamma', 'Cn_ideal', 'H_ideal', 'S_ideal',
        'mu', 'V', 'kappa', 'Hvap', 'sigma', 'epsilon', 'MWs', 'PCF',
    )

    #: Phases that account for excess energies of mixing.
    liquid_phases = frozenset(['l', 'L'])

    def __init__(self, chemicals, Gamma, Cn_ideal, H_ideal, S_ideal,
                 mu, V, kappa, Hvap, sigma, epsilon, MWs, PCF=MockPoyintingCorrectionFactors):
        self.chemicals = tuple(chemicals)
        self.Gamma = Gamma
        self.PCF = PCF
        self.Cn_ideal = Cn_ideal
        self.H_ideal = H_ideal
        self.S_ideal = S_ideal
        self.mu = mu
        self.V = V
        self.kappa = kappa
        self.Hvap = Hvap
        self.sigma = sigma
        self.epsilon = epsilon
        self.MWs = MWs

    @classmethod
    def from_chemicals(cls, chemicals, Gamma, cache=True, PCF=MockPoyintingCorrectionFactors):
        """
        Create a GibbsExcessMixture object from chemical objects.

        Parameters
        ----------
        chemicals : Iterable[Chemical]
            For retrieving pure component chemical data.
        Gamma : type[ActivityCoefficients]
            Activity coefficient model.
        cache : optional
            Whether or not to use cached chemicals and cache new chemicals. Defaults to True.
        PCF : type[PoyintingCorrectionFactors], optional
            Poyinting correction factor model. Defaults to no correction.

        """
        isa = isinstance
        if isa(chemicals, CompiledChemicals):
            MWs = chemicals.MW
            chemicals = chemicals.tuple
        else:
            chemicals = [(i if isa(i, Chemical) else Chemical(i, cache=cache)) for i in chemicals]
            MWs = chemical_data_array(chemicals, 'MW')
        getfield = getattr
        Cn_ideal = create_mixture_model(chemicals, 'Cn', IdealTMixtureModel)
        H_ideal = create_mixture_model(chemicals, 'H', IdealTPMixtureModel)
        S_ideal = create_mixture_model(chemicals, 'S', IdealEntropyModel)
        IDs = [i.ID for i in chemicals]
        V = create_mixture_model(chemicals, 'V', IdealTPMixtureModel)
        mu = ViscosityMixtureModel(get_phase_handles(chemicals, 'mu'), MWs, IDs)
        kappa = ThermalConductivityMixtureModel(get_phase_handles(chemicals, 'kappa'), mu.models, V.models, MWs, IDs)
        Hvap = IdealHvapModel(chemicals)
        sigma = SurfaceTensionMixtureModel([getfield(i, 'sigma') for i in chemicals], V.models, IDs)
        epsilon = SinglePhaseIdealTMixtureModel([getfield(i, 'epsilon') for i in chemicals], 'epsilon')
        return cls(chemicals, Gamma, Cn_ideal, H_ideal, S_ideal,
                   mu, V, kappa, Hvap, sigma, epsilon, MWs, PCF)

    def _lngammas(self, gamma, x, T, P):
        return np.log(gamma.f(x, T, *gamma.args, P=P))

    def _dlngammas_dT(self, gamma, x, T, P):
        # Analytical temperature derivative from the activity coefficient model
        args = gamma.args
        return gamma.f_der_T(x, T, *args, P=P) / gamma.f(x, T, *args, P=P)

    def _GE(self, mol, T, P):
        """Return excess Gibbs free energy of mixing of a liquid [J]."""
        index = mol.nonzero_keys()
        N = len(index)
        if N < 2: return 0.
        x = np.fromiter(mol.nonzero_values(), float, N)
        total = x.sum()
        x /= total
        chemicals = self.chemicals
        gamma = self.Gamma([chemicals[i] for i in index])
        return R * T * (x * self._lngammas(gamma, x, T, P)).sum() * total

    def _HE(self, mol, T, P):
        """Return excess enthalpy of mixing of a liquid [J]."""
        index = mol.nonzero_keys()
        N = len(index)
        if N < 2: return 0.
        x = np.fromiter(mol.nonzero_values(), float, N)
        total = x.sum()
        x /= total
        chemicals = self.chemicals
        gamma = self.Gamma([chemicals[i] for i in index])
        return -R * T * T * (x * self._dlngammas_dT(gamma, x, T, P)).sum() * total

    def _SE(self, mol, T, P):
        """Return excess entropy of mixing of a liquid [J/K]."""
        index = mol.nonzero_keys()
        N = len(index)
        if N < 2: return 0.
        x = np.fromiter(mol.nonzero_values(), float, N)
        total = x.sum()
        x /= total
        chemicals = self.chemicals
        gamma = self.Gamma([chemicals[i] for i in index])
        lngammas = self._lngammas(gamma, x, T, P)
        dlngammas_dT = self._dlngammas_dT(gamma, x, T, P)
        # s^E = (h^E - g^E) / T
        return -R * (x * (T * dlngammas_dT + lngammas)).sum() * total

    def CnE(self, mol, T, P):
        """Return excess isobaric heat capacity of mixing of a liquid [J/K]."""
        if mol.__class__ is not SparseVector: mol = SparseVector(mol)
        index = mol.nonzero_keys()
        N = len(index)
        if N < 2: return 0.
        x = np.fromiter(mol.nonzero_values(), float, N)
        total = x.sum()
        x /= total
        chemicals = self.chemicals
        gamma = self.Gamma([chemicals[i] for i in index])
        # c_p^E = -R * sum_i(x_i * [2T * d ln gamma_i / dT + T^2 * d2 ln gamma_i / dT2])
        # d ln gamma / dT = gamma' / gamma
        # d2 ln gamma / dT2 = gamma'' / gamma - (gamma' / gamma)^2
        args = gamma.args
        gammas = gamma.f(x, T, *args, P=P)
        dlngammas_dT = gamma.f_der_T(x, T, *args, P=P) / gammas
        d2lngammas_dT2 = gamma.f_der2_T(x, T, *args, P=P) / gammas - dlngammas_dT * dlngammas_dT
        return -R * T * (x * (2. * dlngammas_dT + T * d2lngammas_dT2)).sum() * total

    def dh_dep_dzs(self, phase, mol, T, P):
        r"""
        Return partial molar excess enthalpies of mixing [J/mol],
        :math:`\bar{h}_i^E = \partial (n h^E) / \partial n_i =
        -RT^2 \partial \ln \gamma_i / \partial T`. Values are zero for
        non-liquid phases and for chemicals not present.
        """
        dh_dep_dzs = np.zeros(len(self.chemicals))
        if phase not in self.liquid_phases: return dh_dep_dzs
        if mol.__class__ is not SparseVector: mol = SparseVector(mol)
        index = mol.nonzero_keys()
        N = len(index)
        if N < 2: return dh_dep_dzs
        x = np.fromiter(mol.nonzero_values(), float, N)
        x /= x.sum()
        chemicals = self.chemicals
        gamma = self.Gamma([chemicals[i] for i in index])
        dh_dep_dzs[np.fromiter(index, int, N)] = -R * T * T * self._dlngammas_dT(gamma, x, T, P)
        return dh_dep_dzs

    def H(self, phase, mol, T, P):
        """Return enthalpy [J/mol]."""
        H = self.H_ideal(phase, mol, T, P)
        if phase in self.liquid_phases:
            if mol.__class__ is not SparseVector: mol = SparseVector(mol)
            H += self._HE(mol, T, P) + self.PCF.H(self, mol, T, P)
        return H

    def S(self, phase, mol, T, P):
        """Return entropy [J/mol/K]."""
        S = self.S_ideal(phase, mol, T, P)
        if phase in self.liquid_phases:
            if mol.__class__ is not SparseVector: mol = SparseVector(mol)
            S += self._SE(mol, T, P) + self.PCF.S(self, mol, T, P)
        return S

    def Cn(self, phase, mol, T, P=101325):
        """Return molar isobaric heat capacity [J/mol/K]."""
        Cn = self.Cn_ideal(phase, mol, T, P)
        if phase in self.liquid_phases:
            if mol.__class__ is not SparseVector: mol = SparseVector(mol)
            Cn += self.CnE(mol, T, P) + self.PCF.Cn(self, mol, T, P)
        return Cn

    def __repr__(self):
        return f"{type(self).__name__}(Gamma={self.Gamma.__name__}, ...)"

    def _info(self):
        return (f"{type(self).__name__}(...\n"
                f"    Gamma={self.Gamma.__name__}\n"
                 ")")


# %% Thermo mixture

class EOSMixture(Mixture):
    """
    Abstract class for estimating mixture properties with a cubic equation 
    of state. Enthalpies, entropies, heat capacities, and heats of 
    vaporization of liquid and gas phases include departures given by
    the equation of state. Gas molar volumes are given by the equation of 
    state, while liquid molar volumes are molar weighted (Amagat's law). 
    Transport and interfacial properties are computed by the following 
    mixing rules (see :mod:`~thermosteam.mixture.mixing_rules`):
    
    * Liquid viscosity: logarithmic molar mixing (Grunberg-Nissan).
    * Gas viscosity: Wilke.
    * Liquid thermal conductivity: Li (DIPPR 9I).
    * Gas thermal conductivity: Wassiljewa with Mason-Saxena coefficients.
    * Surface tension: Winterfeld, Scriven, and Davis.
    
    The departures of enthalpies, entropies, and heat capacities may be 
    given instead by the Lee-Kesler equation of state with the mixing rules 
    of Plöcker, Knapp, and Prausnitz (see :mod:`~thermosteam.lee_kesler`) 
    by passing `energy='Lee-Kesler'`. Phase equilibrium, gas molar 
    volumes, and heats of vaporization are still given by the cubic equation 
    of state.
    
    By default, liquid enthalpies, entropies, and heat capacities follow the 
    liquid heat capacity models of the pure chemicals, to which the departure 
    of the mixture minus the departures of the pure reference liquids is 
    added (see :mod:`~thermosteam.free_energy`). By passing 
    `ideal_gas_reference=True`, they are instead the ideal gas properties
    plus the liquid departures, as for gases (and as in process simulators 
    with equation of state property packages; e.g., Peng-Robinson in DWSIM). 
    The reference phase of each chemical keeps its reference enthalpy and 
    entropy at the reference temperature and pressure, so that enthalpies 
    remain consistent with heats of formation. Only chemicals in the 
    equation of state are affected.
    
    """
    __slots__ = (
        'chemicals', 'eos_chemical_index', 'Cn_ideal', 'mu', 'V_ideal', 
        'kappa', 'sigma', 'epsilon', 'MWs', 
        'H_ideal', 'S_ideal', 
        'H_excess', 'S_excess', 
        'eos_cache', 'active_eos', 'energy_EOS', 'ideal_gas_reference',
        'liquid_extension_anchor_key', 'liquid_extension_anchor_eos',
    )
    chemsep_db = None
    
    #: Equations of state for departure energies by name of energy method.
    energy_methods = {'Lee-Kesler': LeeKesler}
    
    def __init__(self, chemicals, eos_chemical_index, 
                 Cn_ideal, H_ideal, S_ideal, 
                 mu, V, kappa, sigma, epsilon, MWs, energy=None, ideal_gas_reference=False):
        self.chemicals = chemicals
        self.eos_chemical_index = eos_chemical_index
        self.ideal_gas_reference = ideal_gas_reference
        if energy is None:
            self.energy_EOS = self.EOS
        elif energy in self.energy_methods:
            self.energy_EOS = self.energy_methods[energy]
        else:
            raise ValueError(
                f"energy method {energy!r} not implemented; "
                f"valid options are {list(self.energy_methods)}"
            )
        self.Cn_ideal = Cn_ideal
        self.H_ideal = H_ideal
        self.S_ideal = S_ideal
        self.mu = mu
        self.V_ideal = V
        self.kappa = kappa
        self.sigma = sigma
        self.epsilon = epsilon
        self.MWs = MWs
        self.eos_cache = {}
        self.active_eos = {}
        self.liquid_extension_anchor_key = () # Pressure, composition, and chemicals of the cached liquid anchor
        
        # Ensure consistent equation of state
        eos_chemicals = [i for _, i in eos_chemical_index.values()]
        mol = np.zeros(len(chemicals))
        mol[list(eos_chemical_index)] = 1.
        eos_mix = self.eos_args('g', mol, 298.15, 101325)[0]
        if eos_mix is not None: 
            energy_eos_mix = self.eos_args('g', mol, 298.15, 101325, energy=True)[0]
            for chemical, eos, energy_eos in zip(eos_chemicals, eos_mix.pures(), energy_eos_mix.pures()):
                chemical._eos = eos
                chemical.reset_free_energies(energy_eos)
            
        # Populate excess energies
        for name in ('H_excess', 'S_excess'):
            E_excess = {}
            setattr(self, name, E_excess)
            for phase in 'lg':
                E_excess[phase] = E_excess_phase = []
                for chemical in eos_chemicals:
                    handle = getattr(chemical, name)
                    E_excess_phase.append(
                        getattr(handle, 'g' if ideal_gas_reference else phase, handle)
                    )
        
        if ideal_gas_reference:
            # Liquids of chemicals in the equation of state follow the ideal gas models
            Cn_handles = list(Cn_ideal.models)
            H_handles = list(H_ideal.models)
            S_handles = list(S_ideal.models)
            for i, (k, chemical) in eos_chemical_index.items():
                Cn = Cn_handles[i]
                H = H_handles[i]
                S = S_handles[i]
                H_g = H.g
                S_g = S.g
                if chemical.phase_ref == 'l':
                    # The ideal gas is anchored at the reference liquid, which
                    # keeps its reference enthalpy and entropy
                    T_ref = chemical.T_ref
                    P_ref = chemical.P_ref
                    eos = chemical.energy_eos
                    H_g = Gas_Enthalpy_Ref_Gas.functor(Cn.g, T_ref, chemical.H_ref)
                    S_g = Gas_Entropy_Ref_Gas.functor(Cn.g, T_ref, P_ref, chemical.S0)
                    H_dep_ref = Excess_Gas_Enthalpy_Ref_Gas.functor(eos, get_excess_energy(eos, T_ref, P_ref, 'H', 'l'))
                    S_dep_ref = Excess_Gas_Entropy_Ref_Gas.functor(eos, get_excess_energy(eos, T_ref, P_ref, 'S', 'l'))
                    for phase in 'lg':
                        self.H_excess[phase][k] = H_dep_ref
                        self.S_excess[phase][k] = S_dep_ref
                Cn_handles[i] = type(Cn)(Cn.var, Cn.s, Cn.g, Cn.g, Cn.Tc)
                H_handles[i] = type(H)(H.var, H.s, H_g, H_g, H.Tc)
                S_handles[i] = type(S)(S.var, S.s, S_g, S_g, S.Tc)
            Cn_ideal.models = tuple(Cn_handles)
            H_ideal.models = tuple(H_handles)
            S_ideal.models = tuple(S_handles)
    
    def solve_T_at_HP(self, phase, mol, H, T_guess, P):
        """Solve for temperature in Kelvin."""
        self.active_eos[phase] = self.eos_args(phase, mol, T_guess, P, energy=True)
        T = super().solve_T_at_HP(phase, mol, H, T_guess, P)
        self.active_eos.clear()
        return T
        
    def xsolve_T_at_HP(self, phase_mol, H, T_guess, P):
        """Solve for temperature in Kelvin."""
        phase_mol = tuple(phase_mol)
        for phase, mol in phase_mol: self.active_eos[phase] = self.eos_args(phase, mol, T_guess, P, energy=True)
        T = super().xsolve_T_at_HP(phase_mol, H, T_guess, P)
        self.active_eos.clear()
        return T
    
    def solve_T_at_SP(self, phase, mol, S, T_guess, P):
        """Solve for temperature in Kelvin."""
        self.active_eos[phase] = self.eos_args(phase, mol, T_guess, P, energy=True)
        T = super().solve_T_at_SP(phase, mol, S, T_guess, P)
        self.active_eos.clear()
        return T
        
    def xsolve_T_at_SP(self, phase_mol, S, T_guess, P):
        """Solve for temperature in Kelvin."""
        phase_mol = tuple(phase_mol)
        for phase, mol in phase_mol: self.active_eos[phase] = self.eos_args(phase, mol, T_guess, P, energy=True)
        T = super().xsolve_T_at_SP(phase_mol, S, T_guess, P)
        self.active_eos.clear()
        return T
    
    @property
    def energy(self):
        """[str] Name of the method for departure energies, or None if given 
        by the cubic equation of state."""
        EOS = self.energy_EOS
        for name, energy_EOS in self.energy_methods.items():
            if EOS is energy_EOS: return name
    
    def eos_parameters(self, EOS, chemicals):
        """Return a dictionary of parameters of an equation of state for the 
        given chemicals, which are independent of temperature, pressure, and 
        composition."""
        data = tmo.ChemicalData(chemicals)
        if EOS is LeeKesler:
            kijs = tmo.equilibrium.Plocker_Knapp_kijs(chemicals)
        elif self.chemsep_db is None:
            kijs = None
        else:
            try:
                kijs = tmo.equilibrium.get_kijs(self.chemsep_db, chemicals)
            except:
                kijs = None
        return dict(Tcs=data.Tcs, Pcs=data.Pcs, omegas=data.omegas, kijs=kijs)
    
    def eos_args(self, phase, mol, T, P, energy=False):
        """
        Return the equation of state object at the given condition, the 
        indices of all chemicals present, the indices of the chemicals 
        present among those in the equation of state, and their total moles.
        If `energy` is True, the equation of state for departure energies is 
        returned.
        
        """
        EOS = self.energy_EOS if energy else self.EOS
        if energy and phase in self.active_eos:
            eos, index, eos_index, eos_mol = self.active_eos[phase]
            if eos is None or (eos.T == T and eos.P == P):
                return eos, index, eos_index, eos_mol
            else:
                eos = eos.to_TP_zs(
                    T=T, P=P, zs=eos.zs, 
                    only_g=phase=='g', only_l=phase=='l',
                    fugacities=False
                )
                return eos, index, eos_index, eos_mol
        if mol.__class__ is SparseVector: 
            items = mol.dct.items()
        else:
            items = [(i, j) for i, j in enumerate(mol) if j]
        eos_chemical_index = self.eos_chemical_index
        chemical_subset = []
        mol_subset = []
        eos_mol = 0
        index = []
        eos_index = []
        for i, j in items:
            index.append(i)
            if i in eos_chemical_index:
                k, chemical = eos_chemical_index[i]
                chemical_subset.append(chemical)
                eos_index.append(k)
                mol_subset.append(j)
                eos_mol += j
        zs = [i / eos_mol for i in mol_subset]
        eos_chemicals = tuple(chemical_subset)
        key = (EOS, eos_chemicals, phase) # EOS objects keep the root (phase) they were created with
        cache = self.eos_cache
        only_g = phase == 'g'
        only_l = phase == 'l'
        if key in cache:
            eos = cache[key]
            if eos is not None:
                eos = eos.to_TP_zs(
                    T=T, P=P, zs=zs, only_g=only_g, only_l=only_l,
                    fugacities=False
                )
        else:
            if eos_chemicals == ():
                eos = None
            else:
                eos = EOS(
                    T=T, P=P, zs=zs, only_g=only_g, only_l=only_l,
                    fugacities=False, **self.eos_parameters(EOS, eos_chemicals)
                )
            cache[key] = eos
        return eos, index, eos_index, eos_mol

    def V(self, phase, mol, T, P):
        """Return molar volume [m^3/mol]."""
        if phase != 'g': return self.V_ideal(phase, mol, T, P)
        eos, index, eos_index, eos_mol = self.eos_args(phase, mol, T, P)
        if eos is None: return self.V_ideal(phase, mol, T, P)
        try: V = eos.V_g
        except: V = eos.V_l # Maybe identified closer to liquid near supercritical conditions
        V *= eos_mol
        eos_chemical_index = self.eos_chemical_index
        V_ideal_models = self.V_ideal.models
        for i in index:
            if i not in eos_chemical_index: V += mol[i] * V_ideal_models[i](phase, T, P)
        return V
    
    def Hvap(self, mol, T, P):
        phase = 'l'
        eos, _, _, eos_mol = self.eos_args(phase, mol, T, P)
        if eos is None: return 0
        return eos.Hvap(T) * eos_mol

    def dh_dep_dzs(self, phase, mol, T, P):
        if phase == 's': return 0 * mol
        eos, index, eos_index, eos_mol = self.eos_args(
            phase, mol, T, P, energy=True
        )
        dnH_dep_dns = np.zeros(len(self.chemicals))
        if eos is None: return dnH_dep_dns
        if phase == 'l':
            # Beyond the limit of the liquid branch, the composition derivative
            # at the limit is used (that of the extension's heat capacity is neglected)
            eos_a = self.liquid_extension_anchor(eos)
            H_dep = liquid_extension_departure(eos, eos_a, 'H')
            dH_dep_dzs = np.array(eos_a.dH_dep_dzs(eos_a.Z_l if hasattr(eos_a, 'V_l') else eos_a.Z_g))
        else:
            H_dep = get_departure_property(eos, 'H', phase)
            dH_dep_dzs = np.array(eos.dH_dep_dzs(eos.Z_g if hasattr(eos, 'V_g') else eos.Z_l))
        # Partial molar departure enthalpies, d(n H_dep)/dn_i, from the mole fraction derivatives
        eos_chemical_index = self.eos_chemical_index
        index = [i for i in index if i in eos_chemical_index]
        dnH_dep_dns[index] = H_dep + dH_dep_dzs - np.dot(eos.zs, dH_dep_dzs)
        H_excess = self.H_excess[phase]
        for i, j in zip(index, eos_index):
            dnH_dep_dns[i] -= H_excess[j](T, P, ref=True)
        return dnH_dep_dns

    def liquid_extension_anchor(self, eos):
        """
        Return `eos` if its liquid root is within the limit of the liquid
        branch. Otherwise, return the EOS object at the limit (at the same
        pressure and composition), from which the liquid departure is extended
        in temperature (see `thermosteam.free_energy.liquid_extension_departure`).
        The last anchor is cached, as property calls at the same pressure and
        composition (e.g., when solving for temperature) share it.

        """
        margin = liquid_extension_margin(eos)
        if margin > 0: return eos
        key = (eos.P, eos.zs, eos.Tcs)
        if key != self.liquid_extension_anchor_key:
            self.liquid_extension_anchor_eos = liquid_extension_anchor_multicomponent(eos, margin)
            self.liquid_extension_anchor_key = key
        return self.liquid_extension_anchor_eos

    def Cn(self, phase, mol, T, P=101325):
        """Return heat capacity [J/mol/K]."""
        if mol.__class__ is not SparseVector: mol = SparseVector(mol)
        Cn = self.Cn_ideal(phase, mol, T, P)
        if phase == 's': return Cn
        eos, index, eos_index, eos_mol = self.eos_args(
            phase, mol, T, P, energy=True
        )
        if eos is None: return Cn
        # Temperature derivative of the reference departures used by H (central difference)
        H_excess = self.H_excess[phase]
        dT = 1e-3
        dH_ref_dT = 0
        for i, z in zip(eos_index, eos.zs):
            H_excess_i = H_excess[i]
            dH_ref_dT += z * (H_excess_i(T + dT, P, ref=True) - H_excess_i(T - dT, P, ref=True))
        dH_ref_dT /= 2 * dT
        if phase == 'l':
            Cp_dep = liquid_extension_departure(eos, self.liquid_extension_anchor(eos), 'Cp')
        else:
            Cp_dep = get_departure_property(eos, 'Cp', phase)
        Cn += (Cp_dep - dH_ref_dT) * eos_mol
        return Cn

    def H(self, phase, mol, T, P):
        """Return enthalpy [J/mol]."""
        if mol.__class__ is not SparseVector: mol = SparseVector(mol)
        H = self.H_ideal(phase, mol, T, P)
        if phase == 's': return H
        eos, index, eos_index, eos_mol = self.eos_args(
            phase, mol, T, P, energy=True
        )
        if eos is None: return H
        if phase == 'l':
            H_dep = liquid_extension_departure(eos, self.liquid_extension_anchor(eos), 'H')
        else:
            H_dep = get_departure_property(eos, 'H', phase)
        H_excess = self.H_excess[phase]
        H_ref = 0
        for i, z in zip(eos_index, eos.zs):
            H_ref += z * H_excess[i](T, P, ref=True)
        return H + (H_dep - H_ref) * eos_mol

    def S(self, phase, mol, T, P):
        """Return entropy [J/mol/K]."""
        if mol.__class__ is not SparseVector: mol = SparseVector(mol)
        S = self.S_ideal(phase, mol, T, P)
        if phase == 's': return S
        eos, index, eos_index, eos_mol = self.eos_args(
            phase, mol, T, P, energy=True
        )
        if eos is None: return S
        if phase == 'l':
            S_dep = liquid_extension_departure(eos, self.liquid_extension_anchor(eos), 'S')
        else:
            S_dep = get_departure_property(eos, 'S', phase)
        S_excess = self.S_excess[phase]
        S_ref = 0
        for i, z in zip(eos_index, eos.zs):
            S_ref += z * S_excess[i](T, P, ref=True)
        return S + (S_dep - S_ref) * eos_mol

    @property
    def options(self):
        """[dict] Keyword arguments of `from_chemicals` that recreate the 
        mixture with other chemicals."""
        return dict(energy=self.energy, ideal_gas_reference=self.ideal_gas_reference)

    @classmethod
    def from_chemicals(cls, chemicals, eos_chemical_index=None, cache=True, energy=None, **kwargs):
        """
        Create a EOSMixture object from chemical objects.
        
        Parameters
        ----------
        chemicals : Iterable[Chemical]
            For retrieving pure component chemical data.
        eos_chemical_index : Dict[int, tuple[int, Chemical]]
            index-(eos_index, eos_chemical) pairs.
        cache : optional
            Whether or not to use cached chemicals and cache new chemicals. Defaults to True.
        energy : str, optional
            Method for the departures of enthalpies, entropies, and heat 
            capacities. If 'Lee-Kesler', departures are given by the 
            Lee-Kesler equation of state with the mixing rules of Plöcker, 
            Knapp, and Prausnitz regardless of the cubic equation of state. 
            Defaults to the cubic equation of state.
        ideal_gas_reference : bool, optional
            Whether liquid enthalpies, entropies, and heat capacities are the
            ideal gas properties plus the liquid departures (as for gases) 
            instead of following the liquid heat capacity models of the pure 
            chemicals. Defaults to False.
        **kwargs
            Other parameters of the mixture (given by subclasses).
    
        Examples
        --------
        Calculate enthalpy of evaporation for a water and ethanol mixture:
        
        >>> from thermosteam import PRMixture
        >>> mixture = PRMixture.from_chemicals(['Water', 'Ethanol'])
        >>> mixture.Hvap([0.2, 0.8], 350, 101325)
        40817.32

        Calculate density for a water and ethanol mixture in g/L:

        >>> from thermosteam import PRMixture
        >>> mixture = PRMixture.from_chemicals(['Water', 'Ethanol'])
        >>> mixture.get_property('rho', 'g/L', 'l', [0.2, 0.8], 350, 101325)
        754.23
        
        Estimate enthalpies with the Lee-Kesler equation of state instead of
        the Peng-Robinson equation of state:
        
        >>> mixture = PRMixture.from_chemicals(['Propane', 'Pentane'], energy='Lee-Kesler')
        >>> mixture.H('g', [0.5, 0.5], 400., 1e6)
        23270.0
        
        """
        isa = isinstance
        if isa(chemicals, CompiledChemicals):
            MWs = chemicals.MW
            chemicals = chemicals.tuple
        else:
            chemicals = [(i if isa(i, Chemical) else Chemical(i, cache=cache)) for i in chemicals]
            MWs = chemical_data_array(chemicals, 'MW')
        if eos_chemical_index is None:
            eos_chemicals = [
                (i, j) for i, j in enumerate(chemicals) 
                if j.locked_state is None and 
                j.Tc is not None and 
                j.Pc is not None
            ]
            eos_chemical_index = {i: (k, j) for k, (i, j) in enumerate(eos_chemicals)}
        getfield = getattr
        Cn = create_mixture_model(chemicals, 'Cn', IdealTMixtureModel)
        H = create_mixture_model(chemicals, 'H', IdealTPMixtureModel)
        S = create_mixture_model(chemicals, 'S', IdealEntropyModel)
        V = create_mixture_model(chemicals, 'V', IdealTPMixtureModel)
        IDs = [i.ID for i in chemicals]
        mu = ViscosityMixtureModel(get_phase_handles(chemicals, 'mu'), MWs, IDs)
        kappa = ThermalConductivityMixtureModel(get_phase_handles(chemicals, 'kappa'), mu.models, V.models, MWs, IDs)
        sigma = SurfaceTensionMixtureModel([getfield(i, 'sigma') for i in chemicals], V.models, IDs)
        epsilon = SinglePhaseIdealTMixtureModel([getfield(i, 'epsilon') for i in chemicals], 'epsilon')
        return cls(chemicals, eos_chemical_index, Cn, H, S, mu, V, kappa, sigma, epsilon, MWs, energy, **kwargs)
    
    @classmethod
    def subclass(cls, EOS, name=None):
        if name is None: name = EOS.__name__.replace('MIX', '') + 'Mixture'
        return type(name, (cls,), dict(EOS=EOS, cache={}))

    def __repr__(self):
        options = ''
        energy = self.energy
        if energy is not None: options += f", energy={energy!r}"
        if self.ideal_gas_reference: options += ", ideal_gas_reference=True"
        return f"{type(self).__name__}(...{options})"

    def _info(self):
        info = (
            f"{type(self).__name__}(\n"
            f"    eos_chemicals=[{', '.join([i.ID for _, i in self.eos_chemical_index.values()])}]"
        )
        energy = self.energy
        if energy is not None: info += f",\n    energy={energy!r}"
        if self.ideal_gas_reference: info += ",\n    ideal_gas_reference=True"
        return info + "\n)"


class EOSGibbsExcessMixture(EOSMixture):
    """
    Abstract class for estimating mixture properties with a cubic equation
    of state with excess Gibbs energy mixing rules (e.g., VTPR and UMR-PRU),
    where an activity coefficient model gives the attractive parameter of 
    the mixture (see :mod:`~thermosteam.equilibrium.gibbs_excess_eos`). 
    Mixture properties are estimated as in 
    :class:`~thermosteam.mixture.EOSMixture`.
    
    Subclasses are created from an equation of state, which defines the
    activity coefficient model and the pure component parameters:
        
    >>> import thermosteam as tmo
    >>> from thermosteam.equilibrium import UMRPRU, ModifiedUNIFACActivityCoefficients
    >>> class UMRPRDortmund(UMRPRU): # Universal mixing rule with modified UNIFAC (Dortmund)
    ...     Gamma = ModifiedUNIFACActivityCoefficients
    >>> UMRPRDortmundMixture = tmo.EOSGibbsExcessMixture.subclass(UMRPRDortmund)
    >>> mixture = UMRPRDortmundMixture.from_chemicals(['Water', 'Ethanol'])
    >>> mixture.H('l', [0.5, 0.5], 350, 101325) # Enthalpy [J]
    5541.3
    
    Examples
    --------
    Calculate the enthalpy of a liquid mixture of water and ethanol with VTPR:
    
    >>> from thermosteam import VTPRMixture
    >>> mixture = VTPRMixture.from_chemicals(['Water', 'Ethanol'])
    >>> mixture.H('l', [0.5, 0.5], 350, 101325) # Enthalpy [J]
    5506.2
    
    """
    __slots__ = ()
    
    def eos_parameters(self, EOS, chemicals):
        if EOS is self.EOS: return EOS.parameters(chemicals)
        return super().eos_parameters(EOS, chemicals) # Equation of state for departure energies

class HaydenOConnellMixture(EOSMixture):
    """
    Create a HaydenOConnellMixture object for estimating mixture properties
    with the Hayden-O'Connell correlation for second virial coefficients 
    [1]_ in the gas phase. Gas enthalpies, entropies, heat capacities, and 
    molar volumes are given by the virial equation or, if any pair of 
    chemicals is strongly associating (e.g., carboxylic acids), by the 
    chemical theory of dimerization [2]_ [3]_ (see 
    :mod:`~thermosteam.hayden_oconnell`).
    
    The equation of state does not describe liquids. Liquids are ideal 
    mixtures unless an activity coefficient model is given, in which case 
    their enthalpies, entropies, and heat capacities include the excess 
    terms of :class:`~thermosteam.mixture.GibbsExcessMixture`. Heats of 
    vaporization and liquid molar volumes are molar weighted. Transport and 
    interfacial properties are computed as in 
    :class:`~thermosteam.mixture.EOSMixture`.
    
    Examples
    --------
    Enthalpy and heat capacity of an acetic acid and water vapor. The heat 
    capacity is about three times that of an ideal gas because the dimers of 
    acetic acid dissociate with temperature:
    
    >>> import thermosteam as tmo
    >>> chemicals = tmo.Chemicals(['AceticAcid', 'Water'], cache=True)
    >>> mixture = tmo.HaydenOConnellMixture.from_chemicals(chemicals)
    >>> round(mixture.H('g', [0.5, 0.5], 400., 101325.))
    45265
    >>> round(mixture.Cn('g', [0.5, 0.5], 400., 101325.), 1)
    168.3
    
    Include the excess enthalpy of the liquid by passing an activity 
    coefficient model, and create a property package with the same vapor 
    model for phase equilibrium:
        
    >>> Gamma = tmo.equilibrium.ModifiedUNIFACActivityCoefficients
    >>> mixture = tmo.HaydenOConnellMixture.from_chemicals(chemicals, Gamma=Gamma)
    >>> round(mixture.H('l', [0.5, 0.5], 350., 101325.))
    5997
    >>> thermo = tmo.Thermo(
    ...     chemicals, mixture, Gamma=Gamma,
    ...     Phi=tmo.equilibrium.HaydenOConnellFugacityCoefficients,
    ...     PCF=tmo.equilibrium.HaydenOConnellPoyintingCorrectionFactors,
    ... )
    
    The same property package by name:
    
    >>> thermo = tmo.Thermo(chemicals, pkg='Hayden-OConnell | Dortmund-UNIFAC')
    >>> thermo.mixture
    HaydenOConnellMixture(Gamma=ModifiedUNIFACActivityCoefficients, ...)
    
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
    __slots__ = ('Gamma', 'association_threshold')
    EOS = HaydenOConnell
    cache = {}
    liquid_phases = GibbsExcessMixture.liquid_phases
    
    # Excess energies of liquids are those of GibbsExcessMixture
    _lngammas = GibbsExcessMixture._lngammas
    _dlngammas_dT = GibbsExcessMixture._dlngammas_dT
    _HE = GibbsExcessMixture._HE
    _SE = GibbsExcessMixture._SE
    CnE = GibbsExcessMixture.CnE
    
    def __init__(self, chemicals, eos_chemical_index, 
                 Cn_ideal, H_ideal, S_ideal, 
                 mu, V, kappa, sigma, epsilon, MWs, energy=None,
                 Gamma=None, association_threshold=4.5):
        self.Gamma = Gamma
        self.association_threshold = association_threshold
        super().__init__(chemicals, eos_chemical_index, Cn_ideal, H_ideal, S_ideal, 
                         mu, V, kappa, sigma, epsilon, MWs, energy)
    
    @classmethod
    def from_chemicals(cls, chemicals, eos_chemical_index=None, cache=True, energy=None,
                       Gamma=None, association_threshold=4.5):
        """
        Create a HaydenOConnellMixture object from chemical objects.
        
        Parameters
        ----------
        chemicals : Iterable[Chemical]
            For retrieving pure component chemical data.
        eos_chemical_index : Dict[int, tuple[int, Chemical]]
            index-(eos_index, eos_chemical) pairs.
        cache : optional
            Whether or not to use cached chemicals and cache new chemicals. Defaults to True.
        energy : str, optional
            Method for the departures of gas enthalpies, entropies, and heat 
            capacities (see :class:`~thermosteam.mixture.EOSMixture`). 
            Defaults to Hayden-O'Connell.
        Gamma : type[ActivityCoefficients], optional
            Activity coefficient model for the excess energies of liquids.
            Defaults to ideal liquids.
        association_threshold : float, optional
            The vapor follows the chemical theory if any association or 
            solvation parameter is at least this value. Defaults to 4.5 (that 
            of carboxylic acids), as recommended in [1]_.
        
        """
        return super().from_chemicals(chemicals, eos_chemical_index, cache, energy, 
                                      Gamma=Gamma, association_threshold=association_threshold)
    
    @property
    def options(self):
        return dict(energy=self.energy, Gamma=self.Gamma, association_threshold=self.association_threshold)
    
    def eos_parameters(self, EOS, chemicals):
        if EOS is HaydenOConnell: 
            return dict(**EOS.parameters(chemicals), association_threshold=self.association_threshold)
        return super().eos_parameters(EOS, chemicals) # Equation of state for departure energies

    def Hvap(self, mol, T, P=None):
        return IdealHvapModel(self.chemicals)(mol, T)
    
    def dh_dep_dzs(self, phase, mol, T, P):
        if phase == 'g': return super().dh_dep_dzs(phase, mol, T, P)
        if self.Gamma is None: return np.zeros(len(self.chemicals))
        return GibbsExcessMixture.dh_dep_dzs(self, phase, mol, T, P)

    def Cn(self, phase, mol, T, P=101325):
        """Return heat capacity [J/mol/K]."""
        if phase == 'g': return super().Cn(phase, mol, T, P)
        Cn = self.Cn_ideal(phase, mol, T, P)
        if self.Gamma and phase in self.liquid_phases: Cn += self.CnE(mol, T, P)
        return Cn

    def H(self, phase, mol, T, P):
        """Return enthalpy [J/mol]."""
        if phase == 'g': return super().H(phase, mol, T, P)
        if mol.__class__ is not SparseVector: mol = SparseVector(mol)
        H = self.H_ideal(phase, mol, T, P)
        if phase in self.liquid_phases:
            # Liquids are referenced to the gas by the departure of the 
            # saturated vapor at the normal boiling point
            eos_chemical_index = self.eos_chemical_index
            H_excess = self.H_excess['l']
            for i, j in mol.dct.items():
                if i in eos_chemical_index: H += j * H_excess[eos_chemical_index[i][0]](T, P)
            if self.Gamma: H += self._HE(mol, T, P)
        return H

    def S(self, phase, mol, T, P):
        """Return entropy [J/mol/K]."""
        if phase == 'g': return super().S(phase, mol, T, P)
        if mol.__class__ is not SparseVector: mol = SparseVector(mol)
        S = self.S_ideal(phase, mol, T, P)
        if phase in self.liquid_phases:
            eos_chemical_index = self.eos_chemical_index
            S_excess = self.S_excess['l']
            for i, j in mol.dct.items():
                if i in eos_chemical_index: S += j * S_excess[eos_chemical_index[i][0]](T, P)
            if self.Gamma: S += self._SE(mol, T, P)
        return S

    def __repr__(self):
        if self.Gamma is None: return f"{type(self).__name__}(...)"
        return f"{type(self).__name__}(Gamma={self.Gamma.__name__}, ...)"

    def _info(self):
        info = (
            f"{type(self).__name__}(\n"
            f"    eos_chemicals=[{', '.join([i.ID for _, i in self.eos_chemical_index.values()])}]"
        )
        if self.Gamma is not None: info += f",\n    Gamma={self.Gamma.__name__}"
        return info + "\n)"


dct = globals()
mixture_classes = [IdealMixture, GibbsExcessMixture, HaydenOConnellMixture]    
clsnames = []
for name in ('PRMIX', 'SRKMIX', 'PR78MIX', 'VDWMIX', 'PRSVMIX',
             'PRSV2MIX', 'TWUPRMIX', 'TWUSRKMIX', 'APISRKMIX', 'IGMIX', 'RKMIX',
             'PRMIXTranslatedConsistent', 'PRMIXTranslatedPPJP', 'PRMIXTranslated',
             'SRKMIXTranslatedConsistent', 'PSRK', 'MSRKMIXTranslated',
             'SRKMIXTranslated'):
    cls = EOSMixture.subclass(getattr(eos_mix, name))
    clsname = cls.__name__
    clsnames.append(clsname)
    dct[clsname] = cls
    mixture_classes.append(cls)

for EOS in (gibbs_excess_eos.VTPR, gibbs_excess_eos.UMRPRU):
    cls = EOSGibbsExcessMixture.subclass(EOS)
    clsname = cls.__name__
    clsnames.append(clsname)
    dct[clsname] = cls
    mixture_classes.append(cls)

dct['PRMixture'].chemsep_db = 'ChemSep PR'
dct['PR78Mixture'].chemsep_db = 'ChemSep PR'
dct['SRKMixture'].chemsep_db = 'ChemSep SRK'
__all__ = (*__all__, *clsnames, 'mixture_classes')
del dct, clsnames, EOS