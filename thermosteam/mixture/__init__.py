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
from ..base import PhaseHandle, MockPhaseTHandle, MockPhaseTPHandle, SparseVector, sparse
from ..equilibrium.bubble_point import BubblePoint, bubble_point_P_error_phi, solve_bubble_point_P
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

__all__ = ('Mixture', 'IdealMixture', 'GibbsExcessMixture')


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

    Examples
    --------
    >>> import thermosteam as tmo
    >>> mixture = tmo.GibbsExcessMixture.from_chemicals(
    ...     ['Water', 'Ethanol'], tmo.equilibrium.ModifiedUNIFACActivityCoefficients
    ... )
    >>> mol = [0.5, 0.5]
    >>> mixture.HE(mol, 350, 101325) # Excess enthalpy [J]
    228.7
    >>> mixture.GE(mol, 350, 101325) # Excess Gibbs free energy [J]
    880.63

    References
    ----------
    .. [1] Prausnitz, J. M.; Lichtenthaler, R. N.; de Azevedo, E. G.
       Molecular Thermodynamics of Fluid-Phase Equilibria, 3rd ed.;
       Prentice Hall: Upper Saddle River, NJ, 1999.

    """
    __slots__ = (
        'chemicals', 'Gamma', 'Cn_ideal', 'H_ideal', 'S_ideal',
        'mu', 'V', 'kappa', 'Hvap', 'sigma', 'epsilon', 'MWs',
    )

    #: Phases that account for excess energies of mixing.
    liquid_phases = frozenset(['l', 'L'])

    def __init__(self, chemicals, Gamma, Cn_ideal, H_ideal, S_ideal,
                 mu, V, kappa, Hvap, sigma, epsilon, MWs):
        self.chemicals = tuple(chemicals)
        self.Gamma = Gamma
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
    def from_chemicals(cls, chemicals, Gamma, cache=True):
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
                   mu, V, kappa, Hvap, sigma, epsilon, MWs)

    def _liquid_data(self, mol):
        # Return activity coefficient object, index, molar fractions,
        # and total moles of chemicals present.
        if mol.__class__ is SparseVector:
            items = mol.dct.items()
        else:
            items = [(i, j) for i, j in enumerate(mol) if j]
        if len(items) < 2: return None, None, None, 0.
        index, mol = zip(*items)
        mol = np.array(mol, float)
        total = mol.sum()
        chemicals = self.chemicals
        gamma = self.Gamma([chemicals[i] for i in index])
        return gamma, list(index), mol / total, total

    def _lngammas(self, gamma, x, T, P):
        return np.log(gamma.f(x, T, *gamma.args, P=P))

    def _dlngammas_dT(self, gamma, x, T, P):
        # Analytical temperature derivative from the activity coefficient model
        args = gamma.args
        return gamma.f_der_T(x, T, *args, P=P) / gamma.f(x, T, *args, P=P)

    def GE(self, mol, T, P):
        """Return excess Gibbs free energy of mixing of a liquid [J]."""
        gamma, index, x, total = self._liquid_data(mol)
        if gamma is None: return 0.
        return R * T * (x * self._lngammas(gamma, x, T, P)).sum() * total

    def HE(self, mol, T, P):
        """Return excess enthalpy of mixing of a liquid [J]."""
        gamma, index, x, total = self._liquid_data(mol)
        if gamma is None: return 0.
        return -R * T * T * (x * self._dlngammas_dT(gamma, x, T, P)).sum() * total

    def SE(self, mol, T, P):
        """Return excess entropy of mixing of a liquid [J/K]."""
        gamma, index, x, total = self._liquid_data(mol)
        if gamma is None: return 0.
        lngammas = self._lngammas(gamma, x, T, P)
        dlngammas_dT = self._dlngammas_dT(gamma, x, T, P)
        # s^E = (h^E - g^E) / T
        return -R * (x * (T * dlngammas_dT + lngammas)).sum() * total

    def CnE(self, mol, T, P):
        """Return excess isobaric heat capacity of mixing of a liquid [J/K]."""
        gamma, index, x, total = self._liquid_data(mol)
        if gamma is None: return 0.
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
        gamma, index, x, total = self._liquid_data(mol)
        if gamma is None: return dh_dep_dzs
        dh_dep_dzs[index] = -R * T * T * self._dlngammas_dT(gamma, x, T, P)
        return dh_dep_dzs

    def H(self, phase, mol, T, P):
        """Return enthalpy [J/mol]."""
        H = self.H_ideal(phase, mol, T, P)
        if phase in self.liquid_phases: H += self.HE(mol, T, P)
        return H

    def S(self, phase, mol, T, P):
        """Return entropy [J/mol/K]."""
        S = self.S_ideal(phase, mol, T, P)
        if phase in self.liquid_phases: S += self.SE(mol, T, P)
        return S

    def Cn(self, phase, mol, T, P=101325):
        """Return molar isobaric heat capacity [J/mol/K]."""
        Cn = self.Cn_ideal(phase, mol, T, P)
        if phase in self.liquid_phases: Cn += self.CnE(mol, T, P)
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
    
    """
    __slots__ = (
        'chemicals', 'eos_chemical_index', 'Cn_ideal', 'mu', 'V_ideal', 
        'kappa', 'sigma', 'epsilon', 'MWs', 
        'H_ideal', 'S_ideal', 
        'H_excess', 'S_excess', 
        'eos_cache', 'active_eos', 'Phi', 'PCF', 
    )
    chemsep_db = None
    
    def __init__(self, chemicals, eos_chemical_index, 
                 Cn_ideal, H_ideal, S_ideal, 
                 mu, V, kappa, sigma, epsilon, MWs):
        self.chemicals = chemicals
        self.eos_chemical_index = eos_chemical_index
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
        
        # Ensure consistent equation of state
        eos_chemicals = [i for _, i in eos_chemical_index.values()]
        # Fugacity coefficients and Poyinting correction factors for the superheat
        # test and bubble point of liquids (Thermo objects set their own)
        self.Phi = getattr(tmo.equilibrium, type(self).EOS.__name__.replace('MIX', '') + 'FugacityCoefficients')
        self.PCF = tmo.equilibrium.MockPoyintingCorrectionFactors
        eos_mix = self.eos_args('g', np.ones(len(eos_chemicals)), 298.15, 101325)[0]
        if eos_mix is not None: 
            for chemical, eos in zip(eos_chemicals, eos_mix.pures()):
                chemical._eos = eos
                chemical.reset_free_energies()
            
        # Populate excess energies
        for name in ('H_excess', 'S_excess'):
            E_excess = {}
            setattr(self, name, E_excess)
            for phase in 'lg':
                E_excess[phase] = E_excess_phase = []
                for chemical in eos_chemicals:
                    handle = getattr(chemical, name)
                    E_excess_phase.append(
                        getattr(handle, phase, handle)
                    )
    
    def solve_T_at_HP(self, phase, mol, H, T_guess, P):
        """Solve for temperature in Kelvin."""
        self.active_eos[phase] = self.eos_args(phase, mol, T_guess, P)
        T = super().solve_T_at_HP(phase, mol, H, T_guess, P)
        self.active_eos.clear()
        return T
        
    def xsolve_T_at_HP(self, phase_mol, H, T_guess, P):
        """Solve for temperature in Kelvin."""
        phase_mol = tuple(phase_mol)
        for phase, mol in phase_mol: self.active_eos[phase] = self.eos_args(phase, mol, T_guess, P)
        T = super().xsolve_T_at_HP(phase_mol, H, T_guess, P)
        self.active_eos.clear()
        return T
    
    def solve_T_at_SP(self, phase, mol, S, T_guess, P):
        """Solve for temperature in Kelvin."""
        self.active_eos[phase] = self.eos_args(phase, mol, T_guess, P)
        T = super().solve_T_at_SP(phase, mol, S, T_guess, P)
        self.active_eos.clear()
        return T
        
    def xsolve_T_at_SP(self, phase_mol, S, T_guess, P):
        """Solve for temperature in Kelvin."""
        phase_mol = tuple(phase_mol)
        for phase, mol in phase_mol: self.active_eos[phase] = self.eos_args(phase, mol, T_guess, P)
        T = super().xsolve_T_at_SP(phase_mol, S, T_guess, P)
        self.active_eos.clear()
        return T
    
    def eos_args(self, phase, mol, T, P):
        if phase in self.active_eos:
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
        key = (eos_chemicals, phase) # EOS objects keep the root (phase) they were created with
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
            data = tmo.ChemicalData(eos_chemicals)
            if self.chemsep_db is None:
                kijs = None
            else:
                try:
                    kijs = tmo.equilibrium.get_kijs(self.chemsep_db, eos_chemicals)
                except:
                    kijs = None
            if eos_chemicals == ():
                eos = None
            else:
                eos = self.EOS(
                    Tcs=data.Tcs, Pcs=data.Pcs, omegas=data.omegas, kijs=kijs,
                    T=T, P=P, zs=zs, only_g=only_g, only_l=only_l,
                    fugacities=False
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
            phase, mol, T, P
        )
        dH_dep_dzs = np.zeros(len(self.chemicals))
        if phase == 'l':
            dH_dep_dzs[index] = eos.dH_dep_dzs(eos.Z_l)
        else:
            dH_dep_dzs[index] = eos.dH_dep_dzs(eos.Z_g)
        H_excess = self.H_excess[phase]
        for i, j in zip(index, eos_index):
            dH_dep_dzs[i] -= H_excess[j](T, P, ref=True)
        return dH_dep_dzs

    def bubble_point_variables(self, eos, eos_index, T):
        """
        Return the liquid composition, saturation pressures [Pa], vapor 
        composition guess, liquid and vapor fugacity coefficients (`Phi`), 
        Poyinting correction factors (`PCF`), and an ideal bubble pressure 
        guess [Pa] for the phi-phi bubble point error function shared with 
        `BubblePoint`.
        
        """
        eos_chemicals = dict(self.eos_chemical_index.values())
        chemicals = [eos_chemicals[i] for i in eos_index]
        z = np.array(eos.zs)
        Psats = np.array([i.Psat(T) for i in chemicals])
        z_Psats = z * Psats
        P_guess = z_Psats.sum()
        y = z_Psats / P_guess
        phi_l = self.Phi(chemicals, 'l')
        phi_g = self.Phi(chemicals, 'g')
        pcf = self.PCF(chemicals)
        return z, Psats, y, phi_l, phi_g, pcf, P_guess
    
    def liquid_bubble_point(self, mol, eos, index, eos_index, T, P):
        """
        Return the bubble pressure [Pa] and vapor composition of the EOS 
        chemicals in the liquid at T if the liquid is superheated at P (i.e., 
        P is below its bubble pressure); otherwise return P and an estimate 
        of the incipient vapor composition. At most one bubble point is solved, 
        using the same algorithm as `BubblePoint`. A bubble point requires a 
        coexisting vapor root (e.g., there is none above the critical point).
        
        """
        z, Psats, y, phi_l, phi_g, pcf, P_guess = self.bubble_point_variables(eos, eos_index, T)
        error_args = (T, z, Psats, y, phi_l, phi_g, pcf) # Vapor composition, y, is updated in place
        if bubble_point_P_error_phi(P, *error_args) >= 0: return P, y # Not superheated
        P_bub = solve_bubble_point_P(
            bubble_point_P_error_phi, error_args, max(P_guess, P), 
            BubblePoint.Pmin_factor * P_guess, BubblePoint.Pmax_factor * P_guess,
            BubblePoint.P_tol, BubblePoint.maxiter
        )
        if P_bub <= P: return P, y
        eos_g, _, _, _ = self.eos_args('g', self.vapor_mol(index, y), T, P_bub)
        if hasattr(eos_g, 'Z_g'): return P_bub, y
        return P, y
    
    def vapor_mol(self, index, y):
        """Return molar flows of a vapor with composition y of the EOS chemicals in `index`."""
        mol_g = np.zeros(len(self.chemicals))
        mol_g[[i for i in index if i in self.eos_chemical_index]] = y
        return mol_g
    
    def bubble_curve_derivatives(self, mol, index, T, P_bub, y):
        """
        Return the liquid volume [m^3/mol] of the EOS chemicals at the bubble 
        point, its total temperature derivative along the bubble pressure curve, 
        the slope of the bubble pressure curve [Pa/K], and the isothermal 
        compressibility derivative of the liquid volume, dV/dP [m^3/mol/Pa].
        The bubble pressure slope follows from the bubble point condition 
        (Clapeyron-like), so no additional bubble points are solved.
        
        """
        eos_l, _, _, _ = self.eos_args('l', mol, T, P_bub)
        eos_g, _, _, _ = self.eos_args('g', self.vapor_mol(index, y), T, P_bub)
        dlnK_dT = np.array(eos_l.dlnphis_dT('l')) - np.array(eos_g.dlnphis_dT('g'))
        dlnK_dP = np.array(eos_l.dlnphis_dP('l')) - np.array(eos_g.dlnphis_dP('g'))
        dP_dT = -(y * dlnK_dT).sum() / (y * dlnK_dP).sum()
        dV_dP = eos_l.dV_dP_l
        V = eos_l.V_l
        dV_dT = eos_l.dV_dT_l + dV_dP * dP_dT
        return V, dV_dT, dP_dT, dV_dP
    
    def Cn(self, phase, mol, T, P=101325):
        """Return heat capacity [J/mol/K]. See `H` for superheated liquids."""
        if phase == 'l':
            eos, index, eos_index, eos_mol = self.eos_args(phase, mol, T, P)
            if eos is not None:
                P_bub, y = self.liquid_bubble_point(mol, eos, index, eos_index, T, P)
                if P_bub > P:
                    V, dV_dT, dP_dT, dV_dP = self.bubble_curve_derivatives(mol, index, T, P_bub, y)
                    # Second derivative of the bubble liquid volume from predicted
                    # bubble points at T +/- dT (no additional bubble point solves)
                    dT = 1e-3
                    dV_dT_bounds = []
                    for sign in (1, -1):
                        T_i = T + sign * dT
                        P_i = P_bub + sign * dT * dP_dT
                        *args, _ = self.bubble_point_variables(eos, eos_index, T_i)
                        y_i = args[2]
                        y_i[:] = y
                        bubble_point_P_error_phi(P_i, T_i, *args) # Updates y_i in place
                        V_i, dV_dT_i, dP_dT_i, dV_dP_i = self.bubble_curve_derivatives(mol, index, T_i, P_i, y_i)
                        dV_dT_bounds.append(dV_dT_i)
                    dV_dT_plus, dV_dT_minus = dV_dT_bounds
                    d2V_dT2 = (dV_dT_plus - dV_dT_minus) / (2 * dT)
                    return self.EOS_Cn(phase, mol, T, P_bub) + T * eos_mol * (dV_dP * dP_dT * dP_dT - d2V_dT2 * (P - P_bub))
        return self.EOS_Cn(phase, mol, T, P)
    
    def H(self, phase, mol, T, P):
        """
        Return enthalpy [J/mol]. Below its bubble pressure (superheated), the 
        liquid Gibbs energy is extended linearly in pressure from the bubble 
        point, G = G_bub(T) + V_bub(T) * (P - P_bub(T)), so that enthalpy and 
        entropy remain consistent (dH = T dS + V dP) and never depend on 
        metastable or missing liquid roots.
        
        """
        if phase == 'l':
            eos, index, eos_index, eos_mol = self.eos_args(phase, mol, T, P)
            if eos is not None:
                P_bub, y = self.liquid_bubble_point(mol, eos, index, eos_index, T, P)
                if P_bub > P:
                    V, dV_dT, dP_dT, dV_dP = self.bubble_curve_derivatives(mol, index, T, P_bub, y)
                    return self.EOS_H(phase, mol, T, P_bub) + (V - T * dV_dT) * (P - P_bub) * eos_mol
        return self.EOS_H(phase, mol, T, P)
    
    def S(self, phase, mol, T, P):
        """Return entropy [J/mol/K]. See `H` for superheated liquids."""
        if phase == 'l':
            eos, index, eos_index, eos_mol = self.eos_args(phase, mol, T, P)
            if eos is not None:
                P_bub, y = self.liquid_bubble_point(mol, eos, index, eos_index, T, P)
                if P_bub > P:
                    V, dV_dT, dP_dT, dV_dP = self.bubble_curve_derivatives(mol, index, T, P_bub, y)
                    return self.EOS_S(phase, mol, T, P_bub) - dV_dT * (P - P_bub) * eos_mol
        return self.EOS_S(phase, mol, T, P)
    
    def EOS_Cn(self, phase, mol, T, P=101325):
        """Return heat capacity [J/mol/K] from the EOS root of the given phase."""
        Cn = self.Cn_ideal(phase, mol, T, P)
        if phase == 's': return Cn
        eos, index, eos_index, eos_mol = self.eos_args(
            phase, mol, T, P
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
        Cn += (get_departure_property(eos, 'Cp', phase) - dH_ref_dT) * eos_mol
        return Cn
    
    def EOS_H(self, phase, mol, T, P):
        """Return enthalpy [J/mol] from the EOS root of the given phase."""
        H = self.H_ideal(phase, mol, T, P)
        if phase == 's': return H
        eos, index, eos_index, eos_mol = self.eos_args(
            phase, mol, T, P
        )
        if eos is None: return H
        H_dep = get_departure_property(eos, 'H', phase)
        H_excess = self.H_excess[phase]
        H_ref = 0
        for i, z in zip(eos_index, eos.zs):
            H_ref += z * H_excess[i](T, P, ref=True)
        dH_dep = (H_dep - H_ref) * eos_mol
        return H + dH_dep
    
    def EOS_S(self, phase, mol, T, P):
        """Return entropy [J/mol/K] from the EOS root of the given phase."""
        S = self.S_ideal(phase, mol, T, P)
        if phase == 's': return S
        eos, index, eos_index, eos_mol = self.eos_args(
            phase, mol, T, P
        )
        if eos is None: return S
        S_dep = get_departure_property(eos, 'S', phase)
        S_excess = self.S_excess[phase]
        S_ref = 0
        for i, z in zip(eos_index, eos.zs):
            S_ref += z * S_excess[i](T, P, ref=True)
        return S + (S_dep - S_ref) * eos_mol
    
    @classmethod
    def from_chemicals(cls, chemicals, eos_chemical_index=None, cache=True):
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
    
        Examples
        --------
        Calculate enthalpy of evaporation for a water and ethanol mixture:
        
        >>> from thermosteam import PRMixture
        >>> mixture = PRMixture.from_chemicals(['Water', 'Ethanol'])
        >>> mixture.Hvap([0.2, 0.8], 350, 101325)
        39763.83

        Calculate density for a water and ethanol mixture in g/L:

        >>> from thermosteam import PRMixture
        >>> mixture = PRMixture.from_chemicals(['Water', 'Ethanol'])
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
        if eos_chemical_index is None:
            eos_chemical_index = {
                i: (i, j) for i, j in enumerate(chemicals) 
                if j.locked_state is None and 
                j.Tc is not None and 
                j.Pc is not None
            }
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
        return cls(chemicals, eos_chemical_index, Cn, H, S, mu, V, kappa, sigma, epsilon, MWs)
    
    @classmethod
    def subclass(cls, EOS, name=None):
        if name is None: name = EOS.__name__.replace('MIX', '') + 'Mixture'
        return type(name, (cls,), dict(EOS=EOS, cache={}))

    def _info(self):
        return (
            f"{type(self).__name__}(\n"
            f"    eos_chemicals=[{', '.join([i.ID for i in self.eos_chemicals])}]\n"
             ")"
        )

dct = globals()
mixture_classes = [IdealMixture, GibbsExcessMixture]    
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

dct['PRMixture'].chemsep_db = 'ChemSep PR'
dct['PR78Mixture'].chemsep_db = 'ChemSep PR'
dct['SRKMixture'].chemsep_db = 'ChemSep SRK'
__all__ = (*__all__, *clsnames, 'mixture_classes')
del dct, clsnames