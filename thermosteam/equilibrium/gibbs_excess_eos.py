# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2026, Yoel Cortes-Pena <yoelcortes@gmail.com>
#
# This module is under the UIUC open-source license. See
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
Cubic equations of state (EOS) with excess Gibbs energy mixing rules, where
an activity coefficient model gives the attractive parameter of the mixture:
the volume translated Peng-Robinson (VTPR) [1]_ [2]_ [3]_ and the universal
mixing rule Peng-Robinson UNIFAC (UMR-PRU) [4]_ [5]_ group contribution EOS.

Data sources (see :mod:`~thermosteam.equilibrium.unifac` for groups):

* VTPR: The Twu alpha function parameters and volume translations fitted by
  the developers of VTPR are not public. Those of the translated-consistent
  Peng-Robinson EOS in thermo are used instead: for 1800 chemicals [6]_,
  Twu parameters for 2304 chemicals [7]_, and estimates from the acentric
  factor [8]_ (see `VTPR.pure_parameter_options`).
* UMR-PRU: Mathias-Copeman parameters are from NeqSim
  (https://github.com/equinor/neqsim, commit 43ce47c; Apache License 2.0),
  columns MCPR1-3 of src/main/resources/data/COMP.csv reformatted to
  data/neqsim_umrpru_mathias_copeman.tsv with these changes: water and TEG
  are those in AttractiveTermMatCopPR.java (which override COMP.csv in
  NeqSim), and 9 components with parameters copied from other components
  (PG, c-C4, seawater, sulfuric acid, SO2, NO2, nitric acid, 1-butene, and
  3-methyl-1-butene) and 2 without a CAS number were left out. Chemicals
  not in NeqSim use other parameters (see `UMRPRU.pure_parameter_options`).

References
----------
.. [1] Ahlers, J.; Gmehling, J. Development of a Universal Group Contribution
   Equation of State. 2. Prediction of Vapor-Liquid Equilibria for Asymmetric
   Systems. Ind. Eng. Chem. Res. 2002, 41 (14), 3489-3498.
.. [2] Schmid, B.; Gmehling, J. Revised Parameters and Typical Results of the
   VTPR Group Contribution Equation of State. Fluid Phase Equilib. 2012, 317,
   110-126.
.. [3] Schmid, B.; Schedemann, A.; Gmehling, J. Extension of the VTPR Group
   Contribution Equation of State: Group Interaction Parameters for
   Additional 192 Group Combinations and Typical Results. Ind. Eng. Chem.
   Res. 2014, 53 (8), 3393-3405.
.. [4] Voutsas, E.; Magoulas, K.; Tassios, D. Universal Mixing Rule for Cubic
   Equations of State Applicable to Symmetric and Asymmetric Systems: Results
   with the Peng-Robinson Equation of State. Ind. Eng. Chem. Res. 2004, 43
   (19), 6238-6246.
.. [5] Louli, V.; Pappa, G.; Boukouvalas, C.; Skouras, S.; Solbraa, E.;
   Christensen, K. O.; Voutsas, E. Measurement and Prediction of Dew Point
   Curves of Natural Gas Mixtures. Fluid Phase Equilib. 2012, 334, 1-9.
.. [6] Pina-Martinez, A.; Privat, R.; Jaubert, J.-N. Use of 300,000
   Pseudo-Experimental Data over 1800 Pure Fluids to Assess the Performance
   of Four Cubic Equations of State: SRK, PR, tc-RK, and tc-PR. AIChE J.
   2022, 68 (2), e17518.
.. [7] Bell, I. H.; Satyro, M.; Lemmon, E. W. Consistent Twu Parameters for
   More than 2500 Pure Fluids from Critically Evaluated Experimental Data.
   J. Chem. Eng. Data 2018, 63 (7), 2402-2409.
.. [8] Le Guennec, Y.; Privat, R.; Jaubert, J.-N. Development of the
   Translated-Consistent tc-PR and tc-RK Cubic Equations of State for a Safe
   and Accurate Prediction of Volumetric, Energetic and Saturation
   Properties of Pure Compounds in the Sub- and Super-Critical Domains.
   Fluid Phase Equilib. 2016, 429, 301-312.

"""
import numpy as np
from math import log, sqrt
from fluids.constants import R
from chemicals.utils import dxs_to_dns, dxs_to_dn_partials
from thermo.eos import PRTranslatedTwu, PRTranslatedConsistent, PRTranslatedMathiasCopeman
from thermo.eos_mix import GCEOSMIX, PRMIXTranslated
from thermo.eos_alpha_functions import Twu91_a_alpha, Mathias_Copeman_poly_a_alpha
from thermo.interaction_parameters import SPDB
from .unifac import read_data
from .activity_coefficients import (
    EOSActivityCoefficients,
    VTPRGroupActivityCoefficients,
    UMRPRUGroupActivityCoefficients,
)
from .fugacity_coefficients import GCEOSFugacityCoefficients

__all__ = ('GibbsExcessPRMIX', 'VTPR', 'UMRPRU',
           'GibbsExcessEOSFugacityCoefficients',
           'VTPRFugacityCoefficients',
           'UMRPRUFugacityCoefficients',
           'GibbsExcessEOSActivityCoefficients',
           'VTPRActivityCoefficients',
           'UMRPRUActivityCoefficients')

# %% Equations of state

def composition_derivative_not_implemented(self):
    raise NotImplementedError(
        'second and third composition derivatives are not implemented for '
        'excess Gibbs energy mixing rules'
    )

class GibbsExcessPRMIX(PRMIXTranslated):
    r"""
    Abstract class for solving the volume translated Peng-Robinson equation
    of state for a mixture with excess Gibbs energy mixing rules:

    .. math::
        P = \frac{RT}{v + c - b} - \frac{a\alpha}{(v + c)(v + c + b) + b(v + c - b)}

        \frac{a\alpha}{b} = \sum_i z_i \frac{(a\alpha)_i}{b_i} + \frac{g^E}{A}
        \quad g^E = RT \sum_i z_i \ln \gamma_i

        b = \sum_i \sum_j z_i z_j b_{ij} \quad
        b_{ij}^{1/s} = \frac{b_i^{1/s} + b_j^{1/s}}{2} \quad
        c = \sum_i z_i c_i

        (a\alpha)_i = 0.45724 \frac{R^2 T_{c,i}^2}{P_{c,i}} \alpha_i(T) \quad
        b_i = 0.07780 \frac{R T_{c,i}}{P_{c,i}}

    The fugacity coefficients follow from the partial molar properties of
    the mixing rules:

    .. math::
        \ln \phi_i = \frac{\bar{b}_i}{b}(Z - 1) - \ln(Z - B)
        - \frac{\bar{q}_i}{2\sqrt{2}RT} \ln \frac{Z + (1 + \sqrt{2})B}{Z + (1 - \sqrt{2})B}
        - \frac{c_i P}{RT}

        \bar{b}_i = 2 \sum_j z_j b_{ij} - b \quad
        \bar{q}_i = \frac{(a\alpha)_i}{b_i} + \frac{RT \ln \gamma_i}{A} \quad
        Z = \frac{P(v + c)}{RT} \quad B = \frac{bP}{RT}

    In these equations, :math:`b` is the covolume without volume translation
    (attribute `b0`). As in thermo, attribute `b` is the covolume with volume
    translation, :math:`b - c`. Temperature and first composition derivatives
    are analytical, given the temperature derivatives of the activity
    coefficient model. Second and third composition derivatives are not
    implemented.

    Non-abstract subclasses must mix in an alpha function from
    :mod:`thermo.eos_alpha_functions` and define the following attributes:

    * `A`: Constant of the mixing rule.
    * `s`: Exponent of the combining rule of the covolume.
    * `eos_pure`: EOS class of the pure components.
    * `Gamma`: Activity coefficient class used to create an EOS object
      from chemicals (see `parameters`).

    Subclasses must also implement `pure_parameter_options`, which returns
    the available alpha function coefficients and volume translations of a
    chemical.

    Parameters
    ----------
    Tcs : list[float]
        Critical temperatures of all compounds [K].
    Pcs : list[float]
        Critical pressures of all compounds [Pa].
    omegas : list[float]
        Acentric factors of all compounds.
    zs : list[float]
        Mole fractions of all compounds.
    alpha_coeffs : list[tuple[float]]
        Coefficients of the alpha function of all compounds.
    gamma : :class:`~thermosteam.equilibrium.activity_coefficients.ActivityCoefficients`
        Activity coefficient model of all compounds, in the same order
        (it must implement `f`, `f_der_T`, `f_der2_T`, and `args`).
    cs : list[float], optional
        Volume translations of all compounds [m^3/mol]. Defaults to zero.
    T : float, optional
        Temperature [K].
    P : float, optional
        Pressure [Pa].
    V : float, optional
        Molar volume [m^3/mol].
    fugacities : bool, optional
        Whether to calculate fugacities. Defaults to True.
    only_l : bool, optional
        Whether to only set the liquid root if there are two roots.
    only_g : bool, optional
        Whether to only set the vapor root if there are two roots.

    """
    A = None #: [float] Constant of the mixing rule.
    s = None #: [float] Exponent of the combining rule of the covolume.
    Gamma = None #: type[ActivityCoefficients] Activity coefficient class.

    #: [float] Relative error of the vapor pressure at a reduced temperature
    #: of 0.7 below which alpha function coefficients are used for a chemical.
    Psat_tolerance = 0.05

    mix_kwargs_to_pure = {'cs': 'c', 'alpha_coeffs': 'alpha_coeffs'}
    kwargs_linear = ('cs', 'alpha_coeffs')
    kwargs_keys = ('alpha_coeffs', 'cs', 'gamma')

    def __init__(self, Tcs, Pcs, omegas, zs, alpha_coeffs, gamma, cs=None,
                 T=None, P=None, V=None,
                 fugacities=True, only_l=False, only_g=False):
        self.N = N = len(Tcs)
        self.Tcs = Tcs
        self.Pcs = Pcs
        self.omegas = omegas
        self.zs = zs
        self.vectorized = type(zs) is np.ndarray
        self.kijs = self.one_minus_kijs = None # Not used by excess Gibbs energy mixing rules
        self.T = T
        self.P = P
        self.V = V
        if cs is None: cs = [0.] * N
        self.kwargs = {'alpha_coeffs': alpha_coeffs, 'cs': cs, 'gamma': gamma}
        self.alpha_coeffs = alpha_coeffs
        self.cs = cs
        self.gamma = gamma
        Tcs = np.array(Tcs, float)
        self._cs = cs = np.array(cs, float)
        # Pure component covolumes (without volume translation) and attractive parameters
        self._b0s = b0s = self.c2R * Tcs / np.array(Pcs, float)
        ais = self.c1R2_c2R * Tcs * b0s
        bs = b0s - cs
        # Combining rule of the covolume: b_ij = [(b_i^(1/s) + b_j^(1/s)) / 2]^s
        s = self.s
        b0s_root = b0s ** (1. / s)
        self._b0ijs = (0.5 * (b0s_root[:, None] + b0s_root)) ** s
        if self.vectorized:
            self.b0s = b0s
            self.ais = ais
            self.bs = bs
        else:
            self.b0s = b0s.tolist()
            self.ais = ais.tolist()
            self.bs = bs.tolist()
        self._set_covolume()
        self.solve(only_l=only_l, only_g=only_g)
        if fugacities: self.fugacities()

    def _fast_init_specific(self, other):
        self.alpha_coeffs = other.alpha_coeffs
        self.cs = other.cs
        self.gamma = other.gamma
        self.b0s = other.b0s
        self._cs = other._cs
        self._b0s = other._b0s
        self._b0ijs = other._b0ijs
        self._set_covolume()

    def _set_covolume(self):
        z = np.asarray(self.zs, float)
        # b0 = sum_i sum_j z_i z_j b_ij (without volume translation)
        self._db0_dzs = db0_dzs = 2. * (self._b0ijs @ z)
        self.b0 = b0 = 0.5 * float(z @ db0_dzs)
        self.c = c = float(z @ self._cs)
        self.b = b0 - c
        self.delta = 2. * (c + b0)
        self.epsilon = -b0 * b0 + c * (c + b0 + b0)

    def a_alpha_and_derivatives(self, T, full=True, quick=True, pure_a_alphas=True):
        r"""
        Return `a_alpha` and, if `full` is True, its first and second
        temperature derivatives:

        .. math::
            a\alpha = b q \quad q = \sum_i z_i q_i \quad
            q_i = \frac{(a\alpha)_i}{b_i} + \frac{RT \ln \gamma_i}{A}

            \frac{\partial q_i}{\partial T} = \frac{1}{b_i}
            \frac{\partial (a\alpha)_i}{\partial T} + \frac{R}{A} \left(
            \ln \gamma_i + T \frac{\partial \ln \gamma_i}{\partial T}\right)

            \frac{\partial^2 q_i}{\partial T^2} = \frac{1}{b_i}
            \frac{\partial^2 (a\alpha)_i}{\partial T^2} + \frac{R}{A} \left(
            2 \frac{\partial \ln \gamma_i}{\partial T}
            + T \frac{\partial^2 \ln \gamma_i}{\partial T^2}\right)

        where `b` is the covolume without volume translation.

        """
        if full:
            if pure_a_alphas or not hasattr(self, 'da_alpha_dTs'):
                self.a_alphas, self.da_alpha_dTs, self.d2a_alpha_dT2s = self.a_alpha_and_derivatives_vectorized(T)
        elif pure_a_alphas:
            self.a_alphas = self.a_alphas_vectorized(T)
        z = np.asarray(self.zs, float)
        b0 = self.b0
        b0s = self._b0s
        R_A = R / self.A
        gamma = self.gamma
        args = gamma.args
        gammas = gamma.f(z, T, *args)
        lngammas = np.log(gammas)
        self._dq_dzs = dq_dzs = np.array(self.a_alphas) / b0s + R_A * T * lngammas
        self._q = q = float(z @ dq_dzs)
        a_alpha = b0 * q
        if not full: return a_alpha
        dlngammas_dT = gamma.f_der_T(z, T, *args) / gammas
        d2lngammas_dT2 = gamma.f_der2_T(z, T, *args) / gammas - dlngammas_dT * dlngammas_dT
        self._dq_dT_dzs = dq_dT_dzs = (
            np.array(self.da_alpha_dTs) / b0s + R_A * (lngammas + T * dlngammas_dT)
        )
        self._d2q_dT2_dzs = d2q_dT2_dzs = (
            np.array(self.d2a_alpha_dT2s) / b0s + R_A * (2. * dlngammas_dT + T * d2lngammas_dT2)
        )
        self._dq_dT = dq_dT = float(z @ dq_dT_dzs)
        self._d2q_dT2 = d2q_dT2 = float(z @ d2q_dT2_dzs)
        return a_alpha, b0 * dq_dT, b0 * d2q_dT2

    def fugacity_coefficients(self, Z):
        """Return the log fugacity coefficient of each compound given the
        compressibility factor of a phase."""
        P_RT = self.P / (R * self.T)
        b0 = self.b0
        B = b0 * P_RT
        Z0 = Z + self.c * P_RT # Without volume translation
        lnphis = (
            (self._db0_dzs - b0) / b0 * (Z0 - 1.) - log(Z0 - B)
            - self._dq_dzs / (2. * sqrt(2.) * R * self.T)
            * log((Z0 + (1. + sqrt(2.)) * B) / (Z0 + (1. - sqrt(2.)) * B))
            - self._cs * P_RT
        )
        return lnphis if self.vectorized else lnphis.tolist()

    # Formulas of the Peng-Robinson EOS in thermo assume classical mixing rules
    dlnphis_dT = GCEOSMIX.dlnphis_dT
    dlnphis_dP = GCEOSMIX.dlnphis_dP

    def _mole_number_derivatives(self, dzs):
        # Mole number derivatives from mole fraction derivatives
        dns = dxs_to_dns(dzs, self.zs)
        return np.array(dns) if self.vectorized else dns

    def _partial_molar_properties(self, dzs, value):
        # Partial molar properties from mole fraction derivatives
        partials = dxs_to_dn_partials(dzs, self.zs, value)
        return np.array(partials) if self.vectorized else partials

    ### Composition derivatives of the covolume ###

    @property
    def db_dzs(self):
        """Mole fraction derivatives of `b` [m^3/mol]."""
        # b = b0 - c
        db_dzs = self._db0_dzs - self._cs
        return db_dzs if self.vectorized else db_dzs.tolist()

    @property
    def db_dns(self):
        """Mole number derivatives of `b` [m^3/mol^2]."""
        return self._mole_number_derivatives(self.db_dzs)

    @property
    def dnb_dns(self):
        """Partial molar `b` [m^3/mol]."""
        return self._partial_molar_properties(self.db_dzs, self.b)

    @property
    def ddelta_dzs(self):
        """Mole fraction derivatives of `delta` [m^3/mol]."""
        # delta = 2*(c + b0)
        ddelta_dzs = 2. * (self._cs + self._db0_dzs)
        return ddelta_dzs if self.vectorized else ddelta_dzs.tolist()

    @property
    def ddelta_dns(self):
        """Mole number derivatives of `delta` [m^3/mol^2]."""
        return self._mole_number_derivatives(self.ddelta_dzs)

    @property
    def depsilon_dzs(self):
        """Mole fraction derivatives of `epsilon` [m^6/mol^2]."""
        # epsilon = -b0^2 + c^2 + 2*c*b0
        b0 = self.b0
        c = self.c
        depsilon_dzs = 2. * ((c - b0) * self._db0_dzs + (c + b0) * self._cs)
        return depsilon_dzs if self.vectorized else depsilon_dzs.tolist()

    @property
    def depsilon_dns(self):
        """Mole number derivatives of `epsilon` [m^6/mol^3]."""
        return self._mole_number_derivatives(self.depsilon_dzs)

    ### Composition derivatives of the attractive parameter ###

    @property
    def da_alpha_dzs(self):
        """Mole fraction derivatives of `a_alpha` [J^2/mol^2/Pa]."""
        # a_alpha = b0 * q
        da_alpha_dzs = self._q * self._db0_dzs + self.b0 * self._dq_dzs
        return da_alpha_dzs if self.vectorized else da_alpha_dzs.tolist()

    @property
    def da_alpha_dns(self):
        """Mole number derivatives of `a_alpha` [J^2/mol^3/Pa]."""
        return self._mole_number_derivatives(self.da_alpha_dzs)

    @property
    def dna_alpha_dns(self):
        """Partial molar `a_alpha` [J^2/mol^2/Pa]."""
        return self._partial_molar_properties(self.da_alpha_dzs, self.a_alpha)

    @property
    def da_alpha_dT_dzs(self):
        """Mole fraction derivatives of `da_alpha_dT` [J^2/mol^2/Pa/K]."""
        da_alpha_dT_dzs = self._dq_dT * self._db0_dzs + self.b0 * self._dq_dT_dzs
        return da_alpha_dT_dzs if self.vectorized else da_alpha_dT_dzs.tolist()

    @property
    def da_alpha_dT_dns(self):
        """Mole number derivatives of `da_alpha_dT` [J^2/mol^3/Pa/K]."""
        return self._mole_number_derivatives(self.da_alpha_dT_dzs)

    @property
    def dna_alpha_dT_dns(self):
        """Partial molar `da_alpha_dT` [J^2/mol^2/Pa/K]."""
        return self._partial_molar_properties(self.da_alpha_dT_dzs, self.da_alpha_dT)

    @property
    def d2a_alpha_dT2_dzs(self):
        """Mole fraction derivatives of `d2a_alpha_dT2` [J^2/mol^2/Pa/K^2]."""
        d2a_alpha_dT2_dzs = self._d2q_dT2 * self._db0_dzs + self.b0 * self._d2q_dT2_dzs
        return d2a_alpha_dT2_dzs if self.vectorized else d2a_alpha_dT2_dzs.tolist()

    @property
    def d2a_alpha_dT2_dns(self):
        """Mole number derivatives of `d2a_alpha_dT2` [J^2/mol^3/Pa/K^2]."""
        return self._mole_number_derivatives(self.d2a_alpha_dT2_dzs)

    d2b_dzizjs = d2b_dninjs = d3b_dzizjzks = d3b_dninjnks = \
    d2delta_dzizjs = d2delta_dninjs = d3delta_dzizjzks = d3delta_dninjnks = \
    d2epsilon_dzizjs = d2epsilon_dninjs = d3epsilon_dzizjzks = d3epsilon_dninjnks = \
    d2a_alpha_dzizjs = d2a_alpha_dninjs = d3a_alpha_dzizjzks = d3a_alpha_dninjnks = \
        property(composition_derivative_not_implemented)

    ### Parameters from chemicals ###

    @classmethod
    def pure_parameter_options(cls, chemical):
        """Return a list of alpha function coefficients and volume
        translations [m^3/mol] available for a chemical, by priority."""
        raise NotImplementedError

    @classmethod
    def pure_parameters(cls, chemical):
        """
        Return the alpha function coefficients and the volume translation
        [m^3/mol] of a chemical. Parameters in databases were fitted with
        critical properties that may differ from those of the chemical.
        The first option (see `pure_parameter_options`) which gives the vapor
        pressure of the chemical at a reduced temperature of 0.7 (where the
        acentric factor is defined) within `Psat_tolerance` is returned, or
        otherwise the closest.

        """
        Tc = chemical.Tc
        T = 0.7 * Tc
        Psat = chemical.Psat(T)
        options = cls.pure_parameter_options(chemical)
        errors = [
            abs(Psat / cls.eos_pure(
                Tc=Tc, Pc=chemical.Pc, omega=chemical.omega,
                alpha_coeffs=alpha_coeffs, c=c, T=T, P=101325.
            ).Psat(T) - 1.)
            for alpha_coeffs, c in options
        ]
        for parameters, error in zip(options, errors):
            if error < cls.Psat_tolerance: return parameters
        return options[np.argmin(errors)]

    @classmethod
    def parameters(cls, chemicals):
        """
        Return a dictionary of parameters to create an EOS object, which are
        independent of temperature, pressure, and composition.

        Parameters
        ----------
        chemicals : Iterable[:class:`~thermosteam.Chemical`]

        """
        chemicals = tuple(chemicals)
        pure_parameters = [cls.pure_parameters(i) for i in chemicals]
        return dict(
            Tcs=[i.Tc for i in chemicals],
            Pcs=[i.Pc for i in chemicals],
            omegas=[i.omega for i in chemicals],
            alpha_coeffs=[i for i, _ in pure_parameters],
            cs=[i for _, i in pure_parameters],
            gamma=cls.Gamma(chemicals),
        )


class VTPR(Twu91_a_alpha, GibbsExcessPRMIX):
    r"""
    Class for solving the volume translated Peng-Robinson (VTPR) group
    contribution equation of state for a mixture [1]_. The excess Gibbs
    energy of the mixing rule is given by the residual term of UNIFAC with
    VTPR parameters, and the alpha function is that of Twu:

    .. math::
        \frac{a\alpha}{b} = \sum_i z_i \frac{(a\alpha)_i}{b_i} - \frac{g^E_{res}}{0.53087}

        b_{ij}^{3/4} = \frac{b_i^{3/4} + b_j^{3/4}}{2}

        \alpha_i = T_{r,i}^{N_i(M_i - 1)} \exp\left[L_i\left(1 - T_{r,i}^{M_i N_i}\right)\right]

    See :class:`GibbsExcessPRMIX` for all equations and parameters.

    Examples
    --------
    Fugacity coefficients of the liquid and vapor roots for a mixture of
    hexane and ethanol:

    >>> import thermosteam as tmo
    >>> from thermosteam.equilibrium import VTPR
    >>> chemicals = tmo.Chemicals(['Hexane', 'Ethanol'], cache=True)
    >>> eos = VTPR(T=330., P=1e5, zs=[0.5, 0.5], **VTPR.parameters(chemicals))
    >>> eos.phase
    'l/g'
    >>> eos.phis_l
    [1.188, 0.6385]
    >>> eos.phis_g
    [0.9601, 0.9748]

    References
    ----------
    .. [1] Schmid, B.; Schedemann, A.; Gmehling, J. Extension of the VTPR
       Group Contribution Equation of State: Group Interaction Parameters
       for Additional 192 Group Combinations and Typical Results. Ind. Eng.
       Chem. Res. 2014, 53 (8), 3393-3405.

    """
    A = -0.53087
    s = 4. / 3.
    eos_pure = PRTranslatedTwu
    Gamma = VTPRGroupActivityCoefficients
    model_id = 11210

    @classmethod
    def pure_parameter_options(cls, chemical):
        """
        Return a list of coefficients of the Twu alpha function (L, M, N) and
        volume translations [m^3/mol] available for a chemical, by priority:
        those of the translated-consistent Peng-Robinson EOS by Pina-Martinez
        et al., the Twu coefficients by Bell et al., and those estimated from
        the acentric factor (as in :class:`thermo.eos.PRTranslatedConsistent`,
        which also gives the volume translation for the Twu coefficients by
        Bell et al.).

        """
        CAS = chemical.CAS
        options = []
        data = SPDB.tables['PRTwu_PinaMartinez'].get(CAS)
        if data: options.append(((data['TwuPRL'], data['TwuPRM'], data['TwuPRN']), data['TwuPRc']))
        generalized = PRTranslatedConsistent(Tc=chemical.Tc, Pc=chemical.Pc, omega=chemical.omega, T=298.15, P=101325.)
        data = SPDB.tables['PRTwu_ibell_2018'].get(CAS)
        if data: options.append(((data['TwuPRL'], data['TwuPRM'], data['TwuPRN']), generalized.c))
        options.append((tuple(generalized.alpha_coeffs), generalized.c))
        return options


#: Mathias-Copeman parameters (c1, c2, c3) of the Peng-Robinson EOS for
#: UMR-PRU by CAS number, loaded on first request.
UMRPRU_Mathias_Copeman_parameters = {}

class UMRPRU(Mathias_Copeman_poly_a_alpha, GibbsExcessPRMIX):
    r"""
    Class for solving the universal mixing rule Peng-Robinson UNIFAC
    (UMR-PRU) group contribution equation of state for a mixture [1]_ [2]_.
    The excess Gibbs energy of the mixing rule is given by the residual term
    and the Staverman-Guggenheim part of the combinatorial term of UNIFAC
    with UMR-PRU parameters, and the alpha function is that of
    Mathias-Copeman:

    .. math::
        \frac{a\alpha}{b} = \sum_i z_i \frac{(a\alpha)_i}{b_i}
        - \frac{g^E_{SG} + g^E_{res}}{0.53}

        b_{ij}^{1/2} = \frac{b_i^{1/2} + b_j^{1/2}}{2}

        \alpha_i = \left[1 + c_{1,i}(1 - \sqrt{T_{r,i}}) + c_{2,i}(1 - \sqrt{T_{r,i}})^2
        + c_{3,i}(1 - \sqrt{T_{r,i}})^3\right]^2

    where :math:`c_{2,i}` and :math:`c_{3,i}` are zero above the critical
    temperature. Volume translations default to zero. See
    :class:`GibbsExcessPRMIX` for all equations and parameters.

    Examples
    --------
    >>> import thermosteam as tmo
    >>> from thermosteam.equilibrium import UMRPRU
    >>> chemicals = tmo.Chemicals(['Methane', 'Propane'], cache=True)
    >>> eos = UMRPRU(T=250., P=2e6, zs=[0.5, 0.5], **UMRPRU.parameters(chemicals))
    >>> eos.phase
    'l/g'
    >>> eos.phis_l
    [3.929, 0.1282]
    >>> eos.phis_g
    [1.024, 0.5640]

    References
    ----------
    .. [1] Voutsas, E.; Magoulas, K.; Tassios, D. Universal Mixing Rule for
       Cubic Equations of State Applicable to Symmetric and Asymmetric
       Systems: Results with the Peng-Robinson Equation of State. Ind. Eng.
       Chem. Res. 2004, 43 (19), 6238-6246.
    .. [2] Louli, V.; Pappa, G.; Boukouvalas, C.; Skouras, S.; Solbraa, E.;
       Christensen, K. O.; Voutsas, E. Measurement and Prediction of Dew
       Point Curves of Natural Gas Mixtures. Fluid Phase Equilib. 2012, 334,
       1-9.

    """
    A = -0.53
    s = 2.
    eos_pure = PRTranslatedMathiasCopeman
    Gamma = UMRPRUGroupActivityCoefficients
    model_id = 11211

    @classmethod
    def pure_parameter_options(cls, chemical):
        """
        Return a list of coefficients of the Mathias-Copeman alpha function
        (c3, c2, c1, 1) and volume translations [m^3/mol] available for a
        chemical, by priority: Mathias-Copeman parameters from NeqSim, those
        fitted to the Twu alpha function of the translated-consistent
        Peng-Robinson EOS by Pina-Martinez et al. (at reduced temperatures
        from 0.4 to 1), and those of the alpha function of the Peng-Robinson
        EOS (c1 is given by the acentric factor, and c2 and c3 are zero).
        All volume translations are zero.

        """
        parameters = UMRPRU_Mathias_Copeman_parameters
        if not parameters:
            for CAS, name, c1, c2, c3 in read_data('neqsim_umrpru_mathias_copeman.tsv'):
                parameters[CAS] = (float(c3), float(c2), float(c1), 1.)
        CAS = chemical.CAS
        options = []
        if CAS in parameters: options.append((parameters[CAS], 0.))
        data = SPDB.tables['PRTwu_PinaMartinez'].get(CAS)
        if data:
            L = data['TwuPRL']
            M = data['TwuPRM']
            N = data['TwuPRN']
            Tr = np.linspace(0.4, 1., 61)
            # Linear least squares: sqrt(alpha) - 1 = c1*x + c2*x^2 + c3*x^3, where x = 1 - sqrt(Tr)
            x = 1. - np.sqrt(Tr)
            y = np.sqrt(Tr ** (N * (M - 1.)) * np.exp(L * (1. - Tr ** (M * N)))) - 1.
            c1, c2, c3 = np.linalg.lstsq(np.stack((x, x * x, x * x * x), axis=1), y)[0]
            options.append(((float(c3), float(c2), float(c1), 1.), 0.))
        omega = chemical.omega
        options.append(((0., 0., 0.37464 + 1.54226 * omega - 0.26992 * omega * omega, 1.), 0.))
        return options


# %% Fugacity coefficients

class GibbsExcessEOSFugacityCoefficients(GCEOSFugacityCoefficients):
    """
    Abstract class for estimating fugacity coefficients using a cubic
    equation of state with excess Gibbs energy mixing rules when called with
    composition, temperature (K), and pressure (Pa).

    Parameters
    ----------
    chemicals : Iterable[:class:`~thermosteam.Chemical`]
    phase : str
        Either 'g' or 'l'.

    """
    __slots__ = ()

    def eos_parameters(self):
        return self.EOS.parameters(self.chemicals)


class VTPRFugacityCoefficients(GibbsExcessEOSFugacityCoefficients):
    """
    Create a VTPRFugacityCoefficients object that estimates fugacity
    coefficients using the volume translated Peng-Robinson (VTPR) group
    contribution equation of state when called with composition, temperature
    (K), and pressure (Pa).

    Parameters
    ----------
    chemicals : Iterable[:class:`~thermosteam.Chemical`]
    phase : str
        Either 'g' or 'l'.

    Examples
    --------
    >>> import thermosteam as tmo
    >>> chemicals = tmo.Chemicals(['Water', 'Ethanol'], cache=True)
    >>> Phi = tmo.equilibrium.VTPRFugacityCoefficients(chemicals, 'g')
    >>> Phi([0.5, 0.5], 400., 101325.)
    array([0.993, 0.985])

    """
    __slots__ = ()
    EOS = VTPR
    cache = {}


class UMRPRUFugacityCoefficients(GibbsExcessEOSFugacityCoefficients):
    """
    Create a UMRPRUFugacityCoefficients object that estimates fugacity
    coefficients using the universal mixing rule Peng-Robinson UNIFAC
    (UMR-PRU) group contribution equation of state when called with
    composition, temperature (K), and pressure (Pa).

    Parameters
    ----------
    chemicals : Iterable[:class:`~thermosteam.Chemical`]
    phase : str
        Either 'g' or 'l'.

    Examples
    --------
    >>> import thermosteam as tmo
    >>> chemicals = tmo.Chemicals(['Water', 'Ethanol'], cache=True)
    >>> Phi = tmo.equilibrium.UMRPRUFugacityCoefficients(chemicals, 'g')
    >>> Phi([0.5, 0.5], 400., 101325.)
    array([0.993, 0.986])

    """
    __slots__ = ()
    EOS = UMRPRU
    cache = {}


# %% Activity coefficients

class GibbsExcessEOSActivityCoefficients(EOSActivityCoefficients):
    """
    Abstract class for the estimation of activity coefficients using a cubic
    equation of state with excess Gibbs energy mixing rules when called with
    a composition, a temperature (K), and a pressure (Pa). Activity
    coefficients are the ratio of the fugacity coefficient of each chemical
    in the liquid mixture to its fugacity coefficient as a pure liquid
    (see :class:`~thermosteam.equilibrium.activity_coefficients.EOSActivityCoefficients`).

    Parameters
    ----------
    chemicals : Iterable[:class:`~thermosteam.Chemical`]

    """
    __slots__ = ()

    def _save_eos_parameters(self):
        self._eos_parameters = self.EOS.parameters([self._chemicals[i] for i in self._index])


class VTPRActivityCoefficients(GibbsExcessEOSActivityCoefficients):
    """
    Create a VTPRActivityCoefficients object that estimates activity
    coefficients using the volume translated Peng-Robinson (VTPR) group
    contribution equation of state when called with a composition, a
    temperature (K), and a pressure (Pa).

    Parameters
    ----------
    chemicals : Iterable[:class:`~thermosteam.Chemical`]

    Examples
    --------
    >>> import thermosteam as tmo
    >>> chemicals = tmo.Chemicals(['Water', 'Ethanol'], cache=True)
    >>> Gamma = tmo.equilibrium.VTPRActivityCoefficients(chemicals)
    >>> Gamma([0.5, 0.5], 350., 101325.)
    array([1.466, 1.222])

    """
    __slots__ = ()
    EOS = VTPR


class UMRPRUActivityCoefficients(GibbsExcessEOSActivityCoefficients):
    """
    Create a UMRPRUActivityCoefficients object that estimates activity
    coefficients using the universal mixing rule Peng-Robinson UNIFAC
    (UMR-PRU) group contribution equation of state when called with a
    composition, a temperature (K), and a pressure (Pa).

    Parameters
    ----------
    chemicals : Iterable[:class:`~thermosteam.Chemical`]

    Examples
    --------
    >>> import thermosteam as tmo
    >>> chemicals = tmo.Chemicals(['Water', 'Ethanol'], cache=True)
    >>> Gamma = tmo.equilibrium.UMRPRUActivityCoefficients(chemicals)
    >>> Gamma([0.5, 0.5], 350., 101325.)
    array([1.616, 1.226])

    """
    __slots__ = ()
    EOS = UMRPRU
