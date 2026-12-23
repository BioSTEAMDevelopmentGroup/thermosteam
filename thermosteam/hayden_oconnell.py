# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2026, Yoel Cortes-Pena <yoelcortes@gmail.com>
#
# This module is under the UIUC open-source license. See
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
r"""
Hayden-O'Connell equation of state for vapors: the virial equation truncated
at the second virial coefficient [1]_, with the chemical theory of
dimerization for strongly associating substances such as carboxylic acids
[2]_ [3]_.

The second virial coefficient of each pair of molecules is the sum of the
contributions of free pairs, :math:`B^F`, and of metastable, bound, and
chemically bound pairs (dimers), :math:`B^D` (Equations 6, 13, 26, and 29 in
[1]_):

.. math::
    B_{ij} = B^F_{ij} + B^D_{ij}

    \frac{B^F_{ij}}{b_0} = 0.94 - \frac{1.47}{T^{*\prime}} - \frac{0.85}{T^{*\prime2}} + \frac{1.015}{T^{*\prime3}}
    - \mu^{*\prime} \left(0.75 - \frac{3}{T^{*\prime}} + \frac{2.1}{T^{*\prime2}} + \frac{2.1}{T^{*\prime3}}\right)

    \frac{B^D_{ij}}{b_0} = A \exp\left(\frac{\Delta H \epsilon}{kT}\right) + E \left[1 - \exp\left(\frac{1500\eta}{T}\right)\right]

    \frac{1}{T^{*\prime}} = \frac{\epsilon}{kT} - 1.6\omega^\prime
    \quad
    b_0 = \frac{2\pi}{3} N_0 \sigma^3
    \quad
    \mu^* = \frac{\mu_i \mu_j}{\epsilon \sigma^3}

    A = -0.3 - 0.05\mu^*
    \quad
    \Delta H = 1.99 + 0.2\mu^{*2}
    \quad
    E = \exp\left[\eta\left(\frac{650}{\epsilon/k + 300} - 4.27\right)\right]

where :math:`\mu^{*\prime}` is :math:`\mu^*` below 0.04, zero up to 0.25,
and :math:`\mu^* - 0.25` above. If the association (i = j) or solvation
(i ≠ j) parameter, :math:`\eta`, is at least 4.5, the ratio in :math:`E` is
:math:`42800 / (\epsilon/k + 22400)`. The energy, :math:`\epsilon/k` [K],
size, :math:`\sigma` [Å], and nonpolar acentric factor,
:math:`\omega^\prime`, of each pair are given by the critical temperatures
[K], critical pressures [atm], mean radii of gyration, :math:`R^\prime` [Å],
dipole moments, :math:`\mu` [D], and :math:`\eta` (see
`virial_parameters`). The correlation is not extrapolated to reduced
temperatures of a pair, :math:`kT/\epsilon`, below 0.5; it is evaluated at
this limit instead.

Without strong association, the fugacity coefficients, molar volume, and
departures follow the virial equation (Equations 1, 2, and 4 in [1]_):

.. math::
    B = \sum_i \sum_j y_i y_j B_{ij}
    \quad
    V = \frac{RT}{P} + B
    \quad
    \ln \phi_i = \left(2 \sum_j y_j B_{ij} - B\right) \frac{P}{RT}

    H^{dep} = P \left(B - T\frac{dB}{dT}\right)
    \quad
    S^{dep} = -P \frac{dB}{dT}
    \quad
    C_p^{dep} = -PT \frac{d^2B}{dT^2}

If any pair is strongly associating (:math:`\eta` of at least 4.5 by
default), the whole mixture follows the chemical theory [2]_ [3]_: the vapor
is a mixture of monomers and dimers in chemical equilibrium,
:math:`i + j \rightleftharpoons ij`, whose fugacity coefficients are given
by their free contributions alone (the Lewis fugacity rule). The equilibrium
constants are given by the dimer contributions (Equation 31 in [1]_; the
factor of 2 for unlike pairs follows from Equation 2 in [1]_):

.. math::
    K_{ij} = \frac{z_{ij} \phi^\dagger_{ij}}{z_i \phi^\dagger_i z_j \phi^\dagger_j P}
    = -\frac{(2 - \delta_{ij}) B^D_{ij}}{RT}
    \quad
    \ln \phi^\dagger_i = \frac{B^F_{ii} P}{RT}
    \quad
    \ln \phi^\dagger_{ij} = \frac{B^F_{ij} P}{RT}

The material balance on each chemical gives the true mole fractions of the
monomers, :math:`z_i`, from which the apparent fugacity coefficients follow
(the balances are solved for :math:`\ln(z_i / y_i)` with their analytic
Jacobian by the Levenberg-Marquardt method in SciPy):

.. math::
    z_i \left(1 + \sum_j k_{ij} z_j\right) = y_i \left(2 - \sum_j z_j\right)
    \quad
    k_{ij} = -\frac{2 B^D_{ij} P}{RT} \exp\left[\left(B^F_{ii} + B^F_{jj} - B^F_{ij}\right) \frac{P}{RT}\right]

    \phi_i = \frac{z_i \phi^\dagger_i}{y_i}

The true mole fraction of dimers is :math:`\sum_i \sum_j k_{ij} z_i z_j / 2`,
and each mole of vapor (as monomers) holds :math:`1 / (2 - \sum_j z_j)` moles
of true species. The molar volume and departure enthalpy add up the true species,
including the enthalpy of dimerization,
:math:`RT^2 \, d\ln K_{ij} / dT`. The Gibbs energy, entropy, and heat
capacity departures follow from the fugacity coefficients and the enthalpy.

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
import numpy as np
from math import pi
from numba import njit
from scipy.optimize import leastsq
from chemicals.molecular_geometry import RG, RG_methods
from .constants import R

__all__ = ('HaydenOConnell',)

#: Avogadro's number [1/mol] and Boltzmann constant [erg/K] as given in [1]_
N0 = 6.0225e23
k_B = 1.3805e-16

#: Mean radii of gyration [m] by CAS number that take priority over those in
#: the `chemicals` package (e.g., for chemicals without data). Radii of
#: gyration of many chemicals are listed in [3]_. Those here are not in a
#: databank. They were computed as sqrt(2 pi (Ia Ib Ic)^(1/3) / M) from the
#: principal moments of inertia, I, and the molecular weight, M, of the
#: lowest energy conformer (MMFF94 force field in RDKit). The same
#: calculation is within 2% on average (4% at most; lower for carboxylic
#: acids) of the radii in the ChemSep databank for water, 4 alcohols,
#: ethylene glycol, 3 carboxylic acids, 2 acetates, acetone, benzene, hexane,
#: and phenol.
radii_of_gyration = {
    '50-21-5': 3.26e-10, # Lactic acid
    '547-64-8': 3.61e-10, # Methyl lactate
    '97-64-3': 4.05e-10, # Ethyl lactate
    '110-15-6': 3.86e-10, # Succinic acid
}

def virial_parameters(Tcs, Pcs, radii_of_gyration, dipoles, etas):
    """
    Return the temperature independent parameters of the second virial
    coefficients of all pairs [1]_ as 2d arrays: the equivalent hard sphere
    volume, b0 [m3/mol]; energy parameter, epsilon / k [K]; nonpolar acentric
    factor; reduced dipole moment of the free contribution; A; delta H; E;
    and the association and solvation parameters, eta.

    Parameters
    ----------
    Tcs : 1d array
        Critical temperatures [K].
    Pcs : 1d array
        Critical pressures [Pa].
    radii_of_gyration : 1d array
        Mean radii of gyration [m].
    dipoles : 1d array
        Dipole moments [D].
    etas : 2d array
        Association (diagonal) and solvation (off-diagonal) parameters.

    """
    Pcs = Pcs / 101325. # atm
    radii = 1e10 * radii_of_gyration # Angstrom
    mu = dipoles
    eta = np.diag(etas)
    omega = 0.006 * radii + 0.02087 * radii ** 2 - 0.00136 * radii ** 3 # Eq. 15
    epsilon = Tcs * (0.748 + 0.91 * omega - 0.4 * eta / (2. + 20. * omega)) # Eqs. 16 and 30
    sigma = (2.44 - omega) * np.cbrt(Tcs / Pcs) # Eq. 17

    # Angle averaged effect of large dipole moments on the nonpolar parameters
    n = 16. + 400. * omega # Eq. 24
    C = 2.882 - 1.882 * omega / (0.03 + omega) # Eq. 25
    xi = np.where(mu > 1.45, mu ** 4 / (5.723e-8 * C * epsilon * sigma ** 6 * Tcs), 0.) # Eq. 23
    c = n / (n - 6.)
    epsilon = epsilon * (1. - c * xi * (1. - (c + 1.) * xi / 2.)) # Eq. 21
    sigma3 = sigma ** 3 * (1. + 3. * xi / (n - 6.)) # Eq. 22

    # Cross parameters
    epsilon_i = epsilon[:, None]
    sigma3_i = sigma3[:, None]
    mu_i = mu[:, None]
    epsilon_ij = 0.7 * np.sqrt(epsilon_i * epsilon) + 0.6 / (1. / epsilon_i + 1. / epsilon) # Eq. 32
    sigma3_ij = np.sqrt(sigma3_i * sigma3) # Eq. 33
    omega_ij = 0.5 * (omega[:, None] + omega) # Eq. 34

    # Angle averaged effect of induction between a polar and a nonpolar molecule
    n = 16. + 400. * omega_ij
    polarizability = mu ** 2 * (mu > 2.) # Dipole moment squared of the polar molecule
    polarizability = (
        polarizability[:, None] * (mu == 0.) * epsilon ** (2. / 3.) * sigma3 ** (4. / 3.)
        + polarizability * (mu_i == 0.) * epsilon_i ** (2. / 3.) * sigma3_i ** (4. / 3.)
    )
    xi = polarizability / (epsilon_ij * sigma3_ij ** 2) # Eq. 38
    epsilon_ij = epsilon_ij * (1. + xi * n / (n - 6.)) # Eq. 36
    sigma3_ij = sigma3_ij * (1. - 3. * xi / (n - 6.)) # Eq. 37

    b0 = 2e-30 * pi / 3. * N0 * sigma3_ij # Eq. 7
    mu_reduced = 1e-12 / k_B * mu_i * mu / (epsilon_ij * sigma3_ij) # Eqs. 10 and 35
    mu_free = np.where(mu_reduced < 0.04, mu_reduced, np.where(mu_reduced < 0.25, 0., mu_reduced - 0.25)) # Eq. 27
    A = -0.3 - 0.05 * mu_reduced # Eq. 8
    dH = 1.99 + 0.2 * mu_reduced ** 2 # Eq. 9
    # Eq. 29, with the ratio for carboxylic acids (eta of 4.5) noted with Eq. 31
    E = np.exp(etas * (np.where(etas < 4.5, 650. / (epsilon_ij + 300.), 42800. / (epsilon_ij + 22400.)) - 4.27))
    return b0, epsilon_ij, omega_ij, mu_free, A, dH, E, etas

@njit(cache=True)
def virial_coefficients(T, b0, epsilon, omega, mu_free, A, dH, E, eta):
    """
    Return the free and dimer contributions to the second virial coefficients
    [m3/mol] of all pairs, each followed by its first and second temperature
    derivatives, given the temperature [K] and the parameters from
    `virial_parameters`.

    """
    # The correlation is not extrapolated to reduced temperatures of a pair,
    # kT / epsilon, below 0.5 (where saturated vapors are nearly ideal and
    # its exponential terms grow without bound)
    T = np.maximum(T, 0.5 * epsilon)

    # Free pairs (Eqs. 13, 14, and 26)
    t = epsilon / T - 1.6 * omega
    dt = -epsilon / (T * T)
    d2t = -2. * dt / T
    f = 0.94 + t * (-1.47 + t * (-0.85 + 1.015 * t)) - mu_free * (0.75 + t * (-3. + t * (2.1 + 2.1 * t)))
    df = -1.47 + t * (-1.7 + 3.045 * t) - mu_free * (-3. + t * (4.2 + 6.3 * t))
    d2f = -1.7 + 6.09 * t - mu_free * (4.2 + 12.6 * t)
    BF = b0 * f
    dBF = b0 * df * dt
    d2BF = b0 * (d2f * dt * dt + df * d2t)

    # Metastable and bound pairs (Eq. 6)
    x = dH * epsilon / T
    g = b0 * A * np.exp(x)
    dg = -g * x / T
    d2g = g * x * (x + 2.) / (T * T)

    # Chemically bound pairs (Eq. 29)
    x = 1500. * eta / T
    h = b0 * E * np.exp(x)
    dh = -h * x / T
    d2h = h * x * (x + 2.) / (T * T)
    return BF, dBF, d2BF, g + b0 * E - h, dg - dh, d2g - d2h

@njit(cache=True)
def virial_properties(T, P, y, BF, dBF, d2BF, BD, dBD, d2BD):
    """
    Return the logarithm of the fugacity coefficients, the partial molar
    departure enthalpies [J/mol], and the molar volume [m3/mol], departure
    enthalpy [J/mol], departure entropy [J/mol/K], and departure heat
    capacity [J/mol/K] of a vapor by the virial equation.

    """
    B = BF + BD
    dB = dBF + dBD
    By = B @ y
    dBy = dB @ y
    B_mix = y @ By
    dB_mix = y @ dBy
    lnphis = (2. * By - B_mix) * P / (R * T) # Eq. 4
    H_partial = P * (2. * By - B_mix - T * (2. * dBy - dB_mix)) # -R T^2 d(ln phi)/dT
    return (lnphis, H_partial, R * T / P + B_mix, P * (B_mix - T * dB_mix),
            -P * dB_mix, -P * T * (y @ (d2BF + d2BD) @ y))

@njit(cache=True)
def dimerization_coefficients(T, P, BF, dBF, BD, dBD):
    """
    Return the coefficients of dimerization, k (the moles of dimer ij in a
    mole of true species are k_ij * z_i * z_j / 2), their temperature
    derivatives, and the ratio of the fugacity coefficients of the monomers
    to that of the dimer, each as a 2d array.

    """
    BF_i = np.diag(BF)
    dBF_i = np.diag(dBF)
    x = (BF_i.reshape(-1, 1) + BF_i - BF) * P / (R * T)
    dx = (dBF_i.reshape(-1, 1) + dBF_i - dBF) * P / (R * T) - x / T
    phi_ratio = np.exp(x)
    k = -2. * P / (R * T) * BD * phi_ratio
    dk = -2. * P / (R * T) * (dBD - BD / T + BD * dx) * phi_ratio
    return k, dk, phi_ratio

@njit(cache=True)
def monomer_balance(lnw, y, k):
    # Material balance on each chemical, w_i (1 + sum_j k_ij y_j w_j) + sum_j y_j w_j = 2,
    # where w_i = z_i / y_i. All terms are positive, so the logarithm of
    # their sum is nearly linear with the logarithm of w
    w = np.exp(lnw)
    z = y * w
    return np.log(0.5 * (w * (1. + k @ z) + z.sum()))

@njit(cache=True)
def monomer_balance_jacobian(lnw, y, k):
    w = np.exp(lnw)
    z = y * w
    monomers_and_dimers = w * (1. + k @ z)
    return (np.diag(monomers_and_dimers) + w.reshape(-1, 1) * k * z + z) / (monomers_and_dimers + z.sum()).reshape(-1, 1)

@njit(cache=True)
def chemical_theory_properties(T, P, y, lnw, k, dk, phi_ratio, BF, dBF, d2BF, BD, dBD, d2BD):
    """
    Return the logarithm of the fugacity coefficients, the partial molar
    departure enthalpies [J/mol], and the molar volume [m3/mol], departure
    enthalpy [J/mol], departure entropy [J/mol/K], and departure heat
    capacity [J/mol/K] of a vapor by the chemical theory, given the logarithm
    of the ratios of the true mole fractions of the monomers to the mole
    fractions of the chemicals, `lnw`.

    """
    BF_i = np.diag(BF)
    dBF_i = np.diag(dBF)
    w = np.exp(lnw)
    z = y * w
    true_moles = 1. / (2. - z.sum()) # Per mole of vapor as monomers

    # Fugacity coefficients: ln(z_i / y_i) + ln(phi_i^true)
    lnphis = lnw + BF_i * P / (R * T)

    # Volume of monomers and dimers
    V = true_moles * (R * T / P + z @ BF_i + 0.5 * z @ (k * BF) @ z)

    # Departure enthalpy of monomers and dimers, including the enthalpy of
    # dimerization, R T^2 d(ln K)/dT, times k
    H_monomers = P * (BF_i - T * dBF_i)
    dimerization = -2. * P * phi_ratio * (T * dBD - BD)
    H_dimers = k * P * (BF - T * dBF) + dimerization
    H_true = z @ H_monomers + 0.5 * z @ H_dimers @ z
    H = true_moles * H_true
    S = H / T - R * (y @ lnphis)

    # Temperature derivative of the monomer mole fractions from the material balance
    dw = np.linalg.solve(np.diag(1. + k @ z) + w.reshape(-1, 1) * k * y + y, -w * (dk @ z))
    dz = y * dw
    dtrue_moles = true_moles * true_moles * dz.sum()
    H_partial = -R * T * T * (dw / w + P / (R * T) * (dBF_i - BF_i / T))

    # Heat capacity as the temperature derivative of the departure enthalpy
    x = (BF_i.reshape(-1, 1) + BF_i - BF) * P / (R * T) # Logarithm of the ratio
    dphi_ratio = phi_ratio * ((dBF_i.reshape(-1, 1) + dBF_i - dBF) * P / (R * T) - x / T)
    dH_dimers = (
        dk * P * (BF - T * dBF) - k * P * T * d2BF
        - 2. * P * (dphi_ratio * (T * dBD - BD) + phi_ratio * T * d2BD)
    )
    dH_true = dz @ H_monomers - P * T * (z @ np.diag(d2BF)) + z @ H_dimers @ dz + 0.5 * z @ dH_dimers @ z
    Cp = dtrue_moles * H_true + true_moles * dH_true
    return lnphis, H_partial, V, H, S, Cp


class HaydenOConnell:
    """
    Create a HaydenOConnell object that estimates the fugacity coefficients,
    molar volume, and departure enthalpy, entropy, and heat capacity of a
    vapor (a pure component or a mixture) with the Hayden-O'Connell
    correlation for second virial coefficients [1]_. If any pair of molecules
    is strongly associating (e.g., carboxylic acids), the vapor follows the
    chemical theory of dimerization [2]_ [3]_. Otherwise, it follows the
    virial equation.

    The interface follows that of the cubic equations of state in the `thermo`
    package as used by thermosteam. All properties are of the gas (ending
    with `_g`); there is no liquid root.

    Parameters
    ----------
    Tcs : Sequence[float]
        Critical temperatures [K].
    Pcs : Sequence[float]
        Critical pressures [Pa].
    radii_of_gyration : Sequence[float]
        Mean radii of gyration [m].
    dipoles : Sequence[float]
        Dipole moments [D].
    etas : 2d array, optional
        Association (diagonal) and solvation (off-diagonal) parameters.
        Defaults to zero for all pairs.
    T : float, optional
        Temperature [K].
    P : float, optional
        Pressure [Pa].
    zs : Sequence[float], optional
        Molar composition. Must be given for mixtures.
    only_l, only_g, fugacities : bool, optional
        Not used; only the gas is available.
    association_threshold : float, optional
        The vapor follows the chemical theory if any association or solvation
        parameter is at least this value. Defaults to 4.5 (that of carboxylic
        acids), as recommended in [1]_.

    Attributes
    ----------
    Z_g : float
        Compressibility factor.
    V_g : float
        Molar volume [m3/mol].
    H_dep_g : float
        Departure enthalpy [J/mol].
    S_dep_g : float
        Departure entropy [J/mol/K].
    Cp_dep_g : float
        Departure heat capacity [J/mol/K].
    lnphis_g : 1d array
        Logarithm of the fugacity coefficients.
    true_monomer_fractions : 1d array
        True mole fractions of the monomers, if the vapor follows the
        chemical theory.

    Examples
    --------
    Compressibility factor and fugacity coefficient of acetic acid vapor at
    its normal boiling point, and the true mole fraction of monomers (the
    rest are dimers):

    >>> import thermosteam as tmo
    >>> from thermosteam.hayden_oconnell import HaydenOConnell
    >>> chemicals = tmo.Chemicals(['AceticAcid', 'Water'], cache=True)
    >>> parameters = HaydenOConnell.parameters(chemicals)
    >>> acetic_acid, water = HaydenOConnell(**parameters).pures()
    >>> eos = acetic_acid.to_TP(T=391.05, P=101325.)
    >>> print(f"{eos.Z_g:.3f}, {eos.phi_g:.3f}, {eos.true_monomer_fractions[0]:.3f}")
    0.630, 0.412, 0.412

    Without strong association, water vapor follows the virial equation:

    >>> eos = water.to_TP(T=373.15, P=101325.)
    >>> print(f"{eos.Z_g:.4f}, {eos.H_dep_g:.1f}")
    0.9841, -311.1

    Fugacity coefficients of an acetic acid and water vapor:

    >>> eos = HaydenOConnell(**parameters, T=380., P=101325., zs=[0.3, 0.7])
    >>> np.exp(eos.fugacity_coefficients()).round(3)
    array([0.432, 1.081])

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
    #: The equation of state has no critical point or liquid root. The
    #: departures of liquids are zero, as with an ideal gas.
    Tc = None

    def __init__(self, Tcs, Pcs, radii_of_gyration, dipoles, etas=None,
                 T=298.15, P=101325., zs=None, only_l=False, only_g=False,
                 fugacities=False, association_threshold=4.5):
        self.Tcs = Tcs
        self.Pcs = Pcs
        self.radii_of_gyration = radii_of_gyration
        self.dipoles = dipoles
        N = len(Tcs)
        self.etas = etas = np.zeros((N, N)) if etas is None else np.array(etas, float)
        self.association_threshold = association_threshold
        self.chemical_theory = bool((etas >= association_threshold).any())
        self.pair_parameters = virial_parameters(
            np.array(Tcs, float), np.array(Pcs, float),
            np.array(radii_of_gyration, float), np.array(dipoles, float), etas
        )
        self.zs = [1.] if zs is None else zs
        self.T = T
        self.P = P

    @classmethod
    def parameters(cls, chemicals):
        """
        Return a dictionary of parameters to create a HaydenOConnell object
        (critical temperatures and pressures, radii of gyration, dipole
        moments, and association and solvation parameters), which are
        independent of temperature, pressure, and composition.

        Radii of gyration are taken from `radii_of_gyration` or, if not
        available, from the `chemicals` package: those of the ChemSep pure
        component databank (which are like those in [3]_; e.g., 0.615
        Angstrom for water) or, for chemicals not in it, those computed with
        the Psi4 quantum chemistry software (see
        `chemicals.molecular_geometry.RG`). Critical properties and dipole
        moments are those of the chemicals; missing dipole moments are
        assumed to be zero. Association and solvation parameters [3]_ are
        given by :func:`~thermosteam.equilibrium.Hayden_OConnell_etas`.

        """
        import thermosteam as tmo
        chemicals = tuple(chemicals)
        radii = []
        for chemical in chemicals:
            CAS = chemical.CAS
            if CAS in radii_of_gyration:
                radius = radii_of_gyration[CAS]
            elif 'CHEMSEP' in RG_methods(CAS):
                radius = RG(CAS, 'CHEMSEP')
            else:
                radius = RG(CAS)
            if radius is None:
                raise ValueError(
                    f"no radius of gyration available for {chemical.ID}; "
                    f"set it in thermosteam.hayden_oconnell.radii_of_gyration[{CAS!r}] (in meters)"
                )
            radii.append(radius)
        return dict(
            Tcs=[i.Tc for i in chemicals],
            Pcs=[i.Pc for i in chemicals],
            radii_of_gyration=radii,
            dipoles=[i.dipole or 0. for i in chemicals],
            etas=tmo.equilibrium.Hayden_OConnell_etas(chemicals),
        )

    def __getattr__(self, name):
        # Properties are solved when first requested
        dct = self.__dict__
        if name[:2] == '__' or 'T' not in dct or name[-2:] == '_l': raise AttributeError(name)
        T = self.T
        P = self.P
        # Chemicals without a positive mole fraction are not in the vapor
        y = np.maximum(np.array(self.zs, float), 0.)
        total = y.sum()
        if total > 0.: y /= total
        coefficients = virial_coefficients(T, *self.pair_parameters)
        if self.chemical_theory:
            BF, dBF, d2BF, BD, dBD, d2BD = coefficients
            k, dk, phi_ratio = dimerization_coefficients(T, P, BF, dBF, BD, dBD)
            # Initial guess: each chemical as a pure vapor with its average
            # coefficient of dimerization, w (1 + k w) + w = 2
            lnw, flag = leastsq(
                monomer_balance, np.log(2. / (1. + np.sqrt(1. + 2. * (k @ y)))), (y, k),
                monomer_balance_jacobian, xtol=1e-12, ftol=1e-12,
            )
            if not np.abs(monomer_balance(lnw, y, k)).max() < 1e-9:
                raise RuntimeError(f'could not solve the true mole fractions of monomers at {T:.2f} K and {P:.0f} Pa')
            dct['true_monomer_fractions'] = y * np.exp(lnw)
            properties = chemical_theory_properties(T, P, y, lnw, k, dk, phi_ratio, *coefficients)
        else:
            properties = virial_properties(T, P, y, *coefficients)
        lnphis, dct['H_partial_g'], V, dct['H_dep_g'], dct['S_dep_g'], dct['Cp_dep_g'] = properties
        dct['lnphis_g'] = lnphis
        dct['V_g'] = V
        dct['Z_g'] = P * V / (R * T)
        if len(lnphis) == 1: dct['phi_g'] = np.exp(lnphis[0])
        if name in dct: return dct[name]
        raise AttributeError(name)

    def fugacity_coefficients(self, Z=None):
        """Return the logarithm of the fugacity coefficients."""
        return self.lnphis_g

    def dH_dep_dzs(self, Z=None):
        """Return the partial molar departure enthalpies [J/mol], which add
        up to the departure enthalpy when weighted by composition."""
        return self.H_partial_g

    def to_TP_zs(self, T, P, zs, only_l=False, only_g=False, fugacities=False):
        """Return a HaydenOConnell object at the given temperature, pressure,
        and composition."""
        new = HaydenOConnell.__new__(HaydenOConnell)
        dct = new.__dict__
        for i in ('Tcs', 'Pcs', 'radii_of_gyration', 'dipoles', 'etas',
                  'association_threshold', 'chemical_theory', 'pair_parameters'):
            dct[i] = getattr(self, i)
        new.zs = zs
        new.T = T
        new.P = P
        return new

    def to_TP_zs_fast(self, T, P, zs, only_l=False, only_g=False, full_alphas=False):
        return self.to_TP_zs(T, P, zs)

    def to_TP(self, T, P):
        """Return a HaydenOConnell object at the given temperature and pressure."""
        return self.to_TP_zs(T, P, self.zs)

    to = to_TP

    def pures(self):
        """Return a list of HaydenOConnell objects for each pure component."""
        etas = self.etas
        return [
            HaydenOConnell([Tc], [Pc], [radius], [dipole], [[etas[i, i]]], T=self.T, P=self.P,
                           association_threshold=self.association_threshold)
            for i, (Tc, Pc, radius, dipole) in enumerate(
                zip(self.Tcs, self.Pcs, self.radii_of_gyration, self.dipoles)
            )
        ]

    def __repr__(self):
        return (f"{type(self).__name__}(Tcs={self.Tcs}, Pcs={self.Pcs}, "
                f"radii_of_gyration={self.radii_of_gyration}, dipoles={self.dipoles}, "
                f"etas={self.etas.tolist()}, T={self.T}, P={self.P}, zs={self.zs})")
