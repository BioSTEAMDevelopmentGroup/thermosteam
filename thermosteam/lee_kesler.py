# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2026, Yoel Cortes-Pena <yoelcortes@gmail.com>
#
# This module is under the UIUC open-source license. See
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
Lee-Kesler equation of state (EOS) for departure enthalpies, entropies, and
heat capacities [1]_, with the mixing rules of Plöcker, Knapp, and
Prausnitz [2]_.

The compressibility factor and the departures of a fluid are interpolated in
the acentric factor between those of a simple fluid (omega = 0) and a
reference fluid (n-octane; omega = 0.3978) at the same reduced temperature and
pressure:

.. math::

    M = M^{(0)} + \\frac{\\omega}{\\omega^{(r)}} (M^{(r)} - M^{(0)})

Both fluids follow a modified Benedict-Webb-Rubin EOS in terms of the reduced
volume, :math:`V_r = P_c V / (R T_c)`:

.. math::

    Z = \\frac{P_r V_r}{T_r} = 1 + \\frac{B}{V_r} + \\frac{C}{V_r^2} + \\frac{D}{V_r^5}
    + \\frac{c_4}{T_r^3 V_r^2} \\left(\\beta + \\frac{\\gamma}{V_r^2}\\right)
    \\exp\\left(-\\frac{\\gamma}{V_r^2}\\right)

    B = b_1 - \\frac{b_2}{T_r} - \\frac{b_3}{T_r^2} - \\frac{b_4}{T_r^3}
    \\quad
    C = c_1 - \\frac{c_2}{T_r} + \\frac{c_3}{T_r^3}
    \\quad
    D = d_1 + \\frac{d_2}{T_r}

Data sources:

* The constants of the simple and reference fluids are those of Table 1 in
  [1]_ as listed in Cantera (https://github.com/Cantera/cantera, file
  src/tpx/lk.cpp), pychemqt (https://github.com/jjgomera/pychemqt, file
  lib/EoS/Lee_Kesler.py), and DWSIM (https://github.com/DanWBR/dwsim, file
  DWSIM.Thermodynamics/PropertyPackages/Models/LeeKeslerPlocker.vb), which
  agree. The documentation of teqp (https://teqp.readthedocs.io/en/latest/models/LKP.html)
  lists the constant d1 of the simple fluid as 0.155428e-4 instead of
  0.155488e-4. That value is not used here because it moves the critical 
  point of the simple fluid away from a reduced temperature and pressure of 1 
  (by 1e-5 in reduced pressure instead of 5e-8).
* The mixing rules are those of [2]_ as given in the documentation of teqp. 
  With the constants of teqp, the equations of this module give the residual 
  Helmholtz energy of the check value in that documentation. Note that the
  departures are interpolated between the simple and reference fluids at the
  same reduced temperature and pressure (as in [1]_ and [2]_), while teqp 
  interpolates the Helmholtz energy at the same reduced density.
* The binary interaction parameters of the mixing rules are documented in
  :mod:`~thermosteam.equilibrium.interaction_parameters`.
* The pressure of the reference liquid (`LeeKesler.reference_pressure`) is
  the vapor pressure correlation in [1]_ with an acentric factor of zero, with
  the coefficients of `chemicals.vapor_pressure.Lee_Kesler`.
* The critical densities of the simple and reference fluids and the upper 
  bound of the reduced density are not from the literature; they were solved 
  from the equations in this module.
* The compressibility factors in the tests (tests/test_lee_kesler.py) are from 
  the table of [1]_ as reprinted in Appendix B of Himmelblau, D. M.; Riggs, 
  J. B. Basic Principles and Calculations in Chemical Engineering
  (https://www.oreilly.com/library/view/basic-principles-and/9780137327164/appb.xhtml).

References
----------
.. [1] Lee, B. I.; Kesler, M. G. A Generalized Thermodynamic Correlation Based
   on Three-Parameter Corresponding States. AIChE J. 1975, 21 (3), 510-527.
.. [2] Plöcker, U.; Knapp, H.; Prausnitz, J. Calculation of High-Pressure
   Vapor-Liquid Equilibria from a Corresponding-States Correlation with
   Emphasis on Asymmetric Mixtures. Ind. Eng. Chem. Process Des. Dev. 1978,
   17 (3), 324-332.

"""
import numpy as np
import flexsolve as flx
from numba import njit
from math import exp, log
from .constants import R

__all__ = ('LeeKesler',)

#: Constants b1, b2, b3, b4, c1, c2, c3, c4, d1, d2, beta, and gamma of the
#: simple fluid (Table 1 in [1]_)
simple = (0.1181193, 0.265728, 0.154790, 0.030323,
          0.0236744, 0.0186984, 0.0, 0.042724,
          0.155488e-4, 0.623689e-4, 0.65392, 0.060167)

#: Constants of the reference fluid (Table 1 in [1]_)
reference = (0.2026579, 0.331511, 0.027655, 0.203488,
             0.0313385, 0.0503618, 0.016901, 0.041577,
             0.48736e-4, 0.0740336e-4, 1.226, 0.03754)

#: Acentric factor of the reference fluid
omega_reference = 0.3978

#: Critical reduced densities, R*Tc/(Pc*Vc), of the simple and reference fluids
#: (where the first and second derivatives of the reduced pressure with respect 
#: to the reduced density are zero at a reduced temperature of 1)
critical_density_simple = 3.44233
critical_density_reference = 3.90627

#: Upper bound of the reduced density, R*Tc/(Pc*V). The reduced pressure of
#: both fluids is over 1500 at this density.
density_bound = 20.

@njit(cache=True)
def pressure_error(rho, Tr, Pr, b1, b2, b3, b4, c1, c2, c3, c4, d1, d2, beta, gamma):
    """Return the relative error of the reduced pressure of a fluid at the
    reduced density, `rho` = 1 / Vr."""
    rho2 = rho * rho
    B = b1 - (b2 + (b3 + b4 / Tr) / Tr) / Tr
    C = c1 - (c2 - c3 / (Tr * Tr)) / Tr
    D = d1 + d2 / Tr
    Z = 1. + rho * (B + rho * (C + D * rho2 * rho)) + c4 / (Tr * Tr * Tr) * rho2 * (beta + gamma * rho2) * exp(-gamma * rho2)
    return Tr * rho * Z / Pr - 1.

@njit(cache=True)
def pressure_slope(rho, Tr, b1, b2, b3, b4, c1, c2, c3, c4, d1, d2, beta, gamma):
    """Return the derivative of the reduced pressure of a fluid with respect
    to the reduced density (zero at the spinodals)."""
    rho2 = rho * rho
    B = b1 - (b2 + (b3 + b4 / Tr) / Tr) / Tr
    C = c1 - (c2 - c3 / (Tr * Tr)) / Tr
    D = d1 + d2 / Tr
    gamma_rho2 = gamma * rho2
    return (
        Tr * (1. + rho * (2. * B + rho * (3. * C + 6. * D * rho2 * rho)))
        + c4 / (Tr * Tr) * rho2 * (3. * beta + gamma_rho2 * (5. - 2. * beta - 2. * gamma_rho2)) * exp(-gamma_rho2)
    )

@njit(cache=True)
def liquid_bracket(Tr, Pr, critical_density, constants):
    """Return the lower bound of the liquid root (the highest density root)
    of a subcritical fluid and the pressure error at the bound, which is
    positive if there is no liquid root."""
    # Always between the highest density pair of spinodals
    rho = critical_density * (1. + 1.2 * (1. - Tr))
    error = pressure_error(rho, Tr, Pr, *constants)
    if error > 0.:
        args = (Tr,) + constants
        slope = pressure_slope(rho, *args)
        if slope < 0.: # The liquid spinodal bounds the liquid root
            rho = flx.IQ_interpolation(pressure_slope, rho, density_bound, slope, pressure_slope(density_bound, *args), 0.5 * (rho + density_bound), 1e-12, 1e-12, args, 100, False, True, False)
            error = pressure_error(rho, Tr, Pr, *constants)
    return rho, error

@njit(cache=True)
def gas_bracket(Tr, Pr, critical_density, constants):
    """Return the upper bound of the gas root (the lowest density root) of a
    subcritical fluid and the pressure error at the bound, which is negative
    if there is no gas root."""
    # Always between the lowest density pair of spinodals
    rho = critical_density * Tr
    error = pressure_error(rho, Tr, Pr, *constants)
    if error < 0.:
        args = (Tr,) + constants
        slope = pressure_slope(rho, *args)
        if slope < 0.: # The gas spinodal bounds the gas root (the slope at zero density is Tr)
            rho = flx.IQ_interpolation(pressure_slope, 0., rho, Tr, slope, 0.5 * rho, 1e-12, 1e-12, args, 100, False, True, False)
            error = pressure_error(rho, Tr, Pr, *constants)
    return rho, error

@njit(cache=True)
def reduced_density(Tr, Pr, liquid, critical_density, constants):
    """Return the reduced density of the liquid root (the highest density
    root) or the gas root (the lowest density root) of a fluid. If the root
    does not exist, the only root is returned."""
    args = (Tr, Pr) + constants
    x0 = 0.
    y0 = -1. # No pressure at zero density
    x1 = density_bound
    y1 = pressure_error(x1, *args)
    if Tr < 1.: # Bracket the root between spinodals, where it is unique
        if liquid:
            x, y = liquid_bracket(Tr, Pr, critical_density, constants)
            if y <= 0.:
                x0 = x
                y0 = y
            else: # No liquid root
                x1, y1 = gas_bracket(Tr, Pr, critical_density, constants)
                if y1 < 0.: # No spinodals just below the critical temperature
                    x0 = x1
                    y0 = y1
                    x1 = x
                    y1 = y
        else:
            x, y = gas_bracket(Tr, Pr, critical_density, constants)
            if y >= 0.:
                x1 = x
                y1 = y
            else: # No gas root
                x0, y0 = liquid_bracket(Tr, Pr, critical_density, constants)
                if y0 > 0.: # No spinodals just below the critical temperature
                    x1 = x0
                    y1 = y0
                    x0 = x
                    y0 = y
    return flx.IQ_interpolation(pressure_error, x0, x1, y0, y1, 0.5 * (x0 + x1), 1e-13, 1e-13, args, 100, False, True, True)

@njit(cache=True)
def fluid_departures(rho, Tr, b1, b2, b3, b4, c1, c2, c3, c4, d1, d2, beta, gamma):
    """
    Return the following properties of a fluid at the reduced density,
    `rho` = 1 / Vr:

    * An array with the compressibility factor, Z; departure enthalpy,
      H_dep/(R*Tc); departure entropy, S_dep/R; departure heat capacity,
      Cp_dep/R; and the derivative of H_dep/(R*Tc) with respect to the reduced
      pressure.
    * The stiffness, (dP/drho)_T / RT.
    * The liquid likeness: the phase identification parameter minus one,
      multiplied by the stiffness and by (dPr/dTr)/rho (both positive) so
      that it remains finite at a spinodal. It is positive for liquid-like
      states and zero for an ideal gas.

    """
    rho2 = rho * rho
    rho3 = rho2 * rho
    rho5 = rho3 * rho2
    Tr2 = Tr * Tr
    Tr3 = Tr2 * Tr
    B = b1 - b2 / Tr - b3 / Tr2 - b4 / Tr3
    C = c1 - c2 / Tr + c3 / Tr3
    D = d1 + d2 / Tr
    TB = (b2 + (2. * b3 + 3. * b4 / Tr) / Tr) / Tr # Tr * dB/dTr
    TC = (c2 - 3. * c3 / Tr2) / Tr # Tr * dC/dTr
    TD = - d2 / Tr # Tr * dD/dTr
    gamma_rho2 = gamma * rho2
    decay = exp(-gamma_rho2)
    Z = 1. + B * rho + C * rho2 + D * rho5 + c4 / Tr3 * rho2 * (beta + gamma_rho2) * decay
    # The residual Helmholtz energy is A/RT = B*rho + C*rho^2/2 + D*rho^5/5 + E
    E = c4 / (2. * Tr3 * gamma) * (beta + 1. - (beta + 1. + gamma_rho2) * decay)
    # H_dep/(R*Tc) = Tr * (Z - 1 - Tr * d(A/RT)/dTr)
    h = Tr * (Z - 1. - TB * rho - TC * rho2 / 2. - TD * rho5 / 5. + 3. * E)
    # S_dep/R = ln(Z) - A/RT - Tr * d(A/RT)/dTr
    s = log(Z) - (B + TB) * rho - (C + TC) * rho2 / 2. - (D + TD) * rho5 / 5. + 2. * E
    # Cv_dep/R = -Tr * d2(Tr * A/RT)/dTr2
    cv = 2. * (b3 + 3. * b4 / Tr) / Tr2 * rho - 3. * c3 / Tr3 * rho2 - 6. * E
    # Derivatives of the reduced pressure, Pr = Tr * rho * Z
    dG = rho2 * (3. * beta + gamma_rho2 * (5. - 2. * beta - 2. * gamma_rho2)) * decay # d[rho^3 * (beta + gamma*rho^2) * decay]/drho
    d2G = rho * (6. * beta + gamma_rho2 * (20. - 14. * beta + gamma_rho2 * (4. * beta - 22. + 4. * gamma_rho2))) * decay
    dP_dT = rho + (B + TB) * rho2 + (C + TC) * rho3 + (D + TD) * rho5 * rho - 2. * c4 / Tr3 * rho3 * (beta + gamma_rho2) * decay
    dP_drho = Tr * (1. + 2. * B * rho + 3. * C * rho2 + 6. * D * rho5) + c4 / Tr2 * dG
    d2P_drho2 = Tr * (2. * B + 6. * C * rho + 30. * D * rho3 * rho) + c4 / Tr2 * d2G
    d2P_drhodT = 1. + 2. * (B + TB) * rho + 3. * (C + TC) * rho2 + 6. * (D + TD) * rho5 - 2. * c4 / Tr3 * dG
    # Cp_dep/R = Cv_dep/R - 1 - Tr * (dPr/dTr)^2 / (dPr/dVr); infinite at a spinodal
    cp = cv - 1. + Tr * dP_dT * dP_dT / (rho2 * dP_drho)
    # d[H_dep/(R*Tc)]/dPr = Vr - Tr * (dVr/dTr) at constant pressure
    dh_dP = (1. - Tr * dP_dT / (rho * dP_drho)) / rho
    stiffness = dP_drho / Tr
    # The phase identification parameter is 2 + rho * [(d2P/drho2)/(dP/drho) - (d2P/drhodT)/(dP/dT)]
    liquid_likeness = (dP_dT * (dP_drho + rho * d2P_drho2) - rho * d2P_drhodT * dP_drho) / (rho * Tr)
    return np.array([Z, h, s, cp, dh_dP]), stiffness, liquid_likeness

@njit(cache=True)
def departures(Tr, Pr, w, liquid):
    """
    Return the properties given by `fluid_departures` at the liquid or gas
    root, interpolated between the simple and reference fluids given the
    acentric factor over that of the reference fluid, `w`. The derivative of
    the array of properties with respect to `w` is also returned.
    The stiffness and liquid likeness are the lesser of the two fluids, as the
    root of both fluids must be liquid-like for a liquid.

    """
    rho_0 = reduced_density(Tr, Pr, liquid, critical_density_simple, simple)
    rho_r = reduced_density(Tr, Pr, liquid, critical_density_reference, reference)
    M_0, stiffness_0, liquid_likeness_0 = fluid_departures(rho_0, Tr, *simple)
    M_r, stiffness_r, liquid_likeness_r = fluid_departures(rho_r, Tr, *reference)
    dM_dw = M_r - M_0
    return M_0 + w * dM_dw, dM_dw, min(stiffness_0, stiffness_r), min(liquid_likeness_0, liquid_likeness_r)

@njit(cache=True)
def pseudo_critical_point(zs, omegas, Vcs, VcTcs):
    """
    Return the pseudo-critical temperature, pseudo-critical pressure, and
    acentric factor of a mixture by the mixing rules of Plöcker, Knapp, and
    Prausnitz, as well as the composition derivatives of the pseudo-critical
    temperature and pressure. `Vcs` and `VcTcs` are matrices of the binary
    critical volumes, Vc_ij, and Vc_ij^0.25 * Tc_ij.

    """
    dVc_dzs = 2. * Vcs @ zs
    Vc = 0.5 * dVc_dzs @ zs # Vc = sum_i sum_j z_i * z_j * Vc_ij
    dVcTc_dzs = 2. * VcTcs @ zs
    Vc_eta = Vc ** 0.25
    Tc = 0.5 * dVcTc_dzs @ zs / Vc_eta # Vc^0.25 * Tc = sum_i sum_j z_i * z_j * Vc_ij^0.25 * Tc_ij
    dTc_dzs = dVcTc_dzs / Vc_eta - 0.25 * Tc / Vc * dVc_dzs
    omega = omegas @ zs
    Zc = 0.2905 - 0.085 * omega
    Pc = Zc * R * Tc / Vc
    dPc_dzs = Pc * (dTc_dzs / Tc - dVc_dzs / Vc - 0.085 / Zc * omegas)
    return Tc, Pc, omega, dTc_dzs, dPc_dzs


class LeeKesler:
    """
    Create a LeeKesler object that estimates the compressibility factor and
    the departure enthalpy, entropy, and heat capacity of a pure component or
    a mixture with the Lee-Kesler equation of state [1]_. Mixtures follow the
    mixing rules of Plöcker, Knapp, and Prausnitz [2]_:

    .. math::

        V_{c,ij} = \\frac{1}{8} \\left(V_{c,i}^{1/3} + V_{c,j}^{1/3}\\right)^3
        \\quad
        T_{c,ij} = k_{ij} \\sqrt{T_{c,i} T_{c,j}}
        \\quad
        V_{c,i} = (0.2905 - 0.085 \\omega_i) \\frac{R T_{c,i}}{P_{c,i}}

        V_c = \\sum_i \\sum_j z_i z_j V_{c,ij}
        \\quad
        T_c = \\frac{1}{V_c^{0.25}} \\sum_i \\sum_j z_i z_j V_{c,ij}^{0.25} T_{c,ij}

        \\omega = \\sum_i z_i \\omega_i
        \\quad
        P_c = (0.2905 - 0.085 \\omega) \\frac{R T_c}{V_c}

    The interface follows that of the cubic equations of state in the `thermo`
    package as used by thermosteam. Properties of the liquid root (the
    highest density root of the simple and reference fluids) end with `_l` and
    those of the gas root (the lowest density root) end with `_g`. If a fluid
    does not have one of the roots, its only root is used.

    Parameters
    ----------
    Tcs : Sequence[float]
        Critical temperatures [K].
    Pcs : Sequence[float]
        Critical pressures [Pa].
    omegas : Sequence[float]
        Acentric factors.
    kijs : 2d array, optional
        Binary interaction parameters. Defaults to 1 for all pairs.
    T : float, optional
        Temperature [K].
    P : float, optional
        Pressure [Pa].
    zs : Sequence[float], optional
        Molar composition. Must be given for mixtures.
    only_l : bool, optional
        Whether to only allow the liquid root.
    only_g : bool, optional
        Whether to only allow the gas root.
    fugacities : bool, optional
        Not used; fugacities are not available.

    Attributes
    ----------
    Tc : float
        Critical temperature (or pseudo-critical temperature of a mixture) [K].
    Pc : float
        Critical pressure (or pseudo-critical pressure of a mixture) [Pa].
    omega : float
        Acentric factor.
    Z_l, Z_g : float
        Compressibility factor.
    V_l, V_g : float
        Molar volume [m3/mol].
    H_dep_l, H_dep_g : float
        Departure enthalpy [J/mol].
    S_dep_l, S_dep_g : float
        Departure entropy [J/mol/K].
    Cp_dep_l, Cp_dep_g : float
        Departure heat capacity [J/mol/K].
    stiffness_l, stiffness_g : float
        Stiffness, (dP/drho)_T / RT, of the simple or reference fluid
        (whichever is less).
    liquid_likeness_l, liquid_likeness_g : float
        Liquid likeness (as in `fluid_departures`) of the simple or reference
        fluid (whichever is less).

    Examples
    --------
    Compressibility factor, departure enthalpy, and departure entropy of
    propane gas:

    >>> from thermosteam.lee_kesler import LeeKesler
    >>> eos = LeeKesler(Tcs=[369.83], Pcs=[4.248e6], omegas=[0.152], T=400., P=2e6)
    >>> print(f"{eos.Z_g:.4f}, {eos.H_dep_g:.1f}, {eos.S_dep_g:.3f}")
    0.8644, -1557.4, -2.816

    Departure enthalpy of a liquid mixture of propane and pentane:

    >>> eos = LeeKesler(Tcs=[369.83, 469.7], Pcs=[4.248e6, 3.37e6], omegas=[0.152, 0.251],
    ...                 kijs=[[1., 1.006], [1.006, 1.]], T=300., P=2e6, zs=[0.5, 0.5])
    >>> print(f"{eos.H_dep_l:.1f}")
    -21082.3

    The same mixture at another temperature, pressure, and composition:

    >>> eos = eos.to_TP_zs(T=350., P=1e6, zs=[0.2, 0.8])
    >>> print(f"{eos.H_dep_l:.1f}")
    -21911.1

    """

    def __init__(self, Tcs, Pcs, omegas, kijs=None, T=298.15, P=101325., zs=None,
                 only_l=False, only_g=False, fugacities=False):
        self.Tcs = Tcs
        self.Pcs = Pcs
        self.omegas = omegas
        self.kijs = kijs
        Tcs = np.array(Tcs, float)
        omegas = np.array(omegas, float)
        Vcs = np.cbrt((0.2905 - 0.085 * omegas) * R * Tcs / np.array(Pcs, float))
        Vcs = (Vcs[:, None] + Vcs) ** 3 / 8.
        Tcs = np.sqrt(Tcs[:, None] * Tcs)
        if kijs is not None: Tcs *= np.array(kijs, float)
        self.mixing_data = (omegas, Vcs, Vcs ** 0.25 * Tcs)
        self.set_composition([1.] if zs is None else zs)
        self.T = T
        self.P = P
        self.phases = 'l' if only_l else ('g' if only_g else 'lg')

    def set_composition(self, zs):
        self.zs = zs
        self.Tc, self.Pc, self.omega, self.dTc_dzs, self.dPc_dzs = pseudo_critical_point(
            np.array(zs, float), *self.mixing_data
        )

    @property
    def pseudo_Tc(self):
        return self.Tc

    def __getattr__(self, name):
        # Properties of a root are solved when first requested
        dct = self.__dict__
        phase = name[-1]
        if name[-2:-1] != '_' or phase not in dct.get('phases', ''): raise AttributeError(name)
        T = self.T
        Tc = self.Tc
        M, dM_dw, stiffness, liquid_likeness = departures(
            T / Tc, self.P / self.Pc, self.omega / omega_reference, phase == 'l'
        )
        Z, h, s, cp, dh_dP = M
        dct['Z_' + phase] = Z
        dct['V_' + phase] = Z * R * T / self.P
        dct['H_dep_' + phase] = R * Tc * h
        dct['S_dep_' + phase] = R * s
        dct['Cp_dep_' + phase] = R * cp
        dct['stiffness_' + phase] = stiffness
        dct['liquid_likeness_' + phase] = liquid_likeness
        dct['composition_data_' + phase] = (h, cp, dh_dP, dM_dw[1])
        if name in dct: return dct[name]
        raise AttributeError(name)

    def dH_dep_dzs(self, Z):
        """Return the composition derivatives of the departure enthalpy
        [J/mol] at the root with compressibility factor `Z`."""
        phase = 'l' if self.__dict__.get('Z_l') == Z else 'g'
        h, cp, dh_dP, dh_dw = getattr(self, 'composition_data_' + phase)
        Tc = self.Tc
        dTc_dzs = self.dTc_dzs
        # H_dep = R * Tc * h(Tr, Pr, w), where the heat capacity is dh/dTr
        return R * (
            (h - cp * self.T / Tc) * dTc_dzs
            - Tc * dh_dP * self.P / (self.Pc * self.Pc) * self.dPc_dzs
            + Tc * dh_dw / omega_reference * self.mixing_data[0]
        )

    def liquid_margin(self, stiffness_limit):
        """
        Return the margin of the liquid root (or the gas root if liquids are
        not allowed) to the limit of the liquid branch. The margin is the
        lesser of the stiffness above `stiffness_limit` and the liquid
        likeness.

        If the acentric factor is above that of the reference fluid, the
        simple fluid has a negative weight in the departures. As the simple
        fluid approaches its spinodal, its heat capacity diverges and the
        departure heat capacity of the liquid turns negative. The margin is
        then also limited by the departure heat capacity over R, multiplied
        by the stiffness so that it remains finite.

        """
        phase = 'l' if 'l' in self.phases else 'g'
        stiffness = getattr(self, 'stiffness_' + phase)
        margin = min(stiffness - stiffness_limit, getattr(self, 'liquid_likeness_' + phase))
        if self.omega > omega_reference: margin = min(margin, getattr(self, 'Cp_dep_' + phase) * stiffness / R)
        return margin

    def to_TP_zs(self, T, P, zs, only_l=False, only_g=False, fugacities=False):
        """Return a LeeKesler object at the given temperature, pressure,
        and composition."""
        new = LeeKesler.__new__(LeeKesler)
        dct = new.__dict__
        for i in ('Tcs', 'Pcs', 'omegas', 'kijs', 'mixing_data', 'zs', 'Tc', 'Pc', 'omega', 'dTc_dzs', 'dPc_dzs'):
            dct[i] = getattr(self, i)
        if zs is not self.zs: new.set_composition(zs)
        new.T = T
        new.P = P
        new.phases = 'l' if only_l else ('g' if only_g else 'lg')
        return new

    def to_TP(self, T, P):
        """Return a LeeKesler object at the given temperature and pressure."""
        return self.to_TP_zs(T, P, self.zs)

    to = to_TP

    def pures(self):
        """Return a list of LeeKesler objects for each pure component."""
        return [
            LeeKesler([Tc], [Pc], [omega], T=self.T, P=self.P)
            for Tc, Pc, omega in zip(self.Tcs, self.Pcs, self.omegas)
        ]

    def model_hash(self):
        """Return a hash of the model parameters and composition."""
        return hash(('Lee-Kesler', self.Tc, self.Pc, self.omega))

    def reference_pressure(self, T):
        """
        Return the pressure [Pa] of the reference liquid above 1 atm and its
        temperature derivative [Pa/K]: the vapor pressure of the simple fluid
        at the same reduced temperature by the Lee-Kesler correlation [1]_.
        The correlation is slightly above the vapor pressure of the simple
        fluid given by the EOS (and thereby that of the reference fluid) up to
        the critical temperature. Hence, both the simple and reference fluids
        always have a liquid root at this pressure.

        """
        Tr = T / self.Tc
        P = self.Pc * exp(5.92714 - 6.09648 / Tr - 1.28862 * log(Tr) + 0.169347 * Tr ** 6)
        return P, P * (6.09648 / Tr - 1.28862 + 1.016082 * Tr ** 6) / T

    def reference_temperature(self, P):
        """Return the temperature [K] at which the pressure of the reference
        liquid (see `reference_pressure`) is `P` [Pa], or the critical
        temperature if higher."""
        Tc = self.Tc
        error_at = lambda T: self.reference_pressure(T)[0] - P
        error = error_at(Tc)
        if error <= 0.: return Tc
        T_low = 0.1 * Tc
        return flx.IQ_interpolation(error_at, T_low, Tc, error_at(T_low), error, xtol=1e-9, ytol=1e-9 * P)

    def __repr__(self):
        return f"{type(self).__name__}(Tcs={self.Tcs}, Pcs={self.Pcs}, omegas={self.omegas}, kijs={self.kijs}, T={self.T}, P={self.P}, zs={self.zs})"
