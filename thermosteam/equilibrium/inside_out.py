# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2026, Yoel Cortes-Pena <yoelcortes@gmail.com>
#
# This module is under the UIUC open-source license. See
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
Compiled functions of the inside-out algorithm for single-stage
vapor-liquid equilibrium [1]_ [2]_ [3]_ [4]_ [5]_.

The rigorous thermodynamic models are only evaluated in an outer loop to
fit the parameters of simple models. The flash is solved in an inner loop
with the simple models alone, for which this module defines the compiled
residuals and analytical Jacobians.

The simple model of the partition coefficients is

.. math::

    \\ln K_i = u_i + \\ln K_b

    \\ln K_b = A + B \\left(\\frac{1}{T} - \\frac{1}{T^*}\\right) + B_P \\ln\\frac{P}{P^*}

where :math:`K_b` is the reference partition coefficient (a weighted
geometric mean of the partition coefficients with the weighting factors of
Boston and Britt), :math:`u_i` are the volatility parameters, and
:math:`T^*` and :math:`P^*` are the reference temperature and pressure.
The pressure term is equivalent to the model of :math:`K_b P` in [4]_,
with :math:`B_P` shifted by one.

An energy-like property (enthalpy or entropy) is divided into an ideal gas
term and a departure term. As in [1]_ [2]_, only the departure of each
phase is a simple model:

.. math::

    \\Delta \\Pi_V = C + D (T - T^*) + D_P \\ln\\frac{P}{P^*}

    \\Delta \\Pi_L = E + F (T - T^*) + F_P \\ln\\frac{P}{P^*}

All energies and the vapor fraction are by mol. The mass balance reduces
the ideal gas energy of both phases to the ideal gas energy of the feed, so
all effects of composition (including the entropy of mixing) are in the 
departures. At specified energy and either pressure or temperature, the 
departure of the liquid is also linear in its composition:

.. math::

    \\Delta \\Pi_L = \\sum_i x_i E_i + E + F (T - T^*) + F_P \\ln\\frac{P}{P^*}

where :math:`E_i` is the departure of each pure liquid from its gas (it 
is only evaluated once, with the rigorous models of an ideal mixture) and 
:math:`E` is the departure in excess of the pure liquids. The departure by 
mol of a wide-boiling liquid varies with its composition as much as the 
energies of vaporization of its chemicals do, which a model without 
composition cannot follow. 

The pressure terms are linear in log pressure (they are linear in pressure 
in [4]_) because the ideal gas entropy and the entropy of vaporization are
linear in log pressure. The ideal gas energy of the feed is evaluated
rigorously in the outer loop at :math:`T_k` and :math:`P_k` (the solution
to the last inner loop) and extrapolated linearly in the inner loop, as
rigorous models cannot be compiled.

The inner loops are:

* At specified energy and either pressure or temperature, the energy 
  balance is solved for the variable of Boston and Britt [1]_,
  :math:`R = K_b V / (K_b V + L)`, between 0 and 1. The compositions of both 
  phases, the vapor fraction, and :math:`K_b` are explicit in :math:`R` 
  (the mass balance and equilibrium are always satisfied), and either 
  temperature or pressure is explicit in :math:`K_b`.
* At specified vapor fraction and either pressure or temperature, the
  Rachford-Rice equation is solved for log temperature or log pressure.
* At specified vapor fraction and energy, the Rachford-Rice equation and
  the energy balance are solved simultaneously for log temperature and
  log pressure.

The inner loops at specified vapor fraction are those of Monroy-Loperena 
[4]_ in log form. The loops themselves are in 
:class:`~thermosteam.equilibrium.vle.VLE`, where the inner loops are solved 
by `flexsolve.IQ_interpolation` (at specified energy and either pressure or 
temperature) or `scipy.optimize.fsolve`, and the outer loop by 
`flexsolve.conditional_anderson`.

References
----------
.. [1] Boston, J. F.; Britt, H. I. A Radically Different Formulation and
   Solution of the Single-Stage Flash Problem. Computers & Chemical
   Engineering 1978, 2 (2-3), 109-122.
.. [2] Boston, J. F. Inside-Out Algorithms for Multicomponent Separation
   Process Calculations. In Computer Applications to Chemical
   Engineering; ACS Symposium Series 124; 1980; pp 135-151.
.. [3] Parekh, V. S.; Mathias, P. M. Efficient Flash Calculations for
   Chemical Process Design - Extension of the Boston-Britt
   "Inside-out" Flash Algorithm to Extreme Conditions and New Flash
   Types. Computers & Chemical Engineering 1998, 22 (10), 1371-1380.
.. [4] Monroy-Loperena, R. Revisiting the "Inside-out" Method for
   Vapor-Liquid Adiabatic Flash Calculations. Chemical Thermodynamics and
   Thermal Analysis 2026, 22, 100319.
.. [5] Watson, H. A. J.; Vikse, M.; Gundersen, T.; Barton, P. I.
   Reliable Flash Calculations: Part 1. Nonsmooth Inside-Out
   Algorithms. Ind. Eng. Chem. Res. 2017, 56 (4), 960-973.

"""
import numpy as np
import flexsolve as flx
from numba import float64, types
from ..utils import JitSignature

__all__ = (
    'fit_Kb_model',
    'vapor_fraction_residual',
    'vapor_fraction_jacobian',
    'energy_balance_flash',
    'energy_balance_error',
    'solve_energy_balance',
    'vapor_fraction_energy_balance_residuals',
    'vapor_fraction_energy_balance_jacobian',
)

#: Log of the maximum partition coefficient (1e64) of chemicals that partition.
#: Chemicals above it remain as vapor and chemicals below its inverse remain 
#: as liquid.
lnK_max = 64. * np.log(10.)

compiled_surrogate_flash_function = JitSignature(
    # Output variables
    residuals=float64[:],
    error=float64, # Error in the energy balance
    jacobian=float64[:, :],
    lnKb=float64, # Log of the reference partition coefficient
    w=float64[:], # Weighting factors of the reference partition coefficient

    # Input variables
    logTP=float64[:], # Either log temperature or log pressure
    logT_logP=float64[:], # Both log temperature and log pressure

    # Rigorous partition coefficients (outer loop)
    lnK=float64[:], # Log partition coefficients
    dlnK=float64[:], # Change in log partition coefficients with temperature or pressure

    # Simple model of partition coefficients
    u=float64[:], # Volatility parameters
    A=float64, # Log of the reference partition coefficient at Tref and Pref
    B=float64, # Sensitivity to inverse temperature
    Bp=float64, # Sensitivity to log pressure
    Tref=float64, # Reference temperature of the simple models (T*)
    Pref=float64, # Reference pressure of the simple models (P*)

    # Simple model of energies (all per mol)
    a=float64, # Ideal gas energy of the feed at Tk and Pk minus the specification
    b=float64, # Sensitivity of the ideal gas energy to temperature
    g=float64, # Sensitivity of the ideal gas energy to log P
    Tk=float64, # Temperature at which the ideal gas energy was evaluated
    Pk=float64, # Pressure at which the ideal gas energy was evaluated
    C=float64, # Vapor departure at Tref and Pref
    D=float64, # Sensitivity of the vapor departure to temperature
    Dp=float64, # Sensitivity of the vapor departure to log pressure
    E=float64, # Liquid departure at Tref and Pref (in excess of the pure liquids if Ei is given)
    Ei=float64[:], # Departure of each pure liquid from its gas
    F=float64, # Sensitivity of the liquid departure to temperature
    Fp=float64, # Sensitivity of the liquid departure to log pressure
    scale=float64, # Energy scale of the residual

    # Flash variables
    z=float64[:], # Composition of chemicals in equilibrium (per mol of feed)
    z_light=float64, # Fraction of chemicals that remain as vapor
    z_heavy=float64, # Fraction of chemicals that remain as liquid
    y=float64[:], # Vapor composition of chemicals in equilibrium
    T=float64,
    P=float64,
    V=float64, # Vapor fraction
    R=float64, # Inner loop variable of Boston and Britt, Kb * V / (Kb * V + L)
    T_varies=types.boolean, # Whether temperature (True) or pressure (False) is calculated
)

# %% Simple model of partition coefficients (outer loop)

@compiled_surrogate_flash_function(output='u, lnKb, w')
def fit_Kb_model(lnK, dlnK, y, V):
    """
    Return the volatility parameters, the log of the reference partition
    coefficient, and its weighting factors given rigorous partition
    coefficients; Eqs. (14)-(17) in [5]_.

    """
    w = y * dlnK / (1. - V + V * np.exp(lnK)) # Weighting factors; Eq. (17)
    w /= w.sum() # Eq. (16)
    lnKb = (w * lnK).sum() # Weighted geometric mean; Eq. (15)
    return lnK - lnKb, lnKb, w # Volatility parameters; Eq. (14)

# %% Inner loop at specified vapor fraction and either pressure or temperature

@compiled_surrogate_flash_function(output='residuals')
def vapor_fraction_residual(
        logTP, T_varies, T, P, V, z, z_light, z_heavy, u, A, B, Bp, Tref, Pref,
    ):
    """
    Return the Rachford-Rice equation at the given vapor fraction,
    Eq. (42) in [4]_, as a function of either log temperature or
    log pressure.

    """
    if T_varies: # Inverse temperature and log pressure
        invT = np.exp(-logTP[0])
        logP = np.log(P / Pref)
    else:
        invT = 1. / T
        logP = logTP[0] - np.log(Pref)
    # Simple model of partition coefficients
    lnK = u + (A + B * (invT - 1. / Tref) + Bp * logP)
    # Chemicals with partition coefficients above 1e64 remain as vapor
    # and those below 1e-64 remain as liquid (they do not partition)
    light = lnK > lnK_max
    heavy = lnK < -lnK_max
    za = z_light + np.where(light, z, 0.).sum()
    zb = z_heavy + np.where(heavy, z, 0.).sum()
    K = np.exp(np.where(light | heavy, 0., lnK))
    # Rachford-Rice equation (sum of vapor minus liquid compositions)
    f = (z * (K - 1.) / (1. - V + V * K)).sum()
    if za > 0.: f += za / max(V, 1e-16) # Chemicals that remain as vapor
    if zb > 0.: f -= zb / max(1. - V, 1e-16) # Chemicals that remain as liquid
    return np.array([f])

@compiled_surrogate_flash_function(output='jacobian')
def vapor_fraction_jacobian(
        logTP, T_varies, T, P, V, z, z_light, z_heavy, u, A, B, Bp, Tref, Pref,
    ):
    """Return the Jacobian of :func:`vapor_fraction_residual`."""
    if T_varies:
        invT = np.exp(-logTP[0])
        logP = np.log(P / Pref)
        dlnKb = - B * invT # Derivative of ln(Kb) with respect to log T
    else:
        invT = 1. / T
        logP = logTP[0] - np.log(Pref)
        dlnKb = Bp # Derivative of ln(Kb) with respect to log P
    lnK = u + (A + B * (invT - 1. / Tref) + Bp * logP)
    partition = ~((lnK > lnK_max) | (lnK < -lnK_max)) # Chemicals that partition
    K = np.exp(np.where(partition, lnK, 0.))
    denominator = 1. - V + V * K
    # Chain rule through ln(Kb)
    return np.array([[dlnKb * (np.where(partition, z, 0.) * K / (denominator * denominator)).sum()]])

# %% Inner loop at specified energy and either pressure or temperature

@compiled_surrogate_flash_function(output='V, T, P, lnKb, error')
def energy_balance_flash(
        R, T_varies, T, P, z, z_light, z_heavy, u, A, B, Bp, Tref, Pref,
        a, b, g, Tk, Pk, C, D, Dp, E, Ei, F, Fp,
    ):
    """
    Return the vapor fraction, temperature, pressure, log of the reference 
    partition coefficient, and error in the energy balance given the inner 
    loop variable of Boston and Britt, R = Kb * V / (Kb * V + L); 
    Eqs. (18)-(25) in [2]_. Either temperature (if `T_varies`) or pressure 
    is given by the simple model of Kb.

    """
    # Relative volatilities; Eq. (6) in [2]_
    alpha = np.exp(np.minimum(np.maximum(u, -lnK_max), lnK_max))
    # Liquid of each chemical per mol of feed is (1 - R) * p; Eq. (20) in [2]_
    p = z / (1. - R + R * alpha)
    liquid = p.sum() # Liquid in equilibrium is (1 - R) * liquid
    vapor = (alpha * p).sum() # Vapor in equilibrium is R * vapor
    # Definition of R with the chemicals that remain as liquid and those 
    # that remain as vapor (R is bounded away from 1 and 0 with them); 
    # reduces to Eq. (21) in [2]_
    if z_heavy > 0.: liquid += z_heavy / (1. - R)
    if z_light > 0.: vapor += z_light / R
    lnKb = np.log(liquid / vapor)
    # Simple model of Kb solved for either temperature or log pressure; 
    # Eqs. (10) and (32) in [4]_
    if T_varies:
        # Temperatures above 10,000 K are not physical
        T = 1. / max(1. / Tref + (lnKb - A) / B, 1e-4)
        logP = np.log(P / Pref)
    else:
        logP = (lnKb - A) / Bp
        P = Pref * np.exp(logP)
    # Simple models of departures; Eqs. (11), (12), (33), and (34) in [4]_
    departure_V = C + D * (T - Tref) + Dp * logP
    departure_L = E + F * (T - Tref) + Fp * logP # In excess of the pure liquids
    nV = R * (alpha * p).sum() # Vapor in equilibrium
    # Energy balance: ideal gas energy of the feed plus the departure 
    # of each phase, minus the specification; Eq. (25) in [2]_
    error = (
        a + b * (T - Tk) + g * (logP + np.log(Pref / Pk))
        + nV * departure_V 
        + (1. - R) * (p.sum() * departure_L + (p * Ei).sum())
    )
    return nV + z_light, T, P, lnKb, error

@compiled_surrogate_flash_function(output='error')
def energy_balance_error(
        R, T_varies, T, P, z, z_light, z_heavy, u, A, B, Bp, Tref, Pref,
        a, b, g, Tk, Pk, C, D, Dp, E, Ei, F, Fp,
    ):
    """Return the error in the energy balance of :func:`energy_balance_flash`."""
    return energy_balance_flash(
        R, T_varies, T, P, z, z_light, z_heavy, u, A, B, Bp, Tref, Pref,
        a, b, g, Tk, Pk, C, D, Dp, E, Ei, F, Fp,
    )[4]

@compiled_surrogate_flash_function(output='V, T, P, lnKb')
def solve_energy_balance(
        T_varies, T, P, z, z_light, z_heavy, u, A, B, Bp, Tref, Pref,
        a, b, g, Tk, Pk, C, D, Dp, E, Ei, F, Fp,
    ):
    """
    Return the vapor fraction, temperature, pressure, and log of the 
    reference partition coefficient that solve the inner loop of the 
    inside-out algorithm at specified energy and either pressure or 
    temperature (types I and II).
    
    """
    args = (T_varies, T, P, z, z_light, z_heavy, u, A, B, Bp, Tref, Pref,
            a, b, g, Tk, Pk, C, D, Dp, E, Ei, F, Fp)
    # R is 0 at the bubble point and 1 at the dew point; chemicals that 
    # do not partition leave some vapor or liquid
    Rmin = 1e-12 if z_light > 0. else 0.
    Rmax = 1. - 1e-12 if z_heavy > 0. else 1.
    error_min = energy_balance_error(Rmin, *args)
    error_max = energy_balance_error(Rmax, *args)
    if error_min * error_max > 0.:
        # Without both phases, the feed is at its dew point if the energy 
        # is below the specification and at its bubble point if above
        R = Rmax if error_max < 0. else Rmin
    else:
        R = flx.IQ_interpolation(
            energy_balance_error, Rmin, Rmax, error_min, error_max, 
            0.5, 1e-15, 1e-14 * (abs(error_min) + abs(error_max)), args, 
            100, False, False, False,
        )
    return energy_balance_flash(R, *args)[:4]

# %% Inner loop at specified vapor fraction and energy

@compiled_surrogate_flash_function(output='residuals')
def vapor_fraction_energy_balance_residuals(
        logT_logP, V, z, z_light, z_heavy, u, A, B, Bp, Tref, Pref,
        a, b, g, Tk, Pk, C, D, Dp, E, F, Fp, scale,
    ):
    """
    Return the Rachford-Rice equation and the energy balance at the given
    vapor fraction, Eqs. (42) and (43) in [4]_, as a function of log
    temperature and log pressure.

    """
    T = np.exp(logT_logP[0])
    invT = np.exp(-logT_logP[0])
    logP = logT_logP[1] - np.log(Pref)
    # Simple model of partition coefficients; Eq. (39) in [4]_
    lnK = u + (A + B * (invT - 1. / Tref) + Bp * logP)
    # Chemicals with partition coefficients above 1e64 remain as vapor
    # and those below 1e-64 remain as liquid (they do not partition)
    light = lnK > lnK_max
    heavy = lnK < -lnK_max
    za = z_light + np.where(light, z, 0.).sum()
    zb = z_heavy + np.where(heavy, z, 0.).sum()
    K = np.exp(np.where(light | heavy, 0., lnK))
    # Rachford-Rice equation (sum of vapor minus liquid compositions)
    f = (z * (K - 1.) / (1. - V + V * K)).sum()
    if za > 0.: f += za / max(V, 1e-16) # Chemicals that remain as vapor
    if zb > 0.: f -= zb / max(1. - V, 1e-16) # Chemicals that remain as liquid
    # Energy balance: ideal gas energy of the feed plus the departure
    # of each phase, minus the specification
    e = (
        a + b * (T - Tk) + g * (logP + np.log(Pref / Pk))
        + (V - z_light) * (C + D * (T - Tref) + Dp * logP) # Eq. (40) in [4]_
        + (1. - z_heavy - V) * (E + F * (T - Tref) + Fp * logP) # Eq. (41) in [4]_
    )
    return np.array([f, e / scale])

@compiled_surrogate_flash_function(output='jacobian')
def vapor_fraction_energy_balance_jacobian(
        logT_logP, V, z, z_light, z_heavy, u, A, B, Bp, Tref, Pref,
        a, b, g, Tk, Pk, C, D, Dp, E, F, Fp, scale,
    ):
    """Return the Jacobian of :func:`vapor_fraction_energy_balance_residuals`."""
    T = np.exp(logT_logP[0])
    invT = np.exp(-logT_logP[0])
    logP = logT_logP[1] - np.log(Pref)
    lnK = u + (A + B * (invT - 1. / Tref) + Bp * logP)
    partition = ~((lnK > lnK_max) | (lnK < -lnK_max)) # Chemicals that partition
    K = np.exp(np.where(partition, lnK, 0.))
    denominator = 1. - V + V * K
    df_dlnKb = (np.where(partition, z, 0.) * K / (denominator * denominator)).sum()
    nV = V - z_light # Vapor in equilibrium
    nL = 1. - z_heavy - V # Liquid in equilibrium
    return np.array([ # With respect to log T (left) and log P (right)
        [- df_dlnKb * B * invT, df_dlnKb * Bp],
        [(b + nV * D + nL * F) * T / scale,
         (g + nV * Dp + nL * Fp) / scale],
    ])
