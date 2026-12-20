# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2023, Yoel Cortes-Pena <yoelcortes@gmail.com>
# 
# This module is under the UIUC open-source license. See 
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
Free energy functors for Chemical objects.

"""
from .constants import R
from .base import functor, PhaseTFunctorBuilder, PhaseTPFunctorBuilder
from .lee_kesler import LeeKesler
from math import log, sqrt
import numpy as np
import flexsolve as flx
from numpy.polynomial.chebyshev import chebfit, chebint, chebval

#: Reduced temperature up to which the reference liquid follows the liquid
#: heat capacity model. The heat capacity of the saturated liquid diverges at 
#: the critical point, so fits of liquid heat capacities end below it (e.g., 
#: the fits to reference equations of state in thermo, the default models, end 
#: at 0.9 times the critical temperature and are extrapolated linearly). 
#: Above this temperature, the liquid follows the EOS instead (the ideal gas 
#: heat capacity plus the departure).
_liquid_heat_capacity_Tr_limit = 0.9

#: Chebyshev nodes of the series of the saturated liquid entropy compensation
chebyshev_nodes = np.cos(np.pi * (np.arange(25) + 0.5) / 25)

#: Normal boiling point [K], temperature limit [K], and Chebyshev series of 
#: the saturated liquid entropy compensation of each EOS model (by model hash)
saturated_liquid_entropy_series = {}

def get_excess_energy(eos, T, P, free_energy, phase):
    eos = eos.to(T, P)
    name = f"{free_energy}_dep_{phase}"
    try: return getattr(eos, name)
    except: # Maybe identified closer to another phase near supercritical conditions (doesn't matter)
        name = f"{free_energy}_dep_g" if phase == 'l' else f"{free_energy}_dep_l"
        return getattr(eos, name)

def saturated_liquid_entropy_compensation(eos, T):
    """
    Return -int(V_sat dPsat / T) along the saturated liquid from the normal
    boiling point to T. Above the normal boiling point, the reference liquid
    follows the saturation pressure, so its entropy changes by
    (Cn_l dT - V_sat dPsat) / T rather than Cn_l dT / T.

    Once per EOS model, the integrand is interpolated by a Chebyshev series in
    temperature between the normal boiling point and the temperature limit of
    the reference liquid (see `get_liquid_reference_state`), which is 
    integrated exactly. The saturation pressure, its derivative (both from 
    the vapor pressure fit of the EOS), and the liquid volume (from the volume 
    roots alone) are evaluated without creating EOS objects.
    
    The reference liquid of the Lee-Kesler EOS follows its reference pressure
    (see `LeeKesler.reference_pressure`) instead of the saturation pressure.

    """
    key = eos.model_hash()
    if key in saturated_liquid_entropy_series:
        Tb, T_limit, series = saturated_liquid_entropy_series[key]
    else:
        lee_kesler = isinstance(eos, LeeKesler)
        Tb = eos.reference_temperature(101325.) if lee_kesler else eos.Tsat(101325.)
        T_limit = _liquid_heat_capacity_Tr_limit * eos.Tc
        if Tb >= T_limit: # The reference liquid is always at 1 atm
            saturated_liquid_entropy_series[key] = Tb, T_limit, None
            return 0.
        Ts = Tb + 0.5 * (T_limit - Tb) * (chebyshev_nodes + 1.)
        dPsat_dTs = np.empty(Ts.size)
        V_ls = np.empty(Ts.size)
        if lee_kesler:
            for i, T_i in enumerate(Ts):
                Psat, dPsat_dTs[i] = eos.reference_pressure(T_i)
                V_ls[i] = eos.to(T_i, Psat).V_l
        else:
            b = eos.b
            delta = eos.delta
            epsilon = eos.epsilon
            for i, T_i in enumerate(Ts):
                dPsat_dTs[i], Psat = eos.dPsat_dT(T_i, also_Psat=True)
                a_alpha = eos.a_alpha_and_derivatives(T_i, full=False)
                V_ls[i] = min(V.real for V in eos.volume_solutions(T_i, Psat, b, delta, epsilon, a_alpha) if V.real > b)
        coefficients = chebfit(chebyshev_nodes, -V_ls * dPsat_dTs / Ts, chebyshev_nodes.size - 1)
        series = chebint(coefficients, lbnd=-1., scl=0.5 * (T_limit - Tb)) # Integral from the normal boiling point
        saturated_liquid_entropy_series[key] = Tb, T_limit, series
    if T <= Tb: return 0.
    return chebval(2. * (T - Tb) / (T_limit - Tb) - 1., series)

def get_liquid_reference_state(eos, T):
    """
    Return the temperature and pressure of the reference liquid at T, which
    is where the liquid enthalpy and entropy are given by the liquid heat 
    capacity model: T and 1 atm or, if higher, the saturation pressure. Above 
    `_liquid_heat_capacity_Tr_limit` times the critical temperature, the 
    reference liquid remains at that temperature. A liquid root always exists 
    at the reference state.
    
    The reference liquid of the Lee-Kesler EOS follows its reference pressure
    (see `LeeKesler.reference_pressure`) instead of the saturation pressure.

    """
    T_limit = _liquid_heat_capacity_Tr_limit * eos.Tc
    if T > T_limit: T = T_limit
    P = eos.reference_pressure(T)[0] if isinstance(eos, LeeKesler) else eos.Psat(T)
    return T, max(101325., P)

#: Minimum stiffness, (dP/drho)_T / RT, of the liquid root. Beyond it (i.e.,
#: approaching its spinodal or the critical point), the liquid departure is
#: extended in temperature with constant heat capacity.
_liquid_extension_stiffness_limit = 0.1

#: Last liquid extension anchor of each pure EOS model (by model hash), shared
#: by property calls at the same pressure
liquid_extension_anchors = {}

def liquid_extension_margin(eos):
    """
    Return the margin of the liquid root of `eos` (or its only root) to the
    limit of the liquid branch: the lesser of its stiffness, (dP/drho)_T / RT,
    above `_liquid_extension_stiffness_limit` (i.e., away from its spinodal)
    and its phase identification parameter above 1 (i.e., liquid-like, also
    above the critical pressure). The liquid root is used where the margin is
    positive. The margin of the Lee-Kesler EOS is given by 
    `LeeKesler.liquid_margin`.

    """
    if isinstance(eos, LeeKesler): return eos.liquid_margin(_liquid_extension_stiffness_limit)
    if hasattr(eos, 'V_l'):
        V = eos.V_l
        dP_dV = eos.dP_dV_l
        PIP = eos.PIP_l
    else:
        V = eos.V_g
        dP_dV = eos.dP_dV_g
        PIP = eos.PIP_g
    return min(-V * V * dP_dV / (R * eos.T) - _liquid_extension_stiffness_limit, PIP - 1.)

def liquid_extension_temperature(eos, margin, margin_at, T_low):
    """
    Return the temperature [K] at the limit of the liquid branch (zero margin)
    along the isobar of `eos`, whose liquid root is beyond the limit
    (`margin` <= 0), given the margin at any temperature, `margin_at(T)`, and
    a lower temperature, `T_low` [K], where the liquid is dense and within the
    limit (e.g., 0.8 times the critical temperature). The limit is solved
    within these bounds by inverse quadratic interpolation, which raises an
    error if the bounds do not bracket the limit or the solution does not
    converge.

    """
    return flx.IQ_interpolation(margin_at, T_low, eos.T, margin_at(T_low), margin, xtol=1e-9, ytol=1e-12)

def liquid_extension_anchor_pure_component(eos, margin):
    """
    Return the EOS object of a pure component at the limit of the liquid
    branch (zero margin) at the pressure of `eos`, whose liquid root is beyond
    the limit (`margin` <= 0). See `liquid_extension_temperature`.

    """
    P = eos.P
    eos_T = eos # Last evaluated EOS object (reused at the limit)
    def margin_at(T):
        nonlocal eos_T
        eos_T = eos.to_TP(T, P)
        return liquid_extension_margin(eos_T)
    T_a = liquid_extension_temperature(eos, margin, margin_at, 0.8 * eos.Tc)
    return eos_T if eos_T.T == T_a else eos.to_TP(T_a, P)

def liquid_extension_anchor_multicomponent(eos, margin):
    r"""
    Return the EOS object of a mixture at the limit of the liquid branch
    (zero margin) at the pressure and composition of `eos`, whose liquid root
    is beyond the limit (`margin` <= 0). See `liquid_extension_temperature`.

    The lower temperature of the search is 0.8 times a temperature at or
    below which the liquid root exists at any pressure. For the Lee-Kesler
    EOS, this is the pseudo-critical temperature. For a cubic EOS,

    .. math::
        P = \frac{RT}{V - b} - \frac{a\alpha}{V^2 + \delta V + \epsilon}

    the liquid root exists down to zero pressure only if

    .. math::
        \frac{a\alpha}{RT} \ge \delta + 2b + 2\sqrt{b^2 + b\delta + \epsilon}

    The molar average of the critical temperatures (`pseudo_Tc`) does not
    meet this criterion when light gases are present. The temperature is
    instead given by the criterion with :math:`a\alpha` at `pseudo_Tc` (or at
    the temperature of `eos`, if lower). It is at or below the temperature
    that meets the criterion exactly because :math:`a\alpha` increases as
    temperature decreases.

    """
    P = eos.P
    zs = eos.zs
    eos_T = eos # Last evaluated EOS object (reused at the limit)
    def margin_at(T):
        nonlocal eos_T
        eos_T = eos.to_TP_zs(T=T, P=P, zs=zs, only_l=True, fugacities=False)
        return liquid_extension_margin(eos_T)
    if isinstance(eos, LeeKesler):
        T_liquid = eos.pseudo_Tc
    else:
        T_near = min(eos.T, eos.pseudo_Tc)
        eos_near = eos if T_near == eos.T else eos.to_TP_zs(T=T_near, P=P, zs=zs, only_l=True, fugacities=False)
        b = eos.b
        delta = eos.delta
        # At zero pressure, RT (V^2 + delta V + epsilon) = a_alpha (V - b)
        # has real roots only if a_alpha / RT is at least:
        a_alpha_over_RT = delta + 2. * b + 2. * sqrt(b * b + b * delta + eos.epsilon)
        T_liquid = min(T_near, eos_near.a_alpha / (R * a_alpha_over_RT))
    T_a = liquid_extension_temperature(eos, margin, margin_at, 0.8 * T_liquid)
    return eos_T if eos_T.T == T_a else eos.to_TP_zs(T=T_a, P=P, zs=zs, only_l=True, fugacities=False)

def liquid_extension_departure(eos, eos_a, name):
    """
    Return the departure ('H', 'S', or 'Cp') of the liquid of `eos` given its
    anchor, `eos_a`: `eos` itself if its liquid root is within the limit of
    the liquid branch, or otherwise the EOS object at the limit, T_a, from which
    the departure is extended in temperature with constant heat capacity
    departure, Cp_a: H = H_a + Cp_a * (T - T_a) and S = S_a + Cp_a * ln(T / T_a).
    Enthalpy, entropy, and heat capacity remain consistent (dH = T dS = Cn dT)
    and continuous, the heat capacity remains positive, and no phase
    equilibrium is solved.

    """
    root = 'l' if hasattr(eos_a, 'V_l') else 'g'
    departure = getattr(eos_a, name + '_dep_' + root)
    if eos_a is eos or name == 'Cp': return departure
    Cp_a = getattr(eos_a, 'Cp_dep_' + root)
    if name == 'H':
        return departure + Cp_a * (eos.T - eos_a.T)
    else:
        return departure + Cp_a * log(eos.T / eos_a.T)

def get_liquid_reference_departure(eos, T, P, free_energy, Cn_l=None, Cn_g=None):
    """
    Return the departure (H or S) of the pure liquid at T and P excluding its
    pressure correction (i.e., the departure minus the excess energy), which is
    evaluated at the reference liquid state where a liquid root always exists
    (see `get_liquid_reference_state`).
    
    Above the temperature of the reference liquid, the liquid follows the 
    ideal gas heat capacity (plus the departure) instead of the liquid heat 
    capacity model, so the difference between their integrals is included.
    Without the heat capacity models, the departure of the reference liquid
    alone is returned.

    """
    if eos.Tc is None: return 0. # Ideal gas
    T_star, P_star = get_liquid_reference_state(eos, T)
    departure = get_excess_energy(eos, T_star, P_star, free_energy, 'l')
    follows_ideal_gas = T > T_star and Cn_l and Cn_g
    if free_energy == 'S':
        # Ideal gas entropy and saturated liquid entropy compensation
        departure += R * log(P / P_star) - saturated_liquid_entropy_compensation(eos, T_star)
        if follows_ideal_gas:
            departure += Cn_l.T_dependent_property_integral_over_T(T_star, T) - Cn_g.T_dependent_property_integral_over_T(T_star, T)
    elif follows_ideal_gas:
        departure += Cn_l.T_dependent_property_integral(T_star, T) - Cn_g.T_dependent_property_integral(T_star, T)
    return departure

def get_liquid_pressure_correction(eos, T, P, free_energy, Cn_l, Cn_g):
    """
    Return the change in liquid energy (H or S) from the reference liquid to P
    (see `get_liquid_reference_departure`). The change follows the liquid 
    departure, which is extended in temperature beyond the limit of the 
    liquid branch (see `liquid_extension_departure`), so that it is 
    consistent across isobaric and isothermal paths (dH = T dS + V dP).

    """
    if eos.Tc is None: return 0. # Ideal gas
    eos_P = eos.to(T, P)
    margin = liquid_extension_margin(eos_P)
    if margin > 0:
        eos_a = eos_P
    else:
        key = eos.model_hash()
        if key in liquid_extension_anchors and liquid_extension_anchors[key].P == P:
            eos_a = liquid_extension_anchors[key]
        else:
            liquid_extension_anchors[key] = eos_a = liquid_extension_anchor_pure_component(eos_P, margin)
    return (
        liquid_extension_departure(eos_P, eos_a, free_energy)
        - get_liquid_reference_departure(eos, T, P, free_energy, Cn_l, Cn_g)
    )

@functor(var='H')
def Enthalpy(T, P, Cn, T_ref, H_ref):
    return H_ref + Cn.T_dependent_property_integral(T_ref, T)

@functor(var='S')
def Entropy(T, P, Cn, T_ref, S0):
    return S0 + Cn.T_dependent_property_integral_over_T(T_ref, T)

@functor(var='S')
def EntropyGas(T, P, Cn, T_ref, P_ref, S0):
    return S0 + Cn.T_dependent_property_integral_over_T(T_ref, T) - R*log(P/P_ref)

@functor(var='H.l')
def Liquid_Enthalpy_Ref_Liquid(T, P, Cn_l, T_ref, H_ref):
    """Enthapy (kJ/kmol) disregarding pressure and assuming the specified phase."""
    return H_ref + Cn_l.T_dependent_property_integral(T_ref, T)

@functor(var='H.l')
def Liquid_Enthalpy_Ref_Gas(T, P, Cn_l, H_int_Tb_to_T_ref_g, Hvap_Tb, Tb, H_ref):
    return H_ref - H_int_Tb_to_T_ref_g - Hvap_Tb + Cn_l.T_dependent_property_integral(Tb, T)
    
@functor(var='H.l')
def Liquid_Enthalpy_Ref_Solid(T, Cn_l, H_int_T_ref_to_Tm_s, Hfus, Tm, H_ref):
    return H_ref + H_int_T_ref_to_Tm_s + Hfus + Cn_l.T_dependent_property_integral(Tm, T)
    
@functor(var='H.s')
def Solid_Enthalpy_Ref_Solid(T, P, Cn_s, T_ref, H_ref):
    return H_ref + Cn_s.T_dependent_property_integral(T_ref, T)

@functor(var='H.s')
def Solid_Enthalpy_Ref_Liquid(T, P, Cn_s, H_int_Tm_to_T_ref_l, Hfus, Tm, H_ref):
    return H_ref - H_int_Tm_to_T_ref_l - Hfus + Cn_s.T_dependent_property_integral(Tm, T)

@functor(var='H.s')
def Solid_Enthalpy_Ref_Gas(T, P, Cn_s, H_int_Tb_to_T_ref_g, Hvap_Tb,
                           H_int_Tm_to_Tb_l, Hfus, Tm, H_ref):
    return H_ref - H_int_Tb_to_T_ref_g - Hvap_Tb - H_int_Tm_to_Tb_l - Hfus + Cn_s.T_dependent_property_integral(Tm, T)
    
@functor(var='H.g')
def Gas_Enthalpy_Ref_Gas(T, P, Cn_g, T_ref, H_ref):
    return H_ref + Cn_g.T_dependent_property_integral(T_ref, T)

@functor(var='H.g')
def Gas_Enthalpy_Ref_Liquid(T, P, Cn_g, H_int_T_ref_to_Tb_l, Hvap_Tb, 
                            Tb, H_ref):
    return H_ref + H_int_T_ref_to_Tb_l + Hvap_Tb + Cn_g.T_dependent_property_integral(Tb, T)

@functor(var='H.g')
def Gas_Enthalpy_Ref_Solid(T, P, Cn_g, H_int_T_ref_to_Tm_s, Hfus,
                           H_int_Tm_to_Tb_l, Hvap_Tb, Tb, H_ref):
    return H_ref + H_int_T_ref_to_Tm_s + Hfus + H_int_Tm_to_Tb_l + Hvap_Tb + Cn_g.T_dependent_property_integral(Tb, T)


EnthalpyRefLiquid = PhaseTPFunctorBuilder('H',
                                        Solid_Enthalpy_Ref_Liquid.functor,
                                        Liquid_Enthalpy_Ref_Liquid.functor,
                                        Gas_Enthalpy_Ref_Liquid.functor)

EnthalpyRefSolid = PhaseTPFunctorBuilder('H',
                                       Solid_Enthalpy_Ref_Solid.functor,
                                       Liquid_Enthalpy_Ref_Solid.functor,
                                       Gas_Enthalpy_Ref_Solid.functor)

EnthalpyRefGas = PhaseTPFunctorBuilder('H',
                                     Solid_Enthalpy_Ref_Gas.functor,
                                     Liquid_Enthalpy_Ref_Gas.functor,
                                     Gas_Enthalpy_Ref_Gas.functor)

@functor(var='S.l')
def Liquid_Entropy_Ref_Liquid(T, P, Cn_l, T_ref, S0):
    """Enthapy (kJ/kmol) disregarding pressure and assuming the specified phase."""
    return S0 + Cn_l.T_dependent_property_integral_over_T(T_ref, T)

@functor(var='S.l')
def Liquid_Entropy_Ref_Gas(T, P, Cn_l, S_int_Tb_to_T_ref_g, Svap_Tb, Tb, S0):
    return S0 - S_int_Tb_to_T_ref_g - Svap_Tb + Cn_l.T_dependent_property_integral_over_T(Tb, T)
    
@functor(var='S.l')
def Liquid_Entropy_Ref_Solid(T, P, Cn_l, S_int_T_ref_to_Tm_s, Sfus, Tm, S0):
    return S0 + S_int_T_ref_to_Tm_s + Sfus + Cn_l.T_dependent_property_integral_over_T(Tm, T)
    
@functor(var='S.s')
def Solid_Entropy_Ref_Solid(T, P, Cn_s, T_ref, S0):
    return S0 + Cn_s.T_dependent_property_integral_over_T(T_ref, T)

@functor(var='S.s')
def Solid_Entropy_Ref_Liquid(T, P, Cn_s, S_int_Tm_to_T_ref_l, Sfus, Tm, S0):
    return S0 - S_int_Tm_to_T_ref_l - Sfus + Cn_s.T_dependent_property_integral_over_T(Tm, T)

@functor(var='S.s')
def Solid_Entropy_Ref_Gas(T, P, Cn_s, S_int_Tb_to_T_ref_g, Svap_Tb, 
                          S_int_Tm_to_Tb_l, Sfus, Tm, S0):
    return S0 - S_int_Tb_to_T_ref_g - Svap_Tb - S_int_Tm_to_Tb_l - Sfus + Cn_s.T_dependent_property_integral_over_T(Tm, T)
    
@functor(var='S.g')
def Gas_Entropy_Ref_Gas(T, P, Cn_g, T_ref, P_ref, S0):
    return S0 + Cn_g.T_dependent_property_integral_over_T(T_ref, T) - R*log(P/P_ref)

@functor(var='S.g')
def Gas_Entropy_Ref_Liquid(T, P, Cn_g, S_int_T_ref_to_Tb_l, Svap_Tb,
                           Tb, P_ref, S0):
    return S0 + S_int_T_ref_to_Tb_l + Svap_Tb + Cn_g.T_dependent_property_integral_over_T(Tb, T) - R*log(P/P_ref)

@functor(var='S.g')
def Gas_Entropy_Ref_Solid(T, P, Cn_g, S_int_T_ref_to_Tm_s, Sfus,
                          S_int_Tm_to_Tb_l, Svap_Tb, Tb, P_ref, S0):
    return S0 + S_int_T_ref_to_Tm_s + Sfus + S_int_Tm_to_Tb_l + Svap_Tb + Cn_g.T_dependent_property_integral_over_T(Tb, T) - R*log(P/P_ref)


EntropyRefLiquid = PhaseTPFunctorBuilder('S',
                                        Solid_Entropy_Ref_Liquid.functor,
                                        Liquid_Entropy_Ref_Liquid.functor,
                                        Gas_Entropy_Ref_Liquid.functor)

EntropyRefSolid = PhaseTPFunctorBuilder('S',
                                       Solid_Entropy_Ref_Solid.functor,
                                       Liquid_Entropy_Ref_Solid.functor,
                                       Gas_Entropy_Ref_Solid.functor)

EntropyRefGas = PhaseTPFunctorBuilder('S',
                                     Solid_Entropy_Ref_Gas.functor,
                                     Liquid_Entropy_Ref_Gas.functor,
                                     Gas_Entropy_Ref_Gas.functor)

@functor(var='H.l')
def Excess_Liquid_Enthalpy_Ref_Liquid(T, P, ref=False):
    return 0

@functor(var='H.l')
def Excess_Liquid_Enthalpy_Ref_Gas(T, P, eos, H_correction_ref, Cn_l, Cn_g, ref=False):
    # Liquid enthalpy correction for pressure relative to the reference liquid,
    # which is zero at the reference temperature and pressure
    if ref: return get_liquid_reference_departure(eos, T, P, 'H', Cn_l, Cn_g) + H_correction_ref
    return get_liquid_pressure_correction(eos, T, P, 'H', Cn_l, Cn_g) - H_correction_ref

@functor(var='H.l')
def Excess_Liquid_Enthalpy_Ref_Solid(T, P, ref=False):
    return 0
    
@functor(var='H.s')
def Excess_Solid_Enthalpy_Ref_Solid(T, P, ref=False):
    return 0

@functor(var='H.s')
def Excess_Solid_Enthalpy_Ref_Liquid(T, P, ref=False):
    return 0

@functor(var='H.s')
def Excess_Solid_Enthalpy_Ref_Gas(T, P, ref=False):
    return 0
    
@functor(var='H.g')
def Excess_Gas_Enthalpy_Ref_Gas(T, P, eos, H_dep_ref_g, ref=False):
    if ref: return H_dep_ref_g
    H_dep_g = get_excess_energy(eos, T, P, 'H', 'g')
    return H_dep_g - H_dep_ref_g

@functor(var='H.g')
def Excess_Gas_Enthalpy_Ref_Liquid(T, P, eos, H_dep_Tb_Pb_g, ref=False):
    if ref: return H_dep_Tb_Pb_g
    H_dep_g = get_excess_energy(eos, T, P, 'H', 'g')
    return H_dep_g - H_dep_Tb_Pb_g

@functor(var='H.g')
def Excess_Gas_Enthalpy_Ref_Solid(T, ref=False):
    return 0

# The liquid departure is referenced to the liquid at 1 atm regardless of the reference phase
ExcessEnthalpyRefLiquid = PhaseTPFunctorBuilder('H_excess',
                                               Excess_Solid_Enthalpy_Ref_Liquid.functor,
                                               Excess_Liquid_Enthalpy_Ref_Gas.functor,
                                               Excess_Gas_Enthalpy_Ref_Liquid.functor)

ExcessEnthalpyRefSolid = PhaseTPFunctorBuilder('H_excess',
                                                Excess_Solid_Enthalpy_Ref_Solid.functor,
                                                Excess_Liquid_Enthalpy_Ref_Solid.functor,
                                                Excess_Gas_Enthalpy_Ref_Solid.functor)

ExcessEnthalpyRefGas = PhaseTPFunctorBuilder('H_excess',
                                            Excess_Solid_Enthalpy_Ref_Gas.functor,
                                            Excess_Liquid_Enthalpy_Ref_Gas.functor,
                                            Excess_Gas_Enthalpy_Ref_Gas.functor)

@functor(var='S.l')
def Excess_Liquid_Entropy_Ref_Liquid(T, P, ref=False):
    return 0

@functor(var='S.l')
def Excess_Liquid_Entropy_Ref_Gas(T, P, eos, S_correction_ref, Cn_l, Cn_g, ref=False):
    # Liquid entropy correction for pressure relative to the reference liquid,
    # which is zero at the reference temperature and pressure
    if ref: return get_liquid_reference_departure(eos, T, P, 'S', Cn_l, Cn_g) + S_correction_ref
    return get_liquid_pressure_correction(eos, T, P, 'S', Cn_l, Cn_g) - S_correction_ref

@functor(var='S.l')
def Excess_Liquid_Entropy_Ref_Solid(T, P, ref=False):
    return 0
    
@functor(var='S.s')
def Excess_Solid_Entropy_Ref_Solid(T, P, ref=False):
    return 0

@functor(var='S.s')
def Excess_Solid_Entropy_Ref_Liquid(T, P, ref=False):
    return 0

@functor(var='S.s')
def Excess_Solid_Entropy_Ref_Gas(T, P, ref=False):
    return 0
    
@functor(var='S.g')
def Excess_Gas_Entropy_Ref_Gas(T, P, eos, S_dep_ref_g, ref=False):
    if ref: return S_dep_ref_g
    S_dep_g = get_excess_energy(eos, T, P, 'S', 'g')
    return S_dep_g - S_dep_ref_g

@functor(var='S.g')
def Excess_Gas_Entropy_Ref_Liquid(T, P, eos,  S_dep_Tb_Pb_g, ref=False):
    if ref: return S_dep_Tb_Pb_g
    S_dep_g = get_excess_energy(eos, T, P, 'S', 'g')
    return S_dep_g - S_dep_Tb_Pb_g

@functor(var='S.g')
def Excess_Gas_Entropy_Ref_Solid(T, P, ref=False):
    return 0

# The liquid departure is referenced to the liquid at 1 atm regardless of the reference phase
ExcessEntropyRefLiquid = PhaseTPFunctorBuilder('S_excess',
                                              Excess_Solid_Entropy_Ref_Liquid.functor,
                                              Excess_Liquid_Entropy_Ref_Gas.functor,
                                              Excess_Gas_Entropy_Ref_Liquid.functor)

ExcessEntropyRefSolid = PhaseTPFunctorBuilder('S_excess',
                                             Excess_Solid_Entropy_Ref_Solid.functor,
                                             Excess_Liquid_Entropy_Ref_Solid.functor,
                                             Excess_Gas_Entropy_Ref_Solid.functor)

ExcessEntropyRefGas = PhaseTPFunctorBuilder('S_excess',
                                           Excess_Solid_Entropy_Ref_Gas.functor,
                                           Excess_Liquid_Entropy_Ref_Gas.functor,
                                           Excess_Gas_Entropy_Ref_Gas.functor)