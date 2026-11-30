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
from math import log
from numpy.polynomial.legendre import leggauss

gauss_points, gauss_weights = leggauss(16)
    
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

    """
    Tb = eos.Tsat(101325.)
    if T <= Tb: return 0.
    Ts = 0.5 * (T - Tb) * gauss_points + 0.5 * (T + Tb)
    f = [eos.to(Ti, eos.Psat(Ti)).V_l * eos.dPsat_dT(Ti) / Ti for Ti in Ts]
    return -0.5 * (T - Tb) * (gauss_weights * f).sum()

def get_liquid_reference_state(eos, T):
    """
    Return the temperature and pressure of the reference liquid at T: 1 atm or,
    if higher, the saturation pressure (the critical point at supercritical
    temperatures). A liquid root always exists at the reference state.

    """
    if T < eos.Tc:
        return T, max(101325., eos.Psat(T))
    else:
        return eos.Tc, eos.Pc

def get_liquid_reference_volume(eos, T):
    T_iso, P_star = get_liquid_reference_state(eos, T)
    return eos.to(T_iso, P_star).V_l

def get_liquid_extension_volume(eos, T):
    """
    Return the volume (and its temperature derivative) that extends the liquid
    Gibbs energy linearly below the reference pressure. It is the reference
    liquid volume up to 0.9 Tc and blends smoothly (cubic Hermite) to the
    critical volume with zero slope at Tc, so that the extension remains bounded
    and continuous across the critical temperature.

    """
    Tc = eos.Tc
    if T >= Tc: return eos.Vc, 0.
    T_cap = 0.9 * Tc
    dT = 1e-3
    if T <= T_cap:
        V = get_liquid_reference_volume(eos, T)
        dV_dT = (get_liquid_reference_volume(eos, T + dT) - get_liquid_reference_volume(eos, T - dT)) / (2 * dT)
        return V, dV_dT
    V0 = get_liquid_reference_volume(eos, T_cap)
    dV0_dT = (get_liquid_reference_volume(eos, T_cap + dT) - get_liquid_reference_volume(eos, T_cap - dT)) / (2 * dT)
    h = Tc - T_cap
    t = (T - T_cap) / h
    t2 = t * t
    t3 = t2 * t
    V = (2 * t3 - 3 * t2 + 1) * V0 + (t3 - 2 * t2 + t) * h * dV0_dT + (3 * t2 - 2 * t3) * eos.Vc
    dV_dT = ((6 * t2 - 6 * t) * V0 + (3 * t2 - 4 * t + 1) * h * dV0_dT + (6 * t - 6 * t2) * eos.Vc) / h
    return V, dV_dT

def get_liquid_pressure_correction(eos, T, P, free_energy):
    """
    Return the change in liquid energy (H or S) from the reference liquid to P,
    plus the saturated liquid entropy compensation. Above the reference
    pressure, the change follows the EOS isotherm. Below the reference pressure
    (a hypothetical liquid), the Gibbs energy is extended linearly in pressure
    with the reference liquid volume. Both are consistent across isobaric and
    isothermal paths (dH = T dS + V dP).

    """
    if eos.Tc is None: return 0. # Ideal gas
    T_iso, P_star = get_liquid_reference_state(eos, T)
    if P >= P_star:
        correction = (
            get_excess_energy(eos, T_iso, P, free_energy, 'l')
            - get_excess_energy(eos, T_iso, P_star, free_energy, 'l')
        )
        if free_energy == 'S': correction -= R * log(P / P_star) # Ideal gas entropy
    else: # G = G_ref(T) + V_x(T) * (P - P_star(T))
        V_x, dV_x_dT = get_liquid_extension_volume(eos, T)
        if T_iso == T and P_star > 101325.:
            dP_star_dT = eos.dPsat_dT(T)
            V_ref = eos.to(T, P_star).V_l
        else:
            dP_star_dT = V_ref = 0.
        S_correction = -dV_x_dT * (P - P_star) + (V_x - V_ref) * dP_star_dT
        if free_energy == 'H':
            correction = V_x * (P - P_star) + T * S_correction
        else:
            correction = S_correction
    if free_energy == 'S': correction += saturated_liquid_entropy_compensation(eos, T_iso)
    return correction

def get_liquid_reference_departure(eos, T, P, free_energy):
    """
    Return the departure (H or S) of the pure liquid at T and P excluding its
    pressure correction (i.e., the departure minus the excess energy), which is
    evaluated at the reference liquid state where a liquid root always exists.

    """
    if eos.Tc is None: return 0. # Ideal gas
    T_iso, P_star = get_liquid_reference_state(eos, T)
    departure = get_excess_energy(eos, T_iso, P_star, free_energy, 'l')
    if free_energy == 'S':
        departure += R * log(P / P_star) - saturated_liquid_entropy_compensation(eos, T_iso)
    return departure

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
def Excess_Liquid_Enthalpy_Ref_Gas(T, P, eos, H_correction_ref, ref=False):
    # Liquid enthalpy correction for pressure relative to the reference liquid,
    # which is zero at the reference temperature and pressure
    if ref: return get_liquid_reference_departure(eos, T, P, 'H') + H_correction_ref
    return get_liquid_pressure_correction(eos, T, P, 'H') - H_correction_ref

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
def Excess_Liquid_Entropy_Ref_Gas(T, P, eos, S_correction_ref, ref=False):
    # Liquid entropy correction for pressure relative to the reference liquid,
    # which is zero at the reference temperature and pressure
    if ref: return get_liquid_reference_departure(eos, T, P, 'S') + S_correction_ref
    return get_liquid_pressure_correction(eos, T, P, 'S') - S_correction_ref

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