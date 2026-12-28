# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020, Yoel Cortes-Pena <yoelcortes@gmail.com>
#
# This module is under the UIUC open-source license. See
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
Thermodynamic consistency of enthalpy and entropy across isobaric and
isothermal paths (dH = T dS + V dP), state-to-state cycles, and energy
balance round trips. Departures are given by cubic equations of state and by
the Lee-Kesler equation of state.
"""
import numpy as np
import flexsolve as flx
import thermosteam as tmo
from thermosteam.constants import R
from thermosteam.lee_kesler import LeeKesler
from numpy.testing import assert_allclose

# %% Utilities

gauss_points, gauss_weights = np.polynomial.legendre.leggauss(20)

def integral(f, a, b, kinks=()):
    """
    Return the integral of f from a to b by Gauss-Legendre quadrature on each 
    smooth segment between the kinks of f (points where its derivative jumps).
    
    """
    lower, upper = sorted([a, b])
    inner = sorted([i for i in kinks if lower < i < upper], reverse=a > b)
    bounds = [a, *inner, b]
    total = 0.
    for start, end in zip(bounds[:-1], bounds[1:]):
        half_width = 0.5 * (end - start)
        midpoint = 0.5 * (end + start)
        total += half_width * sum([w * f(midpoint + half_width * x) for x, w in zip(gauss_points, gauss_weights)])
    return total

def integral_T_dS(S, T1, T2, kinks=()):
    """Return reversible heat, int(T dS) = [T S] - int(S dT), along an isobar from T1 to T2."""
    return T2 * S(T2) - T1 * S(T1) - integral(S, T1, T2, kinks)

def liquid_reference_kinks(chemicals):
    """
    Return temperatures where liquid energies have kinks because the
    reference liquid switches: the normal boiling point (where the reference
    pressure starts following the saturation pressure) and the temperature
    limit of the liquid heat capacity model (above which the liquid follows 
    the ideal gas heat capacity plus the departure).

    """
    kinks = []
    for chemical in chemicals:
        eos = chemical.energy_eos
        Tb = eos.reference_temperature(101325.) if isinstance(eos, LeeKesler) else eos.Tsat(101325.)
        kinks.extend([Tb, tmo.free_energy._liquid_heat_capacity_Tr_limit * eos.Tc])
    return kinks

def pure_liquid_kinks(chemical, P):
    """
    Return temperatures where the energies of a pure liquid at P have kinks:
    where the reference liquid switches and where the liquid extension starts
    (the heat capacity departure becomes constant).

    """
    kinks = liquid_reference_kinks([chemical])
    eos = chemical.energy_eos
    eos = eos.to(2. * eos.Tc, P)
    margin = tmo.free_energy.liquid_extension_margin(eos)
    if margin <= 0: kinks.append(tmo.free_energy.liquid_extension_anchor_pure_component(eos, margin).T)
    return kinks

def assert_cycle(H, S, V, T1, T2, P1, P2, rtol, kinks):
    """
    Check each leg and the overall energy balance of the cycle
    a (T1, P1) -> b (T2, P1) -> c (T2, P2) -> d (T1, P2) -> a (T1, P1),
    where a -> b and c -> d are isobaric and b -> c and d -> a are isothermal.

    """
    # Isobaric legs: dH = T dS
    Q_ab = integral_T_dS(lambda T: S(T, P1), T1, T2, kinks(P1))
    Q_cd = integral_T_dS(lambda T: S(T, P2), T2, T1, kinks(P2))
    dH_ab = H(T2, P1) - H(T1, P1)
    dH_cd = H(T1, P2) - H(T2, P2)
    assert_allclose(dH_ab, Q_ab, rtol=rtol)
    assert_allclose(dH_cd, Q_cd, rtol=rtol)
    # Isothermal legs: dG = V dP
    W_bc = integral(lambda P: V(T2, P), P1, P2)
    W_da = integral(lambda P: V(T1, P), P2, P1)
    Q_bc = T2 * (S(T2, P2) - S(T2, P1))
    Q_da = T1 * (S(T1, P1) - S(T1, P2))
    dH_bc = H(T2, P2) - H(T2, P1)
    dH_da = H(T1, P1) - H(T1, P2)
    scale = abs(dH_ab)
    assert_allclose(dH_bc - Q_bc, W_bc, atol=rtol * scale)
    assert_allclose(dH_da - Q_da, W_da, atol=rtol * scale)
    # Cycle energy balance: net reversible heat + net flow work = 0 (H not used)
    assert_allclose(Q_ab + Q_bc + Q_cd + Q_da + W_bc + W_da, 0, atol=rtol * scale)

# %% Pure chemicals

def pure_chemical(ID, lee_kesler):
    chemical = tmo.Chemical(ID)
    if lee_kesler: chemical.reset_free_energies(LeeKesler([chemical.Tc], [chemical.Pc], [chemical.omega]))
    return chemical

def pure_liquid(ID, lee_kesler):
    chemical = pure_chemical(ID, lee_kesler)
    eos = chemical.energy_eos
    H = lambda T, P: chemical.H('l', T) + chemical.H_excess('l', T, P)
    S = lambda T, P: chemical.S('l', T) + chemical.S_excess('l', T, P)
    V = lambda T, P: eos.to(T, P).V_l # Pressure corrections are from the EOS
    return chemical, H, S, V

def test_pure_liquid_cycles():
    # Compressed liquids (P > Psat) below the critical temperature
    for lee_kesler in (False, True):
        for ID, T1, T2, P1, P2 in [
                ('Pentane', 320., 360., 10e5, 50e5),
                ('Water', 350., 450., 20e5, 100e5),
                ('Ethanol', 320., 400., 10e5, 50e5),
                ('Propane', 260., 300., 15e5, 60e5), # Gas reference phase
            ]:
            chemical, H, S, V = pure_liquid(ID, lee_kesler)
            assert P1 > chemical.Psat(T2)
            kinks = lambda P: pure_liquid_kinks(chemical, P)
            assert_cycle(H, S, V, T1, T2, P1, P2, rtol=1e-4, kinks=kinks)

def test_pure_liquid_isobars():
    # Isobars through every regime of the liquid reference: below and across
    # the normal boiling point, across the saturation temperature at P
    # (hypothetical liquid below its vapor pressure), across the critical
    # temperature, and below 1 atm
    for lee_kesler in (False, True):
        for ID, T1, T2, P in [
                ('Water', 300., 370., 101325.),
                ('Water', 300., 500., 101325.),
                ('Water', 380., 480., 5e5),
                ('Water', 300., 400., 0.5e5),
                ('Pentane', 280., 420., 10e5),
                ('Pentane', 440., 520., 50e5),
                ('Propane', 250., 400., 30e5),
                ('Ethanol', 300., 480., 20e5),
            ]:
            chemical, H, S, V = pure_liquid(ID, lee_kesler)
            dH = H(T2, P) - H(T1, P)
            Q = integral_T_dS(lambda T: S(T, P), T1, T2, pure_liquid_kinks(chemical, P))
            assert_allclose(dH, Q, rtol=1e-4, err_msg=f'{ID} {T1}-{T2} K {P} Pa')

def test_pure_liquid_continuity():
    # No jumps in enthalpy or entropy where the liquid reference switches (at
    # the normal boiling point and at the temperature limit of the liquid heat
    # capacity model), at the critical temperature (below and above the
    # critical pressure), and at the reference pressure along an isotherm
    eps = 1e-6
    for lee_kesler in (False, True):
        for ID in ('Pentane', 'Water', 'Propane'):
            chemical, H, S, V = pure_liquid(ID, lee_kesler)
            eos = chemical.energy_eos
            Tb, T_limit = liquid_reference_kinks([chemical])
            for T, P in [(Tb, 50e5), (Tb, 101325.), (Tb, 0.5e5),
                         (T_limit, 0.7 * eos.Pc), (T_limit, 1.5 * eos.Pc),
                         (eos.Tc, 0.7 * eos.Pc), (eos.Tc, 1.5 * eos.Pc)]:
                assert_allclose(H(T + eps, P), H(T - eps, P), atol=1e-2, err_msg=f'{ID} T={T} P={P}')
                assert_allclose(S(T + eps, P), S(T - eps, P), atol=1e-4, err_msg=f'{ID} T={T} P={P}')
            for T in (0.7 * eos.Tc, 0.85 * eos.Tc):
                P = tmo.free_energy.get_liquid_reference_state(eos, T)[1]
                assert_allclose(H(T, P * (1 + eps)), H(T, P * (1 - eps)), atol=1e-3, err_msg=f'{ID} T={T}')
                assert_allclose(S(T, P * (1 + eps)), S(T, P * (1 - eps)), atol=1e-5, err_msg=f'{ID} T={T}')

def test_pure_liquid_heat_capacity_near_critical_temperature():
    # The heat capacity of the saturated liquid diverges at the critical
    # point, but liquid heat capacity models do not. Above 0.9 times the
    # critical temperature, the liquid follows the ideal gas heat capacity
    # plus the departure instead, so the heat capacity remains positive at all
    # pressures and is that of the EOS
    dT = 1e-3
    for lee_kesler in (False, True):
        for ID in ('Pentane', 'Water', 'Ethanol', 'LacticAcid', 'CO2'):
            chemical, H, S, V = pure_liquid(ID, lee_kesler)
            eos = chemical.energy_eos
            Tc = eos.Tc
            for Pr in (0.5, 1.5, 5., 30.):
                P = Pr * eos.Pc
                for Tr in (0.85, 0.899, 0.901, 0.95, 0.97, 0.99, 0.999, 1.001, 1.05, 1.2):
                    T = Tr * Tc
                    Cn = (H(T + dT, P) - H(T - dT, P)) / (2. * dT)
                    msg = f"{ID} {'Lee-Kesler ' if lee_kesler else ''}Tr={Tr} Pr={Pr}"
                    assert Cn > 0, msg
                    assert_allclose(T * (S(T + dT, P) - S(T - dT, P)) / (2. * dT), Cn, rtol=1e-5, err_msg=msg)
                    eos_P = eos.to(T, P)
                    if Tr > 0.9 and tmo.free_energy.liquid_extension_margin(eos_P) > 0:
                        assert_allclose(Cn, chemical.Cn('g', T) + eos_P.Cp_dep_l, rtol=1e-5, err_msg=msg)

def test_pure_reference_state():
    for ID, lee_kesler in [(ID, lee_kesler) for lee_kesler in (False, True) 
                           for ID in ('Pentane', 'Water', 'Ethanol', 'Propane', 'Methane', 'Nitrogen')]:
        chemical = pure_chemical(ID, lee_kesler)
        phase = chemical.phase_ref
        T_ref = chemical.T_ref
        P_ref = chemical.P_ref
        assert (T_ref, P_ref) == (298.15, 101325.)
        H = chemical.H(phase, T_ref, P_ref) + chemical.H_excess(phase, T_ref, P_ref)
        S = chemical.S(phase, T_ref, P_ref) + chemical.S_excess(phase, T_ref, P_ref)
        assert_allclose(H, chemical.H_ref, atol=1e-9)
        assert_allclose(S, chemical.S0, atol=1e-12)
        # The liquid is anchored at the reference state, or for a gas reference
        # phase, by condensation at the normal boiling point
        if phase == 'l':
            assert chemical.H_excess('l', T_ref, P_ref) == 0
            assert chemical.S_excess('l', T_ref, P_ref) == 0
        else:
            Tb = chemical.Tb
            Hvap = chemical.Hvap(Tb)
            dH = (chemical.H('g', Tb, P_ref) + chemical.H_excess('g', Tb, P_ref)
                  - chemical.H('l', Tb, P_ref) - chemical.H_excess('l', Tb, P_ref))
            dS = (chemical.S('g', Tb, P_ref) + chemical.S_excess('g', Tb, P_ref)
                  - chemical.S('l', Tb, P_ref) - chemical.S_excess('l', Tb, P_ref))
            assert_allclose(dH, Hvap, atol=1e-6)
            assert_allclose(dS, Hvap / Tb, atol=1e-9)

# %% Mixtures

def PR_thermo(IDs, energy, ideal_gas_reference=False):
    chemicals = tmo.Chemicals(IDs, cache=True)
    mixture = tmo.PR78Mixture.from_chemicals(chemicals, energy=energy, ideal_gas_reference=ideal_gas_reference)
    return tmo.Thermo(chemicals, mixture, pkg='PR')

def mixture_phase(thermo, phase, mol):
    mixture = thermo.mixture
    H = lambda T, P: mixture.H(phase, mol, T, P)
    S = lambda T, P: mixture.S(phase, mol, T, P)
    def V(T, P): # Pressure corrections are from the EOS for departure energies
        eos, index, eos_index, eos_mol = mixture.eos_args(phase, mol, T, P, energy=True)
        return getattr(eos, 'V_' + phase) * eos_mol
    return mixture, H, S, V

def test_EOS_mixture_cycles():
    for energy in (None, 'Lee-Kesler'):
        thermo = PR_thermo(['Propane', 'Butane', 'Pentane'], energy)
        mol = np.array([0.3, 0.4, 0.3])
        for phase, T1, T2, P1, P2 in [
                ('l', 280., 320., 30e5, 80e5),
                ('l', 330., 350., 20e5, 30e5), # Propane above its saturation temperature
                ('g', 400., 450., 5e5, 15e5),
            ]:
            mixture, H, S, V = mixture_phase(thermo, phase, mol)
            for T in (T1, T2): # The mixture itself has a root in this phase
                for P in (P1, P2): 
                    eos, index, eos_index, eos_mol = mixture.eos_args(phase, mol, T, P, energy=True)
                    assert hasattr(eos, f'Z_{phase}')
                    if phase == 'l': assert tmo.free_energy.liquid_extension_margin(eos) > 0
            kinks = lambda P: liquid_reference_kinks(thermo.chemicals)
            assert_cycle(H, S, V, T1, T2, P1, P2, rtol=1e-4, kinks=kinks)

def assert_heat_capacity(mixture, phase, mol, T, P):
    """Check that the heat capacity is the temperature derivative of enthalpy."""
    dT = 1e-3
    dH_dT = (mixture.H(phase, mol, T + dT, P) - mixture.H(phase, mol, T - dT, P)) / (2 * dT)
    assert_allclose(mixture.Cn(phase, mol, T, P), dH_dT, rtol=1e-6, err_msg=f'{phase} {T} K {P} Pa')

def test_mixture_heat_capacity_and_energy_balance():
    # Heat capacity is the temperature derivative of enthalpy, and solving
    # temperature from enthalpy returns the original state
    EOS_states = [('l', 300., 30e5), ('l', 340., 20e5), ('g', 420., 10e5)]
    for thermo, mol, states in [
            (PR_thermo(['Propane', 'Butane', 'Pentane'], None), [0.3, 0.4, 0.3], EOS_states),
            (PR_thermo(['Propane', 'Butane', 'Pentane'], 'Lee-Kesler'), [0.3, 0.4, 0.3], EOS_states),
            (tmo.Thermo(['Ethanol', 'Water'], pkg='Dortmund-UNIFAC', cache=True), [0.4, 0.6],
             [('l', 330., 101325.)]),
        ]:
        mixture = thermo.mixture
        mol = np.array(mol)
        for phase, T, P in states:
            assert_heat_capacity(mixture, phase, mol, T, P)
            H = mixture.H(phase, mol, T, P)
            assert_allclose(mixture.solve_T_at_HP(phase, mol, H, T - 20, P), T, rtol=1e-6)

def test_EOS_mixture_ideal_gas_reference():
    # With the ideal gas as the reference of liquids, the liquid and the gas 
    # share the ideal gas enthalpy, entropy, and heat capacity, so they differ 
    # by their departures alone
    IDs = ['Propane', 'Butane', 'Pentane']
    mol = np.array([0.3, 0.4, 0.3])
    T, P = 320., 10e5 # Subcooled liquid with a (metastable) gas root
    for energy in (None, 'Lee-Kesler'):
        thermo = PR_thermo(IDs, energy, ideal_gas_reference=True)
        mixture = thermo.mixture
        eos_l, *_ = mixture.eos_args('l', mol, T, P, energy=True)
        eos_g, *_ = mixture.eos_args('g', mol, T, P, energy=True)
        assert tmo.free_energy.liquid_extension_margin(eos_l) > 0
        for name, departure in [('H', 'H_dep'), ('S', 'S_dep'), ('Cn', 'Cp_dep')]:
            gas = getattr(mixture, name)('g', mol, T, P)
            liquid = getattr(mixture, name)('l', mol, T, P)
            assert_allclose(gas - liquid, getattr(eos_g, departure + '_g') - getattr(eos_l, departure + '_l'), rtol=1e-9, err_msg=f'{energy} {name}')
        # Liquid energies remain consistent (dH = T dS + V dP and Cn = dH/dT)
        _, H, S, V = mixture_phase(thermo, 'l', mol)
        for T1, T2, P1, P2 in [(280., 320., 30e5, 80e5), (330., 350., 20e5, 30e5)]:
            assert_cycle(H, S, V, T1, T2, P1, P2, rtol=1e-4, kinks=lambda P: [])
        for T, P in [(300., 30e5), (340., 20e5)]:
            assert_heat_capacity(mixture, 'l', mol, T, P)
            assert_allclose(mixture.solve_T_at_HP('l', mol, mixture.H('l', mol, T, P), T - 20, P), T, rtol=1e-6)

def test_EOS_mixture_ideal_gas_reference_state():
    # With the ideal gas as the reference of liquids, the reference phase of 
    # each pure chemical keeps its reference enthalpy and entropy at the 
    # reference temperature and pressure (as heats of formation require)
    IDs = ['Pentane', 'Water', 'Ethanol', 'Propane', 'Methane', 'Nitrogen']
    for energy in (None, 'Lee-Kesler'):
        thermo = PR_thermo(IDs, energy, ideal_gas_reference=True)
        mixture = thermo.mixture
        for i, chemical in enumerate(thermo.chemicals.tuple):
            mol = np.zeros(len(IDs))
            mol[i] = 1
            phase = chemical.phase_ref
            assert_allclose(mixture.H(phase, mol, chemical.T_ref, chemical.P_ref), chemical.H_ref, atol=1e-9, err_msg=f'{energy} {chemical}')
            assert_allclose(mixture.S(phase, mol, chemical.T_ref, chemical.P_ref), chemical.S0, atol=1e-12, err_msg=f'{energy} {chemical}')

def test_EOS_mixture_ideal_gas_reference_vaporization():
    # With the ideal gas as the reference of liquids, the enthalpy and entropy 
    # of vaporization of a pure chemical at the saturation pressure of the 
    # equation of state are those of the equation of state (the liquid and 
    # the vapor have the same Gibbs energy)
    thermo = PR_thermo(['Propane', 'Pentane', 'Water'], None, ideal_gas_reference=True)
    mixture = thermo.mixture
    for i, chemical in enumerate(thermo.chemicals.tuple):
        mol = np.zeros(3)
        mol[i] = 1
        for Tr in (0.6, 0.75, 0.9):
            T = Tr * chemical.Tc
            P = chemical.eos.Psat(T, polish=True)
            Hvap = mixture.H('g', mol, T, P) - mixture.H('l', mol, T, P)
            Svap = mixture.S('g', mol, T, P) - mixture.S('l', mol, T, P)
            assert_allclose(Hvap, mixture.Hvap(mol, T, P), rtol=1e-6, err_msg=f'{chemical} {T} K')
            assert_allclose(Svap, Hvap / T, rtol=1e-6, err_msg=f'{chemical} {T} K')

def test_activity_coefficient_mixture_isobar():
    # Liquid excess energies from the activity model are consistent (dH = T dS)
    thermo = tmo.Thermo(['Ethanol', 'Water'], pkg='Dortmund-UNIFAC', cache=True)
    mixture = thermo.mixture
    mol = np.array([0.4, 0.6])
    T1, T2, P = 300., 350., 101325.
    dH = mixture.H('l', mol, T2, P) - mixture.H('l', mol, T1, P)
    Q = integral_T_dS(lambda T: mixture.S('l', mol, T, P), T1, T2)
    assert_allclose(dH, Q, rtol=1e-4)

def test_extended_mixture_liquid():
    # Beyond the limit of the liquid branch (approaching its spinodal or the 
    # critical point), the liquid departure is extended in temperature with 
    # constant heat capacity: isobars through the limit are consistent 
    # (dH = T dS = Cn dT), enthalpy and heat capacity are continuous at the 
    # limit, and the heat capacity remains positive
    for energy in (None, 'Lee-Kesler'):
        thermo = PR_thermo(['Propane', 'Butane', 'Pentane'], energy)
        mixture = thermo.mixture
        mol = np.array([0.3, 0.4, 0.3])
        H = lambda T, P: mixture.H('l', mol, T, P)
        S = lambda T, P: mixture.S('l', mol, T, P)
        for P in (101325., 10e5, 50e5): # Below and above the mechanical critical pressure
            eos = mixture.eos_args('l', mol, 600., P, energy=True)[0]
            T_a = mixture.liquid_extension_anchor(eos).T
            T1, T2 = T_a - 30, T_a + 60
            kinks = [T_a, *liquid_reference_kinks(thermo.chemicals)]
            dH = H(T2, P) - H(T1, P)
            assert_allclose(dH, integral_T_dS(lambda T: S(T, P), T1, T2, kinks), rtol=1e-4)
            eps = 1e-6
            assert_allclose(H(T_a + eps, P), H(T_a - eps, P), atol=1e-2)
            assert_allclose(mixture.Cn('l', mol, T_a + eps, P), mixture.Cn('l', mol, T_a - eps, P), rtol=1e-4)
            for T in (T1, T_a + 1, T2): 
                assert mixture.Cn('l', mol, T, P) > 0
                assert_heat_capacity(mixture, 'l', mol, T, P)

def test_extended_liquid_mixture_with_light_gases():
    # Light gases lower the critical temperature of a cubic EOS at a fixed 
    # composition well below the molar average of the critical temperatures. 
    # The limit of the liquid branch is still found, and enthalpy, entropy, 
    # and heat capacity remain consistent (dH = T dS = Cn dT)
    for energy in (None, 'Lee-Kesler'):
        thermo = PR_thermo(['Water', 'Octane', 'Hexadecane', 'N2', 'H2'], energy)
        mixture = thermo.mixture
        for mol, T, P in [([0.25, 0., 0., 0.49, 0.26], 374., 534e3),
                          ([0.1, 0.1, 0.4, 0., 0.4], 473., 121e3)]:
            mol = np.array(mol)
            eos = mixture.eos_args('l', mol, T, P, energy=True)[0]
            assert mixture.liquid_extension_anchor(eos).T < T
            Cn = mixture.Cn('l', mol, T, P)
            assert Cn > 0
            assert_heat_capacity(mixture, 'l', mol, T, P)
            dT = 1e-3
            dS_dT = (mixture.S('l', mol, T + dT, P) - mixture.S('l', mol, T - dT, P)) / (2 * dT)
            assert_allclose(T * dS_dT, Cn, rtol=1e-6)

def test_zero_pressure_liquid_root_of_cubic_EOS():
    # A cubic EOS has a liquid root at zero pressure only if a_alpha / RT is 
    # at least delta + 2b + 2 sqrt(b^2 + b delta + epsilon), which gives the 
    # lower temperature of the search for the limit of the liquid branch
    chemicals = tmo.Chemicals(['Water', 'Hexadecane', 'N2', 'H2'], cache=True)
    P = 1e-3
    for Mixture in (tmo.PR78Mixture, tmo.SRKMixture, tmo.VDWMixture, tmo.PRTranslatedConsistentMixture):
        mixture = Mixture.from_chemicals(chemicals)
        for mol in ([0.1, 0.4, 0.1, 0.4], [0.25, 0., 0.49, 0.26]):
            eos = mixture.eos_args('l', np.array(mol), 300., P, energy=True)[0]
            at = lambda T: eos.to_TP_zs(T=T, P=P, zs=eos.zs, fugacities=False)
            b = eos.b
            delta = eos.delta
            a_alpha_over_RT = delta + 2. * b + 2. * (b * b + b * delta + eos.epsilon) ** 0.5
            T = flx.IQ_interpolation(lambda T: at(T).a_alpha / (R * T) - a_alpha_over_RT, 30., 1000.)
            assert hasattr(at(0.99 * T), 'V_l')
            assert not hasattr(at(1.01 * T), 'V_l')

def test_partial_molar_departure_enthalpies():
    # Partial molar departure enthalpies add up to the departure enthalpy of
    # the mixture, including liquids beyond the limit of the liquid branch
    # and dense gases whose only root is liquid-like
    for energy in (None, 'Lee-Kesler'):
        thermo = PR_thermo(['Water', 'LacticAcid', 'Hexadecane', 'N2', 'H2'], energy)
        mixture = thermo.mixture
        for phase, mol, T, P in [('l', [0.3, 0.1, 0.6, 0., 0.], 350., 101325.),
                                 ('l', [0.1, 0., 0.5, 0., 0.4], 473., 121e3),
                                 ('g', [0.3, 0., 0., 0.5, 0.2], 500., 10e5),
                                 ('g', [0.4, 0.4, 0., 0.2, 0.], 322., 240e5)]:
            mol = np.array(mol)
            H_dep = mixture.H(phase, mol, T, P) - mixture.H_ideal(phase, mol, T, P)
            assert_allclose(mol @ mixture.dh_dep_dzs(phase, mol, T, P), H_dep, rtol=1e-9, atol=1e-6)

def test_extended_liquid_above_reference_acentric_factor():
    # With an acentric factor above that of the Lee-Kesler reference fluid, 
    # the simple fluid has a negative weight and the departure heat capacity
    # turns negative approaching its spinodal. The liquid extension starts 
    # before then: isobars through the limit are consistent, enthalpy is 
    # continuous, and the heat capacity remains positive
    thermo = PR_thermo(['Ethanol', 'LacticAcid'], 'Lee-Kesler')
    mixture = thermo.mixture
    for mol in (np.array([1., 0.]), np.array([0.5, 0.5])):
        H = lambda T, P: mixture.H('l', mol, T, P)
        S = lambda T, P: mixture.S('l', mol, T, P)
        for P in (101325., 20e5):
            eos = mixture.eos_args('l', mol, 800., P, energy=True)[0]
            assert eos.omega > tmo.lee_kesler.omega_reference
            eos_a = mixture.liquid_extension_anchor(eos)
            T_a = eos_a.T
            assert eos_a.stiffness_l > tmo.free_energy._liquid_extension_stiffness_limit
            assert_allclose(eos_a.Cp_dep_l, 0., atol=1e-6)
            T1, T2 = T_a - 20, T_a + 15
            kinks = [T_a, *liquid_reference_kinks(thermo.chemicals)]
            dH = H(T2, P) - H(T1, P)
            assert_allclose(dH, integral_T_dS(lambda T: S(T, P), T1, T2, kinks), rtol=1e-4)
            eps = 1e-6
            assert_allclose(H(T_a + eps, P), H(T_a - eps, P), atol=1e-2)
            for T in (T1, T_a + 1, T2):
                assert mixture.Cn('l', mol, T, P) > 0
                assert_heat_capacity(mixture, 'l', mol, T, P)

def test_mixture_pure_component_limit():
    # A mixture of a single component gives the pure chemical enthalpy and
    # entropy, including compressed, saturated, and superheated liquids below
    # and above the critical temperature
    for energy in (None, 'Lee-Kesler'):
        thermo = PR_thermo(['Propane', 'Pentane', 'Water'], energy)
        mixture = thermo.mixture
        for i, chemical in enumerate(thermo.chemicals.tuple):
            assert isinstance(chemical.energy_eos, LeeKesler) == (energy == 'Lee-Kesler')
            mol = np.zeros(3)
            mol[i] = 1
            Tc = chemical.eos.Tc
            for phase, T, P in [('l', 0.65 * Tc, 101325.), ('l', 0.75 * Tc, 0.5 * chemical.Psat(0.75 * Tc)),
                                ('l', 0.85 * Tc, 2 * chemical.Psat(0.85 * Tc)), ('g', 1.1 * Tc, 10e5),
                                ('l', 0.97 * Tc, 0.5 * chemical.Pc), ('l', 0.97 * Tc, 2 * chemical.Pc),
                                ('l', 1.1 * Tc, 2 * chemical.Pc), ('l', 1.3 * Tc, 0.5 * chemical.Pc)]:
                H = chemical.H(phase, T, P) + chemical.H_excess(phase, T, P)
                S = chemical.S(phase, T, P) + chemical.S_excess(phase, T, P)
                assert_allclose(mixture.H(phase, mol, T, P), H, atol=1e-2, err_msg=f'{chemical} {phase} {T} K {P} Pa')
                assert_allclose(mixture.S(phase, mol, T, P), S, atol=1e-4, err_msg=f'{chemical} {phase} {T} K {P} Pa')

if __name__ == '__main__':
    test_pure_liquid_cycles()
    test_pure_liquid_isobars()
    test_pure_liquid_continuity()
    test_pure_liquid_heat_capacity_near_critical_temperature()
    test_pure_reference_state()
    test_EOS_mixture_cycles()
    test_mixture_heat_capacity_and_energy_balance()
    test_EOS_mixture_ideal_gas_reference()
    test_EOS_mixture_ideal_gas_reference_state()
    test_EOS_mixture_ideal_gas_reference_vaporization()
    test_activity_coefficient_mixture_isobar()
    test_extended_mixture_liquid()
    test_extended_liquid_mixture_with_light_gases()
    test_zero_pressure_liquid_root_of_cubic_EOS()
    test_partial_molar_departure_enthalpies()
    test_extended_liquid_above_reference_acentric_factor()
    test_mixture_pure_component_limit()
