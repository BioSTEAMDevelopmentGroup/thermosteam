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
balance round trips.
"""
import numpy as np
import thermosteam as tmo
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
    pressure starts following the saturation pressure) and the critical
    temperature (where the reference liquid stays at the critical point).

    """
    kinks = []
    for chemical in chemicals:
        eos = chemical.eos
        kinks.extend([eos.Tsat(101325.), eos.Tc])
    return kinks

def pure_liquid_kinks(chemical, P):
    """
    Return temperatures where the energies of a pure liquid at P have kinks:
    where the reference liquid switches and, below the critical temperature,
    where the liquid extension starts (the heat capacity becomes constant).

    """
    kinks = liquid_reference_kinks([chemical])
    eos = chemical.eos.to(chemical.eos.Tc, P)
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

def pure_liquid(ID):
    chemical = tmo.Chemical(ID)
    eos = chemical.eos
    H = lambda T, P: chemical.H('l', T) + chemical.H_excess('l', T, P)
    S = lambda T, P: chemical.S('l', T) + chemical.S_excess('l', T, P)
    V = lambda T, P: eos.to(T, P).V_l # Pressure corrections are from the EOS
    return chemical, H, S, V

def test_pure_liquid_cycles():
    # Compressed liquids (P > Psat) below the critical temperature
    for ID, T1, T2, P1, P2 in [
            ('Pentane', 320., 360., 10e5, 50e5),
            ('Water', 350., 450., 20e5, 100e5),
            ('Ethanol', 320., 400., 10e5, 50e5),
            ('Propane', 260., 300., 15e5, 60e5), # Gas reference phase
        ]:
        chemical, H, S, V = pure_liquid(ID)
        assert P1 > chemical.Psat(T2)
        kinks = lambda P: pure_liquid_kinks(chemical, P)
        assert_cycle(H, S, V, T1, T2, P1, P2, rtol=1e-4, kinks=kinks)

def test_pure_liquid_isobars():
    # Isobars through every regime of the liquid reference: below and across
    # the normal boiling point, across the saturation temperature at P
    # (hypothetical liquid below its vapor pressure), across the critical
    # temperature, and below 1 atm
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
        chemical, H, S, V = pure_liquid(ID)
        dH = H(T2, P) - H(T1, P)
        Q = integral_T_dS(lambda T: S(T, P), T1, T2, pure_liquid_kinks(chemical, P))
        assert_allclose(dH, Q, rtol=1e-4, err_msg=f'{ID} {T1}-{T2} K {P} Pa')

# TODO: Fails near the critical temperature (1.4 J/mol enthalpy jump for pentane at Tc and 0.7 Pc)
# def test_pure_liquid_continuity():
#     # No jumps in enthalpy or entropy where the liquid reference switches: at
#     # the normal boiling point, at the critical temperature (below and above
#     # the critical pressure), and at the reference pressure along an isotherm
#     eps = 1e-6
#     for ID in ('Pentane', 'Water', 'Propane'):
#         chemical, H, S, V = pure_liquid(ID)
#         eos = chemical.eos
#         Tb = eos.Tsat(101325.)
#         for T, P in [(Tb, 50e5), (Tb, 101325.), (Tb, 0.5e5), (eos.Tc, 0.7 * eos.Pc), (eos.Tc, 1.5 * eos.Pc)]:
#             assert_allclose(H(T + eps, P), H(T - eps, P), atol=1e-3, err_msg=f'{ID} T={T} P={P}')
#             assert_allclose(S(T + eps, P), S(T - eps, P), atol=1e-5, err_msg=f'{ID} T={T} P={P}')
#         for T in (0.7 * eos.Tc, 0.95 * eos.Tc):
#             Psat = eos.Psat(T)
#             assert_allclose(H(T, Psat * (1 + eps)), H(T, Psat * (1 - eps)), atol=1e-3, err_msg=f'{ID} T={T}')
#             assert_allclose(S(T, Psat * (1 + eps)), S(T, Psat * (1 - eps)), atol=1e-5, err_msg=f'{ID} T={T}')

def test_pure_reference_state():
    for ID in ('Pentane', 'Water', 'Ethanol', 'Propane', 'Methane', 'Nitrogen'):
        chemical = tmo.Chemical(ID)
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

def mixture_phase(thermo, phase, mol):
    mixture = thermo.mixture
    H = lambda T, P: mixture.H(phase, mol, T, P)
    S = lambda T, P: mixture.S(phase, mol, T, P)
    if phase == 'g':
        V = lambda T, P: mixture.V(phase, mol, T, P)
    else: # Liquid volumes are from correlations; pressure corrections are from the EOS
        def V(T, P):
            eos, index, eos_index, eos_mol = mixture.eos_args(phase, mol, T, P)
            return eos.V_l * eos_mol
    return mixture, H, S, V

def test_EOS_mixture_cycles():
    thermo = tmo.Thermo(['Propane', 'Butane', 'Pentane'], pkg='PR', cache=True)
    mol = np.array([0.3, 0.4, 0.3])
    for phase, T1, T2, P1, P2 in [
            ('l', 280., 320., 30e5, 80e5),
            ('l', 330., 350., 20e5, 30e5), # Propane above its saturation temperature
            ('g', 400., 450., 5e5, 15e5),
        ]:
        mixture, H, S, V = mixture_phase(thermo, phase, mol)
        for T in (T1, T2): # The mixture itself has a root in this phase
            for P in (P1, P2): 
                eos, index, eos_index, eos_mol = mixture.eos_args(phase, mol, T, P)
                assert hasattr(eos, f'Z_{phase}')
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
    for pkg, IDs, mol, states in [
            ('PR', ['Propane', 'Butane', 'Pentane'], [0.3, 0.4, 0.3],
             [('l', 300., 30e5), ('l', 340., 20e5), ('g', 420., 10e5)]),
            ('Dortmund-UNIFAC', ['Ethanol', 'Water'], [0.4, 0.6],
             [('l', 330., 101325.)]),
        ]:
        thermo = tmo.Thermo(IDs, pkg=pkg, cache=True)
        mixture = thermo.mixture
        mol = np.array(mol)
        for phase, T, P in states:
            assert_heat_capacity(mixture, phase, mol, T, P)
            H = mixture.H(phase, mol, T, P)
            assert_allclose(mixture.solve_T_at_HP(phase, mol, H, T - 20, P), T, rtol=1e-6)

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
    thermo = tmo.Thermo(['Propane', 'Butane', 'Pentane'], pkg='PR', cache=True)
    mixture = thermo.mixture
    mol = np.array([0.3, 0.4, 0.3])
    H = lambda T, P: mixture.H('l', mol, T, P)
    S = lambda T, P: mixture.S('l', mol, T, P)
    for P in (101325., 10e5, 50e5): # Below and above the mechanical critical pressure
        eos = mixture.eos_args('l', mol, 600., P)[0]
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

def test_mixture_pure_component_limit():
    # A mixture of a single component gives the pure chemical enthalpy and
    # entropy, including compressed, saturated, and superheated liquids below Tc
    thermo = tmo.Thermo(['Propane', 'Pentane', 'Water'], pkg='PR', cache=True)
    mixture = thermo.mixture
    for i, chemical in enumerate(thermo.chemicals.tuple):
        mol = np.zeros(3)
        mol[i] = 1
        Tc = chemical.eos.Tc
        for phase, T, P in [('l', 0.65 * Tc, 101325.), ('l', 0.75 * Tc, 0.5 * chemical.Psat(0.75 * Tc)),
                            ('l', 0.85 * Tc, 2 * chemical.Psat(0.85 * Tc)), ('g', 1.1 * Tc, 10e5)]:
            H = chemical.H(phase, T, P) + chemical.H_excess(phase, T, P)
            S = chemical.S(phase, T, P) + chemical.S_excess(phase, T, P)
            assert_allclose(mixture.H(phase, mol, T, P), H, atol=1e-2, err_msg=f'{chemical} {phase} {T} K {P} Pa')
            assert_allclose(mixture.S(phase, mol, T, P), S, atol=1e-4, err_msg=f'{chemical} {phase} {T} K {P} Pa')

if __name__ == '__main__':
    test_pure_liquid_cycles()
    test_pure_reference_state()
    test_EOS_mixture_cycles()
    test_mixture_heat_capacity_and_energy_balance()
    test_activity_coefficient_mixture_isobar()
    test_extended_mixture_liquid()
    test_mixture_pure_component_limit()
