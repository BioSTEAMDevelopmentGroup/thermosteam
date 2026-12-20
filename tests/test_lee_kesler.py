# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2026, Yoel Cortes-Pena <yoelcortes@gmail.com>
#
# This module is under the UIUC open-source license. See
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
Tests for the Lee-Kesler equation of state: published compressibility
factors, the roots of the simple and reference fluids, thermodynamic
consistency of the departures, and the mixing rules of Plöcker, Knapp, and
Prausnitz.
"""
import numba
import numpy as np
import thermosteam as tmo
from thermosteam import lee_kesler as lk
from thermosteam.lee_kesler import LeeKesler
from thermosteam.constants import R
from chemicals.vapor_pressure import Lee_Kesler as Lee_Kesler_vapor_pressure
from numpy.testing import assert_allclose

fluids = [
    (lk.critical_density_simple, lk.simple),
    (lk.critical_density_reference, lk.reference),
]

def test_simple_fluid_compressibility_factors():
    # Compressibility factors of the simple fluid as tabulated by Lee and
    # Kesler (AIChE J. 1975, 21 (3), 510-527) and reprinted in Appendix B of
    # Himmelblau and Riggs, Basic Principles and Calculations in Chemical
    # Engineering
    Tc = 400.
    Pc = 3e6
    for Tr, Pr, Z in [
            (0.30, 0.010, 0.0029), (0.30, 0.100, 0.0290), (0.30, 0.400, 0.1158),
            (0.30, 1.000, 0.2892), (0.30, 2.000, 0.5775), (0.30, 5.000, 1.4366),
            (0.30, 10.000, 2.8507), (0.50, 0.010, 0.0021), (0.50, 0.100, 0.0207),
            (0.50, 0.400, 0.0825), (0.50, 0.800, 0.1647),
        ]:
        eos = LeeKesler([Tc], [Pc], [0.], T=Tr * Tc, P=Pr * Pc)
        assert_allclose(eos.Z_l, Z, atol=5e-5, err_msg=f'Tr={Tr} Pr={Pr}')

def test_critical_points():
    # The critical point of the simple and reference fluids is at a reduced
    # temperature and pressure of 1
    for critical_density, constants in fluids:
        assert_allclose(lk.pressure_error(critical_density, 1., 1., *constants), 0., atol=1e-5)
        assert_allclose(lk.pressure_slope(critical_density, 1., *constants), 0., atol=1e-5)
        drho = 1e-3
        curvature = (
            lk.pressure_slope(critical_density + drho, 1., *constants)
            - lk.pressure_slope(critical_density - drho, 1., *constants)
        ) / (2. * drho)
        assert_allclose(curvature, 0., atol=1e-5)
    # The critical compressibility factor of the simple fluid is that of the mixing rules
    assert_allclose(LeeKesler([400.], [3e6], [0.], T=400., P=3e6).Z_g, 0.2905, atol=2e-3)

def test_roots():
    # The liquid and gas roots satisfy the pressure and are the highest and
    # lowest density roots of each fluid
    rhos = np.linspace(1e-9, lk.density_bound, 400001)
    for critical_density, constants in fluids:
        b1, b2, b3, b4, c1, c2, c3, c4, d1, d2, beta, gamma = constants
        for Tr in (0.3, 0.5, 0.7, 0.9, 0.99, 0.9999, 1., 1.0001, 1.2, 3.):
            B = b1 - b2 / Tr - b3 / Tr**2 - b4 / Tr**3
            C = c1 - c2 / Tr + c3 / Tr**3
            D = d1 + d2 / Tr
            Zs = (1. + B * rhos + C * rhos**2 + D * rhos**5 
                  + c4 / Tr**3 * rhos**2 * (beta + gamma * rhos**2) * np.exp(-gamma * rhos**2))
            Prs = Tr * rhos * Zs
            for Pr in (1e-6, 1e-3, 0.02, 0.2, 0.8, 1., 1.5, 5., 50.):
                signs = np.sign(Prs - Pr)
                crossings = np.where(signs[1:] != signs[:-1])[0]
                liquid = lk.reduced_density(Tr, Pr, True, critical_density, constants)
                gas = lk.reduced_density(Tr, Pr, False, critical_density, constants)
                drho = 1.1 * (rhos[1] - rhos[0])
                assert_allclose(liquid, rhos[crossings[-1]], atol=drho, err_msg=f'Tr={Tr} Pr={Pr}')
                # Without a gas root (the pressure is over that of the gas spinodal), 
                # the liquid root is given
                gas_spinodal = np.argmax(Prs[1:] < Prs[:-1])
                no_gas_root = Tr < 1. and crossings[0] > gas_spinodal
                assert_allclose(gas, liquid if no_gas_root else rhos[crossings[0]], atol=drho, err_msg=f'Tr={Tr} Pr={Pr}')

def test_reference_pressure():
    # The pressure of the reference liquid is the vapor pressure of the simple
    # fluid by the Lee-Kesler correlation, at which both fluids have a liquid
    # root up to the critical temperature
    Tc = 500.
    Pc = 4e6
    eos = LeeKesler([Tc], [Pc], [0.3])
    for Tr in [*np.linspace(0.2, 0.99, 80), *(1. - np.logspace(-2, -9, 30)), 1.]:
        T = Tr * Tc
        P, dP_dT = eos.reference_pressure(T)
        assert_allclose(P, Lee_Kesler_vapor_pressure(T, Tc, Pc, 0.), rtol=1e-12)
        dT = 1e-4
        assert_allclose(dP_dT, (eos.reference_pressure(T + dT)[0] - eos.reference_pressure(T - dT)[0]) / (2. * dT), rtol=1e-6)
        if Tr == 1.: continue
        for critical_density, constants in fluids:
            rho, error = lk.liquid_bracket(Tr, P / Pc, critical_density, constants)
            assert error <= 0., f'no liquid root at Tr={Tr}'
    T = eos.reference_temperature(101325.)
    assert_allclose(eos.reference_pressure(T)[0], 101325., rtol=1e-9)

def assert_consistent_departures(eos, phase):
    # Cp = dH/dT = T dS/dT at constant pressure and dH = T dS + V dP at
    # constant temperature (the ideal gas contributes -R/P to dS/dP)
    T = eos.T
    P = eos.P
    zs = eos.zs
    H = lambda T, P: getattr(eos.to_TP_zs(T, P, zs), 'H_dep_' + phase)
    S = lambda T, P: getattr(eos.to_TP_zs(T, P, zs), 'S_dep_' + phase)
    dT = 2e-5 * T
    dP = 1e-4 * P
    Cp = getattr(eos, 'Cp_dep_' + phase)
    msg = f'{phase} {T} K {P} Pa'
    assert_allclose((H(T + dT, P) - H(T - dT, P)) / (2. * dT), Cp, rtol=1e-6, err_msg=msg)
    assert_allclose(T * (S(T + dT, P) - S(T - dT, P)) / (2. * dT), Cp, rtol=1e-6, err_msg=msg)
    dH_dP = (H(T, P + dP) - H(T, P - dP)) / (2. * dP)
    dS_dP = (S(T, P + dP) - S(T, P - dP)) / (2. * dP)
    assert_allclose(dH_dP - T * (dS_dP - R / P), getattr(eos, 'V_' + phase), rtol=1e-5, err_msg=msg)

def test_departure_consistency():
    pure = LeeKesler([369.83], [4.248e6], [0.152])
    mixture = LeeKesler(
        Tcs=[369.83, 469.7, 304.2], Pcs=[4.248e6, 3.37e6, 7.376e6], omegas=[0.152, 0.251, 0.225],
        kijs=[[1., 1.006, 0.925], [1.006, 1., 1.002], [0.925, 1.002, 1.]], zs=[0.4, 0.4, 0.2],
    )
    for eos in (pure, mixture):
        Tc = eos.Tc
        Pc = eos.Pc
        for phase, Tr, Pr in [
                ('l', 0.5, 0.05), ('l', 0.8, 0.5), ('l', 0.9, 3.), ('g', 0.8, 0.1),
                ('g', 1.05, 1.2), ('g', 1.5, 4.), ('g', 3., 8.),
            ]:
            assert_consistent_departures(eos.to_TP(Tr * Tc, Pr * Pc), phase)
    # Departures vanish for an ideal gas
    eos = pure.to(600., 1.)
    assert_allclose([eos.Z_g - 1., eos.H_dep_g, eos.S_dep_g, eos.Cp_dep_g], 0., atol=1e-3)

def test_mixing_rules():
    Tcs = [369.83, 469.7, 304.2]
    Pcs = [4.248e6, 3.37e6, 7.376e6]
    omegas = [0.152, 0.251, 0.225]
    kijs = [[1., 1.006, 0.925], [1.006, 1., 1.002], [0.925, 1.002, 1.]]
    zs = [0.4, 0.35, 0.25]
    eos = LeeKesler(Tcs, Pcs, omegas, kijs, T=350., P=2e6, zs=zs)
    # Mixing rules of Plöcker, Knapp, and Prausnitz written as double sums
    N = range(3)
    Vcs = [(0.2905 - 0.085 * omegas[i]) * R * Tcs[i] / Pcs[i] for i in N]
    Vc = Tc = 0.
    for i in N:
        for j in N:
            Vc_ij = (Vcs[i] ** (1/3) + Vcs[j] ** (1/3)) ** 3 / 8.
            Vc += zs[i] * zs[j] * Vc_ij
            Tc += zs[i] * zs[j] * Vc_ij ** 0.25 * kijs[i][j] * (Tcs[i] * Tcs[j]) ** 0.5
    Tc /= Vc ** 0.25
    omega = sum([zs[i] * omegas[i] for i in N])
    assert_allclose([eos.Tc, eos.Pc, eos.omega], [Tc, (0.2905 - 0.085 * omega) * R * Tc / Vc, omega], rtol=1e-13)
    # A pure component keeps its critical point
    for pure, Tc, Pc, omega in zip(eos.pures(), Tcs, Pcs, omegas):
        assert_allclose([pure.Tc, pure.Pc, pure.omega], [Tc, Pc, omega], rtol=1e-13)
    # Composition derivatives of the departure enthalpy
    for phase, T, P in [('g', 450., 2e6), ('l', 300., 3e6)]:
        eos = eos.to_TP_zs(T, P, zs)
        dH_dep_dzs = eos.dH_dep_dzs(getattr(eos, 'Z_' + phase))
        for i in N:
            dz = np.zeros(3)
            dz[i] = 1e-6
            H_upper = getattr(eos.to_TP_zs(T, P, list(zs + dz)), 'H_dep_' + phase)
            H_lower = getattr(eos.to_TP_zs(T, P, list(zs - dz)), 'H_dep_' + phase)
            assert_allclose(dH_dep_dzs[i], (H_upper - H_lower) / 2e-6, rtol=1e-6, err_msg=f'{phase} {i}')

def test_interaction_parameters():
    # Interaction parameters of Plöcker, Knapp, and Prausnitz (1 if not available)
    chemicals = tmo.Chemicals(['Methane', 'Propane', 'CO2', 'Ethanol'], cache=True)
    assert tmo.equilibrium.Plocker_Knapp_kijs(chemicals) == [
        [1., 1.113, 0.975, 1.],
        [1.113, 1., 0.925, 1.],
        [0.975, 0.925, 1., 1.],
        [1., 1., 1., 1.],
    ]

def test_compiled_with_numba():
    if numba.config.DISABLE_JIT: return
    # Only the functions called from Python are checked: the functions they 
    # call are compiled with them and are not listed when loaded from cache
    eos = LeeKesler([400., 500.], [3e6, 4e6], [0.1, 0.3], zs=[0.5, 0.5])
    eos.H_dep_l, eos.H_dep_g
    for f in (lk.departures, lk.pseudo_critical_point):
        assert f.nopython_signatures, f"{f.__name__} is not compiled"

if __name__ == '__main__':
    test_simple_fluid_compressibility_factors()
    test_critical_points()
    test_roots()
    test_reference_pressure()
    test_departure_consistency()
    test_mixing_rules()
    test_interaction_parameters()
    test_compiled_with_numba()
