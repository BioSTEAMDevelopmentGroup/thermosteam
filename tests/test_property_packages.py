# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020, Yoel Cortes-Pena <yoelcortes@gmail.com>
#
# This module is under the UIUC open-source license. See
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
"""
import pickle
import numpy as np
import flexsolve as flx
import thermosteam as tmo
from thermosteam import equilibrium as eq
from numpy.testing import assert_allclose

def get_results(pkg, IDs, flows, P):
    tmo.settings.set_thermo(tmo.Thermo(IDs, cache=True, pkg=pkg))
    stream = tmo.Stream(None, **flows, P=P)
    T_bubble = stream.bubble_point_at_P().T
    T_dew = stream.dew_point_at_P().T
    liquid = tmo.Stream(None, **flows, T=T_bubble - 20, P=P, phase='l')
    gas = tmo.Stream(None, **flows, T=T_dew + 20, P=P, phase='g')
    properties = [T_bubble, T_dew, liquid.Cn, gas.Cn]
    enthalpies = [liquid.H / liquid.F_mol, gas.H / gas.F_mol] # J/mol
    return properties, enthalpies

def test_SRK_vs_PR_property_packages():
    # SRK and PR equations of state should give similar results
    for IDs, flows, P in [
            (['Hexane', 'Heptane'], dict(Hexane=50, Heptane=50), 101325),
            (['Benzene', 'Toluene'], dict(Benzene=40, Toluene=60), 101325),
            (['Propane', 'Butane'], dict(Propane=30, Butane=70), 10e5),
            (['Methane', 'Hexane'], dict(Methane=10, Hexane=90), 20e5),
        ]:
        SRK_properties, SRK_enthalpies = get_results('SRK', IDs, flows, P)
        PR_properties, PR_enthalpies = get_results('PR', IDs, flows, P)
        assert_allclose(SRK_properties, PR_properties, rtol=0.04, err_msg=str(IDs))
        # Enthalpies may be near zero close to the reference state
        assert_allclose(SRK_enthalpies, PR_enthalpies, rtol=0.04, atol=500, err_msg=str(IDs))

def test_PR_vle_with_supercritical_gases():
    # Supercritical gases (e.g., H2 and CO) are in equilibrium with equations
    # of state, but a liquid of the overall composition may not exist
    tmo.settings.set_thermo(tmo.Thermo(['CO', 'H2', 'CO2', 'Methanol', 'Water'], cache=True, pkg='PR'))

    # Only supercritical gases
    syngas = tmo.Stream(None, CO=5, H2=5, T=310, P=101325)
    syngas.vle(T=310, P=101325)
    assert syngas.vapor_fraction == 1

    # Water condenses below the dew point
    stream = tmo.Stream(None, H2=5, Water=5, T=310, P=1e5)
    stream.vle(T=310, P=1e5)
    assert_allclose(stream.imol['l', 'Water'], 4.712, rtol=1e-3)
    assert stream.imol['l', 'H2'] < 1e-3

    # Crude methanol condenses from syngas at high pressure
    effluent = tmo.Stream(None, CO=1, H2=40, CO2=10, Methanol=24, Water=10, T=313, P=50e5)
    effluent.vle(T=313, P=50e5)
    assert_allclose(effluent.vapor_fraction, 0.5959, rtol=1e-3)
    assert_allclose(effluent.imol['l', ('Methanol', 'Water')], [23.657, 9.955], rtol=1e-3)

    # Phases are in equilibrium (equal fugacities)
    chemicals = effluent.chemicals.tuple
    y = effluent.imol['g'].to_array()
    x = effluent.imol['l'].to_array()
    y /= y.sum()
    x /= x.sum()
    phi_g = tmo.equilibrium.PR78FugacityCoefficients(chemicals, 'g')
    phi_l = tmo.equilibrium.PR78FugacityCoefficients(chemicals, 'l')
    assert_allclose(y * phi_g(y, 313, 50e5), x * phi_l(x, 313, 50e5), rtol=1e-3)

    # Partial condensation of water and methanol at low pressure
    stream = tmo.Stream(None, CO=10, H2=20, CO2=3, Methanol=5, Water=3, T=310, P=1e5)
    stream.vle(T=310, P=1e5)
    assert_allclose(stream.vapor_fraction, 0.9541, rtol=1e-3)

def test_PR_vle_below_high_temperature_root():
    # The Peng-Robinson equation of state has a root above all critical 
    # temperatures (1007 K for this liquid), which neither the dew point nor
    # a flash at a boilup ratio may return
    IDs = ['Propane', 'Butane', 'Pentane']
    P = 10e5
    tmo.settings.set_thermo(tmo.Thermo(tmo.Chemicals(IDs, cache=False), pkg='PR'))
    feed = tmo.Stream(None, Propane=30, Butane=40, Pentane=30, units='mol/s', P=P)
    feed.vle(V=0, P=P)
    ms = tmo.MultiStream(None, phases=('g', 'l'), thermo=feed.thermo)
    ms.mix_from([feed])
    ms.vle(P=P, B=0.5)
    liquid = ms['l'].copy()
    T_bubble = liquid.bubble_point_at_P().T
    T_dew = liquid.dew_point_at_P().T
    assert_allclose([T_bubble, T_dew], [345.784, 367.294], atol=0.01)
    for method in ('inside-out', 'fixed-point'):
        liquid = ms['l'].copy()
        liquid.vle.method = method
        liquid.vle(P=P, B=2.0)
        assert_allclose(liquid.T, 361.313, atol=0.01, err_msg=method)

def test_group_contribution_EOS_property_packages():
    IDs = ['Water', 'Ethanol', 'Hexane', 'CO2']
    for pkg, Mixture, Gamma, Phi in [
            ('VTPR', tmo.VTPRMixture, eq.VTPRActivityCoefficients, eq.VTPRFugacityCoefficients),
            ('UMR-PRU', tmo.UMRPRUMixture, eq.UMRPRUActivityCoefficients, eq.UMRPRUFugacityCoefficients),
        ]:
        thermo = tmo.Thermo(IDs, cache=True, pkg=pkg)
        assert type(thermo.mixture) is Mixture, pkg
        assert thermo.Gamma is Gamma, pkg
        assert thermo.Phi is Phi, pkg
        # Subsets and pickled property packages give the same results
        chemicals = thermo.chemicals
        subset = thermo.subset([chemicals.Ethanol, chemicals.Water])
        assert type(subset.mixture) is Mixture, pkg
        assert [i for _, i in subset.mixture.eos_chemical_index.values()] == [chemicals.Ethanol, chemicals.Water], pkg
        pickled = pickle.loads(pickle.dumps(thermo))
        bubble_points = []
        for i in (thermo, subset, pickled):
            tmo.settings.set_thermo(i)
            stream = tmo.Stream(None, Water=1, Ethanol=1)
            bubble_points.append(stream.bubble_point_at_P().T)
        assert_allclose(bubble_points, bubble_points[0], rtol=1e-9, err_msg=pkg)
    # An activity coefficient model can still be used for the liquid
    thermo = tmo.Thermo(IDs, cache=True, pkg='VTPR | Dortmund-UNIFAC')
    assert type(thermo.mixture) is tmo.VTPRMixture
    assert thermo.Gamma is eq.ModifiedUNIFACActivityCoefficients
    assert thermo.Phi is eq.VTPRFugacityCoefficients
    # Departure energies can still be given by another equation of state
    mol = np.array([0.2, 0.3, 0.4, 0.1])
    H = [Mixture.from_chemicals(IDs, energy='Lee-Kesler').H('g', mol, 450., 5e5)
         for Mixture in (tmo.VTPRMixture, tmo.UMRPRUMixture, tmo.PRMixture)]
    assert_allclose(H, H[0], rtol=1e-9)

def test_group_contribution_EOS_azeotropes():
    # Compositions (molar fraction of the first chemical) and temperatures
    # of azeotropes at 101325 Pa [1]_.
    # .. [1] Haynes, W. M., Ed. CRC Handbook of Chemistry and Physics, 
    #    97th ed.; CRC Press: Boca Raton, FL, 2016; Section 6.
    P = 101325
    cases = [
        # Chemicals, composition, temperature, property packages
        (('Ethanol', 'Water'), 0.894, 351.3, ('VTPR',)),
        (('Hexane', 'Ethanol'), 0.668, 331.8, ('VTPR', 'UMR-PRU')),
        (('Benzene', 'Cyclohexane'), 0.538, 350.7, ('VTPR', 'UMR-PRU')),
        (('Acetone', 'Methanol'), 0.80, 328.7, ('VTPR', 'UMR-PRU')),
        (('Benzene', 'Ethanol'), 0.552, 341.0, ('VTPR', 'UMR-PRU')),
        (('EthylAcetate', 'Ethanol'), 0.54, 344.9, ('UMR-PRU',)),
    ]
    for IDs, x, T, pkgs in cases:
        for pkg in pkgs:
            tmo.settings.set_thermo(tmo.Thermo(IDs, cache=True, pkg=pkg))
            stream = tmo.Stream(None, P=P)
            def composition_error(x):
                stream.imol[IDs] = [x, 1. - x]
                return stream.bubble_point_at_P().y[0] - x
            x_azeotrope = flx.IQ_interpolation(composition_error, 0.05, 0.95, xtol=1e-6, ytol=1e-9)
            stream.imol[IDs] = [x_azeotrope, 1. - x_azeotrope]
            msg = f"{pkg}: {IDs}"
            assert_allclose(x_azeotrope, x, atol=0.04, err_msg=msg)
            assert_allclose(stream.bubble_point_at_P().T, T, atol=0.7, err_msg=msg)

def test_group_contribution_EOS_gas_solubilities():
    # Molar fractions of gases dissolved in water at 298.15 K and a partial 
    # pressure of 101325 Pa [1]_, and in cyclohexane [2]_.
    # .. [1] Sander, R. Compilation of Henry's Law Constants (Version 4.0)
    #    for Water as Solvent. Atmos. Chem. Phys. 2015, 15 (8), 4399-4981.
    # .. [2] Wilhelm, E.; Battino, R. Thermodynamic Functions of the
    #    Solubilities of Gases in Liquids at 25 C. Chem. Rev. 1973, 73 (1), 1-9.
    T = 298.15
    cases = [
        # Solvent, gas, molar fraction, relative tolerance, property packages
        ('Water', 'CO2', 6.1e-4, 0.2, ('VTPR', 'UMR-PRU')),
        ('Water', 'Methane', 2.5e-5, 0.2, ('VTPR', 'UMR-PRU')),
        ('Water', 'N2', 1.2e-5, 0.25, ('VTPR', 'UMR-PRU')),
        ('Water', 'H2', 1.4e-5, 0.25, ('VTPR', 'UMR-PRU')),
        ('Cyclohexane', 'CO2', 7.6e-3, 0.2, ('VTPR', 'UMR-PRU')),
        ('Cyclohexane', 'H2', 4.1e-4, 0.25, ('VTPR',)),
    ]
    for solvent, gas, x, rtol, pkgs in cases:
        for pkg in pkgs:
            tmo.settings.set_thermo(tmo.Thermo([solvent, gas], cache=True, pkg=pkg))
            Psat = tmo.settings.chemicals[solvent].Psat(T)
            stream = tmo.Stream(None, T=T, P=101325 + Psat)
            stream.imol[solvent] = 100
            stream.imol[gas] = 50
            stream.vle(T=T, P=101325 + Psat)
            assert_allclose(stream.imol['l', gas] / stream.imol['l'].sum(), x, rtol=rtol,
                            err_msg=f"{pkg}: {gas} in {solvent}")

def test_group_contribution_EOS_vs_PR_property_packages():
    # Equations of state give similar bubble points, dew points, heat
    # capacities, and enthalpies for nearly ideal mixtures of hydrocarbons
    for IDs, flows, P in [
            (['Hexane', 'Heptane'], dict(Hexane=50, Heptane=50), 101325),
            (['Benzene', 'Toluene'], dict(Benzene=40, Toluene=60), 101325),
            (['Propane', 'Butane'], dict(Propane=30, Butane=70), 10e5),
        ]:
        PR_properties, PR_enthalpies = get_results('PR', IDs, flows, P)
        for pkg in ('VTPR', 'UMR-PRU'):
            properties, enthalpies = get_results(pkg, IDs, flows, P)
            assert_allclose(properties, PR_properties, rtol=0.04, err_msg=f"{pkg}: {IDs}")
            assert_allclose(enthalpies, PR_enthalpies, rtol=0.04, atol=500, err_msg=f"{pkg}: {IDs}")

def test_group_contribution_EOS_energy_balance():
    for pkg in ('VTPR', 'UMR-PRU'):
        tmo.settings.set_thermo(tmo.Thermo(['Water', 'Ethanol', 'CO2'], cache=True, pkg=pkg))
        mixture = tmo.settings.thermo.mixture
        mol = np.array([0.4, 0.5, 0.1])
        P = 2e5
        for phase, T in (('l', 300.), ('g', 420.)):
            # Heat capacities are the temperature derivative of enthalpies
            dT = 1e-2
            Cn = (mixture.H(phase, mol, T + dT, P) - mixture.H(phase, mol, T - dT, P)) / (2. * dT)
            assert_allclose(mixture.Cn(phase, mol, T, P), Cn, rtol=1e-4, err_msg=f"{pkg}: {phase}")
            # Entropies and enthalpies are consistent: dS = dH / T at constant pressure
            dS_dT = (mixture.S(phase, mol, T + dT, P) - mixture.S(phase, mol, T - dT, P)) / (2. * dT)
            assert_allclose(dS_dT, Cn / T, rtol=1e-4, err_msg=f"{pkg}: {phase}")
        # Vapor-liquid equilibrium at a given enthalpy returns the same temperature
        stream = tmo.Stream(None, Water=4, Ethanol=5, CO2=1, P=P)
        stream.vle(V=0.5, P=P)
        T = stream.T
        H = stream.H
        stream.vle(T=T + 10., P=P)
        stream.vle(H=H, P=P)
        assert_allclose(stream.T, T, rtol=1e-5, err_msg=pkg)
        assert_allclose(stream.vapor_fraction, 0.5, rtol=1e-3, err_msg=pkg)
        # Phases are in equilibrium (equal fugacities)
        chemicals = stream.chemicals.tuple
        y = stream.imol['g'].to_array()
        x = stream.imol['l'].to_array()
        y /= y.sum()
        x /= x.sum()
        Phi = tmo.settings.thermo.Phi
        assert_allclose(y * Phi(chemicals, 'g')(y, T, P), x * Phi(chemicals, 'l')(x, T, P), rtol=1e-3, err_msg=pkg)

if __name__ == '__main__':
    test_SRK_vs_PR_property_packages()
    test_PR_vle_with_supercritical_gases()
    test_PR_vle_below_high_temperature_root()
    test_group_contribution_EOS_property_packages()
    test_group_contribution_EOS_azeotropes()
    test_group_contribution_EOS_gas_solubilities()
    test_group_contribution_EOS_vs_PR_property_packages()
    test_group_contribution_EOS_energy_balance()
