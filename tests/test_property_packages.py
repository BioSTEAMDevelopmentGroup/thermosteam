# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020, Yoel Cortes-Pena <yoelcortes@gmail.com>
#
# This module is under the UIUC open-source license. See
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
"""
import thermosteam as tmo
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

if __name__ == '__main__':
    test_SRK_vs_PR_property_packages()
    test_PR_vle_with_supercritical_gases()
    test_PR_vle_below_high_temperature_root()
