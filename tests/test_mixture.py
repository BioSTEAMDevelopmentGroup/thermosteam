# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2023, Yoel Cortes-Pena <yoelcortes@gmail.com>
#
# This module is under the UIUC open-source license. See
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
Tests for mixture property values (including derivatives). Excess
properties of the GibbsExcessMixture are compared against thermo's UNIFAC
implementation and checked for thermodynamic consistency.
"""
import numpy as np
import thermosteam as tmo
from thermosteam import equilibrium as eq
from thermo import unifac as tu
from numpy.testing import assert_allclose
from thermosteam.base import SparseVector

# %% Utilities

def get_unifac_models():
    return [
        # Activity coefficient class, group name, subgroups, interaction parameters, thermo version
        (eq.UNIFACActivityCoefficients, 'UNIFAC', tu.UFSG, 'UFIP', 0),
        (eq.ModifiedUNIFACActivityCoefficients, 'Dortmund', tu.DOUFSG, 'DOUFIP2016', 1),
    ]

def get_activity_models():
    return [
        eq.UNIFACActivityCoefficients,
        eq.ModifiedUNIFACActivityCoefficients,
        eq.PR78ActivityCoefficients,
        eq.SRKActivityCoefficients,
    ]

def get_cases():
    return [
        # Chemicals, molar fractions, temperature
        (['Water', 'Ethanol'], [0.5, 0.5], 350.),
        (['Water', 'Ethanol', 'Acetone'], [0.2, 0.5, 0.3], 320.),
        (['Hexane', 'Ethanol'], [0.7, 0.3], 300.),
    ]

def thermo_unifac(chemicals, x, T, group_name, subgroups, interactions, version):
    return tu.UNIFAC.from_subgroups(
        T=T, xs=x,
        chemgroups=[dict(getattr(i, group_name)) for i in chemicals],
        subgroups=subgroups,
        interaction_data=getattr(tu, interactions),
        version=version,
    )

def central_difference(f, x, h):
    return (f(x + h) - f(x - h)) / (2. * h)

def water_ethanol_acetone_mixture(Gamma):
    chemicals = tmo.Chemicals(['Water', 'Ethanol', 'Acetone', 'O2'], cache=True)
    mixture = tmo.GibbsExcessMixture.from_chemicals(chemicals, Gamma)
    mol = np.array([20., 15., 10., 0.])
    return chemicals, mixture, mol

# %% Excess properties

def test_gibbs_excess_mixture_excess_properties():
    # Excess Gibbs free energy, enthalpy, entropy, and heat capacity
    # (molar basis) are equal to thermo's UNIFAC values
    P = 101325.
    for Gamma, group_name, subgroups, interactions, version in get_unifac_models():
        for IDs, x, T in get_cases():
            chemicals = tmo.Chemicals(IDs, cache=True)
            ref = thermo_unifac(chemicals, x, T, group_name, subgroups, interactions, version)
            mixture = tmo.GibbsExcessMixture.from_chemicals(chemicals, Gamma)
            msg = f"{Gamma.__name__}: {IDs}"
            assert_allclose(mixture._GE(SparseVector(x), T, P), ref.GE(), rtol=1e-12, err_msg=msg)
            assert_allclose(mixture._HE(SparseVector(x), T, P), ref.HE(), rtol=1e-12, err_msg=msg)
            assert_allclose(mixture._SE(SparseVector(x), T, P), ref.SE(), rtol=1e-12, err_msg=msg)
            assert_allclose(mixture.CnE(x, T, P), ref.CpE(), rtol=1e-12, err_msg=msg)
            # Excess properties are extensive
            mol = 10. * np.array(x)
            assert_allclose(mixture._HE(SparseVector(mol), T, P), 10. * ref.HE(), rtol=1e-12, err_msg=msg)

def test_gibbs_excess_mixture_excess_property_consistency():
    # g^E = h^E - T s^E and c_p^E = d h^E / dT
    T = 320.
    P = 101325.
    for Gamma in get_activity_models():
        chemicals, mixture, mol = water_ethanol_acetone_mixture(Gamma)
        msg = Gamma.__name__
        assert_allclose(
            mixture._GE(SparseVector(mol), T, P),
            mixture._HE(SparseVector(mol), T, P) - T * mixture._SE(SparseVector(mol), T, P),
            rtol=1e-12, err_msg=msg,
        )
        HE = lambda T: mixture._HE(SparseVector(mol), T, P)
        assert_allclose(mixture.CnE(mol, T, P), central_difference(HE, T, 1e-3), rtol=1e-6, err_msg=msg)
        # Excess enthalpy is consistent with the temperature derivative of
        # the excess Gibbs free energy (Gibbs-Helmholtz): h^E = -T^2 d(g^E/T)/dT
        GE_T = lambda T: mixture._GE(SparseVector(mol), T, P) / T
        assert_allclose(mixture._HE(SparseVector(mol), T, P), -T * T * central_difference(GE_T, T, 1e-3), rtol=1e-6, err_msg=msg)

def test_gibbs_excess_mixture_partial_molar_excess_enthalpies():
    T = 320.
    P = 101325.
    for Gamma in get_activity_models():
        chemicals, mixture, mol = water_ethanol_acetone_mixture(Gamma)
        msg = Gamma.__name__
        h = mixture.dh_dep_dzs('l', mol, T, P)
        # Partial molar excess enthalpies are derivatives of the total excess
        # enthalpy with respect to moles
        for i in range(3):
            dmol = np.zeros(4)
            dmol[i] = 1e-4
            HE = lambda m: mixture._HE(SparseVector(mol + m * dmol / 1e-4), T, P)
            assert_allclose(h[i], central_difference(HE, 0., 1e-4), rtol=1e-6, err_msg=msg)
        # Euler's theorem: h^E = sum_i(x_i * h_i^E)
        assert_allclose((mol * h).sum(), mixture._HE(SparseVector(mol), T, P), rtol=1e-10, err_msg=msg)
        # Absent chemicals and non-liquid phases have no excess enthalpy
        assert h[3] == 0., msg
        assert (mixture.dh_dep_dzs('g', mol, T, P) == 0.).all(), msg

# %% Mixture properties

def test_gibbs_excess_mixture_properties():
    T = 320.
    P = 101325.
    for Gamma in get_activity_models():
        chemicals, mixture, mol = water_ethanol_acetone_mixture(Gamma)
        ideal = tmo.IdealMixture.from_chemicals(chemicals)
        msg = Gamma.__name__
        # Liquid enthalpy, entropy, and heat capacity include excess properties
        for phase in ('l', 'L'):
            assert_allclose(mixture.H(phase, mol, T, P), ideal.H(phase, mol, T, P) + mixture._HE(SparseVector(mol), T, P), rtol=1e-12, err_msg=msg)
            assert_allclose(mixture.S(phase, mol, T, P), ideal.S(phase, mol, T, P) + mixture._SE(SparseVector(mol), T, P), rtol=1e-12, err_msg=msg)
            assert_allclose(mixture.Cn(phase, mol, T, P), ideal.Cn(phase, mol, T, P) + mixture.CnE(mol, T, P), rtol=1e-12, err_msg=msg)
        # Other phases and properties are ideal
        assert mixture.H('g', mol, T, P) == ideal.H('g', mol, T, P), msg
        assert mixture.S('g', mol, T, P) == ideal.S('g', mol, T, P), msg
        assert mixture.Cn('g', mol, T, P) == ideal.Cn('g', mol, T, P), msg
        assert_allclose(mixture.V('l', mol, T, P), ideal.V('l', mol, T, P), rtol=1e-14, err_msg=msg)
        assert mixture.Hvap(mol, T, P) == ideal.Hvap(mol, T, P), msg
        # Heat capacity is consistent with enthalpy
        H = lambda T: mixture.H('l', mol, T, P)
        assert_allclose(mixture.Cn('l', mol, T, P), central_difference(H, T, 1e-3), rtol=1e-8, err_msg=msg)

def test_gibbs_excess_mixture_pure_components():
    T = 320.
    P = 101325.
    for Gamma in get_activity_models():
        chemicals, mixture, mol = water_ethanol_acetone_mixture(Gamma)
        pure = np.array([0., 5., 0., 0.])
        assert mixture._GE(SparseVector(pure), T, P) == 0.
        assert mixture._HE(SparseVector(pure), T, P) == 0.
        assert mixture._SE(SparseVector(pure), T, P) == 0.
        assert mixture.CnE(pure, T, P) == 0.

def test_gibbs_excess_mixture_sparse_flows():
    # Results with sparse molar flows (as in streams) are the same as with arrays
    T = 320.
    P = 101325.
    chemicals, mixture, mol = water_ethanol_acetone_mixture(eq.ModifiedUNIFACActivityCoefficients)
    sparse = SparseVector(mol)
    assert_allclose(mixture.CnE(sparse, T, P), mixture.CnE(mol, T, P), rtol=1e-14)
    assert_allclose(mixture.dh_dep_dzs('l', sparse, T, P), mixture.dh_dep_dzs('l', mol, T, P), rtol=1e-14)
    for name in ('H', 'S', 'Cn'):
        assert_allclose(getattr(mixture, name)('l', sparse, T, P), getattr(mixture, name)('l', mol, T, P), rtol=1e-14)

def test_gibbs_excess_mixture_in_streams():
    chemicals = tmo.Chemicals(['Water', 'Ethanol'], cache=True)
    mixture = tmo.GibbsExcessMixture.from_chemicals(chemicals, eq.ModifiedUNIFACActivityCoefficients)
    tmo.settings.set_thermo(tmo.Thermo(chemicals, mixture=mixture, pkg='Dortmund-UNIFAC'))
    assert tmo.settings.thermo.mixture is mixture
    # Mixing water and ethanol is exothermic near room temperature
    # (negative excess enthalpy), so adiabatic mixing warms the stream
    water = tmo.Stream(None, Water=50, T=298.15)
    ethanol = tmo.Stream(None, Ethanol=50, T=298.15)
    mixed = tmo.Stream(None)
    mixed.mix_from([water, ethanol])
    assert mixture._HE(SparseVector(mixed.mol), 298.15, 101325.) < 0.
    assert mixed.T > 298.15
    assert_allclose(mixed.H, water.H + ethanol.H, atol=1e-6) # Pure streams are at the reference state (H ~ 0)
    # Temperature from enthalpy
    stream = tmo.Stream(None, Water=30, Ethanol=20, T=300)
    H = stream.H
    stream.H = H + 1e5
    assert_allclose(stream.H, H + 1e5, rtol=1e-8)
    # Vapor-liquid equilibrium at given enthalpy and entropy
    stream = tmo.Stream(None, Water=30, Ethanol=20, T=300)
    H = stream.H
    stream.vle(H=H + 5e5, P=101325)
    assert_allclose(stream.H, H + 5e5, rtol=1e-8)
    assert 0. < stream.vapor_fraction < 1.

# %% Mixing rules

def get_nonideal_mixtures(chemicals):
    return [
        tmo.GibbsExcessMixture.from_chemicals(chemicals, eq.ModifiedUNIFACActivityCoefficients),
        tmo.PRMixture.from_chemicals(chemicals),
    ]

def test_mixing_rules():
    # Transport and interfacial properties match the mixing rules
    # implemented in the chemicals library
    from chemicals import viscosity as cv, thermal_conductivity as ck, interface as ci
    chemicals = tmo.Chemicals(['Water', 'Ethanol', 'Methanol', 'O2'], cache=True)
    x = np.array([0.3, 0.4, 0.2, 0.1])
    T = 330.
    P = 101325.
    MWs = [i.MW for i in chemicals]
    Vls = [i.V('l', T, P) for i in chemicals]
    for mixture in get_nonideal_mixtures(chemicals):
        msg = type(mixture).__name__
        mus = [i.mu('l', T, P) for i in chemicals]
        kappas = [i.kappa('l', T, P) for i in chemicals]
        assert_allclose(mixture.mu('l', x, T, P), np.exp((x * np.log(mus)).sum()), rtol=1e-12, err_msg=msg)
        assert_allclose(mixture.kappa('l', x, T, P), ck.DIPPR9I(list(x), Vls, kappas), rtol=1e-12, err_msg=msg)
        mus = [i.mu('g', T, P) for i in chemicals]
        kappas = [i.kappa('g', T, P) for i in chemicals]
        assert_allclose(mixture.mu('g', x, T, P), cv.Wilke(list(x), mus, MWs), rtol=1e-12, err_msg=msg)
        # Mason-Saxena coefficients are the Wilke coefficients
        phis = [[(1 + (mui / muj)**0.5 * (Mj / Mi)**0.25)**2 / (8 * (1 + Mi / Mj))**0.5
                 for muj, Mj in zip(mus, MWs)] for mui, Mi in zip(mus, MWs)]
        kappa = sum([x[i] * kappas[i] / (np.array(phis[i]) * x).sum() for i in range(4)])
        assert_allclose(mixture.kappa('g', x, T, P), kappa, rtol=1e-12, err_msg=msg)
        sigmas = [i.sigma(T) for i in chemicals]
        assert_allclose(
            mixture.sigma(x, T, P),
            ci.Winterfeld_Scriven_Davis(list(x), sigmas, [1 / i for i in Vls]),
            rtol=1e-12, err_msg=msg
        )

def test_mixing_rules_consistency():
    chemicals = tmo.Chemicals(['Water', 'Ethanol', 'O2'], cache=True)
    T = 330.
    P = 101325.
    x = np.array([0.5, 0.5, 0.])
    ideal = tmo.IdealMixture.from_chemicals(chemicals)
    for mixture in get_nonideal_mixtures(chemicals):
        msg = type(mixture).__name__
        for phase in ('l', 'g'):
            # Molar volumes are homogeneous of degree one in moles (as in the ideal mixture)
            assert_allclose(mixture.V(phase, 5 * x, T, P), 5 * mixture.V(phase, x, T, P), rtol=1e-10, err_msg=msg)
            for name in ('mu', 'kappa', 'V'):
                f = getattr(mixture, name)
                # Sparse molar data gives the same result
                assert_allclose(f(phase, tmo.base.SparseVector(x), T, P), f(phase, x, T, P), rtol=1e-14, err_msg=msg)
            for name in ('mu', 'kappa'):
                # Mixing rules take normalized compositions, so multi-phase
                # properties are phase-fraction weighted sums
                f = getattr(mixture, name)
                xf = getattr(mixture, 'x' + name)
                other_phase = 'L' if phase == 'l' else 'l'
                y = np.array([0.2, 0.7, 0.1])
                assert_allclose(
                    xf([(phase, 0.3 * x), (other_phase, 0.7 * y)], T, P),
                    0.3 * f(phase, x, T, P) + 0.7 * f(other_phase, y, T, P),
                    rtol=1e-12, err_msg=msg
                )
            for name in ('mu', 'kappa'):
                # Pure components are not affected by mixing rules
                pure = np.array([0., 2., 0.])
                f = getattr(mixture, name)
                assert f(phase, pure, T, P) == getattr(ideal, name)(phase, pure, T, P), msg
        # Trace dissolved gases (with extrapolated liquid properties above
        # their critical temperature) do not dominate liquid properties
        trace = np.array([0.5, 0.5 - 1e-5, 1e-5])
        for name in ('mu', 'kappa'):
            f = getattr(mixture, name)
            assert_allclose(f('l', trace, T, P), f('l', x, T, P), rtol=1e-3, err_msg=msg)
        assert_allclose(mixture.sigma(trace, T, P), mixture.sigma(x, T, P), rtol=1e-3, err_msg=msg)
        # Mixtures of water and ethanol have lower thermal conductivities and
        # surface tensions than predicted by molar weighting
        assert mixture.kappa('l', x, T, P) < ideal.kappa('l', x, T, P), msg
        assert mixture.sigma(x, T, P) < ideal.sigma(x, T, P), msg

def test_eos_mixture_gas_volume():
    from thermo import PRMIX
    # Gas molar volumes are given by the equation of state
    chemicals = tmo.Chemicals(['Water', 'Ethanol', 'Methane'], cache=True)
    mixture = tmo.PRMixture.from_chemicals(chemicals)
    x = np.array([0.1, 0.1, 0.8])
    T = 450.
    for P in (101325., 2e6):
        data = tmo.ChemicalData(chemicals)
        kijs = tmo.equilibrium.get_kijs('ChemSep PR', chemicals)
        ref = PRMIX(Tcs=data.Tcs, Pcs=data.Pcs, omegas=data.omegas, kijs=kijs, T=T, P=P, zs=list(x))
        assert_allclose(mixture.V('g', x, T, P), ref.V_g, rtol=1e-12)
        assert_allclose(mixture.V('g', 2 * x, T, P), 2 * ref.V_g, rtol=1e-12)
    # Liquid molar volumes follow Amagat's law
    ideal = tmo.IdealMixture.from_chemicals(chemicals)
    assert_allclose(mixture.V('l', x, 300., 101325.), ideal.V('l', x, 300., 101325.), rtol=1e-14)

def test_eos_mixture_with_other_chemicals():
    # Chemicals not in the equation of state (e.g., solids) contribute ideally 
    # and do not change the departures of the other chemicals
    chemicals = tmo.Chemicals([tmo.Chemical('Glucose', phase='s'), 'Propane', 'Butane'], cache=True)
    chemicals.compile()
    eos_chemicals = tmo.Chemicals(['Propane', 'Butane'], cache=True)
    eos_chemicals.compile()
    mol = np.array([0.2, 0.5, 0.3])
    for energy in (None, 'Lee-Kesler'):
        mixture = tmo.PRMixture.from_chemicals(chemicals, energy=energy)
        eos_mixture = tmo.PRMixture.from_chemicals(eos_chemicals, energy=energy)
        assert mixture.energy == energy
        assert [i.ID for _, i in mixture.eos_chemical_index.values()] == ['Propane', 'Butane']
        for phase, T, P in [('g', 400., 5e5), ('l', 280., 20e5)]:
            for name in ('H', 'S', 'Cn'):
                departure = getattr(eos_mixture, name)(phase, mol[1:], T, P) - getattr(eos_mixture, name + '_ideal')(phase, mol[1:], T, P)
                ideal = getattr(mixture, name + '_ideal')(phase, mol, T, P)
                assert_allclose(getattr(mixture, name)(phase, mol, T, P), ideal + departure, rtol=1e-12, err_msg=f'{energy} {name} {phase}')
            assert_allclose(mixture.dh_dep_dzs(phase, mol, T, P), [0., *eos_mixture.dh_dep_dzs(phase, mol[1:], T, P)], rtol=1e-12)

def test_eos_mixture_subset():
    # A subset of a thermodynamic property package keeps the chemicals in the 
    # equation of state, the method for departure energies, and the reference
    # of liquids
    chemicals = tmo.Chemicals([tmo.Chemical('Glucose', phase='s'), 'Propane', 'Butane', 'Pentane'], cache=True)
    for ideal_gas_reference in (False, True):
        mixture = tmo.PR78Mixture.from_chemicals(chemicals, energy='Lee-Kesler', ideal_gas_reference=ideal_gas_reference)
        thermo = tmo.Thermo(chemicals, mixture, pkg='PR')
        subset = thermo.subset(['Glucose', 'Butane', 'Pentane'])
        assert type(subset.mixture) is tmo.PR78Mixture
        assert subset.mixture.energy == 'Lee-Kesler'
        assert subset.mixture.ideal_gas_reference == ideal_gas_reference
        assert [i.ID for _, i in subset.mixture.eos_chemical_index.values()] == ['Butane', 'Pentane']
        mol = np.array([0.2, 0.5, 0.3])
        for phase, T, P in [('g', 420., 5e5), ('l', 300., 20e5)]:
            assert_allclose(subset.mixture.H(phase, mol, T, P), thermo.mixture.H(phase, np.array([0.2, 0., 0.5, 0.3]), T, P), rtol=1e-12)

def test_gibbs_excess_mixture_gas_volume():
    # Molar volumes follow Amagat's law (no excess volume)
    chemicals = tmo.Chemicals(['Water', 'Ethanol', 'CO2', 'N2'], cache=True)
    mixture = tmo.GibbsExcessMixture.from_chemicals(chemicals, eq.ModifiedUNIFACActivityCoefficients)
    ideal = tmo.IdealMixture.from_chemicals(chemicals)
    x = np.array([0.3, 0.2, 0.3, 0.2])
    for P in (101325., 1e6):
        assert_allclose(mixture.V('g', x, 400., P), ideal.V('g', x, 400., P), rtol=1e-14)
        assert_allclose(mixture.V('g', 2 * x, 400., P), 2 * mixture.V('g', x, 400., P), rtol=1e-12)
    assert_allclose(mixture.V('l', x, 300., 101325.), ideal.V('l', x, 300., 101325.), rtol=1e-14)

if __name__ == '__main__':
    test_gibbs_excess_mixture_excess_properties()
    test_gibbs_excess_mixture_excess_property_consistency()
    test_gibbs_excess_mixture_partial_molar_excess_enthalpies()
    test_gibbs_excess_mixture_properties()
    test_gibbs_excess_mixture_pure_components()
    test_gibbs_excess_mixture_sparse_flows()
    test_gibbs_excess_mixture_in_streams()
    test_mixing_rules()
    test_mixing_rules_consistency()
    test_eos_mixture_gas_volume()
    test_eos_mixture_with_other_chemicals()
    test_eos_mixture_subset()
    test_gibbs_excess_mixture_gas_volume()
