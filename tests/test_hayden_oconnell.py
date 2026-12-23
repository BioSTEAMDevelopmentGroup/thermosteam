# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2026, Yoel Cortes-Pena <yoelcortes@gmail.com>
#
# This module is under the UIUC open-source license. See
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
Tests for the Hayden-O'Connell equation of state: second virial coefficients
against an independent correlation, the dimerization of acetic acid vapor
against measurements, the limits and thermodynamic consistency of the virial
equation and the chemical theory, and the mixture and equilibrium classes.
"""
import numba
import numpy as np
import thermosteam as tmo
from thermosteam import hayden_oconnell as hoc
from thermosteam.hayden_oconnell import HaydenOConnell
from thermosteam.constants import R
from chemicals.virial import BVirial_Tsonopoulos
from numpy.testing import assert_allclose

def vapor(IDs, **kwargs):
    chemicals = tmo.Chemicals(IDs, cache=True)
    return HaydenOConnell(**HaydenOConnell.parameters(chemicals), **kwargs)

def departure_gibbs_energy(eos, T, P, n):
    # Departure Gibbs energy over RT of `n` moles [mol]
    n = np.asarray(n, float)
    eos = eos.to_TP_zs(T, P, n / n.sum())
    return n @ eos.lnphis_g

def test_second_virial_coefficients_of_nonpolar_gases():
    # The correlation of Tsonopoulos (AIChE J. 1974, 20 (2), 263-272), as 
    # implemented in the `chemicals` package, is independent of that of
    # Hayden and O'Connell (it is based on the acentric factor) and
    # represents the measurements of nonpolar gases well
    for ID in ('Methane', 'Propane', 'Hexane', 'Nitrogen', 'Benzene'):
        chemical = tmo.Chemical(ID, cache=True)
        eos = vapor([ID])
        for Tr in (0.6, 0.8, 1., 1.2):
            T = Tr * chemical.Tc
            B = eos.to_TP(T, 101325.).V_g - R * T / 101325.
            B_Tsonopoulos = BVirial_Tsonopoulos(T, chemical.Tc, chemical.Pc, chemical.omega)
            assert_allclose(B, B_Tsonopoulos, rtol=0.11, atol=5e-6)

def test_virial_equation():
    T = 350.
    P = 2e5
    y = np.array([0.2, 0.5, 0.3])
    eos = vapor(['Water', 'Ethanol', 'Hexane'], T=T, P=P, zs=y)
    assert not eos.chemical_theory
    BF, dBF, d2BF, BD, dBD, d2BD = hoc.virial_coefficients(T, *eos.pair_parameters)
    B = BF + BD
    assert_allclose(B, B.T)
    B_mix = y @ B @ y
    assert_allclose(eos.Z_g, 1. + B_mix * P / (R * T), rtol=1e-12)
    assert_allclose(eos.lnphis_g, (2. * B @ y - B_mix) * P / (R * T), rtol=1e-12)

    # Each pure vapor follows its own second virial coefficient
    for i, pure in enumerate(eos.pures()):
        assert_allclose(pure.Z_g, 1. + B[i, i] * P / (R * T), rtol=1e-12)
        assert_allclose(np.log(pure.phi_g), B[i, i] * P / (R * T), rtol=1e-12)

    # At a tenth of the pressure, the departure from an ideal gas is a tenth
    low = eos.to_TP(T, 0.1 * P)
    assert_allclose(low.Z_g - 1., 0.1 * (eos.Z_g - 1.), rtol=1e-12)
    assert_allclose(low.H_dep_g, 0.1 * eos.H_dep_g, rtol=1e-12)

def check_thermodynamic_consistency(eos, T, P, y):
    # All properties follow from the departure Gibbs energy, G = RT sum(n_i ln(phi_i)):
    # ln(phi_i) = d(G/RT)/dn_i, H = -RT^2 d(G/RT)/dT, V - RT/P = dG/dP, 
    # S = (H - G)/T, Cp = dH/dT, and partial molar H_i = -RT^2 d(ln(phi_i))/dT
    eos = eos.to_TP_zs(T, P, y)
    G_RT = departure_gibbs_energy(eos, T, P, y)
    dn = 1e-6
    lnphis = np.array([
        (departure_gibbs_energy(eos, T, P, y + dn * unit) - departure_gibbs_energy(eos, T, P, y - dn * unit)) / (2. * dn)
        for unit in np.eye(len(y))
    ])
    assert_allclose(eos.lnphis_g, lnphis, rtol=1e-6, atol=1e-9)
    dT = 1e-2
    high = eos.to_TP(T + dT, P)
    low = eos.to_TP(T - dT, P)
    assert_allclose(eos.H_dep_g, -R * T * T * (y @ high.lnphis_g - y @ low.lnphis_g) / (2. * dT), rtol=1e-6)
    assert_allclose(eos.dH_dep_dzs(), -R * T * T * (high.lnphis_g - low.lnphis_g) / (2. * dT), rtol=1e-6)
    assert_allclose(y @ eos.dH_dep_dzs(), eos.H_dep_g, rtol=1e-10)
    assert_allclose(eos.Cp_dep_g, (high.H_dep_g - low.H_dep_g) / (2. * dT), rtol=1e-6)
    assert_allclose(eos.S_dep_g, eos.H_dep_g / T - R * G_RT, rtol=1e-10)
    dP = 1e-3 * P
    high = eos.to_TP(T, P + dP)
    low = eos.to_TP(T, P - dP)
    assert_allclose(eos.V_g - R * T / P, R * T * (y @ high.lnphis_g - y @ low.lnphis_g) / (2. * dP), rtol=1e-6)

def test_thermodynamic_consistency():
    y = np.array([0.2, 0.5, 0.3])
    virial = vapor(['Water', 'Ethanol', 'Hexane'], zs=y)
    assert not virial.chemical_theory
    chemical_theory = vapor(['AceticAcid', 'Water', 'Ethanol'], zs=y)
    assert chemical_theory.chemical_theory
    for eos in (virial, chemical_theory):
        for T, P in [(320., 2e4), (390., 101325.), (450., 5e5)]:
            check_thermodynamic_consistency(eos, T, P, y)
            
    # Pure vapors and any composition
    for ID in ('Water', 'AceticAcid'):
        check_thermodynamic_consistency(vapor([ID]), 390., 101325., np.array([1.]))
    check_thermodynamic_consistency(chemical_theory, 390., 101325., np.array([0.98, 0.01, 0.01]))
    check_thermodynamic_consistency(chemical_theory, 390., 101325., np.array([1e-6, 0.5, 0.5 - 1e-6]))

def test_dimerization_of_pure_vapor():
    # A pure vapor of monomers, M, and dimers, D, in equilibrium, 
    # K = phi_D z_D / (phi_M z_M)^2 / P, has an explicit solution
    T = 391.05
    P = 101325.
    eos = vapor(['AceticAcid'], T=T, P=P)
    assert eos.chemical_theory
    BF, dBF, d2BF, BD, dBD, d2BD = [i[0, 0] for i in hoc.virial_coefficients(T, *eos.pair_parameters)]
    K = -BD / (R * T) # Eq. 31 of Hayden and O'Connell
    phi = np.exp(BF * P / (R * T)) # Monomers and dimers have the same free contribution
    KP = K * P * phi
    z = (np.sqrt(1. + 4. * KP) - 1.) / (2. * KP) # KP z^2 + z - 1 = 0
    assert_allclose(eos.true_monomer_fractions, [z], rtol=1e-10)
    assert_allclose(eos.phi_g, z * phi, rtol=1e-10)
    true_moles = 1. / (2. - z) # Per mole of acetic acid
    assert_allclose(eos.Z_g, true_moles * (1. + BF * P / (R * T)), rtol=1e-10)

def test_dimerization_of_acetic_acid_against_measurements():
    # Standard enthalpy and entropy of dimerization of acetic acid vapor from
    # thermal conductivity measurements between 350 and 415 K (Frurip, D. J.; 
    # Curtiss, L. A.; Blander, M. J. Am. Chem. Soc. 1980, 102 (8), 2610-2616):
    # -14.64 kcal/mol and -35.50 cal/mol/K (standard state of 1 atm)
    calorie = 4.184
    dH = -14.64e3 * calorie
    dS = -35.50 * calorie
    eos = vapor(['AceticAcid'])
    T = 380.
    dT = 1e-2
    K_low, K, K_high = [
        -hoc.virial_coefficients(T, *eos.pair_parameters)[3][0, 0] * 101325. / (R * T) # 1/atm; Eq. 31 of Hayden and O'Connell
        for T in (T - dT, T, T + dT)
    ]
    dlnK_dT = (np.log(K_high) - np.log(K_low)) / (2. * dT)
    assert_allclose(R * T * T * dlnK_dT, dH, rtol=0.05)
    assert_allclose(np.log(K), (T * dS - dH) / (R * T), atol=0.4)

def test_chemical_theory_limits():
    T = 390.
    y = np.array([0.3, 0.5, 0.2])
    IDs = ['AceticAcid', 'Water', 'Ethanol']
    eos = vapor(IDs, zs=y)
    virial = vapor(IDs, zs=y, association_threshold=5.)
    assert eos.chemical_theory and not virial.chemical_theory
    
    # Ideal gas at zero pressure
    P = 1e-6
    ideal_gas = eos.to_TP(T, P)
    assert_allclose(ideal_gas.Z_g, 1., rtol=1e-6)
    assert_allclose(ideal_gas.lnphis_g, 0., atol=1e-6)
    assert_allclose(ideal_gas.true_monomer_fractions, y, rtol=1e-6)
    
    # Virial equation at low pressure (with the same second virial 
    # coefficients, including those of unlike pairs)
    P = 1.
    eos = eos.to_TP(T, P)
    virial = virial.to_TP(T, P)
    assert_allclose(eos.Z_g - 1., virial.Z_g - 1., rtol=1e-3)
    assert_allclose(eos.lnphis_g, virial.lnphis_g, rtol=1e-3)
    assert_allclose(eos.H_dep_g, virial.H_dep_g, rtol=1e-3)
    
    # Chemicals in monomers and dimers add up to the composition
    P = 101325.
    eos = eos.to_TP(T, P)
    z = eos.true_monomer_fractions
    BF, dBF, d2BF, BD, dBD, d2BD = hoc.virial_coefficients(T, *eos.pair_parameters)
    k, dk, phi_ratio = hoc.dimerization_coefficients(T, P, BF, dBF, BD, dBD)
    dimers = 0.5 * k * z[:, None] * z # True mole fraction of each pair, counted twice off the diagonal
    assert_allclose(z.sum() + dimers.sum(), 1., rtol=1e-10)
    apparent = z + 2 * dimers.sum(axis=1)
    assert_allclose(apparent / apparent.sum(), y, rtol=1e-10)
    
    # Dimers are in equilibrium, K_ij = phi_ij z_ij / (phi_i z_i phi_j z_j P),
    # where an unlike dimer forms twice as easily as a like dimer for the 
    # same second virial coefficient
    phi = np.exp(np.diag(BF) * P / (R * T))
    phi_dimers = np.exp(BF * P / (R * T))
    z_dimers = dimers * (2. - np.eye(3))
    K = phi_dimers * z_dimers / (phi[:, None] * z[:, None] * phi * z * P)
    assert_allclose(K, -(2. - np.eye(3)) * BD / (R * T), rtol=1e-10)

def test_conditions_without_vapor():
    # Phase equilibrium solvers may evaluate fugacity coefficients far from 
    # any vapor (e.g., at the lower bound of a dew point temperature); 
    # properties remain finite
    IDs = ['AceticAcid', 'Water', 'Ethanol', 'Hexane']
    for zs in ([0.3, 0.5, 0.2, 0.], [0., 0.5, 0.3, 0.2], [1.5, -0.2, -0.4, 0.1]):
        eos = vapor(IDs, zs=zs)
        for T in (15., 50., 150.):
            for P in (1e3, 101325., 1e6):
                eos = eos.to_TP(T, P)
                assert np.isfinite(eos.lnphis_g).all()
                assert np.isfinite([eos.V_g, eos.H_dep_g, eos.S_dep_g, eos.Cp_dep_g]).all()
    
    # Negative fractions are taken as zero
    a = vapor(IDs, zs=[1.5, -0.2, -0.4, 0.1], T=390., P=101325.)
    b = vapor(IDs, zs=[1.5, 0., 0., 0.1], T=390., P=101325.)
    assert_allclose(a.lnphis_g, b.lnphis_g, rtol=1e-12)

def test_association_and_solvation_parameters():
    # Values in Prausnitz et al., Computer Calculations for Multicomponent
    # Vapor-Liquid and Liquid-Liquid Equilibria (1980), as listed in ChemSep
    chemicals = tmo.Chemicals(['AceticAcid', 'Water', 'Ethanol', 'Hexane'], cache=True)
    etas = tmo.equilibrium.Hayden_OConnell_etas(chemicals)
    assert etas == [[4.5, 2.5, 2.5, 0.], [2.5, 1.7, 1.55, 0.], [2.5, 1.55, 1.4, 0.], [0., 0., 0., 0.]]

def test_default_parameters_by_chemical_class():
    # Chemicals that are not listed take the parameters of their chemical
    # classes; a hydroxy acid associates as an acid and a hydroxy ester as 
    # an alcohol (the strongest interaction of their groups)
    chemicals = tmo.Chemicals(['LacticAcid', 'MethylLactate', 'Water', 'Methanol', 'SuccinicAcid', 'Hexane'], cache=True)
    assert tmo.equilibrium.Hayden_OConnell_etas(chemicals) == [
        [4.5, 2.5, 2.5, 2.5, 4.5, 0.],
        [2.5, 1.55, 1.55, 1.55, 2.5, 0.],
        [2.5, 1.55, 1.7, 1.55, 2.5, 0.],
        [2.5, 1.55, 1.55, 1.63, 2.5, 0.],
        [4.5, 2.5, 2.5, 2.5, 4.5, 0.],
        [0., 0., 0., 0., 0., 0.],
    ]
    
    # The defaults are the values of all listed pairs of the same classes,
    # except for the association parameters of alcohols and methyl acetate
    from thermosteam.equilibrium import interaction_parameters as ip
    listed = [
        'FormicAcid', 'AceticAcid', 'PropionicAcid', 'MethylAcetate', 'EthylAcetate', 
        'ButylAcetate', 'Methanol', 'Ethanol', 'Propanol', 'Isopropanol', 'Butanol', 
        'Isobutanol', '2-Butanol', 'Tert-Butanol', 'Cyclohexanol', 'EthyleneGlycol', 'Water',
    ]
    chemicals = tmo.Chemicals(listed, cache=True)
    classes = [
        [name for name, groups in ip.Hayden_OConnell_class_groups.items() if not groups.isdisjoint(i.UNIFAC)]
        for i in chemicals
    ]
    assert all([len(i) == 1 for i in classes])
    etas = np.array(tmo.equilibrium.Hayden_OConnell_etas(chemicals))
    assert (etas > 0.).all() # All pairs are listed
    defaults = np.array([
        [ip.Hayden_OConnell_class_etas[tuple(sorted([a, b]))] for b, in classes]
        for a, in classes
    ])
    different = np.argwhere(etas != defaults)
    assert (different[:, 0] == different[:, 1]).all() # Only association parameters
    assert set([listed[i] for i in different[:, 0]]) == {
        'MethylAcetate', 'Methanol', 'Ethanol', 'Propanol', 'Isopropanol', 
        'Butanol', 'Isobutanol', '2-Butanol', 'Tert-Butanol',
    }

def test_radii_of_gyration():
    # Radii of chemicals in the ChemSep databank are preferred (e.g., 
    # 0.615 Angstrom for water, as in Prausnitz et al.), followed by those 
    # computed for chemicals without data
    chemicals = tmo.Chemicals(['Water', 'LacticAcid'], cache=True)
    assert_allclose(HaydenOConnell.parameters(chemicals)['radii_of_gyration'], [0.615e-10, 3.26e-10])
    
def test_fugacity_coefficients_and_equilibrium():
    chemicals = tmo.Chemicals(['AceticAcid', 'Water'], cache=True)
    Phi = tmo.equilibrium.HaydenOConnellFugacityCoefficients
    y = np.array([0.4, 0.6])
    T = 380.
    P = 101325.
    eos = HaydenOConnell(**HaydenOConnell.parameters(chemicals), T=T, P=P, zs=y)
    assert_allclose(Phi(chemicals, 'g')(y, T, P), np.exp(eos.lnphis_g), rtol=1e-12)
    assert_allclose(Phi(chemicals, 'l')(y, T, P), 1.)
    
    # With the fugacity coefficients of the saturated vapors, pure liquids
    # boil at their vapor pressures
    thermo = tmo.Thermo(chemicals, pkg='Hayden-OConnell')
    assert thermo.Phi is Phi
    assert thermo.PCF is tmo.equilibrium.HaydenOConnellPoyintingCorrectionFactors
    assert thermo.mixture.Gamma is None
    for chemical in chemicals:
        stream = tmo.Stream(None, P=P, thermo=thermo, **{chemical.ID: 1.})
        assert_allclose(stream.bubble_point_at_P().T, chemical.Tb, rtol=1e-6)
        assert_allclose(stream.dew_point_at_P().T, chemical.Tb, rtol=1e-6)
    saturated_vapors = HaydenOConnell(**HaydenOConnell.parameters(chemicals)).pures()
    Psats = [chemical.Psat(T) for chemical in chemicals]
    assert_allclose(
        thermo.PCF(chemicals)(T, 1.), # Without Poyinting correction
        [eos.to_TP(T, Psat).phi_g for eos, Psat in zip(saturated_vapors, Psats)],
        rtol=1e-12,
    )
    
    # Above the critical point there is no saturated vapor; vapor pressures 
    # extrapolated by a solver are limited to the critical pressure
    T = 800.
    acetic_acid, water = saturated_vapors
    assert_allclose(
        thermo.PCF(chemicals)(T, 1., np.array([1e30, 1e12])),
        [acetic_acid.to_TP(T, chemicals.AceticAcid.Pc).phi_g, water.to_TP(T, chemicals.Water.Pc).phi_g],
        rtol=1e-12,
    )

def test_mixture():
    chemicals = tmo.Chemicals(['AceticAcid', 'Water', 'CO2'], cache=True)
    mixture = tmo.HaydenOConnellMixture.from_chemicals(chemicals)
    mol = np.array([0.3, 0.5, 0.2])
    P = 101325.
    
    # Gas energies follow the equation of state
    T = 400.
    dT = 1e-2
    assert_allclose(
        mixture.Cn('g', mol, T, P), 
        (mixture.H('g', mol, T + dT, P) - mixture.H('g', mol, T - dT, P)) / (2. * dT),
        rtol=1e-6,
    )
    eos = HaydenOConnell(**HaydenOConnell.parameters(chemicals), T=T, P=P, zs=mol)
    assert_allclose(mixture.V('g', mol, T, P), eos.V_g, rtol=1e-12)
    dn = 1e-6
    partial_enthalpies = np.array([
        (mixture.H('g', mol + dn * unit, T, P) - mixture.H('g', mol - dn * unit, T, P)) / (2. * dn)
        for unit in np.eye(3)
    ])
    ideal_gas = np.array([mixture.H_ideal('g', unit, T, P) for unit in np.eye(3)])
    assert_allclose(mixture.dh_dep_dzs('g', mol, T, P), partial_enthalpies - ideal_gas, rtol=1e-6, atol=1e-3)
    
    # Pure liquids and vapors differ by the heat of vaporization at the 
    # normal boiling point (whether the reference phase is a gas or a liquid)
    for unit, chemical in zip(np.eye(3), chemicals):
        Tb = chemical.Tb
        Hvap = chemical.Hvap(Tb)
        assert_allclose(mixture.H('g', unit, Tb, P) - mixture.H('l', unit, Tb, P), Hvap, rtol=1e-9)
        assert_allclose(mixture.S('g', unit, Tb, P) - mixture.S('l', unit, Tb, P), Hvap / Tb, rtol=1e-9)
        assert_allclose(mixture.Hvap(unit, Tb), Hvap, rtol=1e-9)
    
    # Liquids are ideal unless an activity coefficient model is given
    T = 340.
    liquid = np.array([0.4, 0.6, 0.])
    H = sum([n * mixture.H('l', unit, T, P) for n, unit in zip(liquid, np.eye(3))])
    assert_allclose(mixture.H('l', liquid, T, P), H, rtol=1e-12)
    assert_allclose(mixture.dh_dep_dzs('l', liquid, T, P), 0.)
    Gamma = tmo.equilibrium.ModifiedUNIFACActivityCoefficients
    excess = tmo.HaydenOConnellMixture.from_chemicals(chemicals, Gamma=Gamma)
    gibbs_excess = tmo.GibbsExcessMixture.from_chemicals(tmo.Chemicals(['AceticAcid', 'Water', 'CO2']), Gamma)
    HE = gibbs_excess._HE(tmo.base.SparseVector(liquid), T, P)
    assert abs(HE) > 100.
    assert_allclose(excess.H('l', liquid, T, P), H + HE, rtol=1e-12)
    assert_allclose(excess.S('l', liquid, T, P) - mixture.S('l', liquid, T, P), gibbs_excess._SE(tmo.base.SparseVector(liquid), T, P), rtol=1e-9)
    assert_allclose(excess.Cn('l', liquid, T, P) - mixture.Cn('l', liquid, T, P), gibbs_excess.CnE(liquid, T, P), rtol=1e-9)
    assert_allclose(excess.dh_dep_dzs('l', liquid, T, P), gibbs_excess.dh_dep_dzs('l', liquid, T, P), rtol=1e-12)
    
    # Property packages keep the options of the mixture
    thermo = tmo.Thermo(chemicals, pkg='Hayden-OConnell | Dortmund-UNIFAC')
    assert thermo.mixture.Gamma is Gamma
    subset = thermo.subset(['Water', 'AceticAcid']).mixture
    assert type(subset) is tmo.HaydenOConnellMixture
    assert subset.options == thermo.mixture.options == dict(energy=None, Gamma=Gamma, association_threshold=4.5)

def test_numba_compilation():
    T = 390.
    P = 101325.
    y = np.array([0.3, 0.7])
    eos = vapor(['AceticAcid', 'Water'], T=T, P=P, zs=y)
    eos.Z_g
    vapor(['Water', 'Ethanol'], T=T, P=P, zs=y).Z_g
    if numba.config.DISABLE_JIT: return
    for f in (hoc.virial_coefficients, hoc.virial_properties, hoc.dimerization_coefficients,
              hoc.monomer_balance, hoc.monomer_balance_jacobian, hoc.chemical_theory_properties):
        assert f.signatures, f"{f.__name__} was not compiled"
    
if __name__ == '__main__':
    test_second_virial_coefficients_of_nonpolar_gases()
    test_virial_equation()
    test_thermodynamic_consistency()
    test_dimerization_of_pure_vapor()
    test_dimerization_of_acetic_acid_against_measurements()
    test_chemical_theory_limits()
    test_conditions_without_vapor()
    test_association_and_solvation_parameters()
    test_default_parameters_by_chemical_class()
    test_radii_of_gyration()
    test_fugacity_coefficients_and_equilibrium()
    test_mixture()
    test_numba_compilation()
