# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2023, Yoel Cortes-Pena <yoelcortes@gmail.com>
# 
# This module is under the UIUC open-source license. See 
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
"""
import pytest
import thermosteam as tmo
import numpy as np
from thermosteam.reaction import (
    Reaction, ParallelReaction, SeriesReaction, ReactionSystem, ReactionItem
)
from numpy.testing import assert_allclose

def test_reaction():
    # Test corners in code
    tmo.settings.set_thermo(['H2O', 'H2', 'O2'], cache=True)
    reaction = tmo.Reaction(None, reactant='H2O', X=1.,
                            correct_atomic_balance=True)
    assert not reaction.stoichiometry.any()
    
    # Test math cycles, making sure they balance out
    single_phase_reaction = reaction = tmo.Reaction(
        '2H2O -> 2H2 + O2', reactant='H2O',
        correct_atomic_balance=True, X=0.5
    )
    same_reaction = reaction.copy()
    reaction += same_reaction
    reaction -= same_reaction
    reaction += 0 # Working with 0 allows for pythonic sum method
    reaction -= 0
    reaction += None # While this might not make much pythonic sense, it was voted by biosteam users for convinience
    reaction -= None
    reaction = reaction + 0 
    reaction = reaction - 0
    reaction = reaction + None 
    reaction = reaction - None
    assert_allclose(reaction.X, same_reaction.X)
    reaction *= 2.
    reaction /= 2.
    assert_allclose(reaction.X, same_reaction.X)
    
    # Test negative math
    negative_reaction = 2 * -reaction
    assert_allclose(negative_reaction.X, -1.)
    
    # Test errors with incompatible phases
    multi_phase_reaction = reaction = tmo.Reaction(
        'H2O,l -> H2,g + O2,g', reactant='H2O',
        correct_atomic_balance=True, X=0.7
    )
    stream = tmo.MultiStream(None, l=[('H2O', 10)], phases='lL')
    with pytest.raises(ValueError): reaction(stream)
    
    # Test errors with incompatible chemicals
    stream = tmo.MultiStream(None, l=[('Water', 10)], 
                             thermo=tmo.Thermo(['Water', 'Ethanol']),
                             phases='gl')
    with pytest.raises(tmo.exceptions.UndefinedChemical): reaction(stream)
    
    # Test errors with chemical groups
    tmo.settings.chemicals.define_group('CriticalGases', ['H2', 'O2'])
    with pytest.raises(ValueError): 
        reaction = tmo.Reaction('H2O -> CriticalGases', reactant='H2O',
                                correct_atomic_balance=True, X=0.7)
        
    with pytest.raises(tmo.exceptions.UndefinedChemical): 
        reaction = tmo.Reaction('H2O -> UnknownChemical', reactant='H2O',
                                correct_atomic_balance=True, X=0.7)
        
    # Test special methods
    
    # Test product_yield with and without multiple phases
    assert_allclose(single_phase_reaction.product_yield('O2'), 0.25)
    assert_allclose(multi_phase_reaction.product_yield('O2'), 0.35)
    assert_allclose(single_phase_reaction.product_yield('H2'), 0.5)
    assert_allclose(multi_phase_reaction.product_yield('H2'), 0.7)
    assert_allclose(single_phase_reaction.product_yield('O2', basis='wt'), 0.44405082796381734)
    assert_allclose(multi_phase_reaction.product_yield('O2', basis='wt'), 0.6216711591493442)
    
    # Test product_yield setter with and without multiple phases
    single_phase_reaction.product_yield('O2', product_yield=0.1)
    multi_phase_reaction.product_yield('O2', product_yield=0.1)
    assert_allclose(single_phase_reaction.product_yield('O2'), 0.1)
    assert_allclose(multi_phase_reaction.product_yield('O2'), 0.1)
    
    single_phase_reaction.product_yield('H2', product_yield=0.1)
    multi_phase_reaction.product_yield('H2', product_yield=0.1)
    assert_allclose(single_phase_reaction.product_yield('H2'), 0.1)
    assert_allclose(multi_phase_reaction.product_yield('H2'), 0.1)
    
    single_phase_reaction.product_yield('O2', basis='wt', product_yield=0.1)
    multi_phase_reaction.product_yield('O2', basis='wt', product_yield=0.1)
    assert_allclose(single_phase_reaction.product_yield('O2', basis='wt'), 0.1)
    assert_allclose(multi_phase_reaction.product_yield('O2', basis='wt'), 0.1)
    
    # Test reactant_demand with and without multiple phases
    single_phase_reaction = reaction = tmo.Reaction(
        'H2 + O2 -> H2O', reactant='H2',
        correct_atomic_balance=True, X=0.5
    )
    multi_phase_reaction = reaction = tmo.Reaction(
        'H2,g + O2,g -> H2O,l', reactant='H2',
        correct_atomic_balance=True, X=0.7
    )
    assert_allclose(single_phase_reaction.reactant_demand('O2'), 0.25)
    assert_allclose(multi_phase_reaction.reactant_demand('O2'), 0.35)
    assert_allclose(single_phase_reaction.reactant_demand('H2'), 0.5)
    assert_allclose(multi_phase_reaction.reactant_demand('H2'), 0.7)
    assert_allclose(single_phase_reaction.reactant_demand('O2', basis='wt'), 3.9683413695259637)
    
    # Test reactant_demand setter with and without multiple phases
    single_phase_reaction.reactant_demand('O2', reactant_demand=0.1)
    multi_phase_reaction.reactant_demand('O2', reactant_demand=0.1)
    assert_allclose(single_phase_reaction.reactant_demand('O2'), 0.1)
    assert_allclose(multi_phase_reaction.reactant_demand('O2'), 0.1)
    
    single_phase_reaction.reactant_demand('H2', reactant_demand=0.1)
    multi_phase_reaction.reactant_demand('H2', reactant_demand=0.1)
    assert_allclose(single_phase_reaction.reactant_demand('H2'), 0.1)
    assert_allclose(multi_phase_reaction.reactant_demand('H2'), 0.1)
    
    single_phase_reaction.reactant_demand('O2', basis='wt', reactant_demand=0.1)
    multi_phase_reaction.reactant_demand('O2', basis='wt', reactant_demand=0.1)
    assert_allclose(single_phase_reaction.reactant_demand('O2', basis='wt'), 0.1)
    assert_allclose(multi_phase_reaction.reactant_demand('O2', basis='wt'), 0.1)
    
    
    
def test_reaction_enthalpy_balance():
    # Combustion; ensure heat of gas phase reaction without sensible heats is 
    # the lower heating value
    chemicals = H2O, Methane, CO2, O2, H2 = tmo.Chemicals(['H2O', 'Methane', 'CO2', 'O2', 'H2'])
    H2O.H.g.Hvap_Tb = 44011.496 # Depending on the model, this value may be different.
    tmo.settings.set_thermo(chemicals)
    combustion = tmo.Reaction('Methane + O2 -> H2O + CO2',
                              reactant='Methane', X=1,
                              correct_atomic_balance=True)
    Tref = 298.15
    Tb = H2O.Tb
    feed = tmo.Stream(Methane=1, O2=2, T=Tb, phase='g')
    H0 = feed.Hnet - Methane.Cn.g.T_dependent_property_integral(Tref, Tb) - 2 * O2.Cn.g.T_dependent_property_integral(Tref, Tb) 
    combustion(feed)
    Hf = feed.Hnet - 2 * H2O.Cn.l.T_dependent_property_integral(Tref, Tb) - CO2.Cn.g.T_dependent_property_integral(Tref, Tb)
    assert_allclose(Hf - H0, -Methane.LHV)
    
    # Electrolysis of water; ensure heat of reaction without sensible
    # heats is the higher heating value of hydrogen (with opposite sign)
    tmo.settings.set_thermo(chemicals)
    reaction = tmo.Reaction('2H2O,l -> 2H2,g + O2,g', reactant='H2O', X=1)
    feed = tmo.Stream(None, H2O=1)
    H0 = feed.Hnet
    feed.phases = ('g', 'l') # Gas and liquid phases must be available
    reaction(feed) # Call to run reaction on molar flow
    Hf = feed.Hnet
    assert_allclose(Hf - H0, H2.HHV)
    
    # Electrolysis of water; ensure gas phase heat of reaction without sensible
    # heats is the lower heating value of hydrogen (with opposite sign)
    reaction = tmo.Reaction('2H2O -> 2H2 + O2', reactant='H2O', X=1)
    feed = tmo.Stream(None, H2O=1, T=Tref, phase='g')
    H0 = feed.Hnet - H2O.Cn.l.T_dependent_property_integral(Tref, H2O.Tb) - H2O.Cn.g.T_dependent_property_integral(H2O.Tb, Tref)
    reaction(feed) # Call to run reaction on molar flow
    Hf = feed.Hnet
    assert_allclose(Hf - H0, H2.LHV)
    
def test_reaction_enthalpy_with_phases():
    # Ensure liquid reference phase is accounted for
    tmo.settings.set_thermo(['H2O', 'Methane', 'CO2', 'O2', 'H2'], cache=True)
    combustion = tmo.Reaction('Methane,g + O2,g -> H2O,l + CO2,g',
                              reactant='Methane', X=1,
                              correct_atomic_balance=True)
    assert_allclose(combustion.dH, -890590.0)
    
    combustion = tmo.Reaction('Methane,g + O2,g -> H2O,s + CO2,g',
                              reactant='Methane', X=1,
                              correct_atomic_balance=True)
    assert_allclose(combustion.dH, -902610.0)
    
    tmo.settings.set_thermo(['H2O', 'Methane', 'CO2', 'O2', 'H2'])
    combustion = tmo.Reaction('Methane,g + O2,g -> H2O,g + CO2,g',
                              reactant='Methane', X=1,
                              correct_atomic_balance=True)
    assert_allclose(combustion.dH, -802615.10788, rtol=1e-3)
    
    # Ensure gas reference phase is accounted for
    combustion = tmo.Reaction('Methane,g + O2,g -> H2O,l + CO2,l',
                              reactant='Methane', X=1,
                              correct_atomic_balance=True)
    assert_allclose(combustion.dH, -895855.5436243636, rtol=1e-3)
    
    combustion = tmo.Reaction('Methane,g + O2,g -> H2O,s + CO2,s',
                              reactant='Methane', X=1,
                              correct_atomic_balance=True)
    assert_allclose(combustion.dH, -916890.4976790915, rtol=1e-3)
    
    # Ensure solid reference phase is accounted for
    tmo.settings.set_thermo(['H2O', 'Glucose', 'CO2', 'O2', 'H2'], cache=True)
    combustion = tmo.Reaction('Glucose,s + O2,g -> H2O,g + CO2,g',
                              reactant='Glucose', X=1,
                              correct_atomic_balance=True)
    assert_allclose(combustion.dH, -2541480.7756171282, rtol=1e-3)
    
    tmo.settings.set_thermo(['H2O', 'Glucose', 'CO2', 'O2', 'H2'], cache=True)
    combustion = tmo.Reaction('Glucose,l + O2,g -> H2O,g + CO2,g',
                              reactant='Glucose', X=1,
                              correct_atomic_balance=True)
    assert_allclose(combustion.dH, -2561413.7756171282, rtol=1e-3)
    
    combustion = tmo.Reaction('Glucose,g + O2,g -> H2O,g + CO2,g',
                              reactant='Glucose', X=1,
                              correct_atomic_balance=True)
    assert_allclose(combustion.dH, -2787650.3239119546, rtol=1e-3)

def test_reactive_phase_equilibrium_no_kinetics():
    import thermosteam as tmo
    from numpy.testing import assert_allclose
    tmo.settings.set_thermo(['EthylLactate', 'LacticAcid', 'H2O', 'Ethanol'], cache=True)
    rxn = tmo.Reaction('LacticAcid + Ethanol -> H2O + EthylLactate', reactant='LacticAcid', X=0.2)
    stream = tmo.Stream(
        H2O=1, Ethanol=5, LacticAcid=1
    )
    mol_original = stream.mol.copy()
    F_mass = stream.F_mass
    stream.vle(T=360, P=101325, liquid_conversion=rxn)
    liq_new = stream.imol['l'].copy()
    dliq = rxn.conversion(liq_new)
    assert_allclose(stream.F_mass, F_mass)
    assert_allclose(stream.mol, mol_original + dliq, rtol=1e-6)
    assert_allclose(
        stream.imol['g'], 
        [0.0074480755817397755,
         0.0013627607389679424,
         0.6659671383174538,
         2.8437100641121864],
        atol=1e-6,
        rtol=1e-6,
    )
    assert_allclose(
        stream.imol['l'], 
        [0.15899149544493343, 
         0.8321976682343589, 
         0.5004724327092195, 
         1.98985036486114],
        atol=1e-6,
        rtol=1e-6,
    )
    
    stream.vle(T=340, P=101325, liquid_conversion=rxn)
    assert_allclose(
        stream.imol['l'], 
        stream.mol
    )
    assert_allclose(
        stream.imol['g'], 
        0
    )
    stream.vle(T=450, P=101325, liquid_conversion=rxn)
    assert_allclose(
        stream.imol['g'], 
        stream.mol
    )
    assert_allclose(
        stream.imol['l'], 
        0
    )
    
# TODO: Fix kinetics!
def test_reactive_phase_equilibrium_with_kinetics():
    import thermosteam as tmo
    from math import exp
    from numpy.testing import assert_allclose
    tmo.settings.set_thermo(['EthylLactate', 'LacticAcid', 'H2O', 'Ethanol'], cache=True)
    
    def rate(stream):
        T = stream.T
        if T > 370: return 0 # Prevents multiple steady states.
        R = tmo.constants.R
        kf = 6.52e3 * exp(-4.8e4 / (R * T))
        kr = 2.72e3 * exp(-4.8e4 / (R * T))
        LaEt, La, H2O, EtOH = stream.mol / stream.F_mol
        catalyst = 0.001 # Kg of catalyst
        return catalyst * 3600 * (kf * La * EtOH - kr * LaEt * H2O) # kmol / kg-catalyst / hr
    
    rxn = tmo.Reaction('LacticAcid + Ethanol -> H2O + EthylLactate', reactant='LacticAcid', rate=rate)
    stream = tmo.Stream(
        H2O=2, Ethanol=5, LacticAcid=1, T=355,
    )
    mol_original = stream.mol.copy()
    F_mass = stream.F_mass
    stream.vle(T=360, P=101325, liquid_conversion=rxn)
    liq_new = tmo.Stream(flow=stream.imol['l'].copy(), T=360, P=101325)
    dliq = rxn.conversion(liq_new)
    assert_allclose(stream.F_mass, F_mass)
    assert_allclose(stream.mol, mol_original + dliq, atol=1e-9, rtol=1e-6)
    rxn(stream)
    assert_allclose(
        stream.mol,
        [0.0007410540383631155,
         0.9992589459616369,
         2.000741054038363,
         4.999258945961637],
        atol=1e-3,
        rtol=1e-3,
    )
    stream = tmo.Stream(
        H2O=2, Ethanol=5, LacticAcid=1, T=355,
    )
    T = 360
    P = 101325
    stream.vle(T=T, P=P, liquid_conversion=rxn)
    assert_allclose(
        stream.imol['l'],
        [0.0003217066251995419,
         0.9977636360424719,
         0.8527522568126811,
         1.8154549147227135],
        rtol=1e-3,
        atol=1e-3,
    )
    assert_allclose(
        stream.imol['g'],
        [2.1532296204791153e-05,
         0.001893125036123813,
         1.1475909821087233,
         3.184201846355882],
        rtol=1e-3,
        atol=1e-3,
    )
    V = stream.vapor_fraction
    H = stream.H + stream.Hf
    stream = tmo.Stream(
        H2O=2, Ethanol=5, LacticAcid=1, T=T,
    )
    stream.vle(V=V, P=P, liquid_conversion=rxn)
    assert_allclose(
        stream.imol['l'],
        [0.000321706625199543,
         0.9977636360424719,
         0.8527522568126842,
         1.8154549147227081],
        rtol=1e-3,
        atol=1e-3,
    )
    assert_allclose(
        stream.imol['g'],
        [2.1532296204790777e-05,
         0.0018931250361238195,
         1.1475909821087202,
         3.1842018463558874],
        rtol=1e-3,
        atol=1e-3,
    )
    stream = tmo.Stream(
        H2O=2, Ethanol=5, LacticAcid=1, T=T,
    )
    stream.vle(V=V, T=T, liquid_conversion=rxn)
    assert_allclose(
        stream.imol['l'],
        [0.0003217066251995418,
         0.9977636360424719,
         0.8527522568126833,
         1.8154549147227117],
        rtol=1e-3,
        atol=1e-3,
    )
    assert_allclose(
        stream.imol['g'],
        [2.1532296204790797e-05,
         0.001893125036123813,
         1.1475909821087211,
         3.184201846355884],
        rtol=1e-3,
        atol=1e-3,
    )
    stream = tmo.Stream(
        H2O=2, Ethanol=5, LacticAcid=1, T=T,
    )
    stream.vle(H=H, P=P, liquid_conversion=rxn)
    assert_allclose(
        stream.imol['l'],
        [0.0003217066251995394,
         0.9977636360424678,
         0.8527522568126865,
         1.8154549147227153],
        rtol=1e-3,
        atol=1e-3,
    )
    assert_allclose(
        stream.imol['g'],
        [2.153229620479181e-05,
         0.001893125036127878,
         1.147590982108718,
         3.1842018463558803],
        rtol=1e-3,
        atol=1e-3,
    )
    
    
def test_repr():
    cal2joule = 4.184
    Glucan = tmo.Chemical('Glucan', search_db=False, formula='C6H10O5', Hf=-233200*cal2joule, phase='s', default=True)
    Glucose = tmo.Chemical('Glucose', phase='s')
    CO2 = tmo.Chemical('CO2', phase='g')
    HMF = tmo.Chemical('HMF', search_ID='Hydroxymethylfurfural', phase='l', default=True)
    Biomass = Glucose.copy(ID='Biomass')
    tmo.settings.set_thermo(['Water', 'Ethanol', 'LacticAcid', HMF, Glucose, Glucan, CO2, Biomass])
    saccharification = tmo.PRxn([
        tmo.Rxn('Glucan + H2O -> Glucose', reactant='Glucan', X=0.9),
        tmo.Rxn('Glucan -> HMF + 2H2O', reactant='Glucan', X=0.025)
    ])
    fermentation = tmo.SRxn([
        tmo.Rxn('Glucose -> 2LacticAcid', reactant='Glucose', X=0.03),
        tmo.Rxn('Glucose -> 2Ethanol + 2CO2', reactant='Glucose', X=0.95),
    ])
    cell_growth = tmo.Rxn('Glucose -> Biomass', reactant='Glucose', X=1.0)
    cellulosic_rxnsys = tmo.RxnSys(saccharification, fermentation, cell_growth)
    saccharification = eval(repr(saccharification))
    fermentation = eval(repr(fermentation))
    cell_growth = eval(repr(cell_growth))
    cellulosic_rxnsys = eval(repr(cellulosic_rxnsys))

def test_atomic_balance_correction_of_yeast_with_too_little_nutrients():
    # Yeast needs about 53 mol of N per mol of S, but ammonium sulfate only
    # supplies 2. As the only nutrient, it cannot meet both requirements:
    # there is too little N and too much S. C, H, and O can still be balanced
    # by CO2, water, and O2.
    # Yeast composition: https://bionumbers.hms.harvard.edu/bionumber.aspx?id=101801
    Yeast = tmo.Chemical(
        'Yeast', search_db=False, formula='CH1.61O0.56N0.16S0.003', phase='s', default=True
    )
    AmmoniumSulfate = tmo.Chemical(
        'AmmoniumSulfate', search_db=False, formula='N2H8SO4', phase='l', default=True
    )
    chemicals = tmo.Chemicals(['Glucose', 'O2', 'CO2', 'Water', AmmoniumSulfate, Yeast])
    tmo.settings.set_thermo(chemicals)
    # Half of the carbon in glucose becomes yeast
    growth = tmo.Reaction(
        'Glucose + O2 + AmmoniumSulfate -> 3Yeast + CO2 + Water', 
        reactant='Glucose', X=1.,
    )
    with pytest.warns(UserWarning, match='atomic balance'):
        growth.correct_atomic_balance(constants=['Glucose', 'Yeast'])
    generated = {
        element: sum([growth.istoichiometry[i.ID] * i.atoms.get(element, 0.) for i in chemicals])
        for element in 'CHONS'
    }
    assert_allclose([generated[i] for i in 'CHO'], 0., atol=1e-9)
    assert generated['N'] > 0.01 # Yeast has more N than supplied
    assert generated['S'] < -0.01 # More S is supplied than yeast has
    assert_allclose(growth.istoichiometry['Glucose', 'Yeast', 'CO2'], [-1., 3., 3.])

def test_reaction_subtraction_in_place():
    # Removing the lactic acid route (25% of glucose) from the overall reaction
    # (75% of glucose) leaves fermentation to ethanol (50% of glucose)
    tmo.settings.set_thermo(['Glucose', 'Ethanol', 'CO2', 'LacticAcid'], cache=True)
    ethanol = tmo.Reaction('Glucose -> 2Ethanol + 2CO2', reactant='Glucose', X=0.5)
    lactic_acid = tmo.Reaction('Glucose -> 2LacticAcid', reactant='Glucose', X=0.25)
    reaction = ethanol + lactic_acid
    reaction -= lactic_acid
    assert_allclose(reaction.X, 0.5)
    assert_allclose(
        reaction.istoichiometry['Glucose', 'Ethanol', 'CO2', 'LacticAcid'],
        [-1., 2., 2., 0.], atol=1e-12
    )

def test_backwards_reaction():
    # The reverse of ammonia synthesis is ammonia decomposition;
    # the synthesis reaction remains the same
    tmo.settings.set_thermo(['N2', 'H2', 'NH3'], cache=True)
    synthesis = tmo.Reaction('N2 + 3H2 -> 2NH3', reactant='N2', X=0.2)
    decomposition = synthesis.backwards()
    assert decomposition.reactant == 'NH3'
    assert_allclose(decomposition.istoichiometry['N2', 'H2', 'NH3'], [0.5, 1.5, -1.])
    assert synthesis.reactant == 'N2'
    assert_allclose(synthesis.istoichiometry['N2', 'H2', 'NH3'], [-1., -3., 2.])

def test_backwards_reaction_with_phases():
    # The reverse of hydrogen combustion is water electrolysis
    tmo.settings.set_thermo(['Water', 'H2', 'O2'], cache=True)
    combustion = tmo.Reaction('H2,g + 0.5O2,g -> Water,l', reactant='H2', X=1.)
    electrolysis = combustion.backwards()
    stream = tmo.MultiStream(None, l=[('Water', 2.)], phases='lg')
    electrolysis(stream)
    assert_allclose(stream.imol['l', 'Water'], 0., atol=1e-12)
    assert_allclose(stream.imol['g', ('H2', 'O2')], [2., 1.])

    # The reverse of water electrolysis is hydrogen combustion
    combustion = electrolysis.backwards('H2')
    combustion(stream)
    assert_allclose(stream.imol['l', 'Water'], 2.)
    assert_allclose(stream.imol['g', ('H2', 'O2')], 0., atol=1e-12)

def test_backwards_parallel_reaction_with_phases():
    # The reverse of water electrolysis is hydrogen combustion
    tmo.settings.set_thermo(['Water', 'H2', 'O2'], cache=True)
    electrolysis = tmo.ParallelReaction([
        tmo.Reaction('Water,l -> H2,g + 0.5O2,g', reactant='Water', X=1.)
    ])
    combustion = electrolysis.backwards('H2')
    stream = tmo.MultiStream(None, g=[('H2', 2.), ('O2', 1.)])
    combustion(stream)
    assert_allclose(stream.imol['l', 'Water'], 2.)
    assert_allclose(stream.imol['g', ('H2', 'O2')], 0., atol=1e-12)

def test_mass_balance_correction_with_phases():
    # Electrolysis of 9 kg of water gives 1 kg of hydrogen and 8 kg of oxygen
    tmo.settings.set_thermo(['Water', 'H2', 'O2'], cache=True)
    electrolysis = tmo.Reaction(
        'Water,l -> H2,g + 8O2,g', reactant='Water', X=1., basis='wt'
    )
    electrolysis.correct_mass_balance()
    assert_allclose(electrolysis.istoichiometry['l', 'Water'], -1.)
    assert_allclose(electrolysis.istoichiometry['g', ('H2', 'O2')], [1/9, 8/9])

    # Electrolysis of 2 mol of water gives 2 mol of hydrogen and 1 mol of oxygen
    electrolysis = tmo.Reaction('Water,l -> 2H2,g + O2,g', reactant='Water', X=1.)
    electrolysis.correct_mass_balance()
    assert_allclose(electrolysis.istoichiometry['l', 'Water'], -1.)
    assert_allclose(electrolysis.istoichiometry['g', ('H2', 'O2')], [1., 0.5], rtol=1e-3)

def test_reaction_system_indices():
    # Ethanol fermentation and oxidation to acetic acid do not involve lactic acid
    chemicals = tmo.Chemicals(
        ['Glucose', 'Ethanol', 'CO2', 'O2', 'AceticAcid', 'Water', 'LacticAcid'], cache=True
    )
    tmo.settings.set_thermo(chemicals)
    system = tmo.ReactionSystem(
        tmo.Reaction('Glucose -> 2Ethanol + 2CO2', reactant='Glucose', X=0.9),
        tmo.Reaction('Ethanol + O2 -> AceticAcid + Water', reactant='Ethanol', X=0.1),
    )
    involved = {chemicals.tuple[i].ID for i in system.reaction_indices()}
    assert involved == {'Glucose', 'Ethanol', 'CO2', 'O2', 'AceticAcid', 'Water'}

def test_parallel_reaction_with_new_chemicals():
    # Of 4 mol of glucose, 2 become ethanol and CO2 and 1 becomes lactic acid,
    # regardless of the order and number of chemicals
    tmo.settings.set_thermo(['Glucose', 'Ethanol', 'CO2', 'LacticAcid'], cache=True)
    fermentation = tmo.ParallelReaction([
        tmo.Reaction('Glucose -> 2Ethanol + 2CO2', reactant='Glucose', X=0.5),
        tmo.Reaction('Glucose -> 2LacticAcid', reactant='Glucose', X=0.25),
    ])
    tmo.settings.set_thermo(['Water', 'LacticAcid', 'CO2', 'Ethanol', 'Glucose'], cache=True)
    fermentation.reset_chemicals(tmo.settings.chemicals)
    stream = tmo.Stream(None, Glucose=4., Water=1.)
    fermentation(stream)
    assert_allclose(
        stream.imol['Glucose', 'Ethanol', 'CO2', 'LacticAcid', 'Water'], [1., 4., 4., 2., 1.]
    )

def test_net_conversion_with_phases():
    # 90% of the liquid water is converted by electrolysis
    tmo.settings.set_thermo(['Water', 'H2', 'O2'], cache=True)
    electrolysis = tmo.Reaction('Water,l -> H2,g + 0.5O2,g', reactant='Water', X=0.9)
    for reaction in (
            electrolysis,
            tmo.ParallelReaction([electrolysis]),
            tmo.ReactionSystem(electrolysis),
        ):
        assert_allclose(reaction.X_net(indexer=True)['l', 'Water'], 0.9)

def test_lowercase_chemicals_in_reaction_equation():
    # Dehydration of 1 mol of ethanol gives 1 mol of ethylene and 1 mol of water;
    # the first letter of a chemical is not an exponent
    tmo.settings.set_thermo(
        tmo.Chemicals([tmo.Chemical('ethanol'), tmo.Chemical('ethylene'), 'Water'])
    )
    dehydration = tmo.Reaction(
        '1e-2ethanol,l -> 1e-2ethylene,g + 1e-2Water,l', reactant='ethanol', X=1.
    )
    stream = tmo.MultiStream(None, l=[('ethanol', 1.)], phases='lg')
    dehydration(stream)
    assert_allclose(stream.imol['l', ('ethanol', 'Water')], [0., 1.], atol=1e-12)
    assert_allclose(stream.imol['g', 'ethylene'], 1.)

def test_conversion_over_100_percent():
    # Two reactions cannot consume 120% of the glucose
    tmo.settings.set_thermo(['Glucose', 'Ethanol', 'CO2', 'LacticAcid'], cache=True)
    fermentation = tmo.ParallelReaction([
        tmo.Reaction('Glucose -> 2Ethanol + 2CO2', reactant='Glucose', X=0.9),
        tmo.Reaction('Glucose -> 2LacticAcid', reactant='Glucose', X=0.3),
    ])
    with pytest.raises(RuntimeError, match='Glucose.*over 100%'):
        fermentation(tmo.Stream(None, Glucose=1.))

def test_basis_of_reaction_with_kinetics():
    # The rate is by mol, so the reaction must remain by mol
    tmo.settings.set_thermo(['N2', 'H2', 'NH3'], cache=True)
    synthesis = tmo.Reaction('N2 + 3H2 -> 2NH3', reactant='N2', rate=lambda stream: 0.1)
    with pytest.raises(RuntimeError):
        synthesis.basis = 'wt'
    assert synthesis.basis == 'mol'
    assert_allclose(synthesis.istoichiometry['N2', 'H2', 'NH3'], [-1., -3., 2.])

def test_reaction_system_with_different_phases():
    # Reactions with and without phases cannot be part of the same system
    tmo.settings.set_thermo(['Water', 'H2', 'O2'], cache=True)
    with pytest.raises(ValueError, match='same phases'):
        tmo.ReactionSystem(
            tmo.Reaction('Water,l -> H2,g + 0.5O2,g', reactant='Water', X=1.),
            tmo.Reaction('Water -> H2 + 0.5O2', reactant='Water', X=1.),
        )


if __name__ == '__main__':
    test_reaction()
    test_reaction_enthalpy_balance()
    test_reaction_enthalpy_with_phases()
    test_reactive_phase_equilibrium_no_kinetics()
    test_reactive_phase_equilibrium_with_kinetics()
    test_repr()
    test_atomic_balance_correction_of_yeast_with_too_little_nutrients()
    test_reaction_subtraction_in_place()
    test_backwards_reaction()
    test_backwards_reaction_with_phases()
    test_backwards_parallel_reaction_with_phases()
    test_mass_balance_correction_with_phases()
    test_reaction_system_indices()
    test_parallel_reaction_with_new_chemicals()
    test_net_conversion_with_phases()
    test_lowercase_chemicals_in_reaction_equation()
    test_conversion_over_100_percent()
    test_basis_of_reaction_with_kinetics()
    test_reaction_system_with_different_phases()
