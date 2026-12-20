# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2026, Yoel Cortes-Pena <yoelcortes@gmail.com>
#
# This module is under the UIUC open-source license. See
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
Tests for the VTPR and UMR-PRU group contribution equations of state.
Fugacity coefficients and their analytical derivatives are compared against
finite differences, thermo's generic formulas for cubic equations of state,
CoolProp's VTPR implementation, and values from NeqSim's UMR-PRU
implementation.
"""
import json
import pytest
import numpy as np
import thermosteam as tmo
from thermosteam import equilibrium as eq
from thermosteam.equilibrium.unifac import get_interaction_parameters
from thermosteam.equilibrium.activity_coefficients import lnphis_der2_T
from thermo.eos_mix import GCEOSMIX
from fluids.constants import R
from numpy.testing import assert_allclose

# %% Utilities

def get_cases():
    return [
        # Chemicals, molar fractions, temperature, pressure, phase
        (['Hexane', 'Ethanol', 'Water'], [0.3, 0.5, 0.2], 330., 1e5, 'l'),
        (['Hexane', 'Ethanol', 'Water'], [0.3, 0.5, 0.2], 400., 1e5, 'g'),
        (['Methane', 'Propane', 'CO2'], [0.3, 0.5, 0.2], 250., 3e6, 'l'),
        (['Methane', 'Propane', 'CO2'], [0.6, 0.2, 0.2], 320., 3e6, 'g'), # Methane and CO2 are supercritical
    ]

def create_eos(EOS, parameters, z, T, P, phase, **kwargs):
    return EOS(T=T, P=P, zs=list(z), only_l=phase == 'l', only_g=phase == 'g',
               **parameters, **kwargs)

def lnphis(EOS, parameters, z, T, P, phase):
    eos = create_eos(EOS, parameters, z, T, P, phase)
    return np.array(eos.fugacity_coefficients(getattr(eos, 'Z_' + phase)))

def central_difference(f, x, h):
    return (f(x + h) - f(x - h)) / (2. * h)

# %% Analytical derivatives

def test_fugacity_coefficients_are_partial_molar_departure_Gibbs_energies():
    for EOS in (eq.VTPR, eq.UMRPRU):
        for IDs, z, T, P, phase in get_cases():
            parameters = EOS.parameters(tmo.Chemicals(IDs, cache=True))
            eos = create_eos(EOS, parameters, z, T, P, phase)
            Z = getattr(eos, 'Z_' + phase)
            values = np.array(eos.fugacity_coefficients(Z))
            msg = f"{EOS.__name__}: {IDs}, {phase}"
            # Formula in thermo for all cubic EOS given the composition
            # derivatives of the mixing rules
            assert_allclose(values, GCEOSMIX.fugacity_coefficients(eos, Z), rtol=1e-10, atol=1e-12, err_msg=msg)
            def nG_dep_over_RT(n, i):
                mol = np.array(z)
                mol[i] = n
                total = mol.sum()
                eos = create_eos(EOS, parameters, mol / total, T, P, phase, fugacities=False)
                return total * getattr(eos, 'G_dep_' + phase) / (R * T)
            numerical = [central_difference(lambda n: nG_dep_over_RT(n, i), z[i], 1e-6)
                         for i in range(len(z))]
            assert_allclose(values, numerical, rtol=1e-6, atol=1e-8, err_msg=msg)

def test_temperature_and_pressure_derivatives():
    for EOS in (eq.VTPR, eq.UMRPRU):
        for IDs, z, T, P, phase in get_cases():
            parameters = EOS.parameters(tmo.Chemicals(IDs, cache=True))
            eos = create_eos(EOS, parameters, z, T, P, phase)
            msg = f"{EOS.__name__}: {IDs}, {phase}"
            f = lambda T: create_eos(EOS, parameters, z, T, P, phase, fugacities=False)
            assert_allclose(eos.da_alpha_dT, central_difference(lambda T: f(T).a_alpha, T, 1e-2), rtol=1e-7, err_msg=msg)
            assert_allclose(eos.d2a_alpha_dT2, central_difference(lambda T: f(T).da_alpha_dT, T, 1e-2), rtol=1e-7, err_msg=msg)
            assert_allclose(
                eos.dlnphis_dT(phase),
                central_difference(lambda T: lnphis(EOS, parameters, z, T, P, phase), T, 1e-3),
                rtol=1e-6, atol=1e-10, err_msg=msg,
            )
            assert_allclose(
                eos.dlnphis_dP(phase),
                central_difference(lambda P: lnphis(EOS, parameters, z, T, P, phase), P, 1e-5 * P),
                rtol=1e-6, atol=1e-14, err_msg=msg,
            )
            assert_allclose(
                lnphis_der2_T(eos, phase),
                central_difference(lambda T: np.array(f(T).dlnphis_dT(phase)), T, 1e-2),
                rtol=1e-6, atol=1e-12, err_msg=msg,
            )
            # Partial molar departure enthalpies
            dH_dep_dzs = np.array(eos.dH_dep_dzs(getattr(eos, 'Z_' + phase)))
            assert_allclose(
                getattr(eos, 'H_dep_' + phase) + dH_dep_dzs - np.dot(z, dH_dep_dzs),
                -R * T * T * np.array(eos.dlnphis_dT(phase)),
                rtol=1e-9, err_msg=msg,
            )

def test_pure_component_limit_and_updated_conditions():
    for EOS in (eq.VTPR, eq.UMRPRU):
        for IDs, z, T, P, phase in get_cases():
            parameters = EOS.parameters(tmo.Chemicals(IDs, cache=True))
            eos = create_eos(EOS, parameters, z, T, P, phase)
            msg = f"{EOS.__name__}: {IDs}, {phase}"
            # The mixture EOS reduces to the EOS of each pure component
            for i, pure in enumerate(eos.pures()):
                z_pure = [0.] * len(z)
                z_pure[i] = 1.
                eos_pure = EOS(T=T, P=P, zs=z_pure, **parameters)
                root = 'l' if hasattr(pure, 'phi_l') else 'g'
                assert_allclose(
                    eos_pure.fugacity_coefficients(getattr(eos_pure, 'Z_' + root))[i],
                    np.log(getattr(pure, 'phi_' + root)), rtol=1e-9, atol=1e-12, err_msg=msg,
                )
                assert_allclose(getattr(eos_pure, 'H_dep_' + root), getattr(pure, 'H_dep_' + root),
                                rtol=1e-9, err_msg=msg)
            # Updates of an EOS object give the same values as a new EOS object
            z2 = z[::-1]
            updated = eos.to_TP_zs_fast(T=1.01 * T, P=1.1 * P, zs=z2, only_l=phase == 'l',
                                        only_g=phase == 'g', full_alphas=False)
            assert_allclose(
                updated.fugacity_coefficients(getattr(updated, 'Z_' + phase)),
                lnphis(EOS, parameters, z2, 1.01 * T, 1.1 * P, phase), rtol=1e-12, err_msg=msg,
            )

# %% Other implementations

def test_VTPR_fugacity_coefficients_against_CoolProp(tmp_path):
    CoolProp = pytest.importorskip('CoolProp')
    CP = CoolProp.CoolProp
    # CoolProp reads groups, interaction parameters, and pure component
    # parameters from files, which are written with the same data
    IDs = ['Hexane', 'Ethanol', 'Water', 'CO2', 'Methane', 'Propane',
           'Acetone', 'Cyclohexane', 'Benzene', 'Methanol', 'Nitrogen']
    chemicals = tmo.Chemicals(IDs, cache=True)
    groups = [dict(sgi=i, mgi=j.main_group_id, R_k=1., Q_k=j.Q) for i, j in eq.unifac.VTPRSG.items()]
    interactions = []
    interaction_parameters = get_interaction_parameters('VTPRIP')
    for i, parameters in interaction_parameters.items():
        for j, (a_ij, b_ij, c_ij) in parameters.items():
            if j in interaction_parameters and i in interaction_parameters[j] and j < i: continue # Already added
            a_ji, b_ji, c_ji = interaction_parameters.get(j, {}).get(i, (0., 0., 0.))
            interactions.append(dict(mgi1=i, mgi2=j, a_ij=a_ij, a_ji=a_ji, b_ij=b_ij, b_ji=b_ji, c_ij=c_ij, c_ji=c_ji))
    components = [
        dict(inchikey=i.InChI_key, registry_number=i.CAS, name=i.ID, Tc=i.Tc, pc=i.Pc,
             acentric=i.omega, molemass=i.MW / 1000.,
             alpha=dict(type='Twu', c=list(eq.VTPR.pure_parameters(i)[0])),
             groups=[dict(count=count, sgi=group) for group, count in i.VTPR.items()])
        for i in chemicals
    ]
    for name, data in (('group_data', groups), ('interaction_parameters', interactions), ('decompositions', components)):
        with open(tmp_path / (name + '.json'), 'w') as file: json.dump(data, file)
    CP.set_config_string(CP.VTPR_UNIFAC_PATH, str(tmp_path) + '/')
    for IDs, z, T, P, phase in [
            (['Hexane', 'Ethanol'], [0.5, 0.5], 330., 1e5, 'l'),
            (['Hexane', 'Ethanol'], [0.5, 0.5], 400., 1e5, 'g'),
            (['Ethanol', 'Water'], [0.3, 0.7], 350., 2e5, 'l'),
            (['CO2', 'Propane'], [0.4, 0.6], 270., 4e6, 'l'),
            (['CO2', 'Propane'], [0.4, 0.6], 320., 1e6, 'g'),
            (['Methane', 'Propane', 'Hexane'], [0.2, 0.3, 0.5], 300., 3e6, 'l'),
            (['Acetone', 'Methanol', 'Water'], [0.3, 0.3, 0.4], 320., 1e5, 'l'),
            (['Cyclohexane', 'Benzene', 'Ethanol'], [0.3, 0.3, 0.4], 330., 1e5, 'l'),
            (['Nitrogen', 'Methane', 'CO2'], [0.3, 0.4, 0.3], 250., 5e6, 'g'),
        ]:
        state = CoolProp.AbstractState('VTPR', '&'.join(IDs))
        state.set_mole_fractions(z)
        state.specify_phase(CP.iphase_liquid if phase == 'l' else CP.iphase_gas)
        state.update(CP.PT_INPUTS, P, T)
        parameters = eq.VTPR.parameters(tmo.Chemicals(IDs, cache=True))
        parameters['cs'] = None # No volume translation in CoolProp
        assert_allclose(
            np.exp(lnphis(eq.VTPR, parameters, z, T, P, phase)),
            [state.fugacity_coefficient(i) for i in range(len(IDs))],
            rtol=1e-9, err_msg=f"{IDs}, {phase}",
        )

def get_NeqSim_cases():
    # Fugacity coefficients at the bubble point of a liquid by NeqSim 3.31.0
    # (SystemUMRPRUMCEos with the 'HV' mixing rule and the 'UNIFAC_UMRPRU'
    # excess Gibbs energy model). Temperatures are below critical, as NeqSim
    # uses all Mathias-Copeman parameters above the critical temperature.
    return [
        # Chemicals, temperature, pressure, critical temperatures, critical
        # pressures, acentric factors, Mathias-Copeman coefficients,
        # and the phase, molar fractions, and fugacity coefficients of each phase
    (['Propane', 'Butane'], 300.0, 534547.4868299306,
     [369.83, 425.12],
     [4248000.0, 3796000.0],
     [0.1523, 0.2002],
     [(0.48785, -0.16071, 0.61838, 1.0), (0.21886, -0.03803, 0.67123, 1.0)],
     ('g', [0.6830084529663896, 0.3169915470336098],
      [0.9158336582035668, 0.8633338925853656]),
     ('l', [0.4, 0.6],
      [1.5638053251601962, 0.45611591036211285]),
    ),
    (['Methanol', 'Water'], 340.0, 64940.63320066031,
     [512.64, 647.3],
     [8095999.999999999, 22089000.0],
     [0.559, 0.344],
     [(-0.39823, -0.2735, 1.224003, 1.0), (0.23952676305837425, -0.28722436397952344, 0.9125673511881881, 1.0)],
     ('g', [0.6819983850678216, 0.3180016149321779],
      [0.9886222418899753, 0.9928533053041586]),
     ('l', [0.3, 0.7],
      [2.2474625747036425, 0.4510413635392474]),
    ),
    (['CO2', 'Propane'], 270.0, 1623770.258222783,
     [304.19, 369.83],
     [7381500.0, 4248000.0],
     [0.2276, 0.1523],
     [(2.43752, -0.44764, 0.71369, 1.0), (0.48785, -0.16071, 0.61838, 1.0)],
     ('g', [0.7495462598598711, 0.2504537401401281],
      [0.8913650110839957, 0.7396267961066493]),
     ('l', [0.3, 0.7],
      [2.227064367207159, 0.26463185349625973]),
    ),
    (['Ethanol', 'Water', 'Hexane'], 330.0, 99786.77081852616,
     [513.92, 647.3, 507.59999999999997],
     [6140000.0, 22089000.0, 3025000.0],
     [0.644, 0.344, 0.3013],
     [(0.0, 0.0, 1.25590989888, 1.0), (0.23952676305837425, -0.28722436397952344, 0.9125673511881881, 1.0), (1.02085, -0.31803, 0.8347, 1.0)],
     ('g', [0.2593339692701828, 0.1280206787824302, 0.6126453519473909],
      [0.9755983649424887, 0.9950293346408853, 0.9598252720183281]),
     ('l', [0.6000000000000001, 0.30000000000000004, 0.10000000000000002],
      [0.42167632732347593, 0.4246144360973452, 5.880324915835708]),
    ),
    (['Methane', 'Ethane', 'Propane'], 180.0, 257471.1643637595,
     [190.55999999999997, 305.32, 369.83],
     [4599000.0, 4872000.0, 4248000.0],
     [0.0115, 0.0995, 0.1523],
     [(0.0, 0.0, 0.39234, 1.0), (0.10292, 0.0043, 0.52005, 1.0), (0.48785, -0.16071, 0.61838, 1.0)],
     ('g', [0.9104368562932752, 0.07667793795115845, 0.012885205755570403],
      [0.9756294783367411, 0.9334574941336017, 0.8928866733606989]),
     ('l', [0.1, 0.3, 0.6],
      [8.882490351634633, 0.23858531938522445, 0.019175047504618126]),
    ),
    (['H2S', 'Pentane', 'Cyclohexane'], 320.0, 410531.56894500623,
     [373.53, 469.7, 553.54],
     [8960700.0, 3370000.0000000005, 4074799.9999999995],
     [0.0942, 0.2515, 0.2118],
     [(0.36215, -0.002814, 0.50909, 1.0), (0.49677415, -0.1285039786, 0.7518036461, 1.0), (0.57648, -0.06898, 0.68054, 1.0)],
     ('g', [0.7878032233591563, 0.18111103769289208, 0.031085738947953214],
      [0.9761147274672595, 0.9018995838642929, 0.8527717753025266]),
     ('l', [0.2, 0.4, 0.4],
      [3.844931643292002, 0.40835992383874986, 0.06627260197531709]),
    ),
    (['Ethylene glycol', 'Water'], 360.0, 29267.93459699059,
     [720.0, 647.3],
     [9000000.0, 22089000.0],
     [0.5347, 0.344],
     [(-1.89002, 1.34996, 0.91003, 1.0), (0.23952676305837425, -0.28722436397952344, 0.9125673511881881, 1.0)],
     ('g', [0.019241827816865467, 0.9807581721831484],
      [0.9921578351408806, 0.9972838545675811]),
     ('l', [0.5, 0.5],
      [0.0381818604618691, 1.9561885807069062]),
    ),
    (['N2', 'Methane', 'Benzene'], 120.0, 27559851.8759315,
     [126.09999999999997, 190.55999999999997, 562.16],
     [3394400.0000000005, 4599000.0, 4898000.0],
     [0.0403, 0.0115, 0.2108],
     [(0.0, 0.0, 0.436354704, 1.0), (0.0, 0.0, 0.39234, 1.0), (0.66711, -0.10519, 0.68309, 1.0)],
     ('l', [0.8033077188450934, 0.1966738984954148, 1.8382659477998792e-05],
      [0.17518014479614277, 0.024957299092087475, 1.8717943072530678e-09]),
     ('l', [0.02, 0.08, 0.9],
      [7.036178124654293, 0.0613556163723662, 3.823173045430185e-14]),
    ),

    ]

def test_UMRPRU_fugacity_coefficients_against_NeqSim():
    class UMRPRUNeqSim(eq.UMRPRU): # With the gas constant and rounded Peng-Robinson constants of NeqSim
        c2R = 0.077803333 * 8.3144621
        c1R2_c2R = 0.45724333333 * 8.3144621 / 0.077803333
    for IDs, T, P, Tcs, Pcs, omegas, alpha_coeffs, *phases in get_NeqSim_cases():
        gamma = eq.UMRPRUGroupActivityCoefficients(tmo.Chemicals(IDs, cache=True))
        parameters = dict(Tcs=Tcs, Pcs=Pcs, omegas=omegas, alpha_coeffs=alpha_coeffs, gamma=gamma)
        for phase, z, phis in phases:
            assert_allclose(np.exp(lnphis(UMRPRUNeqSim, parameters, z, T, P, phase)), phis,
                            rtol=5e-6, err_msg=f"{IDs}, {phase}")

# %% Parameters

def test_group_assignments():
    chemicals = tmo.Chemicals(['Water', 'Ethanol', 'Cyclohexane', 'Ethane', 'Methane', 'CO2'], cache=True)
    assert [dict(i.VTPR) for i in chemicals] == [
        {16: 1}, {1: 1, 2: 1, 14: 1}, {78: 6}, {1: 2}, {307: 1}, {306: 1}
    ]
    assert [dict(i.UMRPRU) for i in chemicals] == [
        {16: 1}, {1: 1, 2: 1, 14: 1}, {136: 6}, {134: 1}, {122: 1}, {121: 1}
    ]
    # Original UNIFAC groups are used when not assigned for UMR-PRU
    Acetone = tmo.Chemical('Acetone', cache=True)
    assert dict(Acetone.UMRPRU) == dict(Acetone.UNIFAC) == {1: 1, 18: 1}
    # No groups if a subgroup is not available (e.g., carboxylic acids in VTPR)
    assert not tmo.Chemical('AceticAcid', cache=True).VTPR

def test_pure_component_parameters():
    for ID in ('Water', 'Ethanol', 'Acetone', 'Hexane', 'Benzene', 'Propane',
               'AceticAcid', 'Furfural', 'EthyleneGlycol'):
        chemical = tmo.Chemical(ID, cache=True)
        Tb = chemical.Tb
        for EOS in (eq.VTPR, eq.UMRPRU):
            alpha_coeffs, c = EOS.pure_parameters(chemical)
            eos = EOS.eos_pure(Tc=chemical.Tc, Pc=chemical.Pc, omega=chemical.omega,
                               alpha_coeffs=alpha_coeffs, c=c, T=Tb, P=101325.)
            # Vapor pressure at the normal boiling point
            assert_allclose(eos.Psat(Tb), 101325., rtol=0.03, err_msg=f"{EOS.__name__}: {ID}")
    # Parameters of ethylene glycol in databases were fitted with other critical properties
    EthyleneGlycol = tmo.Chemical('EthyleneGlycol', cache=True)
    for EOS in (eq.VTPR, eq.UMRPRU):
        options = EOS.pure_parameter_options(EthyleneGlycol)
        assert len(options) > 1 and EOS.pure_parameters(EthyleneGlycol) == options[-1]
    # Parameters of water in databases are used
    Water = tmo.Chemical('Water', cache=True)
    for EOS in (eq.VTPR, eq.UMRPRU):
        assert EOS.pure_parameters(Water) == EOS.pure_parameter_options(Water)[0]

def test_second_composition_derivatives_not_implemented():
    chemicals = tmo.Chemicals(['Hexane', 'Ethanol'], cache=True)
    eos = eq.VTPR(T=330., P=1e5, zs=[0.5, 0.5], **eq.VTPR.parameters(chemicals))
    with pytest.raises(NotImplementedError):
        eos.d2a_alpha_dzizjs
    with pytest.raises(NotImplementedError):
        eos.d2b_dninjs

if __name__ == '__main__':
    test_fugacity_coefficients_are_partial_molar_departure_Gibbs_energies()
    test_temperature_and_pressure_derivatives()
    test_pure_component_limit_and_updated_conditions()
    test_UMRPRU_fugacity_coefficients_against_NeqSim()
    test_group_assignments()
    test_pure_component_parameters()
    test_second_composition_derivatives_not_implemented()
