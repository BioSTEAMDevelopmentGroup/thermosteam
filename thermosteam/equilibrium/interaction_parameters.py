# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020, Yoel Cortes-Pena <yoelcortes@gmail.com>
#
# This module is under the UIUC open-source license. See
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
Binary interaction parameters (kij) of cubic equations of state (EOS).

Peng-Robinson (PR) and Soave-Redlich-Kwong (SRK) interaction parameters are
from ChemSep (DECHEMA parameters; Artistic License 2.0, see
data/ChemSep_Artistic_license_2_0.txt). PR interaction parameters of polar 
mixtures missing in ChemSep (e.g., ethanol and water) are from fits to 
vapor-liquid equilibrium data [3]_. Other missing PR interaction parameters are
estimated with the E-PPR78 group contribution method [2]_ using ChemSep's
mapping of UNIFAC subgroups to PPR78 groups (data/chemsep_fac2ppr78.txt).
If E-PPR78 groups are not available (e.g., alcohols), PR interaction 
parameters are predicted from activity coefficients at infinite dilution [3]_.
Missing SRK interaction parameters are estimated from PR interaction
parameters using the PR2SRK relationship [1]_.

Interaction parameters of the Lee-Kesler EOS with the mixing rules of Plöcker,
Knapp, and Prausnitz (data/plocker_knapp_kij.tsv) are those of Table I in [4]_
as listed in Clapeyron.jl (MIT license, see data/Clapeyron_MIT_license.txt).
The data file notes how they compare to the lists in pychemqt and DWSIM.

Association and solvation parameters of the Hayden-O'Connell correlation for
second virial coefficients [5]_ (data/hayden_oconnell_eta.tsv) are those of 
Prausnitz et al. [6]_ as listed in ChemSep (Artistic License 2.0, see 
data/ChemSep_Artistic_license_2_0.txt). Pairs of carboxylic acids, esters, 
alcohols, and water that are not listed default to the value that all listed 
pairs of the same chemical classes share (see `Hayden_OConnell_class_etas`).

References
----------
.. [1] Jaubert, J.-N.; Privat, R. Relationship between the Binary Interaction
   Parameters (kij) of the Peng-Robinson and Those of a Soave-Redlich-Kwong
   Equation of State: Application to the Definition of the PR2SRK Model.
   Fluid Phase Equilib. 2010, 295 (1), 26-37.
.. [2] Qian, J.-W.; Privat, R.; Jaubert, J.-N. Predicting the Phase
   Equilibria, Critical Phenomena, and Mixing Enthalpies of Binary Aqueous
   Systems Containing Alkanes, Cycloalkanes, Aromatics, Alkenes, and Gases
   (N2, CO2, H2S, H2) with the PPR78 Equation of State. Ind. Eng. Chem. Res.
   2013, 52 (46), 16457-16490.
.. [3] Lotfollahi, M. N.; Modarress, H.; Khodakarami, B. VLE Predictions of
   Strongly Non-Ideal Binary Mixtures by Modifying Van Der Waals and
   Orbey-Sandler Mixing Rules. Iran. J. Chem. Chem. Eng. 2007, 26 (3), 73-80.
.. [4] Plöcker, U.; Knapp, H.; Prausnitz, J. Calculation of High-Pressure
   Vapor-Liquid Equilibria from a Corresponding-States Correlation with
   Emphasis on Asymmetric Mixtures. Ind. Eng. Chem. Process Des. Dev. 1978,
   17 (3), 324-332.
.. [5] Hayden, J. G.; O'Connell, J. P. A Generalized Method for Predicting 
   Second Virial Coefficients. Ind. Eng. Chem. Process Des. Dev. 1975, 
   14 (3), 209-216.
.. [6] Prausnitz, J. M.; Anderson, T. F.; Grens, E. A.; Eckert, C. A.; 
   Hsieh, R.; O'Connell, J. P. Computer Calculations for Multicomponent 
   Vapor-Liquid and Liquid-Liquid Equilibria; Prentice-Hall: Englewood 
   Cliffs, NJ, 1980.

"""
import os
import re
from math import log, sqrt
from thermo.interaction_parameters import IPDB
from thermo.eos import PR, SRK
from thermo.group_contribution.ppr78 import PPR78_kij
from chemicals.identifiers import sorted_CAS_key

__all__ = ('PR2SRK_kij', 'PPR78_groups', 'infinite_dilution_PR_kij', 'PR_kij', 'SRK_kij',
           'PR_kijs', 'SRK_kijs', 'Plocker_Knapp_kijs', 'Hayden_OConnell_etas', 
           'Hayden_OConnell_class_etas', 'get_kijs')

data_folder = os.path.join(os.path.dirname(__file__), 'data')

IPDB.load_json(os.path.join(data_folder, 'chemsep_srk.json'), 'ChemSep SRK')

def load_UNIFAC_to_PPR78():
    # Return a dictionary of UNIFAC subgroup numbers (as in thermo) to
    # PPR78 group counts and whether the groups change in rings.
    # ChemSep numbers the C=C subgroup as 9, so subgroups numbered 9-69
    # elsewhere are numbered 10-70 in ChemSep.
    UNIFAC_to_PPR78 = {}
    with open(os.path.join(data_folder, 'chemsep_fac2ppr78.txt')) as file:
        next(file) # Header
        for line in file:
            if line.startswith('#'): continue
            subgroup, *values = line.split()
            subgroup = int(subgroup)
            if values[0] == '0': continue # No PPR78 groups
            if values[0] == 'same':
                groups = {subgroup: 1}
            else: # Pairs of group counts and PPR78 group numbers
                counts = [int(i) for i in values if not i.startswith('fix')]
                groups = dict(zip(counts[1::2], counts[::2]))
            cyclic = values[-1].startswith('fix_cyclic')
            if subgroup == 9:
                subgroup = 70
            elif 9 < subgroup <= 70:
                subgroup -= 1
            UNIFAC_to_PPR78[subgroup] = (groups, cyclic)
    return UNIFAC_to_PPR78

UNIFAC_to_PPR78 = load_UNIFAC_to_PPR78()

def load_binary_parameters(file):
    # Return a dictionary of binary parameters by CAS numbers from a tab 
    # separated file with the CAS numbers and the parameter in each line
    parameters = {}
    with open(os.path.join(data_folder, file)) as file:
        for line in file:
            if line.startswith('#') or line.startswith('CAS'): continue
            CAS_1, CAS_2, value, *names = line.split('\t')
            parameters[' '.join(sorted_CAS_key([CAS_1, CAS_2]))] = float(value)
    return parameters

#: Binary interaction parameters of the Lee-Kesler EOS with the mixing rules
#: of Plöcker, Knapp, and Prausnitz by CAS numbers (Table I in [4]_).
Plocker_Knapp_kij_data = load_binary_parameters('plocker_knapp_kij.tsv')

#: Association (same chemical) and solvation (different chemicals) parameters 
#: of the Hayden-O'Connell correlation by CAS numbers [6]_. Parameters may be 
#: added or replaced; e.g., the association parameter of a carboxylic acid 
#: (4.5 [5]_): `Hayden_OConnell_eta_data['107-92-6 107-92-6'] = 4.5`.
Hayden_OConnell_eta_data = load_binary_parameters('hayden_oconnell_eta.tsv')

#: UNIFAC subgroups that identify the chemical classes with default 
#: association and solvation parameters
Hayden_OConnell_class_groups = {
    'carboxylic acid': frozenset([42, 43]), # COOH, HCOOH
    'ester': frozenset([21, 22, 23, 77]), # CH3COO, CH2COO, HCOO, COO
    'alcohol': frozenset([14, 15, 62]), # OH, CH3OH, DOH
    'water': frozenset([16]), # H2O
}

#: Default association and solvation parameters of the Hayden-O'Connell 
#: correlation by pair of chemical classes, for pairs of chemicals not in 
#: `Hayden_OConnell_eta_data`. Each is the value shared by all pairs of the 
#: same classes listed by Prausnitz et al. [6]_ (e.g., 2.5 for all 29 pairs 
#: of a carboxylic acid and an alcohol), with 4.5 for carboxylic acids as 
#: recommended by Hayden and O'Connell [5]_. Two exceptions among the listed 
#: values: the association parameters of alcohols range from 1.0 to 2.2 (the 
#: default is their median and the value of all unlike pairs of alcohols) 
#: and that of methyl acetate is 0.85 (0.53 for all other esters).
Hayden_OConnell_class_etas = {
    ('carboxylic acid', 'carboxylic acid'): 4.5,
    ('alcohol', 'carboxylic acid'): 2.5,
    ('carboxylic acid', 'water'): 2.5,
    ('carboxylic acid', 'ester'): 2.0,
    ('alcohol', 'alcohol'): 1.55,
    ('alcohol', 'water'): 1.55,
    ('alcohol', 'ester'): 1.3,
    ('ester', 'water'): 1.3,
    ('ester', 'ester'): 0.53,
    ('water', 'water'): 1.7,
}

#: PPR78 groups of molecules by CAS number.
PPR78_molecules = {
    '74-82-8': 5, # Methane
    '74-84-0': 6, # Ethane
    '124-38-9': 12, # Carbon dioxide
    '7727-37-9': 13, # Nitrogen
    '7783-06-4': 14, # Hydrogen sulfide
    '7732-18-5': 16, # Water
    '74-85-1': 17, # Ethylene
    '1333-74-0': 21, # Hydrogen
    '630-08-0': 28, # Carbon monoxide
    '7440-59-7': 29, # Helium
    '7440-37-1': 30, # Argon
    '7446-09-5': 31, # Sulfur dioxide
    '7782-44-7': 32, # Oxygen
    '10102-43-9': 33, # Nitric oxide
    '463-58-1': 34, # Carbonyl sulfide
    '7664-41-7': 35, # Ammonia
    '10024-97-2': 37, # Nitrous oxide
    '74-86-2': 38, # Acetylene
}

#: PR interaction parameters and the temperature [K] of the vapor-liquid
#: equilibrium data they were fitted to, by CAS numbers (Table 1 in [3]_).
literature_PR_kijs = {
    ' '.join(sorted_CAS_key(key)): value for key, value in [
        (('64-17-5', '7732-18-5'), (-0.096, 363.15)), # Ethanol and water
        (('67-63-0', '7732-18-5'), (-0.180, 298.15)), # 2-Propanol and water
        (('67-56-1', '67-64-1'), (-0.042, 298.15)), # Methanol and acetone
        (('64-17-5', '142-82-5'), (0.017, 333.15)), # Ethanol and heptane
        (('71-43-2', '71-23-8'), (0.057, 348.15)), # Benzene and 1-propanol
    ]
}

#: Constants of the excess Gibbs energy at infinite pressure of cubic EOS
#: with van der Waals one-fluid mixing rules:
#: Lambda = ln[(1 + d1)/(1 + d2)] / (d1 - d2), where V^2 + (d1 + d2)bV + d1*d2*b^2
#: is the denominator of the attractive term.
Lambda_PR = log((2. + sqrt(2.)) / (2. - sqrt(2.))) / (2. * sqrt(2.))
Lambda_SRK = log(2.)

#: Default temperature [K] at which PR interaction parameters are estimated
#: and converted when the temperature of the data is not available.
T_default = 298.15

def PR2SRK_kij(kij, T, Tc1, Pc1, omega1, Tc2, Pc2, omega2):
    r"""
    Return the binary interaction parameter of the SRK EOS which gives the
    same excess Gibbs energy at infinite pressure as the PR EOS with the
    given binary interaction parameter (PR2SRK) [1]_:

    .. math::

        k_{ij}^{SRK} = \frac{E_{ij}^{SRK} - (\delta_i^{SRK} - \delta_j^{SRK})^2}
        {2\delta_i^{SRK}\delta_j^{SRK}}

        E_{ij}^{SRK} = \frac{\Lambda^{PR}\Omega_b^{PR}}{\Lambda^{SRK}\Omega_b^{SRK}}
        \left[(\delta_i^{PR} - \delta_j^{PR})^2 + 2\delta_i^{PR}\delta_j^{PR} k_{ij}^{PR}\right]

        \delta_i = \frac{\sqrt{a_i(T)}}{b_i}

    Parameters
    ----------
    kij : float
        PR binary interaction parameter.
    T : float
        Temperature [K].
    Tc1, Tc2 : float
        Critical temperatures [K].
    Pc1, Pc2 : float
        Critical pressures [Pa].
    omega1, omega2 : float
        Acentric factors.

    Examples
    --------
    >>> from thermosteam.equilibrium import PR2SRK_kij
    >>> # Nitrogen/ethane at 200 K
    >>> round(PR2SRK_kij(0.0533, 200., 126.2, 3394387., 0.0372, 305.32, 4872000., 0.0995), 4)
    0.0427

    """
    deltas = {}
    for EOS in (PR, SRK):
        eos1 = EOS(Tc=Tc1, Pc=Pc1, omega=omega1, T=T, P=101325.)
        eos2 = EOS(Tc=Tc2, Pc=Pc2, omega=omega2, T=T, P=101325.)
        deltas[EOS] = (sqrt(eos1.a_alpha) / eos1.b, sqrt(eos2.a_alpha) / eos2.b)
    d1, d2 = deltas[PR]
    E = (d1 - d2) ** 2 + 2. * d1 * d2 * kij
    E *= (Lambda_PR * PR.c2) / (Lambda_SRK * SRK.c2)
    d1, d2 = deltas[SRK]
    return (E - (d1 - d2) ** 2) / (2. * d1 * d2)

def has_ring(smiles):
    # Ring closures are digits outside brackets
    return any([i.isdigit() for i in re.sub(r'\[[^\]]*\]', '', smiles)])

def PPR78_groups(chemical):
    """
    Return PPR78 group counts (by group number) of a chemical using ChemSep's
    mapping of UNIFAC subgroups to PPR78 groups, or None if not available.
    Chemicals with groups that change in rings (e.g., cycloalkanes) are not
    supported.

    Examples
    --------
    >>> import thermosteam as tmo
    >>> from thermosteam.equilibrium import PPR78_groups
    >>> PPR78_groups(tmo.Chemical('Toluene'))
    {7: 5, 8: 1, 1: 1}
    >>> PPR78_groups(tmo.Chemical('CO2'))
    {12: 1}

    """
    if chemical.CAS in PPR78_molecules: return {PPR78_molecules[chemical.CAS]: 1}
    UNIFAC = chemical.UNIFAC
    if not UNIFAC: return None
    ring = has_ring(chemical.smiles) if chemical.smiles else True
    groups = {}
    for subgroup, count in UNIFAC.items():
        if subgroup not in UNIFAC_to_PPR78: return None
        PPR78_counts, cyclic = UNIFAC_to_PPR78[subgroup]
        if cyclic and ring: return None
        for group, n in PPR78_counts.items():
            groups[group] = groups.get(group, 0) + n * count
    return groups

def infinite_dilution_PR_kij(chemical1, chemical2, T=T_default, P=101325.):
    r"""
    Return the PR binary interaction parameter of two chemicals predicted
    from their activity coefficients at infinite dilution [3]_, or None if 
    not available. Activity coefficients are estimated by the modified 
    (Dortmund) UNIFAC 2.0 method, so both chemicals must have Dortmund groups. 
    Both chemicals must also be liquids at the given temperature and pressure 
    according to the PR EOS.
    
    For each chemical at infinite dilution in the other, the interaction 
    parameter is solved from the liquid fugacity coefficients of the PR EOS 
    with van der Waals one-fluid mixing rules:

    .. math::

        \ln \gamma_i^\infty = \ln \phi_i^\infty - \ln \phi_i
    
    The interaction parameter in [3]_ varies linearly with composition 
    between these two values. The value at equimolar composition (their 
    average) is returned.

    Parameters
    ----------
    chemical1, chemical2 : :class:`~thermosteam.Chemical`
    T : float, optional
        Temperature [K]. Defaults to 298.15.
    P : float, optional
        Pressure [Pa]. Defaults to 101325.

    Examples
    --------
    >>> import thermosteam as tmo
    >>> from thermosteam.equilibrium import infinite_dilution_PR_kij
    >>> Water, Ethanol = tmo.Chemicals(['Water', 'Ethanol'])
    >>> # A fit to vapor-liquid equilibrium data at 363.15 K gives -0.096 [3]_
    >>> round(infinite_dilution_PR_kij(Water, Ethanol, T=363.15), 4)
    -0.1053

    """
    from .activity_coefficients import ModifiedUNIFAC2ActivityCoefficients
    chemicals = (chemical1, chemical2)
    if not (chemical1.Dortmund and chemical2.Dortmund): return None
    eos = [PR(Tc=i.Tc, Pc=i.Pc, omega=i.omega, T=T, P=P) for i in chemicals]
    if not (hasattr(eos[0], 'Z_l') and hasattr(eos[1], 'Z_l')): return None
    gamma = ModifiedUNIFAC2ActivityCoefficients(chemicals)
    RT = 8.31446261815324 * T
    kij = 0.
    for solvent, solute in ((0, 1), (1, 0)):
        x = [0., 0.]
        x[solvent] = 1.
        lngamma = log(gamma(x, T)[solute]) # At infinite dilution
        a = eos[solvent].a_alpha
        b = eos[solvent].b
        Z = eos[solvent].Z_l
        a_solute = eos[solute].a_alpha
        b_ratio = eos[solute].b / b
        B = b * P / RT
        # Coefficient of the attractive term of the log fugacity coefficient
        C = a / (2. * sqrt(2.) * b * RT) * log((Z + (1. + sqrt(2.)) * B) / (Z + (1. - sqrt(2.)) * B))
        # Log fugacity coefficient of the solute at infinite dilution:
        # b_ratio * (Z - 1) - log(Z - B) - C * (2 * (1 - kij) * sqrt(a_solute / a) - b_ratio);
        # it must be the log activity coefficient plus the log fugacity 
        # coefficient of the pure solute, which gives the interaction parameter
        lnphi = lngamma + log(eos[solute].phi_l)
        kij += 1. - 0.5 * sqrt(a / a_solute) * (b_ratio + (b_ratio * (Z - 1.) - log(Z - B) - lnphi) / C)
    return 0.5 * kij # At equimolar composition

def PR_kij(chemical1, chemical2):
    """
    Return the PR binary interaction parameter of two chemicals and the
    temperature [K] it applies to, or None if not available. The interaction
    parameter is taken from ChemSep PR data (at the temperature of the data,
    or 298.15 K if not available), from fits to vapor-liquid equilibrium 
    data in the literature, estimated with E-PPR78 (at 298.15 K), or 
    predicted from activity coefficients at infinite dilution (at 298.15 K).

    Parameters
    ----------
    chemical1, chemical2 : :class:`~thermosteam.Chemical`

    """
    key = ' '.join(sorted_CAS_key([chemical1.CAS, chemical2.CAS]))
    PR_data = IPDB.tables['ChemSep PR']
    if key in PR_data:
        data = PR_data[key]
        return data['kij'], data['T'] or data['Tmin'] or T_default
    if key in literature_PR_kijs: return literature_PR_kijs[key]
    groups1 = PPR78_groups(chemical1)
    groups2 = PPR78_groups(chemical2)
    if groups1 and groups2:
        a, b = chemical1, chemical2
        kij = PPR78_kij(T_default, groups1, groups2, a.Tc, a.Pc, a.omega,
                        b.Tc, b.Pc, b.omega, version='extended', string=False)
        return kij, T_default
    kij = infinite_dilution_PR_kij(chemical1, chemical2)
    if kij is not None: return kij, T_default

def SRK_kij(chemical1, chemical2):
    """
    Return the SRK binary interaction parameter of two chemicals. The
    interaction parameter is taken from ChemSep SRK data if available;
    otherwise, it is estimated from the PR interaction parameter (see
    :func:`~thermosteam.equilibrium.PR_kij`) using the PR2SRK relationship.
    Return zero if none of these are available.

    Parameters
    ----------
    chemical1, chemical2 : :class:`~thermosteam.Chemical`

    """
    key = ' '.join(sorted_CAS_key([chemical1.CAS, chemical2.CAS]))
    SRK_data = IPDB.tables['ChemSep SRK']
    if key in SRK_data: return SRK_data[key]['kij']
    PR = PR_kij(chemical1, chemical2)
    if PR is None: return 0.
    kij, T = PR
    a, b = chemical1, chemical2
    return PR2SRK_kij(kij, T, a.Tc, a.Pc, a.omega, b.Tc, b.Pc, b.omega)

def PR_kijs(chemicals):
    """
    Return a matrix of PR binary interaction parameters (see
    :func:`~thermosteam.equilibrium.PR_kij`). Missing interaction parameters
    are zero.

    Parameters
    ----------
    chemicals : Iterable[:class:`~thermosteam.Chemical`]

    """
    chemicals = tuple(chemicals)
    N = len(chemicals)
    kijs = [[0.] * N for i in range(N)]
    for i in range(N):
        for j in range(i + 1, N):
            PR = PR_kij(chemicals[i], chemicals[j])
            if PR is None: continue
            kij, T = PR
            kijs[i][j] = kijs[j][i] = kij
    return kijs

def SRK_kijs(chemicals):
    """
    Return a matrix of SRK binary interaction parameters (see
    :func:`~thermosteam.equilibrium.SRK_kij`).

    Parameters
    ----------
    chemicals : Iterable[:class:`~thermosteam.Chemical`]

    """
    chemicals = tuple(chemicals)
    N = len(chemicals)
    kijs = [[0.] * N for i in range(N)]
    for i in range(N):
        for j in range(i + 1, N):
            kijs[i][j] = kijs[j][i] = SRK_kij(chemicals[i], chemicals[j])
    return kijs

def Plocker_Knapp_kijs(chemicals):
    """
    Return a matrix of binary interaction parameters of the Lee-Kesler EOS 
    with the mixing rules of Plöcker, Knapp, and Prausnitz [4]_, in which the 
    binary critical temperature is kij * sqrt(Tc_i * Tc_j). Missing 
    interaction parameters are one.

    Parameters
    ----------
    chemicals : Iterable[:class:`~thermosteam.Chemical`]

    Examples
    --------
    >>> import thermosteam as tmo
    >>> chemicals = tmo.Chemicals(['Methane', 'Propane', 'Water'], cache=True)
    >>> tmo.equilibrium.Plocker_Knapp_kijs(chemicals)
    [[1.0, 1.113, 1.0], [1.113, 1.0, 1.0], [1.0, 1.0, 1.0]]

    """
    chemicals = tuple(chemicals)
    N = len(chemicals)
    kijs = [[1.] * N for i in range(N)]
    data = Plocker_Knapp_kij_data
    for i in range(N):
        for j in range(i + 1, N):
            key = ' '.join(sorted_CAS_key([chemicals[i].CAS, chemicals[j].CAS]))
            if key in data: kijs[i][j] = kijs[j][i] = data[key]
    return kijs

def Hayden_OConnell_etas(chemicals):
    """
    Return a matrix of association (diagonal) and solvation (off-diagonal)
    parameters of the Hayden-O'Connell correlation for second virial 
    coefficients [5]_ from `Hayden_OConnell_eta_data` [6]_. 
    
    Pairs that are not listed default to the parameter of their chemical 
    classes in `Hayden_OConnell_class_etas` (carboxylic acids, esters, 
    alcohols, and water, as identified by UNIFAC groups). A chemical with 
    groups of more than one class (e.g., a hydroxy acid) takes the largest 
    parameter of its classes, as the strongest interaction governs 
    association (e.g., the parameter listed for 2-ethoxyethanol is that of 
    alcohols). All other pairs are zero (i.e., no association or solvation).

    Examples
    --------
    Listed parameters:
    
    >>> import thermosteam as tmo
    >>> chemicals = tmo.Chemicals(['AceticAcid', 'Water', 'Hexane'])
    >>> tmo.equilibrium.Hayden_OConnell_etas(chemicals)
    [[4.5, 2.5, 0.0], [2.5, 1.7, 0.0], [0.0, 0.0, 0.0]]

    Lactic acid and methyl lactate are not listed and default to the 
    parameters of their chemical classes:
        
    >>> chemicals = tmo.Chemicals(['LacticAcid', 'MethylLactate', 'Water'])
    >>> tmo.equilibrium.Hayden_OConnell_etas(chemicals)
    [[4.5, 2.5, 2.5], [2.5, 1.55, 1.55], [2.5, 1.55, 1.7]]

    """
    chemicals = tuple(chemicals)
    N = len(chemicals)
    etas = [[0.] * N for i in range(N)]
    data = Hayden_OConnell_eta_data
    class_etas = Hayden_OConnell_class_etas
    classes = [
        [name for name, groups in Hayden_OConnell_class_groups.items() 
         if chemical.UNIFAC and not groups.isdisjoint(chemical.UNIFAC)]
        for chemical in chemicals
    ]
    for i in range(N):
        for j in range(i, N):
            key = ' '.join(sorted_CAS_key([chemicals[i].CAS, chemicals[j].CAS]))
            if key in data: 
                eta = data[key]
            else:
                eta = max([class_etas[tuple(sorted([a, b]))] for a in classes[i] for b in classes[j]], default=0.)
            etas[i][j] = etas[j][i] = eta
    return etas

def get_kijs(name, chemicals):
    """
    Return a matrix of binary interaction parameters from a ChemSep database
    (e.g., 'ChemSep PR' or 'ChemSep SRK').

    Parameters
    ----------
    name : str
        Name of database.
    chemicals : Iterable[:class:`~thermosteam.Chemical`]

    """
    if name == 'ChemSep PR':
        return PR_kijs(chemicals)
    elif name == 'ChemSep SRK':
        return SRK_kijs(chemicals)
    else:
        return IPDB.get_ip_asymmetric_matrix(name, [i.CAS for i in chemicals], 'kij')
