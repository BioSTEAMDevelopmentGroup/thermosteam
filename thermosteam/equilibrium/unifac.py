# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020, Yoel Cortes-Pena <yoelcortes@gmail.com>
#
# A significant portion of this module originates from:
# Chemical Engineering Design Library (ChEDL). Utilities for process modeling.
# Copyright (C) 2020 Caleb Bell <Caleb.Andrew.Bell@gmail.com>
#
# This module is under a dual license:
# 1. The UIUC open-source license. See
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
#
# 2. The MIT open-source license. See
# https://github.com/CalebBell/thermo/blob/master/LICENSE.txt for details.
'''
UNIFAC groups, group assignments, and group interaction parameters.

Data sources:

* UNIFAC, modified UNIFAC (Dortmund), NIST, and PSRK: thermo.
* VTPR: Subgroups and interaction parameters [1]_ [2]_ [3]_ are from thermo, 
  with 3 pairs corrected (see `get_interaction_parameters`). Group 
  assignments are those of modified UNIFAC (Dortmund) in thermo, plus 
  `VTPR_assignments` for molecules that are groups themselves.
* UMR-PRU [4]_ [5]_: NeqSim (https://github.com/equinor/neqsim, commit 
  43ce47c; Apache License 2.0, see data/NeqSim_Apache_license_2_0.txt). 
  Files in src/main/resources/data were reformatted to 
  data/neqsim_umrpru_*.tsv with these changes:

  * Interaction parameters (UNIFACInterParam[A, B, C]_UMRMC.csv): 26 pairs 
    (mostly of NH3, O2, Ar, and CO) are PSRK parameters in NeqSim, some 
    incomplete, and were replaced by the PSRK parameters in thermo.
  * Group assignments (UNIFACcompUMRPRU.csv): MEG and TEG are those of 
    UNIFACcompUMRPRUMC.csv, and 5 components that are not in COMP.csv or 
    have no CAS number were left out.
  * Subgroups (UNIFACGroupParam.csv): no changes.

References
----------
.. [1] Schmid, B.; Gmehling, J. Revised Parameters and Typical Results of the
   VTPR Group Contribution Equation of State. Fluid Phase Equilib. 2012, 317,
   110-126.
.. [2] Schmid, B.; Schedemann, A.; Gmehling, J. Extension of the VTPR Group
   Contribution Equation of State: Group Interaction Parameters for
   Additional 192 Group Combinations and Typical Results. Ind. Eng. Chem.
   Res. 2014, 53 (8), 3393-3405.
.. [3] Schmid, B.; Gmehling, J. Present Status of the Group Contribution
   Equation of State VTPR and Typical Applications for Process Development.
   Fluid Phase Equilib. 2016, 425, 443-450.
.. [4] Voutsas, E.; Magoulas, K.; Tassios, D. Universal Mixing Rule for Cubic
   Equations of State Applicable to Symmetric and Asymmetric Systems: Results
   with the Peng-Robinson Equation of State. Ind. Eng. Chem. Res. 2004, 43
   (19), 6238-6246.
.. [5] Louli, V.; Pappa, G.; Boukouvalas, C.; Skouras, S.; Solbraa, E.;
   Christensen, K. O.; Voutsas, E. Measurement and Prediction of Dew Point
   Curves of Natural Gas Mixtures. Fluid Phase Equilib. 2012, 334, 1-9.

'''
import os
from thermo import unifac as thermo_unifac
from thermo.unifac import (
    UNIFAC_subgroup, UFSG, DOUFSG, NISTUFSG, PSRKSG, VTPRSG,
    DDBST_UNIFAC_assignments,
    DDBST_MODIFIED_UNIFAC_assignments,
    DDBST_PSRK_assignments,
    load_group_assignments_DDBST,
)

__all__ = ('GroupCounts',
           'UNIFACGroupCounts',
           'DortmundGroupCounts',
           'NISTGroupCounts',
           'PSRKGroupCounts',
           'VTPRGroupCounts',
           'UMRPRUGroupCounts',
           'get_group_counts',
           'get_interaction_parameters')

data_folder = os.path.join(os.path.dirname(__file__), 'data')

def read_data(file):
    # Return rows of a tab-separated data file without comments and the header
    with open(os.path.join(data_folder, file)) as f:
        rows = [line.rstrip('\n').split('\t') for line in f if not line.startswith('#')]
    return rows[1:]

# Subgroups missing in thermo
DOUFSG[179] = UNIFAC_subgroup(179, 'BTI-', 85, 'BTI', 5.8504, 5.7513)
NISTUFSG[186] = UNIFAC_subgroup(186, 'CH(O)2', 74, 'Acetal', 0.9347, 0.708)

#: UMR-PRU subgroups (original UNIFAC subgroups, gases, and cyclic alkane groups).
UMRPRUSG = {
    int(subgroup): UNIFAC_subgroup(int(subgroup), group, int(main_group), main_group_name, float(R), float(Q))
    for subgroup, group, main_group, main_group_name, R, Q, reference in read_data('neqsim_umrpru_subgroups.tsv')
}


class GroupCounts(dict):
    __slots__ = ()

    def __init_subclass__(cls):
        cls.ids_by_group_name = {subgroup.group: key
                                 for key, subgroup in cls.subgroups_by_id.items()}

    def copy(self):
        return self.__class__(self)

    def set_group_counts_by_name(self, group_counts: dict, reset=True):
        if reset: self.clear()
        ids_by_group_name = self.ids_by_group_name
        for name, count in group_counts.items():
            key = ids_by_group_name[name]
            self[key] = self.get(key, 0) + count

    def _show_group_counts(self):
        if self:
            subgroups_by_id = self.subgroups_by_id
            return ', '.join([str(count) + subgroups_by_id[key].group
                              for key, count in self.items()])
        else:
            return 'Empty'

    def __str__(self):
        return f"<{self._show_group_counts()}>"

    def __repr__(self):
        return f"<{type(self).__name__}: {self._show_group_counts()}>"


class UNIFACGroupCounts(GroupCounts):
    __slots__ = ()
    subgroups_by_id = UFSG

class DortmundGroupCounts(GroupCounts):
    __slots__ = ()
    subgroups_by_id = DOUFSG

class NISTGroupCounts(GroupCounts):
    __slots__ = ()
    subgroups_by_id = NISTUFSG

class PSRKGroupCounts(GroupCounts):
    __slots__ = ()
    subgroups_by_id = PSRKSG

class VTPRGroupCounts(GroupCounts):
    __slots__ = ()
    subgroups_by_id = VTPRSG

class UMRPRUGroupCounts(GroupCounts):
    __slots__ = ()
    subgroups_by_id = UMRPRUSG


#: VTPR group assignments (by InChI key) of molecules that are groups
#: themselves and have no modified UNIFAC (Dortmund) groups, matched to the
#: VTPR subgroups in thermo.
VTPR_assignments = {
    'VGGSQFUCUMXWEO-UHFFFAOYSA-N': {250: 1}, # Ethylene
    'QGZKDVFQNNGYKY-UHFFFAOYSA-N': {300: 1}, # Ammonia
    'UGFAIRIUMAVXCW-UHFFFAOYSA-N': {301: 1}, # Carbon monoxide
    'UFHFLCQGNIYNRP-UHFFFAOYSA-N': {302: 1}, # Hydrogen
    'RWSOTUBLDIXVET-UHFFFAOYSA-N': {303: 1}, # Hydrogen sulfide
    'IJGRMHOSHXDMSA-UHFFFAOYSA-N': {304: 1}, # Nitrogen
    'XKRFYHLGVUSROY-UHFFFAOYSA-N': {305: 1}, # Argon
    'CURLTUGMZLYLDI-UHFFFAOYSA-N': {306: 1}, # Carbon dioxide
    'VNWKTOKETHGBQD-UHFFFAOYSA-N': {307: 1}, # Methane
    'MYMOFIZGZYHOMD-UHFFFAOYSA-N': {308: 1}, # Oxygen
    'RAHZWNYVWXNFOC-UHFFFAOYSA-N': {310: 1}, # Sulfur dioxide
    'GQPLMRYTRLFLPF-UHFFFAOYSA-N': {312: 1}, # Nitrous oxide
    'SWQJXJOGLNCZEY-UHFFFAOYSA-N': {314: 1}, # Helium
    'GKAOGPIIYCISHV-UHFFFAOYSA-N': {315: 1}, # Neon
    'VEXZGXHMUGYJMC-UHFFFAOYSA-N': {319: 1}, # Hydrogen chloride
    'QSHDDOUJBYECFT-UHFFFAOYSA-N': {345: 1}, # Mercury
    'TXEYQDLBPFQVAA-UHFFFAOYSA-N': {146: 1}, # Tetrafluoromethane
    'RWRIWBAIICGTTQ-UHFFFAOYSA-N': {140: 1}, # Difluoromethane
}

#: UMR-PRU group assignments (by InChI key), loaded on first request.
UMRPRU_assignments = {}

group_counts_classes = {
    'UNIFAC': UNIFACGroupCounts,
    'Dortmund': DortmundGroupCounts,
    'NIST': NISTGroupCounts,
    'PSRK': PSRKGroupCounts,
    'VTPR': VTPRGroupCounts,
    'UMRPRU': UMRPRUGroupCounts,
}
group_assignments = { # TODO: Add NIST UNIFAC group assignments
    'UNIFAC': DDBST_UNIFAC_assignments,
    'Dortmund': DDBST_MODIFIED_UNIFAC_assignments,
    'PSRK': DDBST_PSRK_assignments,
    'VTPR': VTPR_assignments,
    'UMRPRU': UMRPRU_assignments,
}
#: Group assignments with the same subgroups, used when a chemical has no
#: assignment and all subgroups are available: VTPR uses modified UNIFAC 
#: (Dortmund) subgroups and UMR-PRU uses original UNIFAC subgroups.
alternative_group_assignments = {
    'VTPR': 'Dortmund',
    'UMRPRU': 'UNIFAC',
}

def load_group_assignments():
    if DDBST_UNIFAC_assignments: return # Already loaded
    load_group_assignments_DDBST()
    # Group assignments missing in thermo
    DDBST_MODIFIED_UNIFAC_assignments['PEDCQBHIVMGVHV-UHFFFAOYSA-N'] = {2: 2, 3: 1, 14: 2, 81: 1} # Glycerol
    for InChI_key, CAS, name, groups in read_data('neqsim_umrpru_group_assignments.tsv'):
        UMRPRU_assignments[InChI_key] = {
            int(subgroup): int(count)
            for subgroup, count in [i.split(':') for i in groups.split()]
        }

def get_group_counts(name, InChI_key):
    """
    Return group counts of a chemical (by InChI key) for the given group
    contribution method (i.e., 'UNIFAC', 'Dortmund', 'PSRK', 'NIST', 'VTPR',
    or 'UMRPRU'). Group assignments are loaded on first request. Returns
    empty group counts if not available.
    """
    GroupCounts = group_counts_classes[name]
    if InChI_key is None or name not in group_assignments: return GroupCounts()
    load_group_assignments()
    groups = group_assignments[name].get(InChI_key, ())
    if not groups and name in alternative_group_assignments:
        groups = group_assignments[alternative_group_assignments[name]].get(InChI_key, ())
        if not all([i in GroupCounts.subgroups_by_id for i in groups]): groups = ()
    return GroupCounts(groups)

#: Group interaction parameters (by main groups) not from thermo.
interaction_parameters = {}

def get_interaction_parameters(name):
    """
    Return group interaction parameters by main groups (e.g., 'UFIP',
    'DOUFIP2016', 'PSRKIP', 'VTPRIP', or 'UMRPRUIP'). Interaction parameters
    are loaded on first request.
    """
    if name in interaction_parameters: return interaction_parameters[name]
    if name == 'VTPRIP':
        parameters = thermo_unifac.VTPRIP
        # Parameters (a, b, c) of psi = exp(-a/T - b - c*T) mistyped in thermo's
        # table of Schmid and Gmehling (2012): c of CH2-H2O is 0.59 (presumed 
        # 0.59e-3, the scale of all others), and a and b of CO2-CY-CH2 and 
        # H2-CY-CH2 are shifted one column to the left (c is zero).
        parameters[1][7] = (2096.9, -1.6565, 0.00059)
        parameters[42][151] = (605.58, -0.2551, 0.)
        parameters[151][42] = (56.062, -0.6271, 0.)
        parameters[42][157] = (382.17, -0.1977, 0.)
        parameters[157][42] = (47.413, -0.0272, 0.)
    elif name == 'UMRPRUIP':
        parameters = {}
        T0 = 298.15
        for n, m, A, B, C in read_data('neqsim_umrpru_interaction_parameters.tsv'):
            A = float(A); B = float(B); C = float(C)
            # psi = exp(-[A + B*(T - T0) + C*(T - T0)^2] / T) = exp(-a/T - b - c*T)
            parameters.setdefault(int(n), {})[int(m)] = (A - B * T0 + C * T0 * T0, B - 2. * C * T0, C)
    else:
        return getattr(thermo_unifac, name)
    interaction_parameters[name] = parameters
    return parameters
