# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2026, Yoel Cortes-Pena <yoelcortes@gmail.com>
#
# This module is under the UIUC open-source license. See
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
Flashes that are hard for the inside-out algorithm of VLE. Each state is set 
by a flash at pressure and vapor fraction and should be recovered by a flash 
at another pair of specifications. The inside-out algorithm itself must 
converge; a flash solved by the fallback method does not pass.

"""
import thermosteam as tmo
from numpy.testing import assert_allclose
from thermosteam.equilibrium.vle import VLE

def assert_inside_out_recovers_state(flows, P, V, specification):
    reference = tmo.Stream(None, **flows, P=P)
    reference.vle(V=V, P=P)
    stream = tmo.Stream(None, **flows, P=P)
    assert stream.vle.method == 'inside-out'
    # Record whether the outer loop of the inside-out algorithm converged
    converged = []
    solve_io = VLE._solve_io
    def recorded_solve_io(*args):
        converged.append(solve_io(*args))
        return converged[-1]
    VLE._solve_io = recorded_solve_io
    try:
        stream.vle(**{i: getattr(reference, i) for i in specification})
    finally:
        VLE._solve_io = solve_io
    case = f"{specification} flash at V={V}"
    assert converged and all(converged), case
    assert_allclose(stream.T, reference.T, rtol=1e-6, err_msg=case)
    assert_allclose(stream.P, P, rtol=1e-6, err_msg=case)
    assert_allclose(stream.vapor_fraction, reference.vapor_fraction, atol=1e-6, err_msg=case)

def test_vle_inside_out_wide_boiling_mixture():
    # Propane is above its critical temperature in all of these flashes
    tmo.settings.set_thermo(['Propane', 'Dodecane'], cache=True)
    flows = dict(Propane=50, Dodecane=50)
    for V, specification in [(0.5, 'TH'), (0.5, 'TS'), (0.8, 'TS')]:
        assert_inside_out_recovers_state(flows, 689300, V, specification)

def test_vle_inside_out_with_chemicals_that_do_not_partition():
    # Oxygen remains as vapor and glucose remains as liquid
    O2 = tmo.Chemical('O2', phase='g')
    Glucose = tmo.Chemical('Glucose', phase='l', default=True)
    tmo.settings.set_thermo(['Water', 'Ethanol', 'Methanol', 'Propanol', O2, Glucose], cache=True)
    flows = dict(Water=304, Ethanol=30, Methanol=40, Propanol=1, O2=10, Glucose=5)
    for specification in ('PH', 'PS', 'TH', 'TS'):
        assert_inside_out_recovers_state(flows, 101325, 0.05, specification)

if __name__ == '__main__':
    test_vle_inside_out_wide_boiling_mixture()
    test_vle_inside_out_with_chemicals_that_do_not_partition()
