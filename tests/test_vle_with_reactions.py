# -*- coding: utf-8 -*-
"""
Vapor-liquid equilibrium with reactions by the inside-out algorithm.

The reaction is the esterification of acetic acid with ethanol in the liquid, 
catalysed by an acidic ion-exchange resin (Amberlyst-15). The rate law (by 
mole fractions), the equilibrium constant (4.0), and the adsorption constant 
of water (3.7) are from [1]_. The rate constant, the amount of catalyst, and 
the residence time are lumped into a Damkohler number (Da), so the flash is 
a continuous stirred-tank reactor at vapor-liquid equilibrium.

References
----------
.. [1] Kirbaslar, S. I.; Baykal, Z. B.; Dramur, U. Esterification of Acetic 
   Acid with Ethanol Catalysed by an Acidic Ion-Exchange Resin. Turk. J. Eng. 
   Environ. Sci. 2001, 25, 569-577.

"""
import pytest
import thermosteam as tmo
from numpy.testing import assert_allclose
from thermosteam.equilibrium.vle import VLE

K_eq = 4.0 # Equilibrium constant [1]_
K_W = 3.7 # Adsorption constant of water [1]_

def reaction_rate(Da, L, x):
    # Reaction per mol of feed given the liquid (L; per mol of feed) and
    # its composition (x); Eq. (11) in [1]_
    xA, xB, xE, xW = x
    adsorption = xB + K_W * xW
    if not adsorption: return 0. # Without ethanol and water, there is no reaction
    return Da * L * (xA * xB - xE * xW / K_eq) / adsorption

def esterification(Da):
    def rate(stream):
        # Flow rates of the liquid [kmol/hr]
        liquid = stream.imol['AceticAcid', 'Ethanol', 'EthylAcetate', 'Water']
        L = liquid.sum()
        return reaction_rate(Da, L, liquid / L) if L else 0.
    return tmo.Reaction(
        'AceticAcid + Ethanol -> EthylAcetate + Water', 
        reactant='AceticAcid', rate=rate
    )

def feed(products=10.):
    tmo.settings.set_thermo(['AceticAcid', 'Ethanol', 'EthylAcetate', 'Water'], cache=True)
    return tmo.Stream(None, AceticAcid=50. - products, Ethanol=50. - products, EthylAcetate=products, Water=products)

@pytest.mark.parametrize('T, Da', [
    (355., 1.), (360., 0.5), (360., 2.), (365., 1.), (365., 2.), (365., 5.),
])
def test_vle_inside_out_with_reaction(T, Da, monkeypatch):
    P = 101325.
    stream = feed()
    assert stream.vle.method == 'inside-out'
    # Record whether the inside-out algorithm converged
    converged = []
    solve_io = VLE._solve_io
    def recorded_solve_io(*args):
        converged.append(solve_io(*args))
        return converged[-1]
    monkeypatch.setattr(VLE, '_solve_io', recorded_solve_io)
    stream.vle(T=T, P=P, liquid_conversion=esterification(Da))
    assert converged and all(converged) # Without sequential substitution as a fallback
    monkeypatch.undo()
    reference = feed()
    reference.vle.method = 'sequential substitution'
    reference.vle(T=T, P=P, liquid_conversion=esterification(Da))
    
    # Both phases are present and the result matches sequential substitution
    assert 0.1 < stream.vapor_fraction < 0.9
    assert_allclose(stream.mol, reference.mol, rtol=1e-3)
    assert_allclose(stream.imol['g'], reference.imol['g'], rtol=1e-3, atol=1e-3)
    
    # Mass balance: the reaction is equimolar and the acetyl and ethyl groups are conserved
    AceticAcid, Ethanol, EthylAcetate, Water = stream.mol
    assert_allclose(stream.F_mol, 100.)
    assert_allclose(AceticAcid + EthylAcetate, 50.)
    assert_allclose(Ethanol + EthylAcetate, 50.)
    assert_allclose(Water - EthylAcetate, 0., atol=1e-9)
    
    # Reactor balance: ethyl acetate produced is given by the rate law at 
    # the composition of the liquid
    liquid = stream.imol['l']
    L = liquid.sum() / 100.
    assert_allclose((EthylAcetate - 10.) / 100., reaction_rate(Da, L, liquid / liquid.sum()), rtol=1e-6)

@pytest.mark.parametrize('T, Da', [(360., 0.5), (360., 2.), (365., 1.)])
def test_vle_inside_out_with_reaction_at_vapor_fraction(T, Da, monkeypatch):
    # The flash at temperature and pressure is recovered by flashes at 
    # vapor fraction and either pressure or temperature
    P = 101325.
    reference = feed()
    reference.vle(T=T, P=P, liquid_conversion=esterification(Da))
    V = reference.vapor_fraction
    converged = []
    solve_io = VLE._solve_io
    def recorded_solve_io(*args):
        converged.append(solve_io(*args))
        return converged[-1]
    monkeypatch.setattr(VLE, '_solve_io', recorded_solve_io)
    for specification in (dict(V=V, P=P), dict(V=V, T=T)):
        stream = feed()
        converged.clear()
        stream.vle(**specification, liquid_conversion=esterification(Da))
        assert converged and all(converged) # Without sequential substitution as a fallback
        assert_allclose(stream.T, T, rtol=1e-6)
        assert_allclose(stream.P, P, rtol=1e-6)
        assert_allclose(stream.mol, reference.mol, rtol=1e-6)
        assert_allclose(stream.imol['g'], reference.imol['g'], rtol=1e-5, atol=1e-6)

@pytest.mark.parametrize('method', ['inside-out', 'sequential substitution'])
def test_vle_with_reaction_without_products_in_feed(method):
    # The feed does not need to have every chemical in the reaction
    stream = feed(products=0.)
    stream.vle.method = method
    stream.vle(T=360., P=101325., liquid_conversion=esterification(1.))
    AceticAcid, Ethanol, EthylAcetate, Water = stream.mol
    assert EthylAcetate > 1.
    assert (stream.mol >= 0.).all()
    assert_allclose(AceticAcid + EthylAcetate, 50.)
    assert_allclose(Ethanol + EthylAcetate, 50.)
    assert_allclose(Water, EthylAcetate)
    liquid = stream.imol['l']
    L = liquid.sum() / 100.
    assert_allclose(EthylAcetate / 100., reaction_rate(1., L, liquid / liquid.sum()), rtol=1e-3)

@pytest.mark.parametrize('method', ['inside-out', 'sequential substitution'])
def test_vle_with_reaction_and_noncondensable_gas(method):
    # The reaction only acts on the liquid; a gas that remains as vapor
    # must not count as part of the phases that react
    O2 = tmo.Chemical('O2', phase='g')
    tmo.settings.set_thermo(['AceticAcid', 'Ethanol', 'EthylAcetate', 'Water', O2], cache=True)
    stream = tmo.Stream(None, AceticAcid=40., Ethanol=40., EthylAcetate=10., Water=10., O2=20.)
    stream.vle.method = method
    Da = 1.
    stream.vle(T=345., P=101325., liquid_conversion=esterification(Da))
    AceticAcid, Ethanol, EthylAcetate, Water, O2 = stream.mol
    assert_allclose(O2, 20.)
    assert_allclose(stream.imol['l', 'O2'], 0.)
    assert_allclose(AceticAcid + EthylAcetate, 50.)
    assert_allclose(Ethanol + EthylAcetate, 50.)
    assert_allclose(Water, EthylAcetate)
    # Reactor balance with the flow rate of the liquid [kmol/hr]
    liquid = stream.imol['l', ('AceticAcid', 'Ethanol', 'EthylAcetate', 'Water')]
    L = liquid.sum()
    assert 10. < L < 90. # Both phases are present
    assert_allclose((EthylAcetate - 10.) / 100., reaction_rate(Da, L / 100., liquid / L), rtol=1e-3)

if __name__ == '__main__':
    pytest.main([__file__])
