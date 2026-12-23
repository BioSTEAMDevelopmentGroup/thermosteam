# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2023, Yoel Cortes-Pena <yoelcortes@gmail.com>
# 
# This module is under the UIUC open-source license. See 
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
"""
from scipy.optimize import fsolve
import flexsolve as flx
from numba import njit
from warnings import warn
from ..base import SparseVector
from ..exceptions import InfeasibleRegion, NoEquilibrium
from . import binary_phase_fraction as binary
from . import inside_out as io
from ..constants import R
from scipy.special import xlogy
from .equilibrium import Equilibrium
from .dew_point import DewPoint, DewPointValues
from .bubble_point import BubblePoint, BubblePointValues
from .fugacity_coefficients import IdealFugacityCoefficients
from . import activity_coefficients as ac
from .. import functional as fn
from ..utils import Cache
import thermosteam as tmo
import numpy as np

__all__ = ('VLE', 'VLECache', 'stable_phase')

@njit(cache=True)
def xy(x, Ks):
    x[x < 0] = 1e-64
    x /= x.sum()
    y = x * Ks
    y /= y.sum()
    return x, y

def solve_energy_balance(
        T_varies, T, P, z, z_light, z_heavy, u, A, B, Bp, Tref, Pref,
        a, b, g, Tk, Pk, C, D, Dp, E, Ei, F, Fp,
    ):
    """
    Return the vapor fraction, temperature, pressure, and log of the 
    reference partition coefficient that solve the inner loop of the 
    inside-out algorithm at specified energy and either pressure or 
    temperature (types I and II).
    
    """
    args = (T_varies, T, P, z, z_light, z_heavy, u, A, B, Bp, Tref, Pref,
            a, b, g, Tk, Pk, C, D, Dp, E, Ei, F, Fp)
    # The inner loop variable of Boston and Britt, R = Kb * V / (Kb * V + L),
    # is 0 at the bubble point and 1 at the dew point; chemicals that do not 
    # partition leave some vapor or liquid
    Rmin = 1e-12 if z_light > 0. else 0.
    Rmax = 1. - 1e-12 if z_heavy > 0. else 1.
    error_min = io.energy_balance_error(Rmin, *args)
    error_max = io.energy_balance_error(Rmax, *args)
    if error_min * error_max > 0.:
        # Without both phases, the feed is at its dew point if the energy 
        # is below the specification and at its bubble point if above
        R = Rmax if error_max < 0. else Rmin
    else:
        R = flx.IQ_interpolation(
            io.energy_balance_error, Rmin, Rmax, error_min, error_max, 
            0.5, 1e-15, 1e-14 * (abs(error_min) + abs(error_max)), args, 
            100, False, False, False,
        )
    return io.energy_balance_flash(R, *args)[:4]

def phase_stability_score(K, z, z_light=0, z_heavy=0, score_limit=1000):
    K = K.copy()
    K[K > score_limit] = score_limit
    inv_limit = 1 / score_limit
    K[K < inv_limit] = inv_limit
    Kinv = 1 / K
    score = ((K + Kinv) * z).sum()
    if z_light:
        score += z_light * score_limit
    if z_heavy:
        score += z_heavy * score_limit
    return score
    
def stable_phase(K, z, z_light=0, z_heavy=0, score_limit=1000, heuristic_score=80):
    score = phase_stability_score(K, z, z_light, z_heavy, score_limit)
    return score > heuristic_score

def set_flows(vapor_mol, liquid_mol, index, vapor_data, total_data):
    vapor_mol[index] = vapor_data
    liquid_mol[index] = total_data - vapor_data

class VLE(Equilibrium, phases='lg'):
    """
    Create a VLE object that performs vapor-liquid equilibrium when called.
        
    Parameters
    ----------
    imol=None : :class:`~thermosteam.indexer.MaterialIndexer`, optional
        Molar chemical phase data is stored here.
    thermal_condition=None : :class:`~thermosteam.ThermalCondition`, optional
        Temperature and pressure results are stored here.
    thermo=None : :class:`~thermosteam.Thermo`, optional
        Themodynamic property package for equilibrium calculations.
        Defaults to `thermosteam.settings.get_thermo()`.
    
    Examples
    --------
    First create a VLE object:
    
    >>> from thermosteam import indexer, equilibrium, settings
    >>> settings.set_thermo(['Water', 'Ethanol', 'Methanol', 'Propanol'], cache=True)
    >>> imol = indexer.MolarFlowIndexer(
    ...             l=[('Water', 304), ('Ethanol', 30)],
    ...             g=[('Methanol', 40), ('Propanol', 1)])
    >>> vle = equilibrium.VLE(imol)
    >>> vle
    VLE(imol=MolarFlowIndexer(
            g=[('Methanol', 40), ('Propanol', 1)],
            l=[('Water', 304), ('Ethanol', 30)]),
        thermal_condition=ThermalCondition(T=298.15, P=101325))
    
    Equilibrium given vapor fraction and pressure:
    
    >>> vle(V=0.5, P=101325)
    >>> vle
    VLE(imol=MolarFlowIndexer(
            g=[('Water', 126.7), ('Ethanol', 26.38), ('Methanol', 33.49), ('Propanol', 0.8958)],
            l=[('Water', 177.3), ('Ethanol', 3.622), ('Methanol', 6.509), ('Propanol', 0.1042)]),
        thermal_condition=ThermalCondition(T=363.85, P=101325))
    
    Equilibrium given pressure and an objective function of the VLE object, 
    which is zero at the vapor fraction of the solution (e.g., a liquid 
    with 95 mol % water):
    
    >>> f = lambda vle: vle.imol['l', 'Water'] / vle.imol['l'].sum() - 0.95
    >>> vle(f=f, P=101325)
    >>> vle
    VLE(imol=MolarFlowIndexer(
            g=[('Water', 140.9), ('Ethanol', 27), ('Methanol', 34.51), ('Propanol', 0.9144)],
            l=[('Water', 163.1), ('Ethanol', 3.004), ('Methanol', 5.493), ('Propanol', 0.08556)]),
        thermal_condition=ThermalCondition(T=364.41, P=101325))
    
    Equilibrium given temperature and pressure:
    
    >>> vle(T=363.88, P=101325)
    >>> vle
    VLE(imol=MolarFlowIndexer(
            g=[('Water', 127.4), ('Ethanol', 26.41), ('Methanol', 33.54), ('Propanol', 0.8968)],
            l=[('Water', 176.6), ('Ethanol', 3.59), ('Methanol', 6.456), ('Propanol', 0.1032)]),
        thermal_condition=ThermalCondition(T=363.88, P=101325))
    
    Equilibrium given enthalpy and pressure:
    
    >>> H = vle.thermo.mixture.xH(vle.imol, T=363.88, P=101325)
    >>> vle(H=H, P=101325)
    >>> vle
    VLE(imol=MolarFlowIndexer(
            g=[('Water', 127.4), ('Ethanol', 26.41), ('Methanol', 33.54), ('Propanol', 0.8968)],
            l=[('Water', 176.6), ('Ethanol', 3.59), ('Methanol', 6.456), ('Propanol', 0.1032)]),
        thermal_condition=ThermalCondition(T=363.88, P=101325))
    
    Equilibrium given entropy and pressure:
    
    >>> S = vle.thermo.mixture.xS(vle.imol, T=363.88, P=101325)
    >>> vle(S=S, P=101325)
    >>> vle
    VLE(imol=MolarFlowIndexer(
            g=[('Water', 127.4), ('Ethanol', 26.41), ('Methanol', 33.54), ('Propanol', 0.8968)],
            l=[('Water', 176.6), ('Ethanol', 3.59), ('Methanol', 6.456), ('Propanol', 0.1032)]),
        thermal_condition=ThermalCondition(T=363.88, P=101325))
    
    Equilibrium given vapor fraction and temperature:
    
    >>> vle(V=0.5, T=363.88)
    >>> vle
    VLE(imol=MolarFlowIndexer(
            g=[('Water', 126.7), ('Ethanol', 26.38), ('Methanol', 33.49), ('Propanol', 0.8958)],
            l=[('Water', 177.3), ('Ethanol', 3.622), ('Methanol', 6.509), ('Propanol', 0.1042)]),
        thermal_condition=ThermalCondition(T=363.88, P=101431))
    
    Equilibrium given enthalpy and temperature:
    
    >>> vle(H=H, T=363.88)
    >>> vle
    VLE(imol=MolarFlowIndexer(
            g=[('Water', 127.4), ('Ethanol', 26.41), ('Methanol', 33.54), ('Propanol', 0.8968)],
            l=[('Water', 176.6), ('Ethanol', 3.59), ('Methanol', 6.456), ('Propanol', 0.1032)]),
        thermal_condition=ThermalCondition(T=363.88, P=101325))
    
    Equilibrium given vapor fraction and enthalpy (only implemented for the 
    'inside-out' method):
    
    >>> vle(V=0.5, H=H)
    >>> vle
    VLE(imol=MolarFlowIndexer(
            g=[('Water', 126.8), ('Ethanol', 26.37), ('Methanol', 33.46), ('Propanol', 0.8958)],
            l=[('Water', 177.2), ('Ethanol', 3.626), ('Methanol', 6.54), ('Propanol', 0.1042)]),
        thermal_condition=ThermalCondition(T=365.23, P=106666))
    
    Non-partitioning heavy and gaseous chemicals also affect VLE. Calculation 
    are repeated with non-partitioning chemicals:
        
    >>> from thermosteam import indexer, equilibrium, settings, Chemical
    >>> O2 = Chemical('O2', phase='g')
    >>> Glucose = Chemical('Glucose', phase='l', default=True)
    >>> settings.set_thermo(['Water', 'Ethanol', 'Methanol', 'Propanol', O2, Glucose], cache=True)
    >>> imol = indexer.MolarFlowIndexer(
    ...             l=[('Water', 304), ('Ethanol', 30), ('Glucose', 5)],
    ...             g=[('Methanol', 40), ('Propanol', 1), ('O2', 10)])
    >>> vle = equilibrium.VLE(imol)
    >>> vle(T=363.88, P=101325)
    >>> vle
    VLE(imol=MolarFlowIndexer(
            g=[('Water', 159.5), ('Ethanol', 27.65), ('Methanol', 35.63), ('Propanol', 0.9337), ('O2', 10)],
            l=[('Water', 144.5), ('Ethanol', 2.352), ('Methanol', 4.369), ('Propanol', 0.0663), ('Glucose', 5)]),
        thermal_condition=ThermalCondition(T=363.88, P=101325))
    
    >>> vle(V=0.5, P=101325)
    >>> vle
    VLE(imol=MolarFlowIndexer(
            g=[('Water', 126.7), ('Ethanol', 26.38), ('Methanol', 33.52), ('Propanol', 0.8957), ('O2', 10)],
            l=[('Water', 177.3), ('Ethanol', 3.618), ('Methanol', 6.478), ('Propanol', 0.1043), ('Glucose', 5)]),
        thermal_condition=ThermalCondition(T=362.47, P=101325))
    
    >>> H = vle.thermo.mixture.xH(vle.imol, T=363.88, P=101325)
    >>> vle(H=H, P=101325)
    >>> vle
    VLE(imol=MolarFlowIndexer(
            g=[('Water', 127.4), ('Ethanol', 26.42), ('Methanol', 33.58), ('Propanol', 0.8968), ('O2', 10)],
            l=[('Water', 176.6), ('Ethanol', 3.583), ('Methanol', 6.421), ('Propanol', 0.1032), ('Glucose', 5)]),
        thermal_condition=ThermalCondition(T=362.51, P=101325))
    
    >>> S = vle.thermo.mixture.xS(vle.imol, T=363.88, P=101325)
    >>> vle(S=S, P=101325)
    >>> vle
    VLE(imol=MolarFlowIndexer(
            g=[('Water', 128.2), ('Ethanol', 26.45), ('Methanol', 33.63), ('Propanol', 0.8979), ('O2', 10)],
            l=[('Water', 175.8), ('Ethanol', 3.548), ('Methanol', 6.365), ('Propanol', 0.1021), ('Glucose', 5)]),
        thermal_condition=ThermalCondition(T=362.54, P=101325))
    
    >>> vle(V=0.5, T=363.88)
    >>> vle
    VLE(imol=MolarFlowIndexer(
            g=[('Water', 126.7), ('Ethanol', 26.38), ('Methanol', 33.49), ('Propanol', 0.8958), ('O2', 10)],
            l=[('Water', 177.3), ('Ethanol', 3.622), ('Methanol', 6.509), ('Propanol', 0.1042), ('Glucose', 5)]),
        thermal_condition=ThermalCondition(T=363.88, P=106841))
    
    >>> vle(H=H, T=363.88)
    >>> vle 
    VLE(imol=MolarFlowIndexer(
            g=[('Water', 126.7), ('Ethanol', 26.38), ('Methanol', 33.49), ('Propanol', 0.8958), ('O2', 10)],
            l=[('Water', 177.3), ('Ethanol', 3.622), ('Methanol', 6.51), ('Propanol', 0.1042), ('Glucose', 5)]),
        thermal_condition=ThermalCondition(T=363.88, P=106842))

    >>> vle(S=S, T=363.88)
    >>> vle 
    VLE(imol=MolarFlowIndexer(
            g=[('Water', 128.1), ('Ethanol', 26.4), ('Methanol', 33.6), ('Propanol', 0.8978), ('O2', 10)],
            l=[('Water', 175.9), ('Ethanol', 3.555), ('Methanol', 6.4), ('Propanol', 0.1022), ('Glucose', 5)]),
        thermal_condition=ThermalCondition(T=363.88, P=106564))

    The presence of a non-partitioning gaseous chemical will result in some
    evaporation, even if the tempeture is below the saturated bubble point:
        
    >>> from thermosteam import indexer, equilibrium, settings, Chemical
    >>> O2 = Chemical('O2', phase='g')
    >>> settings.set_thermo(['Water', O2], cache=True)
    >>> imol = indexer.MolarFlowIndexer(
    ...             l=[('Water', 30)],
    ...             g=[('O2', 10)])
    >>> vle = equilibrium.VLE(imol)
    >>> vle(T=300., P=101325)
    >>> vle
    VLE(imol=MolarFlowIndexer(
            g=[('Water', 0.3617), ('O2', 10)],
            l=[('Water', 29.64)]),
        thermal_condition=ThermalCondition(T=300.00, P=101325))
    
    Notes
    -----
    The `method` attribute defines how equilibrium is solved, which 
    defaults to `VLE.default_method`:
    
    * 'inside-out': The rigorous thermodynamic models are only evaluated in 
      an outer loop to fit simple models, with which the flash is solved in 
      an inner loop [1]_ [2]_ [3]_ [4]_ [5]_. Vapor-liquid equilibrium is 
      solved by the sequential substitution method instead if reactions or vapor 
      fractions by weight are specified, or if the algorithm terminates early.
    * 'sequential substitution': Accelerated sequential substitution of composition
      at given temperature and pressure. Other specifications are solved numerically.
    
    In the inside-out algorithm, the rigorous models are only evaluated in 
    the outer loop to fit the parameters of simple models: the volatility 
    parameters (u), the reference partition coefficient (A and B), and the 
    departures of the vapor (C and D) and the liquid (E and F) from the 
    ideal gas energy (see :mod:`~thermosteam.equilibrium.inside_out`). 
    As in [1]_ [2]_ [3]_, the outer loop iterates on u, A, C, and E, while 
    the sensitivities to temperature and pressure (B, D, and F) are only 
    fitted in the first iteration. The outer loop is a sequential substitution 
    with Anderson acceleration, as recommended in [5]_, and it converges 
    when the calculated parameters match the assumed parameters.
    
    The energy-like property (enthalpy or entropy) is divided into an ideal 
    gas term and a departure term, as recommended in [3]_ for models that 
    are not equations of state. Energies and the vapor fraction are both by 
    mol, so the energy balance is linear in the vapor fraction.
    
    The inner loop solves the flash with the simple models alone using 
    compiled residuals and analytical Jacobians. Temperature and pressure 
    are in log form to keep them positive:
    
    * T and P: The Rachford-Rice equation is solved for the vapor fraction
      with the reference partition coefficient set to 1 [5]_.
    * V and either T or P: The Rachford-Rice equation is solved for 
      pressure or temperature.
    * H or S and either P (type I) or T (type II): The vapor fraction given 
      by the energy balance is substituted into the Rachford-Rice equation, 
      which is solved for temperature or pressure [4]_. Temperature or 
      pressure is first made consistent with the initial guess of the 
      vapor fraction.
    * V and either H or S (type III): The Rachford-Rice equation and the 
      energy balance are solved simultaneously for temperature and 
      pressure [4]_.
    
    References
    ----------
    .. [1] Boston, J. F.; Britt, H. I. A Radically Different Formulation and 
       Solution of the Single-Stage Flash Problem. Computers & Chemical 
       Engineering 1978, 2 (2-3), 109-122.
    .. [2] Boston, J. F. Inside-Out Algorithms for Multicomponent Separation 
       Process Calculations. In Computer Applications to Chemical 
       Engineering; ACS Symposium Series 124; 1980; pp 135-151.
    .. [3] Parekh, V. S.; Mathias, P. M. Efficient Flash Calculations for 
       Chemical Process Design - Extension of the Boston-Britt 
       "Inside-out" Flash Algorithm to Extreme Conditions and New Flash 
       Types. Computers & Chemical Engineering 1998, 22 (10), 1371-1380.
    .. [4] Monroy-Loperena, R. Revisiting the "Inside-out" Method for 
       Vapor-Liquid Adiabatic Flash Calculations. Chemical Thermodynamics 
       and Thermal Analysis 2026, 22, 100319.
    .. [5] Watson, H. A. J.; Vikse, M.; Gundersen, T.; Barton, P. I. 
       Reliable Flash Calculations: Part 1. Nonsmooth Inside-Out 
       Algorithms. Ind. Eng. Chem. Res. 2017, 56 (4), 960-973.
    
    """
    __slots__ = (
        'method', # [str] Method for solving equilibrium.
        '_T', # [float] Temperature [K].
        '_P', # [float] Pressure [Pa].
        '_H_hat', # [float] Specific enthalpy [kJ/kg].
        '_S_hat', # [float] Specific entropy [kJ/K/kg].
        '_V', # [float] Molar vapor fraction.
        '_dew_point', # [DewPoint] Solves for dew point.
        '_bubble_point', # [BubblePoint] Solves for bubble point.
        '_y', # [1d array] Vapor composition.
        '_z_last', # tuple[1d array] Last bulk composition.
        '_phi_g', # [FugacityCoefficients] Estimates fugacity coefficients of gas.
        '_phi_l', # [FugacityCoefficients] Estimates fugacity coefficients of liquid.
        '_pcf', # [PoyintingCorrectionFactors] Estimates the PCF of a liquid.
        '_gamma', # [ActivityCoefficients] Estimates activity coefficients of a liquid.
        '_liquid_mol', # [1d array] Liquid molar data.
        '_vapor_mol', # [1d array] Vapor molar data.
        '_phase_data', # tuple[str, 1d array] Phase-data pairs.
        '_K', # [1d array] Partition coefficients.
        '_v', # [1d array] Molar vapor data in equilibrium.
        '_index', # [1d array] Index of chemicals in equilibrium.
        '_F_mass', # [float] Total mass data.
        '_chemical', # [Chemical] Single chemical in equilibrium.
        '_mol_vle', # [1d array] Moles of chemicals in VLE calculations.
        '_N', # [int] Number of chemicals in equilibrium.
        '_z', # [1d array] Molar composition of chemicals in equilibrium
        '_z_norm', # [1d array] Normalized molar composition of chemicals in equilibrium
        '_z_light', # [1d array] Molar composition of light chemicals not included in equilibrium calculation.
        '_z_heavy', # [1d array] Molar composition of heavy chemicals not included in equilibrium calculation.
        '_nonzero', # [1d array(bool)] Chemicals present in the mixture
        '_F_mol', # [float] Total moles of chemicals (accounting for dissociation).
        '_F_mol_vle', # [float] Total moles in equilibrium.
        '_F_mol_light', # [float] Total moles of gas chemicals not included in equilibrium calculation.
        '_F_mol_heavy', # [float] Total moles of heavy chemicals not included in equilibrium calculation.
        '_dmol_vle',
        '_dF_mol',
        '_vle_chemicals',
        '_z_reacted',
    )
    maxiter = 50
    T_tol = 1e-12
    P_tol = 1e-6
    H_hat_tol = 1e-9
    S_hat_tol = 1e-9
    V_tol = 1e-16
    f_tol = 1e-12
    x_tol = 1e-16
    y_tol = 1e-16
    
    #: Tolerance of the outer loop of the inside-out algorithm; the maximum 
    #: difference between the assumed and the calculated parameters of the 
    #: simple models (with departures relative to their initial difference).
    inside_out_tol = 1e-12
    
    #: Maximum difference between assumed and calculated parameters for which 
    #: the inside-out algorithm is accepted if it terminates early. Otherwise, 
    #: equilibrium is solved by the sequential substitution method.
    inside_out_fallback_tol = 1e-8
    
    #: Maximum residual of the fugacity, mass, and energy balances by the 
    #: rigorous models (as with bubble and dew points) for which the 
    #: inside-out algorithm is accepted. Otherwise, equilibrium is solved 
    #: by the sequential substitution method.
    inside_out_residual_tol = 1e-3
    
    #: Available methods for solving equilibrium.
    methods = (
        'inside-out', # Boston, Britts, and Monroy-Loperena 2026
        'sequential substitution',
    )
    default_method = 'inside-out' # Boston, Britts, and Monroy-Loperena 2026
    
    def __init__(self, imol=None, thermal_condition=None,
                 thermo=None):
        self.method = self.default_method
        self._T = self._P = self._H_hat = self._V = 0
        super().__init__(imol, thermal_condition, thermo)
        self._vle_chemicals = None
        self._z_last = None
        self._nonzero = None
        self._index = ()
    
    def __call__(self, *, T=None, P=None, V=None, H=None, S=None, Q=None, B=None, x=None, y=None,
                 f=None, gas_conversion=None, liquid_conversion=None, wt=False):
        """
        Perform vapor-liquid equilibrium.

        Parameters
        ----------
        T : float, optional
            Operating temperature [K].
        P : float, optional
            Operating pressure [Pa].
        V : float, optional
            Molar vapor fraction [by mol].
        H : float, optional
            Enthalpy [kJ/hr].
        S : float, optional
            Entropy [kJ/hr/K]
        Q : float, optional
            Duty [kJ/hr].
        B : float, optional
            Boil up ratio [by mol]
        x : float, optional
            Molar composition of liquid (for binary mixtures).
        y : float, optional
            Molar composition of vapor (for binary mixtures).
        f : function(vle), optional
            Objective function. Should return a residual given the VLE object 
            (at the specified pressure and a vapor fraction between 0 and 1), 
            which is zero at the vapor fraction of the solution.
        wt : bool, optional
            If true, boil-up and vapor fraction specifications (B and V) are
            by weight (not by mol).
        
        Notes
        -----
        You may only specify two of the following parameters: P, H, S, T, V, x, y, and f.
        Additionally, If x or y is specified, the other parameter must be either
        P or T (e.g., x and V is invalid). Specifying V and either H or S is 
        only implemented for the 'inside-out' method. If f is specified, the 
        other parameter must be P.
        
        """
        if Q is not None:
            H = Q + self.mixture.xH(self.imol, *self.thermal_condition)
        if B is not None:
            if B == np.inf:
                V = 1.
            else:
                V = B / (1 + B)
        if gas_conversion or liquid_conversion:
            # A reaction is evaluated on a new stream; a conversion handle 
            # already has the stream that its reaction is evaluated on 
            # (e.g., the outlet of a unit that the reaction rate depends on).
            if hasattr(gas_conversion, 'conversion_handle'):
                gas_conversion = gas_conversion.conversion_handle(tmo.Stream(thermo=self.thermo))
            if hasattr(liquid_conversion, 'conversion_handle'):
                liquid_conversion = liquid_conversion.conversion_handle(tmo.Stream(thermo=self.thermo))
            if x is not None or y is not None:
                raise ValueError(
                    "can not pass either 'x' or 'y' arguments with reactions preset"
                )
        
        ### Decide what kind of equilibrium to run ###
        T_spec = T is not None
        P_spec = P is not None
        V_spec = V is not None
        H_spec = H is not None
        S_spec = S is not None
        x_spec = x is not None
        y_spec = y is not None
        f_spec = f is not None
        N_specs = (T_spec + P_spec + V_spec + H_spec + S_spec + x_spec + y_spec + f_spec)
        assert N_specs == 2, ("must pass two and only two of the following "
                              "specifications: T, P, V, H, S, x, y, f")
        if f_spec and not P_spec:
            raise NotImplementedError('specification f is only implemented with P')
        
        # Run equilibrium
        if T_spec:
            if P_spec:
                self.set_TP(T, P, gas_conversion, liquid_conversion)
            elif V_spec:
                self.set_TV(T, V, gas_conversion, liquid_conversion, wt=wt)
            elif H_spec:
                self.set_TH(T, H, gas_conversion, liquid_conversion)
            elif S_spec:
                self.set_TS(T, S, gas_conversion, liquid_conversion)
            elif x_spec:
                self.set_Tx(T, np.asarray(x))
            else: # y_spec
                self.set_Ty(T, np.asarray(y))
        elif P_spec:
            if V_spec:
                self.set_PV(P, V, gas_conversion, liquid_conversion, wt=wt)
            elif H_spec:
                self.set_PH(P, H, gas_conversion, liquid_conversion)
            elif S_spec:
                self.set_PS(P, S, gas_conversion, liquid_conversion)
            elif x_spec:
                self.set_Px(P, np.asarray(x))
            elif y_spec:
                self.set_Py(P, np.asarray(y))
            else: # f_spec
                self.set_Pf(P, f, gas_conversion, liquid_conversion)
        elif S_spec: # pragma: no cover
            if y_spec:
                raise NotImplementedError('specification S and y is invalid')
            elif x_spec:
                raise NotImplementedError('specification S and x is invalid')
            elif H_spec:
                raise NotImplementedError('specification H and S is invalid')
            else: # V_spec
                self.set_VS(V, S, gas_conversion, liquid_conversion, wt=wt)
        elif H_spec: # pragma: no cover
            if y_spec:
                raise NotImplementedError('specification H and y is invalid')
            elif x_spec:
                raise NotImplementedError('specification H and x is invalid')
            else: # V_spec
                self.set_VH(V, H, gas_conversion, liquid_conversion, wt=wt)
        elif V_spec: # pragma: no cover
            if y_spec:
                raise ValueError("specification V and y is invalid")
            else: # x_spec
                raise ValueError("specification V and x is invalid")
        else: # pragma: no cover
            raise ValueError("can only pass either 'x' or 'y' arguments, not both")
    
    ### Single component equilibrium case ###
        
    def _set_TP_chemical(self, T, P):
        chemical = self._chemical
        if T >= chemical.Tc: 
            self._liquid_mol[self._index] = 0
            self._vapor_mol[self._index] = self._mol_vle
        else:
            # Either liquid or gas
            Psat = chemical.Psat(T)
            tol = 1e-3
            if P < Psat - tol:
                self._liquid_mol[self._index] = 0
                self._vapor_mol[self._index] = self._mol_vle
            elif P > Psat + tol:
                self._liquid_mol[self._index] = self._mol_vle
                self._vapor_mol[self._index] = 0
    
    def _set_TV_chemical(self, T, V):
        # Set vapor fraction
        self._T = self._thermal_condition.T = self._chemical.Psat(T)
        self._vapor_mol[self._index] = V * self._mol_vle
        self._liquid_mol[self._index] = self._mol_vle - self._vapor_mol[self._index]
        
    def _set_PV_chemical(self, P, V):
        # Set vapor fraction
        self._T = self._thermal_condition.T = self._chemical.Tsat(P, check_validity=False)
        self._vapor_mol[self._index] = self._mol_vle * V
        self._liquid_mol[self._index] = self._mol_vle - self._vapor_mol[self._index]
        
    def _set_PH_chemical(self, P, H): 
        mol = self._mol_vle
        index = self._index
        vapor_mol = self._vapor_mol
        liquid_mol = self._liquid_mol
        thermo = self._thermo
        phase_data = self._phase_data
        mixture = thermo.mixture
        chemical = self._chemical
        
        # Set temperature in equilibrium
        self._T = self._thermal_condition.T = T = chemical.Tsat(P, check_validity=False) 
        
        # Check if super heated vapor
        vapor_mol[index] = mol
        liquid_mol[index] = 0
        H_dew = mixture.xH(phase_data, T, P)
        if H >= H_dew:
            self._thermal_condition.T = mixture.xsolve_T_at_HP(phase_data, H, T, P)
            return

        # Check if subcooled liquid
        vapor_mol[index] = 0
        liquid_mol[index] = mol
        H_bubble = mixture.xH(phase_data, T, P)
        if H <= H_bubble:
            self._thermal_condition.T = mixture.xsolve_T_at_HP(phase_data, H, T, P)
            return
        
        # Adjust vapor fraction accordingly
        V = (H - H_bubble)/(H_dew - H_bubble)
        vapor_mol[index] = mol*V
        liquid_mol[index] = mol - vapor_mol[index]
        
    def _set_TH_chemical(self, T, H):
        index = self._index
        mol = self._mol_vle
        vapor_mol = self._vapor_mol
        liquid_mol = self._liquid_mol
        mixture = self._thermo.mixture
        phase_data = self._phase_data
        
        # Set Pressure in equilibrium
        self._thermal_condition.P = P = self._chemical.Psat(T)
        
        # Check if super heated vapor
        vapor_mol[index] = mol
        liquid_mol[index] = 0
        H_dew = mixture.xH(phase_data, T, P)
        if H >= H_dew:
            raise NotImplementedError('cannot solve for pressure yet')
            self._thermal_condition.P = mixture.xsolve_P_at_HT(phase_data, H, T, P)
            return

        # Check if subcooled liquid
        vapor_mol[index] = 0
        liquid_mol[index] = mol
        H_bubble = mixture.xH(phase_data, T, P)
        if H <= H_bubble:
            raise NotImplementedError('cannot solve for pressure yet')
            self._thermal_condition.P = mixture.xsolve_P_at_HT(phase_data, H, T, P)
            return
        
        # Adjust vapor fraction accordingly
        V = (H - H_bubble)/(H_dew - H_bubble)
        vapor_mol[index] = mol*V
        liquid_mol[index] = mol - vapor_mol[index]
        
    def _set_PS_chemical(self, P, S): 
        mol = self._mol_vle
        index = self._index
        vapor_mol = self._vapor_mol
        liquid_mol = self._liquid_mol
        thermo = self._thermo
        phase_data = self._phase_data
        mixture = thermo.mixture
        chemical = self._chemical
        
        # Set temperature in equilibrium
        self._T = self._thermal_condition.T = T = chemical.Tsat(P, check_validity=False)
        
        # Check if super heated vapor
        vapor_mol[index] = mol
        liquid_mol[index] = 0
        S_dew = mixture.xS(phase_data, T, P)
        if S >= S_dew:
            self._thermal_condition.T = mixture.xsolve_T_at_SP(phase_data, S, T, P)
            return

        # Check if subcooled liquid
        vapor_mol[index] = 0
        liquid_mol[index] = mol
        S_bubble = mixture.xS(phase_data, T, P)
        if S <= S_bubble:
            self._thermal_condition.T = mixture.xsolve_T_at_SP(phase_data, S, T, P)
            return
        
        # Adjust vapor fraction accordingly
        V = (S - S_bubble)/(S_dew - S_bubble)
        vapor_mol[index] = mol*V
        liquid_mol[index] = mol - vapor_mol[index]
        
    def _set_TS_chemical(self, T, S):
        index = self._index
        mol = self._mol_vle
        vapor_mol = self._vapor_mol
        liquid_mol = self._liquid_mol
        mixture = self._thermo.mixture
        phase_data = self._phase_data
        
        # Set Pressure in equilibrium
        self._thermal_condition.P = P = self._chemical.Psat(T)
        
        # Check if super heated vapor
        vapor_mol[index] = mol
        liquid_mol[index] = 0
        S_dew = mixture.xS(phase_data, T, P)
        if S >= S_dew:
            raise NotImplementedError('cannot solve for pressure yet')
            self._thermal_condition.P = mixture.xsolve_P_at_ST(phase_data, S, T, P)
            return

        # Check if subcooled liquid
        vapor_mol[index] = 0
        liquid_mol[index] = mol
        S_bubble = mixture.xS(phase_data, T, P)
        if S <= S_bubble:
            raise NotImplementedError('cannot solve for pressure yet')
            self._thermal_condition.P = mixture.xsolve_P_at_ST(phase_data, S, T, P)
            return
        
        # Adjust vapor fraction accordingly
        V = (S - S_bubble)/(S_dew - S_bubble)
        vapor_mol[index] = mol*V
        liquid_mol[index] = mol - vapor_mol[index]
        
    def _lever_rule(self, x, y):
        split_frac = (self._z[0]-x[0])/(y[0]-x[0])
        if not -0.00001 < split_frac < 1.00001:
            raise InfeasibleRegion('phase composition')
        if split_frac > 1:
            split_frac = 1
        elif split_frac < 0:
            split_frac = 0
        self._vapor_mol[self._index] = v = self._F_mol * split_frac * y
        self._liquid_mol[self._index] = self._mol_vle - v
    
    def set_Tx(self, T, x):
        self._setup()
        assert self._N == 2, 'number of species in equilibrium must be 2 to specify x'
        self._thermal_condition.P, y = self._bubble_point.solve_Py(x, T)
        self._lever_rule(x, y)
    
    def set_Px(self, P, x):
        self._setup()
        assert self._N == 2, 'number of species in equilibrium must be 2 to specify x'
        self._thermal_condition.T, y = self._bubble_point.solve_Ty(x, P) 
        self._lever_rule(x, y)
        
    def set_Ty(self, T, y):
        self._setup()
        assert self._N == 2, 'number of species in equilibrium must be 2 to specify y'
        self._thermal_condition.P, x = self._dew_point.solve_Px(y, T)
        self._lever_rule(x, y)
    
    def set_Py(self, P, y):
        self._setup()
        assert self._N == 2, 'number of species in equilibrium must be 2 to specify y'
        self._thermal_condition.T, x = self._dew_point.solve_Tx(y, P) 
        self._lever_rule(x, y)
        
    def set_TP(self, T, P, gas_conversion=None, liquid_conversion=None):
        self._setup(gas_conversion, liquid_conversion, T, P)
        thermal_condition = self._thermal_condition
        self._T = thermal_condition.T = T
        self._P = thermal_condition.P = P
        if self._N == 0: return
        if self._N == 1: return self._set_TP_chemical(T, P)
        # Check if there is equilibrium
        if gas_conversion:
            P_dew, dz_dew, x_dew, _ = self._dew_point.solve_Px(self._z, T, gas_conversion, scale=self._F_mol_vle)
            if P <= P_dew and not self._F_mol_heavy:
                self._vapor_mol[self._index] = self._mol_vle + dz_dew * self._F_mol_vle
                self._liquid_mol[self._index] = 0
                return
        else:
            P_dew, x_dew = self._dew_point.solve_Px(self._z, T)
            if P <= P_dew and not self._F_mol_heavy:
                self._vapor_mol[self._index] = self._mol_vle
                self._liquid_mol[self._index] = 0
                return
            dz_dew = None
        if liquid_conversion:
            P_bubble, dz_bubble, y_bubble, _ = self._bubble_point.solve_Py(self._z, T, liquid_conversion, scale=self._F_mol_vle)
            if P >= P_bubble and not self._F_mol_light:
                self._vapor_mol[self._index] = 0
                self._liquid_mol[self._index] = self._mol_vle + dz_bubble * self._F_mol_vle
                return
        else:
            P_bubble, y_bubble = self._bubble_point.solve_Py(self._z, T)
            if P >= P_bubble and not self._F_mol_light:
                self._vapor_mol[self._index] = 0
                self._liquid_mol[self._index] = self._mol_vle
                return
            dz_bubble = None
        # Guess composition in the vapor is a
        # weighted average of bubble/dew points
        dP = (P_bubble - P_dew)
        if dP <= 1.:
            V = 0.5
        elif self._gamma is None: 
            # With equations of state, weigh in log pressure (partition coefficients 
            # scale with 1 / P) to avoid liquid guesses without a liquid root
            V = np.log(P / P_dew) / np.log(P_bubble / P_dew)
        else:
            V = (P - P_dew) / dP
        self._refresh_K(V, y_bubble, x_dew, dz_bubble, dz_dew)
        
        method = self.method
        if method == 'inside-out':
            if self._set_TP_io(T, P, gas_conversion, liquid_conversion):
                mol_vle = self._mol_vle
                if gas_conversion or liquid_conversion: mol_vle = mol_vle + self._dmol_vle
            else:
                mol_vle = self._set_TP_ss(T, P, gas_conversion, liquid_conversion)
            set_flows(self._vapor_mol, self._liquid_mol, self._index, self._v, mol_vle)
        elif method == 'sequential substitution':
            mol_vle = self._set_TP_ss(T, P, gas_conversion, liquid_conversion)
        else:
            raise RuntimeError(f'invalid method {method!r}')
        
        return mol_vle
        
    def set_TV(self, T, V, gas_conversion=None, liquid_conversion=None, wt=False):
        self._setup(gas_conversion, liquid_conversion)
        thermal_condition = self._thermal_condition
        thermal_condition.T = self._T = T
        if self._N == 0: raise NoEquilibrium('no chemicals to perform equilibrium')
        if self._N == 1: return self._set_TV_chemical(T, V)
        if self._F_mol_heavy and V == 1.: V = 1. - 1e-3
        if self._F_mol_light and V == 0.: V = 1e-3
        if V == 1:
            if gas_conversion:
                P_dew, dz, y, x_dew = self._dew_point.solve_Px(self._z, T, gas_conversion, scale=self._F_mol_vle)
                self._vapor_mol[self._index] = self._mol_vle + dz * self._F_mol_vle
            else:
                P_dew, x_dew = self._dew_point.solve_Px(self._z, T)
                self._vapor_mol[self._index] = self._mol_vle
            self._liquid_mol[self._index] = 0
            thermal_condition.P = P_dew / (1. - self._z_light) # Account for non-volatiles
            return x_dew
        elif V == 0:
            if liquid_conversion:
                P_bubble, dz, y_bubble, x = self._bubble_point.solve_Py(self._z, T, liquid_conversion, scale=self._F_mol_vle)
                self._liquid_mol[self._index] = self._mol_vle + dz * self._F_mol_vle
            else:
                P_bubble, y_bubble = self._bubble_point.solve_Py(self._z, T)
                self._liquid_mol[self._index] = self._mol_vle
            self._vapor_mol[self._index] = 0
            thermal_condition.P = P_bubble * (1. - self._z_heavy) # Account for non-volatiles
            return y_bubble
        else:
            if liquid_conversion:
                P_bubble, dz_bubble, y_bubble, _ = self._bubble_point.solve_Py(self._z, T, liquid_conversion, scale=self._F_mol_vle)
            else:
                P_bubble, y_bubble = self._bubble_point.solve_Py(self._z, T)
                dz_bubble = None
            if gas_conversion:
                P_dew, dz_dew, y, x_dew = self._dew_point.solve_Px(self._z, T, gas_conversion, scale=self._F_mol_vle)
            else:
                P_dew, x_dew = self._dew_point.solve_Px(self._z, T)
                dz_dew = None
            self._refresh_K(V, y_bubble, x_dew, dz_bubble, dz_dew)
            P_bubble, P_dew = self._pressure_bounds(P_bubble, P_dew)
            
            converged = False
            if self.method == 'inside-out' and not wt and P_dew > 0.:
                # Inside-out algorithm
                z = self._z
                z_light = self._z_light
                z_heavy = self._z_heavy
                Vt = z_light + V * (1. - z_light - z_heavy) # With respect to all chemicals
                Pi = Pref = P_bubble * (P_dew / P_bubble) ** V # Reference pressure of the simple models
                B = dlnK = None
                
                def initialize():
                    nonlocal B, dlnK
                    K = self._K
                    K[K < 1e-64] = 1e-64
                    x, y = xy(z / (1. - Vt + Vt * K), K)
                    # The sensitivity of partition coefficients to pressure is only 
                    # fitted once at a second pressure level; Eq. (19) in [5]_
                    lnK = self._lnK(x, y, T, Pi)
                    dlnK = self._lnK(x, y, T, Pi * np.exp(1e-3)) - lnK
                    u, A, w = io.fit_Kb_model(lnK, dlnK, y, Vt)
                    B = (w * dlnK).sum() / 1e-3
                    return np.array([*u, A])
                
                def inner_loop(parameters, z):
                    nonlocal Pi
                    u = parameters[:-1]
                    A = parameters[-1]
                    # The Rachford-Rice equation is solved for log pressure
                    logP = fsolve(
                        io.vapor_fraction_residual, np.log(Pi), 
                        (False, T, Pi, Vt, z, z_light, z_heavy, u, A, 0., B, T, Pref), 
                        io.vapor_fraction_jacobian,
                        full_output=True, xtol=1e-10,
                    )[0]
                    Pi = np.exp(logP[0])
                    return T, Pi, Vt, u + A + B * np.log(Pi / Pref)
                
                def fit(T, P, V, x, y, v):
                    return self._Kb_model_parameters(x, y, T, P, V, dlnK, 0., B, T, Pref)
                
                converged = self._solve_io(initialize, inner_loop, fit, None, gas_conversion, liquid_conversion)
            if converged:
                P = self._P
                v = self._v
                mol = self._mol_vle
                if gas_conversion or liquid_conversion: mol = mol + self._dmol_vle
            else:
                args = (V, gas_conversion, liquid_conversion, wt)
                err_bubble = self._V_err_at_P(P_bubble, *args)
                err_dew = self._V_err_at_P(P_dew, *args)
                if err_bubble * err_dew < 0.:
                    # The solution is between the bubble and dew points
                    P = flx.IQ_interpolation(
                        self._V_err_at_P,
                        P_bubble, P_dew, err_bubble, err_dew,
                        self._P, self.P_tol, self.V_tol, args,
                        checkiter=False, checkbounds=False,
                        maxiter=self.maxiter,
                    )
                else:
                    # The solution is outside of the bubble and dew points;
                    # the guess is the point with the smaller error and 
                    # the second guess is a small step away from the other point
                    if abs(err_bubble) < abs(err_dew):
                        P_guess = P_bubble
                        dP = 1e-3 * (P_bubble - P_dew)
                    else:
                        P_guess = P_dew
                        dP = 1e-3 * (P_dew - P_bubble)
                    P = flx.aitken_secant(
                        self._V_err_at_P,
                        P_guess, P_guess + dP, self.P_tol, self.V_tol, args,
                        checkiter=False, maxiter=self.maxiter,
                    )
                v = self._v
                mol = self._mol_vle
                if gas_conversion or liquid_conversion:
                    mol = mol + self._dmol_vle
            
            self._P = thermal_condition.P = P
            set_flows(self._vapor_mol, self._liquid_mol, self._index, v, mol)
            if liquid_conversion or gas_conversion:
                self._H_hat = (
                    self.mixture.xH(self._phase_data, T, P) + (self.chemicals.Hf[self._index] * mol).sum()
                ) / self._F_mass
            else:
                self._H_hat = self.mixture.xH(self._phase_data, T, P) / self._F_mass

    def set_TH(self, T, H, gas_conversion=None, liquid_conversion=None):
        self._setup(gas_conversion, liquid_conversion)
        if self._N == 0: raise NoEquilibrium('no chemicals to perform equilibrium')
        if self._N == 1: return self._set_TH_chemical(T, H)
        self._T = T
        index = self._index
        mol = self._mol_vle
        vapor_mol = self._vapor_mol
        liquid_mol = self._liquid_mol
        phase_data = self._phase_data
        
        # Check if super heated vapor
        P_dew, x_dew = self._dew_point.solve_Px(self._z, T)
        P_bubble, y_bubble = self._bubble_point.solve_Py(self._z, T)
        P_bubble, P_dew = self._pressure_bounds(P_bubble, P_dew)
        vapor_mol[index] = mol
        liquid_mol[index] = 0
        H_dew = self.mixture.xH(phase_data, T, P_dew)
        dH_dew = (H - H_dew)
        if dH_dew >= 0:
            raise NotImplementedError('cannot solve for pressure yet')

        # Check if subcooled liquid
        vapor_mol[index] = 0
        liquid_mol[index] = mol
        H_bubble = self.mixture.xH(phase_data, T, P_bubble)
        dH_bubble = (H - H_bubble)
        if dH_bubble <= 0:
            raise NotImplementedError('cannot solve for pressure yet')

        # Guess overall vapor fraction, and vapor flow rates
        V = dH_bubble/(H_dew - H_bubble)
        
        # Guess composition in the vapor is a weighted average of boiling points
        self._refresh_K(V, y_bubble, x_dew)
        F_mass = self._F_mass
        H_hat = H/F_mass
        if (self.method == 'inside-out' 
            and not (gas_conversion or liquid_conversion)
            and P_dew > 0.
            and self._set_TH_io(T, H, P_dew, P_bubble)):
            P = self._P
            set_flows(vapor_mol, liquid_mol, index, self._v, mol)
            self._H_hat = H_hat
        else:
            P = flx.IQ_interpolation(
                self._H_hat_err_at_P,
                P_bubble, P_dew,
                H_bubble/F_mass - H_hat, H_dew/F_mass - H_hat,
                self._P, self.P_tol, self.H_hat_tol,
                (H_hat,), checkiter=False, checkbounds=False,
                maxiter=self.maxiter,
            )
        self._P = self._thermal_condition.P = P   
        self._thermal_condition.T = T
    
    def set_TS(self, T, S, gas_conversion=None, liquid_conversion=None):
        self._setup(gas_conversion, liquid_conversion)
        if self._N == 0: raise NoEquilibrium('no chemicals to perform equilibrium')
        if self._N == 1: return self._set_TS_chemical(T, S)
        self._T = T
        index = self._index
        mol = self._mol_vle
        vapor_mol = self._vapor_mol
        liquid_mol = self._liquid_mol
        phase_data = self._phase_data
        
        # Check if super heated vapor
        P_dew, x_dew = self._dew_point.solve_Px(self._z, T)
        P_bubble, y_bubble = self._bubble_point.solve_Py(self._z, T)
        P_bubble, P_dew = self._pressure_bounds(P_bubble, P_dew)
        vapor_mol[index] = mol
        liquid_mol[index] = 0
        S_dew = self.mixture.xS(phase_data, T, P_dew)
        dS_dew = (S - S_dew)
        if dS_dew >= 0:
            raise NotImplementedError('cannot solve for pressure yet')

        # Check if subcooled liquid
        vapor_mol[index] = 0
        liquid_mol[index] = mol
        S_bubble = self.mixture.xS(phase_data, T, P_bubble)
        dS_bubble = (S - S_bubble)
        if dS_bubble <= 0:
            raise NotImplementedError('cannot solve for pressure yet')

        # Guess overall vapor fraction, and vapor flow rates
        V = dS_bubble/(S_dew - S_bubble)
        
        # Guess composition in the vapor is a weighted average of boiling points
        self._refresh_K(V, y_bubble, x_dew)
        F_mass = self._F_mass
        S_hat = S/F_mass
        if (self.method == 'inside-out' 
            and not (gas_conversion or liquid_conversion)
            and P_dew > 0.
            and self._set_TS_io(T, S, P_dew, P_bubble)):
            P = self._P
            set_flows(vapor_mol, liquid_mol, index, self._v, mol)
            self._S_hat = S_hat
        else:
            P = flx.IQ_interpolation(
                self._S_hat_err_at_P,
                P_bubble, P_dew,
                S_bubble/F_mass - S_hat, S_dew/F_mass - S_hat,
                self._P, self.P_tol, self.S_hat_tol,
                (S_hat,), checkiter=False, checkbounds=False,
                maxiter=self.maxiter,
            )
        self._P = self._thermal_condition.P = P   
        self._thermal_condition.T = T
    
    def set_PV(self, P, V, gas_conversion=None, liquid_conversion=None, wt=False):
        self._setup(gas_conversion, liquid_conversion)
        self._thermal_condition.P = self._P = P
        if self._N == 0: raise NoEquilibrium('no chemicals to perform equilibrium')
        if self._N == 1: return self._set_PV_chemical(P, V)
        
        # Setup bounderies
        thermal_condition = self._thermal_condition
        index = self._index
        vapor_mol = self._vapor_mol
        liquid_mol = self._liquid_mol
        if self._F_mol_heavy and V == 1.: V = 1. - 1e-3
        if self._F_mol_light and V == 0.: V = 1e-3
        if V == 1 and not self._F_mol_heavy:
            P *= 1. - self._z_light # Account for non-volatiles
            if gas_conversion:
                T_dew, dz, y, x_dew = self._dew_point.solve_Tx(self._z, P, gas_conversion, scale=self._F_mol_vle)
                self._vapor_mol[self._index] = self._mol_vle + dz * self._F_mol_vle
            else:
                T_dew, x_dew = self._dew_point.solve_Tx(self._z, P)
                self._vapor_mol[self._index] = self._mol_vle
            self._liquid_mol[self._index] = 0
            thermal_condition.T = T_dew
            return x_dew
        elif V == 0 and not self._F_mol_light:
            P /= 1. - self._z_heavy # Account for non-volatiles
            if liquid_conversion:
                T_bubble, dz, y_bubble, x = self._bubble_point.solve_Ty(self._z, P, liquid_conversion, scale=self._F_mol_vle)
                self._liquid_mol[self._index] = self._mol_vle + dz * self._F_mol_vle
            else:
                T_bubble, y_bubble = self._bubble_point.solve_Ty(self._z, P)
                self._liquid_mol[self._index] = self._mol_vle
            self._vapor_mol[self._index] = 0
            thermal_condition.T = T_bubble
            return y_bubble
        else:
            if liquid_conversion:
                T_bubble, dz_bubble, y_bubble, _ = self._bubble_point.solve_Ty(self._z, P, liquid_conversion, scale=self._F_mol_vle)
            else:
                T_bubble, y_bubble = self._bubble_point.solve_Ty(self._z, P)
                dz_bubble = None
            z_light = self._z_light
            if z_light: T_bubble = z_light * self._bubble_point.Tmin + (1 - z_light) * T_bubble
            if gas_conversion:
                T_dew, dz_dew, y, x_dew = self._dew_point.solve_Tx(self._z, P, gas_conversion, scale=self._F_mol_vle)
            else:
                T_dew, x_dew = self._dew_point.solve_Tx(self._z, P)
                dz_dew = None
            self._refresh_K(V, y_bubble, x_dew, dz_bubble, dz_dew)
            z_heavy = self._z_heavy
            if z_heavy: T_dew = z_heavy * self._dew_point.Tmax + (1 - z_heavy) * T_dew

            converged = (
                self.method == 'inside-out' and not wt
                and self._set_PV_io(P, V, T_bubble, T_dew, gas_conversion, liquid_conversion)
            )
            if converged:
                T = self._T
                v = self._v
                mol = self._mol_vle
                if gas_conversion or liquid_conversion: mol = mol + self._dmol_vle
            else:
                args = (V, gas_conversion, liquid_conversion, wt)
                err_bubble = self._V_err_at_T(T_bubble, *args)
                err_dew = self._V_err_at_T(T_dew, *args)
                if err_bubble * err_dew < 0.:
                    # The solution is between the bubble and dew points
                    T = flx.IQ_interpolation(
                        self._V_err_at_T,
                        T_bubble, T_dew, err_bubble, err_dew,
                        self._T, self.T_tol, self.V_tol, args,
                        checkiter=False, checkbounds=False,
                        maxiter=self.maxiter,
                    )
                else:
                    # The solution is outside of the bubble and dew points;
                    # the guess is the point with the smaller error and 
                    # the second guess is a small step away from the other point
                    if abs(err_bubble) < abs(err_dew):
                        T_guess = T_bubble
                        dT = 1e-3 * (T_bubble - T_dew)
                    else:
                        T_guess = T_dew
                        dT = 1e-3 * (T_dew - T_bubble)
                    T = flx.aitken_secant(
                        self._V_err_at_T,
                        T_guess, T_guess + dT, self.T_tol, self.V_tol, args,
                        checkiter=False, maxiter=self.maxiter,
                    )
                v = self._v
                mol = self._mol_vle
                if gas_conversion or liquid_conversion:
                    mol = mol + self._dmol_vle
            self._T = thermal_condition.T = T
            set_flows(vapor_mol, liquid_mol, index, v, mol)
            if liquid_conversion or gas_conversion:
                self._H_hat = (
                    self.mixture.xH(self._phase_data, T, P) + (self.chemicals.Hf[self._index] * mol).sum(0)
                ) / self._F_mass
            else:
                self._H_hat = self.mixture.xH(self._phase_data, T, P) / self._F_mass
    
    def set_Pf(self, P, f, gas_conversion=None, liquid_conversion=None):
        # Equilibrium at the vapor fraction where the objective function is zero.
        # The guess is the vapor fraction of the phase data.
        F_mol_vapor = self._imol['g'].sum()
        F_mol = F_mol_vapor + self._imol['l'].sum()
        V_guess = F_mol_vapor / F_mol if F_mol else None
        self._setup(gas_conversion, liquid_conversion)
        thermal_condition = self._thermal_condition
        thermal_condition.P = self._P = P
        if self._N == 0: raise NoEquilibrium('no chemicals to perform equilibrium')
        index = self._index
        vapor_mol = self._vapor_mol
        liquid_mol = self._liquid_mol
        V = None # Vapor fraction of the last equilibrium
        if self._N == 1:
            def residual(V_new):
                nonlocal V
                V = V_new
                self._set_PV_chemical(P, V)
                return f(self)
        else:
            # Bubble and dew points, as in `set_PV`
            if liquid_conversion:
                T_bubble, dz_bubble, y_bubble, _ = self._bubble_point.solve_Ty(self._z, P, liquid_conversion, scale=self._F_mol_vle)
            else:
                T_bubble, y_bubble = self._bubble_point.solve_Ty(self._z, P)
                dz_bubble = None
            z_light = self._z_light
            if z_light: T_bubble = z_light * self._bubble_point.Tmin + (1 - z_light) * T_bubble
            if gas_conversion:
                T_dew, dz_dew, y, x_dew = self._dew_point.solve_Tx(self._z, P, gas_conversion, scale=self._F_mol_vle)
            else:
                T_dew, x_dew = self._dew_point.solve_Tx(self._z, P)
                dz_dew = None
            z_heavy = self._z_heavy
            if z_heavy: T_dew = z_heavy * self._dew_point.Tmax + (1 - z_heavy) * T_dew
            reactions = gas_conversion or liquid_conversion
            def residual(V_new):
                nonlocal V
                V = V_new
                self._refresh_K(V, y_bubble, x_dew, dz_bubble, dz_dew)
                if not self._set_PV_io(P, V, T_bubble, T_dew, gas_conversion, liquid_conversion):
                    raise RuntimeError(f'inside-out algorithm did not converge at a vapor fraction of {V:.3g}')
                mol = self._mol_vle
                if reactions: mol = mol + self._dmol_vle
                thermal_condition.T = self._T
                set_flows(vapor_mol, liquid_mol, index, self._v, mol)
                return f(self)
        
        # Both phases have a composition between these vapor fractions
        V0 = 1e-6
        V1 = 1. - 1e-6
        y0 = residual(V0)
        y1 = residual(V1)
        if y0 * y1 < 0.:
            V_solution = flx.IQ_interpolation(
                residual, V0, V1, y0, y1, V_guess, self.f_tol, self.f_tol, 
                checkiter=False, checkbounds=False, maxiter=self.maxiter,
            )
        elif abs(y0) < abs(y1):
            # Without a solution between a vapor fraction of 0 and 1, 
            # equilibrium is at the vapor fraction closest to the solution
            V_solution = V0
        else:
            V_solution = V1
        if V != V_solution: residual(V_solution)
        if self._N == 1: return
        mol = self._mol_vle
        if reactions:
            mol = mol + self._dmol_vle
            self._H_hat = (
                self.mixture.xH(self._phase_data, self._T, P) + (self.chemicals.Hf[self._index] * mol).sum(0)
            ) / self._F_mass
        else:
            self._H_hat = self.mixture.xH(self._phase_data, self._T, P) / self._F_mass
    
    def set_PS(self, P, S, gas_conversion=None, liquid_conversion=None):
        self._setup(gas_conversion, liquid_conversion)
        thermal_condition = self._thermal_condition
        thermal_condition.P = self._P = P
        if self._N == 0: 
            thermal_condition.T = self.mixture.xsolve_T_at_SP(
                self._phase_data, S, thermal_condition.T, P
            )
            return
        if self._N == 1: return self._set_PS_chemical(P, S)
        
        # Setup bounderies
        index = self._index
        mol = self._mol_vle
        vapor_mol = self._vapor_mol
        liquid_mol = self._liquid_mol
        
        # Check if subcooled liquid
        T_bubble, y_bubble = self._bubble_point.solve_Ty(self._z, P)
        z_light = self._z_light
        if z_light: T_bubble = z_light * self._bubble_point.Tmin + (1 - z_light) * T_bubble
        vapor_mol[index] = 0
        liquid_mol[index] = mol
        S_bubble = self.mixture.xS(self._phase_data, T_bubble, P)
        dS_bubble = S - S_bubble
        if dS_bubble <= 0:
            thermal_condition.T = self.mixture.xsolve_T_at_SP(self._phase_data, S, T_bubble, P)
            return
        
        # Check if super heated vapor
        T_dew, x_dew = self._dew_point.solve_Tx(self._z, P)
        if T_dew <= T_bubble: 
            T_dew, T_bubble = T_bubble, T_dew
            T_dew += 0.5
            T_bubble -= 0.5
        
        z_heavy = self._z_heavy
        if z_heavy: T_dew = (1 - z_heavy) * T_dew + z_heavy * self._dew_point.Tmax
        vapor_mol[index] = mol
        liquid_mol[index] = 0
        S_dew = self.mixture.xS(self._phase_data, T_dew, P)
        dS_dew = S - S_dew
        if dS_dew >= 0:
            thermal_condition.T = self.mixture.xsolve_T_at_SP(self._phase_data, S, T_dew, P)
            return
        
        # Guess T, overall vapor fraction, and vapor flow rates
        V = dS_bubble/(S_dew - S_bubble)
        self._refresh_K(V, y_bubble, x_dew)
        
        F_mass = self._F_mass
        S_hat = S/F_mass
        if (self.method == 'inside-out' 
            and not (gas_conversion or liquid_conversion)
            and self._set_PS_io(P, S, T_bubble, T_dew)):
            thermal_condition.T = self._T
            set_flows(vapor_mol, liquid_mol, index, self._v, mol)
            self._S_hat = S_hat
            return
        S_hat_bubble = self._S_hat_err_at_T(T_bubble, 0.)
        if (S_hat_bubble:=self._S_hat_err_at_T(T_bubble, 0.)) > S_hat:
            T = T_bubble
        elif (S_hat_dew:=self._S_hat_err_at_T(T_dew, 0.)) < S_hat:
            T = T_dew
        else:
            T = flx.IQ_interpolation(
                self._S_hat_err_at_T, T_bubble, T_dew, 
                S_hat_bubble - S_hat, S_hat_dew - S_hat,
                self._T, self.T_tol, self.S_hat_tol,
                (S_hat,), checkiter=False, checkbounds=False,
                maxiter=self.maxiter
            )
        # Make sure energy balance is correct by vaporizing a fraction
        # of the liquid or condensing a fraction of the vapor
        self._T = thermal_condition.T = T
        mol_liq = liquid_mol.copy()
        mol_liq[:] = 0.
        mol_liq[index] = liquid_mol[index]
        mol_gas= vapor_mol.copy()
        mol_gas[:] = 0.
        mol_gas[index] = vapor_mol[index]
        S_gas = self.mixture.S('g', mol_gas, T, P)
        S_liq = self.mixture.S('l', mol_liq, T, P)
        S_current = self.mixture.xS(self._phase_data, T, P)
        if S_current > S: # Condense a fraction of the vapor
            # Energy balance: S = f * S_condense + S_current
            S_condense = self.mixture.S('l', mol_gas, T, P) - S_gas
            try:
                f = (S - S_current) / S_condense
            except: # Floating point errors
                f = 0
            else:
                if f < 0.:
                    f = 0.
                elif f > 0.:
                    if f > 1.: f = 1.
                    condensed = f * mol_gas[index]
                    liquid_mol[index] += condensed
                    vapor_mol[index] -= condensed 
                else:
                    f = 0.
        else: # Vaporize a fraction of the liquid
            # Energy balance: S = f * S_vaporise + S_current
            S_vaporise = self.mixture.S('g', mol_liq, T, P) - S_liq
            try:
                f = (S - S_current) / S_vaporise
            except: # Floating point errors
                f = 0
            else:
                if f < 0.:
                    f = 0.
                elif f > 0.:
                    if f > 1.: f = 1.
                    vaporised = f * mol_liq[index]
                    vapor_mol[index] += vaporised
                    liquid_mol[index] -= vaporised
                else:
                    f = 0.
        if f == 0. or f == 1.:
            self._T = thermal_condition.T = self.mixture.xsolve_T_at_SP(
                self._phase_data, S, T, P
            )
        self._S_hat = S_hat
    
    def set_PH(self, P, H, gas_conversion=None, liquid_conversion=None):
        self._setup(gas_conversion, liquid_conversion)
        thermal_condition = self._thermal_condition
        thermal_condition.P = self._P = P
        if self._N == 0: 
            thermal_condition.T = self.mixture.xsolve_T_at_HP(
                self._phase_data, H, thermal_condition.T, P
            )
            return
        if self._N == 1: return self._set_PH_chemical(P, H)
        
        # Setup bounderies
        index = self._index
        vapor_mol = self._vapor_mol
        liquid_mol = self._liquid_mol
        z_light = self._z_light
        z_heavy = self._z_heavy
        
        T = thermal_condition.T
        
        # Check if subcooled liquid
        if liquid_conversion:
            T_bubble, dz_bubble, y_bubble, x = self._bubble_point.solve_Ty(self._z, P, liquid_conversion, scale=self._F_mol_vle)
            mol = self._mol_vle + dz_bubble * self._F_mol_vle
        else:
            T_bubble, y_bubble = self._bubble_point.solve_Ty(self._z, P)
            mol = self._mol_vle
            dz_bubble = None
        if z_light: T_bubble = (1 - z_light) * T_bubble + z_light * self._bubble_point.Tmin
        vapor_mol[index] = 0
        liquid_mol[index] = mol
        H_bubble = self.mixture.xH(self._phase_data, T_bubble, P)
        if liquid_conversion: 
            Hf = (self.chemicals.Hf[self._index] * mol).sum()
            H_bubble += Hf
        dH_bubble = H - H_bubble
        if dH_bubble <= 0:
            if liquid_conversion: H -= Hf
            thermal_condition.T = self.mixture.xsolve_T_at_HP(self._phase_data, H, T_bubble, P)
            return
        
        # Check if super heated vapor
        if gas_conversion:
            T_dew, dz_dew, y, x_dew = self._dew_point.solve_Tx(self._z, P, gas_conversion, scale=self._F_mol_vle)
            mol = self._mol_vle + dz_dew
        else:
            T_dew, x_dew = self._dew_point.solve_Tx(self._z, P)
            mol = self._mol_vle
            dz_dew = None
        if T_dew <= T_bubble: 
            T_dew, T_bubble = T_bubble, T_dew
            T_dew += 0.5
            T_bubble -= 0.5
        if z_heavy: T_dew = (1 - z_heavy) * T_dew + z_heavy * self._dew_point.Tmax
        vapor_mol[index] = mol
        liquid_mol[index] = 0
        H_dew = self.mixture.xH(self._phase_data, T_dew, P)
        if gas_conversion: 
            Hf = (self.chemicals.Hf[self._index] * mol).sum()
            H_dew += Hf
        dH_dew = H - H_dew
        if dH_dew >= 0:
            if gas_conversion: H -= Hf
            thermal_condition.T = self.mixture.xsolve_T_at_HP(self._phase_data, H, T_dew, P)
            return
        
        # Guess T, overall vapor fraction, and vapor flow rates
        V = abs(dH_bubble / (H_dew - H_bubble))
        self._refresh_K(V, y_bubble, x_dew, dz_bubble, dz_dew)
        H_hat = H / self._F_mass
        
        if (self.method == 'inside-out' 
            and not (gas_conversion or liquid_conversion)
            and self._set_PH_io(P, H, T_bubble, T_dew)):
            thermal_condition.T = self._T
            set_flows(vapor_mol, liquid_mol, index, self._v, mol)
            self._H_hat = H_hat
            return
        if (H_hat_bubble:=self._H_hat_err_at_T(T_bubble, 0., gas_conversion, liquid_conversion)) > H_hat:
            T = T_bubble
        elif (H_hat_dew:=self._H_hat_err_at_T(T_dew, 0., gas_conversion, liquid_conversion)) < H_hat:
            T = T_dew
        else:
            T = flx.IQ_interpolation(
                self._H_hat_err_at_T, T_bubble, T_dew, 
                H_hat_bubble - H_hat, H_hat_dew - H_hat,
                self._T, self.T_tol, self.H_hat_tol,
                (H_hat, gas_conversion, liquid_conversion),
                checkiter=False, checkbounds=False,
                maxiter=self.maxiter
            )
         
        if gas_conversion or liquid_conversion: 
            H -= (self.chemicals.Hf[self._index] * (self._mol_vle + self._dmol_vle)).sum()
            
        # Make sure energy balance is correct by vaporizing a fraction
        # of the liquid or condensing a fraction of the vapor
        self._T = thermal_condition.T = T
        mol_liq = liquid_mol.copy()
        mol_liq[:] = 0.
        mol_liq[index] = liquid_mol[index]
        mol_gas= vapor_mol.copy()
        mol_gas[:] = 0.
        mol_gas[index] = vapor_mol[index]
        H_gas = self.mixture.H('g', mol_gas, T, P)
        H_liq = self.mixture.H('l', mol_liq, T, P)
        H_current = self.mixture.xH(self._phase_data, T, P)
        if H_current > H: # Condense a fraction of the vapor
            # Energy balance: H = f * H_condense + H_current
            H_condense = self.mixture.H('l', mol_gas, T, P) - H_gas
            try:
                f = (H - H_current) / H_condense
            except: # Floating point errors
                f = 0
            else:
                if f < 0.:
                    f = 0.
                elif f > 0.:
                    if f > 1.: f = 1.
                    condensed = f * mol_gas[index]
                    liquid_mol[index] += condensed
                    vapor_mol[index] -= condensed 
                else:
                    f = 0
        else: # Vaporize a fraction of the liquid
            # Energy balance: H = f * H_vaporise + H_current
            H_vaporise = self.mixture.H('g', mol_liq, T, P) - H_liq
            try:
                f = (H - H_current) / H_vaporise
            except: # Floating point errors
                f = 0
            else:
                if f < 0.:
                    f = 0.
                elif f > 0.:
                    if f > 1.: f = 1.
                    vaporised = f * mol_liq[index]
                    vapor_mol[index] += vaporised
                    liquid_mol[index] -= vaporised
                else:
                    f = 0
        if f == 0. or f == 1.:
            self._T = thermal_condition.T = self.mixture.xsolve_T_at_HP(
                self._phase_data, H, T, P
            )
            
    def set_VH(self, V, H, gas_conversion=None, liquid_conversion=None, wt=False):
        self._set_VE_io(V, gas_conversion, liquid_conversion, wt, H=H)
        
    def set_VS(self, V, S, gas_conversion=None, liquid_conversion=None, wt=False):
        self._set_VE_io(V, gas_conversion, liquid_conversion, wt, S=S)
    
    def _set_VE_io(self, V, gas_conversion, liquid_conversion, wt, **specification):
        (name, value), = specification.items()
        
        # Both temperature and pressure are solved, 
        # which only the inside-out algorithm supports
        if self.method != 'inside-out' or gas_conversion or liquid_conversion or wt:
            raise NotImplementedError(
                f"specification V and {name} is only implemented for the "
                 "'inside-out' method (by mol and without reactions)"
            )
        self._setup()
        if self._N == 0: raise NoEquilibrium('no chemicals to perform equilibrium')
        if self._N == 1: 
            raise NotImplementedError(
                f'specification V and {name} not implemented for a single chemical'
            )
        if self._F_mol_heavy and V == 1.: V = 1. - 1e-3
        if self._F_mol_light and V == 0.: V = 1e-3
        thermal_condition = self._thermal_condition
        P = thermal_condition.P
        T_bubble, y_bubble = self._bubble_point.solve_Ty(self._z, P)
        T_dew, x_dew = self._dew_point.solve_Tx(self._z, P)
        self._refresh_K(V, y_bubble, x_dew)
        # Inside-out algorithm (type III)
        z = self._z
        z_light = self._z_light
        z_heavy = self._z_heavy
        V = z_light + V * (1. - z_light - z_heavy) # With respect to all chemicals
        T = Tref = T_bubble + V * (T_dew - T_bubble) # Reference temperature of the simple models
        Pref = P # Reference pressure of the simple models
        dlnP = 1e-3 # Change in log pressure at the second pressure level
        ideal_gas_and_departures = self._ideal_gas_and_departures(**specification)
        B = Bp = dlnK = a = b = g = Tk = Pk = D = Dp = F = Fp = scale = None
        
        def initialize():
            nonlocal B, Bp, dlnK, a, b, g, Tk, Pk, D, Dp, F, Fp, scale
            K = self._K
            K[K < 1e-64] = 1e-64
            x = z / (1. - V + V * K)
            v = V * K * x
            x, y = xy(x, K)
            # The sensitivities of partition coefficients are only fitted once 
            # at a second temperature and pressure level; Eq. (19) in [5]_
            lnK = self._lnK(x, y, T, P)
            dlnK = self._lnK(x, y, T + 1., P) - lnK
            u, A, w = io.fit_Kb_model(lnK, dlnK, y, V)
            B = (w * dlnK).sum() / (1. / (T + 1.) - 1. / T)
            Bp = (w * (self._lnK(x, y, T, P * np.exp(dlnP)) - lnK)).sum() / dlnP
            # The sensitivities of energies are only fitted once at a second 
            # temperature and pressure level; Eqs. (31) and (32) in [5]_
            a, departure_V, departure_L = values = ideal_gas_and_departures(T, P, V, v)
            b, D, F = ideal_gas_and_departures(T + 1., P, V, v) - values
            g, Dp, Fp = (ideal_gas_and_departures(T, P * np.exp(dlnP), V, v) - values) / dlnP
            Tk = T
            Pk = P
            # Energy of vaporization; or the ideal gas heat capacity 
            # times temperature without both phases
            scale = max(abs(departure_V - departure_L), abs(b * T))
            return np.array([*u, A, departure_V / scale, departure_L / scale])
        
        def inner_loop(parameters, z):
            nonlocal T, P
            u = parameters[:-3]
            A = parameters[-3]
            C = parameters[-2] * scale
            E = parameters[-1] * scale
            # The Rachford-Rice equation and the energy balance are solved 
            # for log temperature and log pressure; Eqs. (42) and (43) in [4]_
            (logT, logP) = fsolve(
                io.vapor_fraction_energy_balance_residuals, np.log([T, P]), 
                (V, z, z_light, z_heavy, u, A, B, Bp, Tref, Pref,
                 a, b, g, Tk, Pk, C, D, Dp, E, F, Fp, scale), 
                io.vapor_fraction_energy_balance_jacobian,
                full_output=True, xtol=1e-10,
            )[0]
            T = np.exp(logT)
            P = np.exp(logP)
            return T, P, V, u + A + B * (1. / T - 1. / Tref) + Bp * np.log(P / Pref)
        
        def fit(T, P, V, x, y, v):
            nonlocal a, Tk, Pk
            a, departure_V, departure_L = ideal_gas_and_departures(T, P, V, v)
            Tk = T
            Pk = P
            logP = np.log(P / Pref)
            return np.array([
                *self._Kb_model_parameters(x, y, T, P, V, dlnK, B, Bp, Tref, Pref),
                (departure_V - D * (T - Tref) - Dp * logP) / scale, 
                (departure_L - F * (T - Tref) - Fp * logP) / scale,
            ])
        
        if not self._solve_io(initialize, inner_loop, fit):
            raise RuntimeError(
                f'failed to solve vapor-liquid equilibrium at specified V and {name}'
            )
        thermal_condition.T = self._T
        thermal_condition.P = self._P
        set_flows(self._vapor_mol, self._liquid_mol, self._index, self._v, self._mol_vle)
    
    def _pressure_bounds(self, P_bubble, P_dew):
        # Account for non-volatiles
        z_light = self._z_light
        z_heavy = self._z_heavy
        return (
            self._bubble_point.Pmax if z_light else P_bubble * (1. - z_heavy),
            self._bubble_point.Pmin if z_heavy else P_dew / (1. - z_light),
        )

    def _refresh_K(self, V, y_bubble, x_dew, dz_bubble=None, dz_dew=None): # TODO: use reaction data here for better estimate
        L = (1 - V)
        if dz_dew is not None or dz_bubble is not None:
            # Material after the reactions; the conversion at the bubble and 
            # dew points (per mol of chemicals in equilibrium) scales with 
            # the fraction of each phase
            mol = self._mol_vle
            if dz_bubble is not None: mol = mol + dz_bubble * (L * self._F_mol_vle)
            if dz_dew is not None: mol = mol + dz_dew * (V * self._F_mol_vle)
            z = mol / mol.sum()
        else:
            z = self._z_norm
        z = z + 1e-12 # A trace of every chemical prevents division by zero
        K_bubble = y_bubble / z
        x_min = z * 1e-9
        index = x_dew < x_min
        x_dew[index] = x_min[index]
        K_dew = z / x_dew
        self._K = K_dew * V + K_bubble * L
        self._V = V
    
    def _H_hat_err_at_T(self, T, H_hat, gas_conversion, liquid_conversion):
        mol_vle = self._set_TP_ss(T, self._P, gas_conversion, liquid_conversion)
        H = self.mixture.xH(self._phase_data, T, self._P)
        if gas_conversion or liquid_conversion: 
            H += (self.chemicals.Hf[self._index] * mol_vle).sum()
        self._H_hat = H / self._F_mass
        return self._H_hat - H_hat
    
    def _H_hat_err_at_P(self, P, H_hat, gas_conversion=None, liquid_conversion=None):
        mol_vle = self._set_TP_ss(self._T, P, gas_conversion, liquid_conversion)
        H = self.mixture.xH(self._phase_data, self._T, P)
        if gas_conversion or liquid_conversion: 
            H += (self.chemicals.Hf[self._index] * mol_vle).sum()
        self._H_hat = H / self._F_mass
        return self._H_hat - H_hat
    
    def _S_hat_err_at_T(self, T, S_hat):
        self._set_TP_ss(T, self._P)
        self._S_hat = self.mixture.xS(self._phase_data, T, self._P)/self._F_mass
        return self._S_hat - S_hat
    
    def _S_hat_err_at_P(self, P, S_hat):
        self._set_TP_ss(self._T, P)
        self._S_hat = self.mixture.xS(self._phase_data, self._T, P)/self._F_mass
        return self._S_hat - S_hat
    
    def _V_err_at_P(self, P, V, gas_conversion, liquid_conversion, wt):
        if wt: # The vapor fraction by weight cannot be held constant by mol
            mol_vle = self._set_TP_ss(self._T, P, gas_conversion, liquid_conversion)
            MW = self.chemicals.MW[self._index]
            return (self._v * MW).sum() / (mol_vle * MW).sum() - V
        err = self._V_at_TP(self._T , P, V, gas_conversion, liquid_conversion) - V
        self._update_v(self._T, P, gas_conversion, liquid_conversion)
        return err
        
    def _V_err_at_T(self, T, V, gas_conversion, liquid_conversion, wt):
        if wt: # The vapor fraction by weight cannot be held constant by mol
            mol_vle = self._set_TP_ss(T, self._P, gas_conversion, liquid_conversion)
            MW = self.chemicals.MW[self._index]
            return (self._v * MW).sum() / (mol_vle * MW).sum() - V
        err = self._V_at_TP(T , self._P, V, gas_conversion, liquid_conversion) - V
        self._update_v(T, self._P, gas_conversion, liquid_conversion)
        return err
    
    def _xVlogK_iter_2n(
            self, xVlogK, factor, T, P, z, n,
            gas_conversion, liquid_conversion):
        xVlogK = xVlogK.copy()
        x = xVlogK[:n]
        Ks = np.exp(xVlogK[n+1:])
        x, y = xy(x, Ks)
        if self._gamma is None:
            top = self._phi_l(x, T, P)
        else:
            top = self._gamma(x, T, P)
        Ks[:] = top / self._phi_g(y, T, P)
        if factor is not None: Ks *= factor 
        if gas_conversion or liquid_conversion:
            V = xVlogK[n]
            if V < 0.: V = 0.
            elif V > 1.: V = 1.
            V = binary.compute_phase_fraction_2N(z, Ks)
            if gas_conversion: 
                dz = gas_conversion(y * V, T, P, 'g', self._F_mol)
                z = (z + dz) / (1. + dz.sum()) # With respect to all chemicals after the reaction
                z[z <= 0] = 1e-64
            if liquid_conversion:
                dz = liquid_conversion(x * (1. - V), T, P, 'l', self._F_mol)
                z = (z + dz) / (1. + dz.sum()) # With respect to all chemicals after the reaction
                z[z <= 0] = 1e-64
        Ks[Ks < 1e-64] = 1e-64
        xVlogK[n] = V = binary.compute_phase_fraction_2N(z, Ks)
        xVlogK[:n] = z/(1. + V * (Ks - 1.))
        xVlogK[n+1:] = np.log(Ks)
        return xVlogK

    def _xVlogK_iter(
            self, xVlogK, factor, T, P,
            z, z_light, z_heavy, n,
            gas_conversion, liquid_conversion
        ):
        xVlogK = xVlogK.copy()
        x = xVlogK[:n]
        Ks = np.exp(xVlogK[n+1:])
        x, y = xy(x, Ks)
        if self._gamma is None:
            top = self._phi_l(x, T, P)
        else:
            top = self._gamma(x, T, P)
        Ks[:] = top / self._phi_g(y, T, P)
        if factor is not None: Ks[:] *= factor
        V = xVlogK[n]
        if V < 0.: V = 0.
        elif V > 1.: V = 1.
        if gas_conversion or liquid_conversion:
            if gas_conversion: 
                dz = gas_conversion(y * (V - z_light), T, P, 'g', self._F_mol)
                z = (z + dz) / (1. + dz.sum()) # With respect to all chemicals after the reaction
                z[z <= 0] = 1e-64
            if liquid_conversion:
                dz = liquid_conversion(x * (1. - V - z_heavy), T, P, 'l', self._F_mol)
                z = (z + dz) / (1. + dz.sum()) # With respect to all chemicals after the reaction
                z[z <= 0] = 1e-64
        Ks[Ks < 1e-64] = 1e-64
        xVlogK[n] = V = binary.solve_phase_fraction_Rashford_Rice(z, Ks, V, z_light, z_heavy)
        xVlogK[:n] = z / (1. + V * (Ks - 1.))
        xVlogK[n+1:] = np.log(Ks)
        return xVlogK
    
    def _xlogK_iter(
            self, xlogK, factor, T, P, V,
            z, z_light, z_heavy, n,
            gas_conversion, liquid_conversion
        ):
        xlogK = xlogK.copy()
        x = xlogK[:n]
        Ks = np.exp(xlogK[n:])
        x, y = xy(x, Ks)
        if self._gamma is None:
            top = self._phi_l(x, T, P)
        else:
            top = self._gamma(x, T, P)
        Ks[:] = top / self._phi_g(y, T, P)
        if factor is not None: Ks[:] *= factor
        if gas_conversion or liquid_conversion:
            if gas_conversion: 
                dz = gas_conversion(y * (V - z_light), T, P, 'g', self._F_mol)
                z = (z + dz) / (1. + dz.sum()) # With respect to all chemicals after the reaction
                z[z <= 0] = 1e-64
            if liquid_conversion:
                dz = liquid_conversion(x * (1. - V - z_heavy), T, P, 'l', self._F_mol)
                z = (z + dz) / (1. + dz.sum()) # With respect to all chemicals after the reaction
                z[z <= 0] = 1e-64
        self._z_reacted = z
        Ks[Ks < 1e-64] = 1e-64
        xlogK[:n] = z / (1. + V * (Ks - 1.))
        xlogK[n:] = np.log(Ks)
        return xlogK
    
    def _V_at_TP(self, T, P, V, gas_conversion, liquid_conversion):
        if self._gamma is None:
            factor = None # Poyinting correction factors only apply to activity coefficient models
        else:
            Psats = np.array([i(T) for i in
                              self._bubble_point.Psats])
            factor = self._pcf(T, P, Psats) * Psats / P
        z = self._z
        K = self._K
        n = z.size
        z_light = self._z_light
        z_heavy = self._z_heavy
        V = z_light + V * (1. - z_light - z_heavy) # With respect to all chemicals
        args = (
            factor, T, P, V, z, z_light, z_heavy, n, 
            gas_conversion, liquid_conversion
        )
        xlogK = np.zeros(2 * n)
        K[K < 1e-64] = 1e-64
        xlogK[:n] = z / (1. + V * (K - 1.))
        xlogK[n:] = np.log(K)
        if gas_conversion or liquid_conversion:
            # Reactions make the substitution oscillate, which Wegstein's 
            # method damps; it must not stop early while it oscillates
            xlogK = flx.wegstein(
                self._xlogK_iter, xlogK, self.x_tol, args, checkiter=False, 
                checkconvergence=False, maxiter=self.maxiter, subset=n,
            )
        else:
            xlogK = flx.aitken(
                self._xlogK_iter, xlogK, self.x_tol, args, checkiter=False, 
                checkconvergence=False, convergenceiter=5,
                maxiter=self.maxiter, subset=n,
            )
        self._K = K = np.exp(xlogK[n:])
        z = self._z_reacted
        self._V = V = binary.solve_phase_fraction_Rashford_Rice(z, K, V, z_light, z_heavy)
        return (V - z_light) / (1. - z_light - z_heavy) # With respect to chemicals in equilibrium
    
    def _set_TP_ss(self, T, P, gas_conversion=None, liquid_conversion=None):
        if self._gamma is None:
            factor = None # Poyinting correction factors only apply to activity coefficient models
        else:
            Psats = np.array([i(T) for i in
                              self._bubble_point.Psats])
            factor = self._pcf(T, P, Psats) * Psats / P
        z = self._z
        K = self._K
        n = z.size
        z_light = self._z_light
        z_heavy = self._z_heavy
        if n > 2 or z_light or z_heavy:
            f = self._xVlogK_iter
            args = (
                factor, T, P, z, z_light, z_heavy, n, 
                gas_conversion, liquid_conversion
            )
        else:
            f = self._xVlogK_iter_2n
            args = (factor, T, P, z, n, gas_conversion, liquid_conversion)
        xVlogK = np.zeros(2 * n + 1)
        xVlogK[n] = V = self._V
        K[K < 1e-64] = 1e-64
        xVlogK[:n] = z/(1. + V * (K - 1.))
        xVlogK[n+1:] = np.log(K)
        if gas_conversion or liquid_conversion:
            # Reactions make the substitution oscillate, which Wegstein's 
            # method damps; it must not stop early while it oscillates
            xVlogK = flx.wegstein(
                f, xVlogK, self.x_tol, args, checkiter=False, 
                checkconvergence=False, maxiter=self.maxiter, subset=n+1,
            )
        else:
            xVlogK = flx.aitken(
                f, xVlogK, self.x_tol, args, checkiter=False, 
                checkconvergence=False, convergenceiter=5,
                maxiter=self.maxiter, subset=n+1,
            )
        self._V = V = xVlogK[n]
        self._K = K = np.exp(xVlogK[n+1:])
        x = xVlogK[:n]
        x, y = xy(x, K)
        self._z_last = z
        if gas_conversion or liquid_conversion:
            dmol_vle = 0
            if gas_conversion: 
                dmol_vle += gas_conversion(y * (V - z_light), T, P, 'g', self._F_mol)
            if liquid_conversion:
                dmol_vle += liquid_conversion(x * (1. - V - z_heavy), T, P, 'l', self._F_mol)
            dmol_vle *= self._F_mol
            self._dmol_vle = dmol_vle
            self._dF_mol = dmol_vle.sum()
            mol_vle = self._mol_vle + dmol_vle
            v = (self._F_mol + self._dF_mol) * (V - z_light) * y # Account for non-volatiles
        else:
            mol_vle = self._mol_vle
            v = self._F_mol * (V - z_light) * y # Account for non-volatiles
        mask = v > mol_vle
        v[mask] = mol_vle[mask]
        v[v < 0.] = 0.
        self._v = v
        mol_vle = self._mol_vle + self._dmol_vle if (gas_conversion or liquid_conversion) else self._mol_vle 
        set_flows(self._vapor_mol, self._liquid_mol, self._index, v, mol_vle)
        return mol_vle
    
    def _update_v(self, T, P, gas_conversion, liquid_conversion):
        x = self._z_reacted / (1. + self._V * (self._K - 1.))
        y = self._K * x
        if gas_conversion or liquid_conversion:
            dmol_vle = 0
            if gas_conversion: 
                dmol_vle += gas_conversion(y * self._V, T, P, 'g', self._F_mol)
            if liquid_conversion:
                dmol_vle += liquid_conversion(x * (1. - self._V), T, P, 'l', self._F_mol)
            dmol_vle *= self._F_mol
            self._dmol_vle = dmol_vle
            self._dF_mol = dmol_vle.sum()
            mol_vle = self._mol_vle + dmol_vle
            v = (self._F_mol + self._dF_mol) * self._V * y
        else:
            mol_vle = self._mol_vle
            v = self._F_mol * self._V * y
        mask = v > mol_vle
        v[mask] = mol_vle[mask]
        v[v < 0.] = 0.
        self._v = v
        mol_vle = self._mol_vle + self._dmol_vle if (gas_conversion or liquid_conversion) else self._mol_vle 
        set_flows(self._vapor_mol, self._liquid_mol, self._index, v, mol_vle)
    
    def _lnK(self, x, y, T, P):
        """Return the log of the rigorous partition coefficients."""
        if self._gamma is None:
            K = self._phi_l(x, T, P) / self._phi_g(y, T, P)
        else:
            Psats = np.array([i(T) for i in self._bubble_point.Psats])
            K = (self._pcf(T, P, Psats) * Psats * self._gamma(x, T, P)
                 / (P * self._phi_g(y, T, P)))
        return np.log(np.maximum(K, 1e-64))
    
    def _Kb_model_parameters(self, x, y, T, P, V, dlnK, B, Bp, Tref, Pref):
        """
        Return the outer loop variables of the simple model of partition 
        coefficients (u and A) given the rigorous models.
        
        """
        u, lnKb, w = io.fit_Kb_model(self._lnK(x, y, T, P), dlnK, y, V)
        A = lnKb - B * (1. / T - 1. / Tref) - Bp * np.log(P / Pref) # Eq. (20) in [5]_
        return np.array([*u, A])
    
    def _liquid_departure_of_chemicals(self, T, P, name):
        """
        Return the departure of each pure liquid from its gas (per mol); the 
        liquid departure by mol is linear in composition with these as 
        coefficients. The energy-like property is either enthalpy ('H') or 
        entropy ('S').
        
        """
        mixture = self.mixture
        chemicals = self._vle_chemicals
        # In nonideal liquids, the departure of a chemical depends on 
        # composition, so all of it remains in the liquid departure by mol
        if mixture.__class__ is not tmo.IdealMixture or mixture.include_excess_energies:
            return np.zeros(len(chemicals))
        # Each liquid departs from its gas by the energy of vaporization
        Ei = np.array([i('l', T, P) - i('g', T, P) 
                       for i in tmo.mixture.get_phase_handles(chemicals, name)])
        # A liquid cannot have more energy than its gas, but a model 
        # extrapolated above the critical point may give it more; the 
        # energy balance would have a second solution near the bubble point
        Ei[Ei > 0.] = 0.
        return Ei
    
    def _ideal_gas_and_departures(self, **specification):
        """
        Return a function that evaluates the ideal gas energy of the feed 
        minus the specification, the departure of the vapor, and the 
        departure of the liquid (all per mol) given the rigorous models. 
        The energy-like property is either enthalpy ('H') or entropy ('S').
        If the departure of each pure liquid (`Ei`) is given to the function,
        the departure of the liquid is in excess of the pure liquids.
        
        """
        z = self._z
        F_mol = self._F_mol
        index = self._index
        mol = self._mol_vle
        vapor_mol = self._vapor_mol
        liquid_mol = self._liquid_mol
        mixture = self.mixture
        (name, value), = specification.items()
        energy = getattr(mixture, name)
        models = tmo.mixture.get_phase_handles(self._vle_chemicals, name)
        value /= F_mol
        
        # Chemicals that do not partition (and other phases) are fixed
        fixed_vapor = vapor_mol.copy()
        fixed_vapor[index] = 0.
        fixed_liquid = liquid_mol.copy()
        fixed_liquid[index] = 0.
        fixed_phase_data = [
            i for i in [('g', fixed_vapor), ('l', fixed_liquid), 
                        *[i for i in self._phase_data if i[0] not in 'lg']]
            if i[1].any()
        ]
        
        # Without excess energies, the mixture models do not need to be evaluated
        ideal_mixture = mixture.__class__ is tmo.IdealMixture and not mixture.include_excess_energies
        entropy = name == 'S'
        fixed_nV = fixed_vapor.sum() / F_mol
        fixed_nL = fixed_liquid.sum() / F_mol
        
        def ideal_gas_and_departures(T, P, V, v, Ei=None):
            # Ideal gas energy of each chemical in equilibrium (per mol)
            ideal = np.array([i('g', T, P) for i in models])
            # Energy of chemicals that do not partition (per mol of feed)
            fixed = fixed_V = fixed_L = 0.
            for phase, fixed_mol in fixed_phase_data:
                dummy = energy(phase, fixed_mol, T, P) / F_mol
                fixed += dummy
                if phase == 'g': fixed_V = dummy
                elif phase == 'l': fixed_L = dummy
            # Departure of each phase from the ideal gas energy of the 
            # chemicals in equilibrium (per mol of feed); Eqs. (7)-(10) in [2]_
            l = z - v
            nV = v.sum()
            nL = l.sum()
            if ideal_mixture:
                # The liquid departs by the energy of vaporization
                departure_V = 0.
                departure_L = (l * ([i('l', T, P) for i in models] - ideal)).sum()
                if entropy: 
                    # Both phases depart by the ideal entropy of mixing
                    # (including with chemicals that do not partition)
                    if nV > 0.: 
                        total = nV + fixed_nV
                        departure_V -= R * (xlogy(v, v / total).sum() + xlogy(fixed_nV, fixed_nV / total))
                    if nL > 0.:
                        total = nL + fixed_nL
                        departure_L -= R * (xlogy(l, l / total).sum() + xlogy(fixed_nL, fixed_nL / total))
            else:
                set_flows(vapor_mol, liquid_mol, index, np.minimum(v * F_mol, mol), mol)
                departure_V = energy('g', vapor_mol, T, P) / F_mol - fixed_V - (v * ideal).sum()
                departure_L = energy('l', liquid_mol, T, P) / F_mol - fixed_L - (l * ideal).sum()
            # The simple model of the liquid departure may be in excess 
            # of the pure liquids
            if Ei is not None: departure_L -= (l * Ei).sum()
            # The mass balance reduces the ideal gas energy of both 
            # phases to the ideal gas energy of the feed; Eq. (28) in [5]_
            return np.array([
                fixed + (z * ideal).sum() - value, 
                departure_V / nV if nV > 1e-12 else 0., # Per mol of vapor
                departure_L / nL if nL > 1e-12 else 0., # Per mol of liquid
            ])
        
        return ideal_gas_and_departures
    
    def _solve_io(self, initialize, inner_loop, fit, energy_balance=None,
                  gas_conversion=None, liquid_conversion=None):
        """
        Solve the outer loop of the inside-out algorithm and return whether 
        it converged. If converged, the `_T`, `_P`, `_V`, `_K`, and `_v` 
        attributes are updated. With reactions, the change in the feed is 
        an outer loop variable (like the parameters of the simple models) and 
        the `_dmol_vle`, `_dF_mol`, and `_z_reacted` attributes are also updated.
        
        Parameters
        ----------
        initialize : function()
            Should return the initial parameters of the simple models.
        inner_loop : function(parameters, z)
            Should solve the flash with the simple models and return 
            T, P, V, and the log of K.
        fit : function(T, P, V, x, y, v)
            Should return the parameters of the simple models given by 
            the rigorous models.
        energy_balance : function(T, P, V, v), optional
            Should return the relative error in the energy balance given 
            by the rigorous models.
        
        """
        z = self._z.copy()
        z_light = self._z_light
        z_heavy = self._z_heavy
        lnK_max = io.lnK_max
        reactions = gas_conversion or liquid_conversion
        dz = None
        tol = self.inside_out_tol
        maxiter = self.maxiter
        best_error = np.inf
        best = None
        iterations = stalled = 0
        def iteration(parameters):
            nonlocal best, best_error, iterations, stalled
            iterations += 1
            if reactions:
                # The assumed change in the feed (per mol of feed) gives the 
                # composition after reactions, with which the flash is solved
                dz = parameters[N:]
                z[:] = np.maximum(feed + dz, 1e-64) / (1. + dz.sum())
                T, P, V, lnK = inner_loop(parameters[:N], z)
            else:
                dz = None
                T, P, V, lnK = inner_loop(parameters, z)
            # Chemicals with partition coefficients above 1e64 remain as vapor
            # and those below 1e-64 remain as liquid (they do not partition)
            light = lnK > lnK_max
            heavy = lnK < -lnK_max
            K = np.exp(np.minimum(np.maximum(lnK, -lnK_max), lnK_max))
            x = z / (1. - V + V * K) # Mass balance (liquid per mol of liquid)
            v = V * K * x # Vapor per mol of feed
            v[light] = z[light]
            v[heavy] = 0.
            new_parameters = fit(T, P, V, *xy(x, K), v)
            if reactions:
                # The reaction models are only evaluated in the outer loop: 
                # change in the feed given the vapor and the liquid
                dz = np.zeros(z.size)
                if gas_conversion: dz += gas_conversion(v, T, P, 'g', self._F_mol)
                if liquid_conversion: dz += liquid_conversion(z - v, T, P, 'l', self._F_mol)
                new_parameters = np.concatenate([new_parameters, dz])
            # Converges when calculated parameters match assumed parameters; Eq. (34) in [5]_
            error = np.abs(new_parameters - parameters).max()
            if error < best_error:
                best_error = error
                best = (T, P, V, K, v, z.copy(), dz)
                stalled = 0
            else:
                stalled += 1
            # Terminates early if the parameters stop converging
            return new_parameters, error > tol and iterations < maxiter and stalled < 5
        
        parameters = initialize()
        if reactions:
            N = parameters.size # Number of parameters of the simple models
            feed = z.copy() # Composition before reactions
            parameters = np.concatenate([parameters, np.zeros(z.size)])
        # Anderson acceleration as recommended in [5]_
        flx.conditional_anderson(iteration, parameters, memory=3)
        # With early termination, the sequential substitution method is the fallback
        if not best_error < self.inside_out_fallback_tol: return False
        T, P, V, K, v, z_reacted, dz = best
        if reactions: z = z_reacted
        # Phases with the same composition are not in vapor-liquid equilibrium;
        # this is the trivial solution of equations of state (both phases have
        # the same fugacity coefficients), which is satisfied at any temperature
        if np.abs(K - 1.).max() < 1e-6: return False
        # Equations of state may also have roots outside the domain of 
        # vapor-liquid equilibrium (e.g., above all critical temperatures)
        dew_point = self._dew_point
        if not dew_point.Tmin <= T <= dew_point.Tmax: return False
        # True error in vapor-liquid equilibrium by the rigorous models 
        # (as with bubble points)
        x = z / (1. - V + V * K) # Liquid composition
        y = K * x # Vapor composition
        residual = (
            # Fugacity balances (vapor composition by the rigorous 
            # partition coefficients minus vapor composition)
            np.abs(np.exp(self._lnK(*xy(x.copy(), K), T, P)) * x - y).sum()
            # Mass balance (sum of vapor minus liquid compositions)
            + abs((y - x).sum() 
                  + (z_light / V if z_light else 0.)  # Chemicals that remain as vapor
                  - (z_heavy / (1. - V) if z_heavy else 0.)) # Chemicals that remain as liquid
        )
        if energy_balance is not None: residual += energy_balance(T, P, V, v)
        if residual > self.inside_out_residual_tol: return False
        self._T = T
        self._P = P
        self._V = V
        self._K = K
        if reactions:
            self._z_reacted = z
            self._dmol_vle = dmol_vle = dz * self._F_mol
            self._dF_mol = dF_mol = dmol_vle.sum()
            self._v = np.minimum(v * (self._F_mol + dF_mol), self._mol_vle + dmol_vle)
        else:
            self._v = np.minimum(v * self._F_mol, self._mol_vle) # Prevents negative liquid flow rates due to round-off error
        self._z_last = self._z
        return True
    
    def _set_TP_io(self, T, P, gas_conversion=None, liquid_conversion=None):
        """
        Solve vapor-liquid equilibrium at the specified temperature and 
        pressure by the inside-out algorithm. Return whether it converged.
        
        """
        z = self._z
        z_light = self._z_light
        z_heavy = self._z_heavy
        V = min(max(self._V, z_light), 1. - z_heavy)
        lnK_max = io.lnK_max
        
        # The reference partition coefficient is 1, so the outer loop 
        # variables are the log partition coefficients; Algorithm 4 in [5]_
        def initialize():
            K = self._K
            K[K < 1e-64] = 1e-64
            return self._lnK(*xy(z / (1. - V + V * K), K), T, P)
        
        if z.size == 2 and not (z_light or z_heavy):
            def inner_loop(lnK, z):
                K = np.exp(np.minimum(np.maximum(lnK, -lnK_max), lnK_max))
                V = binary.compute_phase_fraction_2N(z, K)
                return T, P, V, lnK
        else:
            def inner_loop(lnK, z):
                K = np.exp(np.minimum(np.maximum(lnK, -lnK_max), lnK_max))
                V = binary.solve_phase_fraction_Rashford_Rice(z, K, self._V, z_light, z_heavy)
                return T, P, V, lnK
        
        def fit(T, P, V, x, y, v):
            return self._lnK(x, y, T, P)
        
        return self._solve_io(initialize, inner_loop, fit, None, gas_conversion, liquid_conversion)
    
    def _set_PV_io(self, P, V, T_bubble, T_dew, gas_conversion=None, liquid_conversion=None):
        """
        Solve vapor-liquid equilibrium at the specified pressure and vapor
        fraction by the inside-out algorithm, given the bubble and dew point
        temperatures. Return whether it converged.
        
        """
        z = self._z
        z_light = self._z_light
        z_heavy = self._z_heavy
        Vt = z_light + V * (1. - z_light - z_heavy) # With respect to all chemicals
        Ti = Tref = T_bubble + V * (T_dew - T_bubble) # Reference temperature of the simple models
        B = dlnK = None
        
        def initialize():
            nonlocal B, dlnK
            K = self._K
            K[K < 1e-64] = 1e-64
            x, y = xy(z / (1. - Vt + Vt * K), K)
            # The sensitivity of partition coefficients to temperature is only 
            # fitted once at a second temperature level; Eq. (19) in [5]_
            lnK = self._lnK(x, y, Ti, P)
            dlnK = self._lnK(x, y, Ti + 1., P) - lnK
            u, A, w = io.fit_Kb_model(lnK, dlnK, y, Vt)
            B = (w * dlnK).sum() / (1. / (Ti + 1.) - 1. / Ti)
            return np.array([*u, A])
        
        def inner_loop(parameters, z):
            nonlocal Ti
            u = parameters[:-1]
            A = parameters[-1]
            # The Rachford-Rice equation is solved for log temperature
            logT = fsolve(
                io.vapor_fraction_residual, np.log(Ti), 
                (True, Ti, P, Vt, z, z_light, z_heavy, u, A, B, 0., Tref, P), 
                io.vapor_fraction_jacobian,
                full_output=True, xtol=1e-10,
            )[0]
            Ti = np.exp(logT[0])
            return Ti, P, Vt, u + A + B * (1. / Ti - 1. / Tref)
        
        def fit(T, P, V, x, y, v):
            return self._Kb_model_parameters(x, y, T, P, V, dlnK, B, 0., Tref, P)
        
        return self._solve_io(initialize, inner_loop, fit, None, gas_conversion, liquid_conversion)
    
    def _set_PS_io(self, P, S, T_bubble, T_dew):
        return self._set_PX_io(P, T_bubble, T_dew, S=S)
    
    def _set_PH_io(self, P, H, T_bubble, T_dew):
        return self._set_PX_io(P, T_bubble, T_dew, H=H)
    
    def _set_PX_io(self, P, T_bubble, T_dew, **specification):
        """
        Solve vapor-liquid equilibrium at the specified pressure and either 
        enthalpy ('H') or entropy ('S') by the inside-out algorithm (type I) 
        given the bubble and dew point temperatures. Return whether 
        it converged.
        
        """
        z = self._z
        z_light = self._z_light
        z_heavy = self._z_heavy
        Vmin = z_light
        Vmax = 1. - z_heavy
        dV = 1e-2 * (Vmax - Vmin) # Both phases must be present to fit departures
        V = min(max(self._V, Vmin + dV), Vmax - dV)
        T = Tref = T_bubble + V * (T_dew - T_bubble) # Initial guess and reference temperature of the simple models
        ideal_gas_and_departures = self._ideal_gas_and_departures(**specification)
        B = dlnK = a = b = Tk = D = Ei = F = scale = None
        
        def initialize():
            nonlocal T, B, dlnK, a, b, Tk, D, Ei, F, scale
            K = self._K
            K[K < 1e-64] = 1e-64
            x, y = xy(z / (1. - V + V * K), K)
            # The sensitivity of partition coefficients to temperature is 
            # only fitted once at a second temperature level; Eq. (19) in [5]_
            lnK = self._lnK(x, y, T, P)
            dlnK = self._lnK(x, y, T + 1., P) - lnK
            u, A, w = io.fit_Kb_model(lnK, dlnK, y, V)
            B = (w * dlnK).sum() / (1. / (T + 1.) - 1. / T)
            # The initial temperature is made consistent with the initial 
            # vapor fraction (as in the initialization by a flash with 
            # approximate partition coefficients in [3]_ and [5]_)
            logT = fsolve(
                io.vapor_fraction_residual, np.log(T), 
                (True, T, P, V, z, z_light, z_heavy, u, A, B, 0., Tref, P), 
                io.vapor_fraction_jacobian,
                full_output=True, xtol=1e-10,
            )[0]
            T = np.exp(logT[0])
            K = np.exp(u + A + B * (1. / T - 1. / Tref))
            v = V * K * z / (1. - V + V * K)
            # The liquid departure is linear in composition; the departure
            # of each pure liquid is only evaluated once
            Ei = self._liquid_departure_of_chemicals(T, P, *specification)
            # The sensitivities of energies to temperature are only fitted 
            # once at a second temperature level; Eqs. (31) and (32) in [5]_
            a, departure_V, departure_L = values = ideal_gas_and_departures(T, P, V, v, Ei)
            b, D, F = ideal_gas_and_departures(T + 1., P, V, v, Ei) - values
            Tk = T
            l = z - v
            scale = abs(departure_V - departure_L - (l * Ei).sum() / l.sum()) # Energy of vaporization
            return np.array([
                *u, A, 
                (departure_V - D * (T - Tref)) / scale, 
                (departure_L - F * (T - Tref)) / scale,
            ])
        
        def inner_loop(parameters, z):
            nonlocal T
            u = parameters[:-3]
            A = parameters[-3]
            C = parameters[-2] * scale
            E = parameters[-1] * scale
            # The energy balance is solved for the variable of Boston and 
            # Britt, which gives the vapor fraction and temperature
            V, T, _, lnKb = solve_energy_balance(
                True, T, P, z, z_light, z_heavy, u, A, B, 0., Tref, P,
                a, b, 0., Tk, P, C, D, 0., E, Ei, F, 0.,
            )
            return T, P, V, u + lnKb
        
        def fit(T, P, V, x, y, v):
            nonlocal a, Tk
            a, departure_V, departure_L = ideal_gas_and_departures(T, P, V, v, Ei)
            Tk = T
            return np.array([
                *self._Kb_model_parameters(x, y, T, P, V, dlnK, B, 0., Tref, P),
                (departure_V - D * (T - Tref)) / scale, 
                (departure_L - F * (T - Tref)) / scale,
            ])
        
        def energy_balance(T, P, V, v):
            # Error in the energy balance relative to the energy of vaporization
            ideal, departure_V, departure_L = ideal_gas_and_departures(T, P, V, v)
            return abs(ideal + (V - z_light) * departure_V + (1. - z_heavy - V) * departure_L) / scale
        
        return self._solve_io(initialize, inner_loop, fit, energy_balance)
    
    def _set_TS_io(self, T, S, P_dew, P_bubble):
        return self._set_TX_io(T, P_dew, P_bubble, S=S)
    
    def _set_TH_io(self, T, H, P_dew, P_bubble):
        return self._set_TX_io(T, P_dew, P_bubble, H=H)
    
    def _set_TX_io(self, T, P_dew, P_bubble, **specification):
        """
        Solve vapor-liquid equilibrium at the specified temperature and either 
        enthalpy ('H') or entropy ('S') by the inside-out algorithm (type II) 
        given the dew and bubble point pressures. Return whether 
        it converged.
        
        """
        z = self._z
        z_light = self._z_light
        z_heavy = self._z_heavy
        Vmin = z_light
        Vmax = 1. - z_heavy
        dV = 1e-2 * (Vmax - Vmin) # Both phases must be present to fit departures
        V = min(max(self._V, Vmin + dV), Vmax - dV)
        P = Pref = P_bubble * (P_dew / P_bubble) ** V # Initial guess and reference pressure of the simple models
        dlnP = 1e-3 # Change in log pressure at the second pressure level
        ideal_gas_and_departures = self._ideal_gas_and_departures(**specification)
        Bp = dlnK = a = g = Pk = Dp = Ei = Fp = scale = None
        
        def initialize():
            nonlocal P, Bp, dlnK, a, g, Pk, Dp, Ei, Fp, scale
            K = self._K
            K[K < 1e-64] = 1e-64
            x, y = xy(z / (1. - V + V * K), K)
            # The sensitivity of partition coefficients to pressure is 
            # only fitted once at a second pressure level
            lnK = self._lnK(x, y, T, P)
            dlnK = self._lnK(x, y, T, P * np.exp(dlnP)) - lnK
            u, A, w = io.fit_Kb_model(lnK, dlnK, y, V)
            Bp = (w * dlnK).sum() / dlnP
            # The initial pressure is made consistent with the initial 
            # vapor fraction (as in the initialization by a flash with 
            # approximate partition coefficients in [3]_ and [5]_)
            logP = fsolve(
                io.vapor_fraction_residual, np.log(P), 
                (False, T, P, V, z, z_light, z_heavy, u, A, 0., Bp, T, Pref), 
                io.vapor_fraction_jacobian,
                full_output=True, xtol=1e-10,
            )[0]
            P = np.exp(logP[0])
            K = np.exp(u + A + Bp * np.log(P / Pref))
            v = V * K * z / (1. - V + V * K)
            # The liquid departure is linear in composition; the departure
            # of each pure liquid is only evaluated once
            Ei = self._liquid_departure_of_chemicals(T, P, *specification)
            # The sensitivities of energies to pressure are only fitted 
            # once at a second pressure level
            a, departure_V, departure_L = values = ideal_gas_and_departures(T, P, V, v, Ei)
            g, Dp, Fp = (ideal_gas_and_departures(T, P * np.exp(dlnP), V, v, Ei) - values) / dlnP
            Pk = P
            l = z - v
            scale = abs(departure_V - departure_L - (l * Ei).sum() / l.sum()) # Energy of vaporization
            return np.array([
                *u, A, 
                (departure_V - Dp * np.log(P / Pref)) / scale, 
                (departure_L - Fp * np.log(P / Pref)) / scale,
            ])
        
        def inner_loop(parameters, z):
            nonlocal P
            u = parameters[:-3]
            A = parameters[-3]
            C = parameters[-2] * scale
            E = parameters[-1] * scale
            # The energy balance is solved for the variable of Boston and 
            # Britt, which gives the vapor fraction and pressure
            V, _, P, lnKb = solve_energy_balance(
                False, T, P, z, z_light, z_heavy, u, A, 0., Bp, T, Pref,
                a, 0., g, T, Pk, C, 0., Dp, E, Ei, 0., Fp,
            )
            return T, P, V, u + lnKb
        
        def fit(T, P, V, x, y, v):
            nonlocal a, Pk
            a, departure_V, departure_L = ideal_gas_and_departures(T, P, V, v, Ei)
            Pk = P
            logP = np.log(P / Pref)
            return np.array([
                *self._Kb_model_parameters(x, y, T, P, V, dlnK, 0., Bp, T, Pref),
                (departure_V - Dp * logP) / scale, 
                (departure_L - Fp * logP) / scale,
            ])
        
        def energy_balance(T, P, V, v):
            # Error in the energy balance relative to the energy of vaporization
            ideal, departure_V, departure_L = ideal_gas_and_departures(T, P, V, v)
            return abs(ideal + (V - z_light) * departure_V + (1. - z_heavy - V) * departure_L) / scale
        
        return self._solve_io(initialize, inner_loop, fit, energy_balance)
    
    def _setup(self, gas_conversion=None, liquid_conversion=None, T=None, P=None):
        imol = self._imol
        self._phase_data = tuple(imol)
        self._liquid_mol = liquid_mol = imol['l']
        self._vapor_mol = vapor_mol = imol['g']
        mol = liquid_mol + vapor_mol
        nonzero = set(mol.nonzero_keys())
        if gas_conversion:
            nonzero.update(
                gas_conversion.reaction.reaction_indices()
            )
        if liquid_conversion:
            nonzero.update(
                liquid_conversion.reaction.reaction_indices()
            )
        chemicals = self.chemicals
        index = chemicals.get_vle_indices(nonzero)
        LNK_index = chemicals._light_indices
        HNK_index = chemicals._heavy_indices
        heavy_solutes = chemicals._heavy_solutes
        if not issubclass(self._thermo.Gamma, ac.EOSActivityCoefficients):
            new_light_chems = []
            if T is not None:
                for i in index:
                    chemical = chemicals.tuple[i]
                    Tc = chemical.Tc
                    if Tc is not None and T >= Tc: # Supercritical (consistent with single component VLE)
                        nonzero.discard(i) # Exclude from VLE
                        new_light_chems.append(i)
                if new_light_chems:
                    if LNK_index:
                        LNK_index = [*LNK_index, *new_light_chems]
                    else:
                        LNK_index = new_light_chems
            if P is not None:
                new_heavy_chems = []
                for i in index:
                    if i in new_light_chems:
                        continue
                    chemical = chemicals.tuple[i]
                    Pc = chemical.Pc
                    if Pc is not None and P > Pc:
                        nonzero.discard(i) # Exclude from VLE
                        new_heavy_chems.append(i)
                if new_heavy_chems:
                    # Newly-excluded chemicals are not literal solutes;
                    # treat each as contributing 1 solute-equivalent.
                    heavy_solutes = np.concatenate(
                        [heavy_solutes, np.ones(len(new_heavy_chems))]
                    )
                    if HNK_index:
                        HNK_index = [*HNK_index, *new_heavy_chems]
                    else:
                        HNK_index = new_heavy_chems
        
        if self._nonzero == nonzero:
            index = self._index
            eq_chems = chemicals.tuple
            eq_chems = [eq_chems[i] for i in index]
            reset = False
        else:
            index = chemicals.get_vle_indices(nonzero)
            # Set up indices for both equilibrium and non-equilibrium species
            eq_chems = chemicals.tuple
            eq_chems = [eq_chems[i] for i in index]
            reset = True     
            self._nonzero = nonzero
            self._index = index
        
        self._vle_chemicals = eq_chems
        if gas_conversion and [i.ID for i in eq_chems] != [i.ID for i in gas_conversion.reaction.chemicals]:
            gas_conversion.set_chemicals(eq_chems)
        if liquid_conversion and [i.ID for i in eq_chems] != [i.ID for i in liquid_conversion.reaction.chemicals]:
            liquid_conversion.set_chemicals(eq_chems)
        
        # Get overall composition
        self._F_mass = (chemicals.MW * mol).sum()
        self._mol_vle = mol_vle = mol[index]

        # Set light and heavy keys
        vapor_mol[HNK_index] = 0
        vapor_mol[LNK_index] = light_mol = mol[LNK_index]
        liquid_mol[LNK_index] = 0
        liquid_mol[HNK_index] = heavy_mol = mol[HNK_index]
        self._F_mol_light = F_mol_light = light_mol.sum()
        self._F_mol_heavy = F_mol_heavy = (heavy_mol * heavy_solutes).sum()
        self._F_mol_vle = F_mol_vle = mol_vle.sum()
        if F_mol_vle == 0: F_mol_vle = 1e-16
        self._F_mol = F_mol = F_mol_vle + F_mol_light + F_mol_heavy
        self._z = mol_vle / F_mol
        self._z_light = z_light = F_mol_light / F_mol
        self._z_heavy = z_heavy = F_mol_heavy / F_mol
        self._z_norm = mol_vle / F_mol_vle
        N = len(index)
        if N:
            N += z_light > 0.
            N += z_heavy > 0.
        self._N = N
        if reset:
            if N == 0:
                self._phi_g = self._phi_l = self._gamma = self._pcf = self._dew_point = self._bubble_point = None
            elif N == 1:
                self._chemical, = eq_chems
            else:
                # Set equilibrium objects
                thermo = self._thermo
                self._bubble_point = bp = BubblePoint(eq_chems, thermo)
                self._dew_point = DewPoint(eq_chems, thermo)
                self._pcf = bp.pcf
                self._gamma = bp.gamma
                self._phi_g = bp.phi_g
                self._phi_l = bp.phi_l


class VLECache(Cache): load = VLE
del Cache, Equilibrium
