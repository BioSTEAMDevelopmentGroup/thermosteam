# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020, Yoel Cortes-Pena <yoelcortes@gmail.com>
# 
# This module extends the t_dependent_property module from the thermo library:
# https://github.com/CalebBell/thermo
# Copyright (C) 2020 Caleb Bell <Caleb.Andrew.Bell@gmail.com>
#
# This module is under a dual license:
# 1. The UIUC open-source license. See 
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
# 
# 2. The MIT open-source license. See
# https://github.com/CalebBell/chemicals/blob/master/LICENSE.txt for details.
from thermo import TDependentProperty, VolumeSolid
from warnings import warn
from numpy.polynomial import chebyshev
import numpy as np
TDependentProperty.RAISE_PROPERTY_CALCULATION_ERROR = True

# Remove cache from call
TDependentProperty.__call__ = TDependentProperty.T_dependent_property

### Backwards compatibility with past thermosteam versions

# Allow for decorators
def add_model(self, f=None, *args, top_priority=True, **kwargs):
    if f is None:
        return lambda f: self.add_method(f, *args, **kwargs)
    else:
        self.add_method(f, *args, **kwargs)

TDependentProperty.add_model = add_model

# Missing method 
def has_method(self):
    return bool(self._method)

TDependentProperty.__bool__ = has_method

# Consistency with other volume phases
def __call__(self, T, P=None):
    return self.T_dependent_property(T)

VolumeSolid.__call__ = __call__

# Shallow copy
def copy(self):
    cls = type(self)
    copy = cls.__new__(cls)
    copy.__dict__.update(self.__dict__)
    return copy

TDependentProperty.copy = copy

# Handling methods

def _set_method(self, method, stacklevel):
    if method is not None:
        old_method = method
        if method not in self.all_methods and method != 'POLY_FIT':
            old_method = method
            method, *_ = method.split('(')
            method = method.upper().replace(' ', '_').replace('_AND_', '_').strip('_').replace('SOLID', 'S').replace('SATURATION', 'SAT')
        if method not in self.all_methods and method != 'POLY_FIT':
            raise ValueError("Method '%s' is not available for this chemical; "
                             "available methods are %s" %(method, self.all_methods))
        if old_method != method:
            warn("Method '%s' does not exist, but was assummed to indicate '%s'" %(old_method, method),
                 category=RuntimeWarning, stacklevel=stacklevel)
    self._method = method

@TDependentProperty.method.setter
def method(self, method):
    self._set_method(method, 2)

def set_model_priority(self, model, priority=0):
    if priority == 0:
        warn("'set_model_priority' is deprecated; set the 'method' "
             "attribute to change model", DeprecationWarning)
        self._set_method(model, 3)
    else:
        raise RuntimeError(
            "'set_model_priority' is deprecated; cannot set model "
            "priority as models are not cycled anymore")
        
def move_up_model_priority(self, model, priority=0):
    if priority == 0:
        warn("'move_up_model_priority' is deprecated; set the 'method' "
             "attribute to change model", DeprecationWarning)
        self._set_method(model, 3)
    else:
        raise RuntimeError(
            "'move_up_model_priority' is deprecated; cannot set model "
            "priority as models are not cycled anymore")

TDependentProperty._set_method = _set_method
TDependentProperty.method = method
TDependentProperty.set_model_priority = set_model_priority
TDependentProperty.move_up_model_priority = move_up_model_priority
# Numerically stable integral over temperature of stable polynomials

# The analytical integral of f(T) / T for a polynomial (the `int_T_coeffs` 
# and `int_T_log_coeff` of the thermo library) is the difference between 
# terms that are many orders of magnitude larger than the integral itself 
# (e.g., 1e13 J/mol/K for the liquid heat capacity of dodecane), which 
# results in round-off errors of up to 1e-2 J/mol/K in entropies. Instead, 
# f(T) / T is interpolated by a Chebyshev series over the valid temperature 
# range of the polynomial and integrated term by term. The series converges 
# geometrically because 1 / T is analytic over this range, and all of its 
# coefficients are in the order of magnitude of f(T) / T.

def stable_integral_over_T_coefficients(f, Tmin, Tmax, N):
    """
    Return the coefficients of the Chebyshev series for the integral of 
    f(T) / T, where f is a polynomial of degree N - 1 that is valid from 
    Tmin to Tmax.
    
    """
    offset = 0.5 * (Tmax + Tmin)
    scale = 0.5 * (Tmax - Tmin)
    # The coefficients of the series for 1 / T decrease by this ratio
    ratio = offset / scale
    ratio += np.sqrt(ratio * ratio - 1.)
    degree = N + min(int(np.ceil(40. / np.log(ratio))), 200)
    coefficients = chebyshev.chebinterpolate(
        lambda x: np.array([f(i) / i for i in offset + scale * x]), degree
    )
    return scale * chebyshev.chebint(coefficients), offset, scale

def calculate_integral_over_T(self, T1, T2, method):
    if method in self.correlations:
        call, kwargs, model, extra = self.correlations[method]
        if model == 'stable_polynomial':
            try:
                coefficients, orders, offset, scale = extra['stable_int_T']
            except KeyError:
                Tmin, Tmax = self.T_limits[method]
                coefficients, offset, scale = stable_integral_over_T_coefficients(
                    lambda T: self.calculate(T, method), Tmin, Tmax, len(kwargs['coeffs'])
                )
                orders = np.arange(coefficients.size, dtype=float)
                extra['stable_int_T'] = (coefficients, orders, offset, scale)
            x1 = (T1 - offset) / scale
            x2 = (T2 - offset) / scale
            if -1. <= x1 <= 1. and -1. <= x2 <= 1.:
                # Chebyshev polynomials are evaluated as cos(n * arccos(x))
                return (
                    (np.cos(orders * np.arccos(x2)) - np.cos(orders * np.arccos(x1))) * coefficients
                ).sum()
    return thermo_calculate_integral_over_T(self, T1, T2, method)

thermo_calculate_integral_over_T = TDependentProperty.calculate_integral_over_T
TDependentProperty.calculate_integral_over_T = calculate_integral_over_T
