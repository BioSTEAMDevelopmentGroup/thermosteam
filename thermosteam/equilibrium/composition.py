# -*- coding: utf-8 -*-
# BioSTEAM: The Biorefinery Simulation and Techno-Economic Analysis Modules
# Copyright (C) 2020-2023, Yoel Cortes-Pena <yoelcortes@gmail.com>
#
# This module is under the UIUC open-source license. See
# github.com/BioSTEAMDevelopmentGroup/biosteam/blob/master/LICENSE.txt
# for license details.
"""
"""
import numpy as np
import flexsolve as flx
from scipy.optimize import fsolve
from .. import functional as fn

__all__ = ('solve_equilibrium_composition',)

#: Maximum iterations of successive substitution.
maxiter = 50

#: Maximum sum of absolute residuals of the composition.
residual_tol = 1e-3

# %% Solvers

def g_iter(g, x_g, T, P, f_g, g_args): # g(x = x_g / g)
    try:
        x = x_g / g
    except FloatingPointError:
        g[g < 1e-32] = 1e-32
        x = x_g / g
    # Add back trace amounts for activity coefficients at infinite dilution
    mask = x < 1e-32
    x[mask] = 1e-32
    x = fn.normalize(x)
    return f_g(x, T, *g_args, P=P)

def x_error(logx, x_g, T, P, f_g, g_args): # y - K * x, divided by K / g
    logx = np.minimum(logx, 10)
    x = np.exp(logx)
    return x_residual(x, x_g, T, P, f_g, g_args)

def x_residual(x, x_g, T, P, f_g, g_args): # Change in x after one iteration
    x_norm = x.copy()
    x_norm[x_norm < 1e-32] = 1e-32
    x_norm /= x_norm.sum()
    return x_g - x * f_g(x_norm, T, *g_args, P=P)

def solve_equilibrium_composition(x_guess, x_g, T, P, g, g_args): # x = x_g / g(x)
    """
    Return the composition, x, that satisfies x = x_g / g(x, T, *g_args, P=P),
    where g are composition dependent coefficients (e.g., activity or
    fugacity coefficients). The returned composition is not normalized.

    Parameters
    ----------
    x_guess : ndarray
        Guess composition.
    x_g : ndarray
        Product of the composition and the coefficients.
    T : float
        Temperature [K].
    P : float
        Pressure [Pa].
    g : Callable(x, T, *g_args, P=P)
        Coefficients as a function of composition.
    g_args : tuple
        Additional arguments to `g`.

    """
    # Multiple starting points may be needed to find the true solution
    args = (x_g, T, P, g, g_args)
    N = x_guess.size
    x = x_guess.copy()
    x[x < 1e-32] = 1e-32
    x = fn.normalize(x)
    x_inv = (1. - x)
    x_inv /= x_inv.sum()
    guesses = (x,  x_inv, *(1e-3 + (1. - 1e-3 * N) * np.eye(N)))
    best_residual = np.inf
    for guess in guesses:
        x = guess
        # Successive substitution (accelerated)
        g_values = flx.wegstein(
            g_iter, g(x, T, *g_args, P=P), 1e-12, args=args, checkiter=False,
            checkconvergence=False, convergenceiter=3, maxiter=maxiter
        )
        try: x = x_g / g_values
        except: x = x_g / g_iter(g_values, *args)
        residual = np.abs(x_residual(x, *args)).sum()
        if residual > residual_tol:
            # Simultaneous correction in log(x)
            logx = np.log(np.maximum(guess, 1e-32))
            # Convergence is checked with the residual below; full output avoids warnings
            x = np.exp(fsolve(x_error, logx, args=args, full_output=True)[0])
            residual = np.abs(x_residual(x, *args)).sum()
        if residual <= residual_tol: return x
        if residual < best_residual:
            best_residual = residual
            best_x = x
    return best_x
