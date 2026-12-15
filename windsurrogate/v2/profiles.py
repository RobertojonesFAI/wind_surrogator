"""Background atmospheric profiles, stability metrics, and exact hydrostatic p_rgh(z).

Supports:
  - constant-N atmospheres (inviscid/uniform U or capped ABL log profile),
  - two-layer / low-level inversion profiles (Durran 1986 hydraulic jump & foehn),
  - arbitrary tabulated soundings (ready for ERA5 pressure-level profiles in Phase F2).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class AtmosphericProfile:
    """1D background state (U(z), theta(z), turbulence) as a function of elevation z (m)."""

    name: str
    u_fn: Callable[[np.ndarray], np.ndarray]
    v_fn: Callable[[np.ndarray], np.ndarray]
    theta_fn: Callable[[np.ndarray], np.ndarray]
    k_fn: Callable[[np.ndarray], np.ndarray]
    eps_fn: Callable[[np.ndarray], np.ndarray]
    omega_fn: Callable[[np.ndarray], np.ndarray]
    U_ref: float
    T_ref: float = 300.0
    beta: float = 1.0 / 300.0
    g: float = 9.81
    z0: float | None = None

    def U_vec(self, z) -> np.ndarray:
        """Return velocity vectors (..., 3) with w = 0."""
        za = np.asarray(z, dtype=np.float64)
        u = np.asarray(self.u_fn(za), dtype=np.float64)
        v = np.asarray(self.v_fn(za), dtype=np.float64)
        w = np.zeros_like(u)
        return np.stack([u, v, w], axis=-1)

    def speed(self, z) -> np.ndarray:
        uv = self.U_vec(z)
        return np.hypot(uv[..., 0], uv[..., 1])

    def theta(self, z) -> np.ndarray:
        """Background potential temperature theta_bg(z) [K]."""
        return np.asarray(self.theta_fn(np.asarray(z, dtype=np.float64)), dtype=np.float64)

    def k(self, z) -> np.ndarray:
        return np.asarray(self.k_fn(np.asarray(z, dtype=np.float64)), dtype=np.float64)

    def epsilon(self, z) -> np.ndarray:
        return np.asarray(self.eps_fn(np.asarray(z, dtype=np.float64)), dtype=np.float64)

    def omega(self, z) -> np.ndarray:
        return np.asarray(self.omega_fn(np.asarray(z, dtype=np.float64)), dtype=np.float64)

    def rhok(self, z) -> np.ndarray:
        """OpenFOAM Boussinesq kinematic density ratio rhok = 1 - beta * (T - T_ref)."""
        return 1.0 - self.beta * (self.theta(z) - self.T_ref)

    def n_squared(self, z, dz: float = 1.0) -> np.ndarray:
        """Brunt-Vaisala frequency squared N^2 = g * beta * d(theta)/dz [s^-2]."""
        za = np.asarray(z, dtype=np.float64)
        z_lo = np.maximum(za - dz, 0.0)
        z_hi = za + dz
        dth_dz = (self.theta(z_hi) - self.theta(z_lo)) / np.maximum(z_hi - z_lo, 1e-9)
        return self.g * self.beta * dth_dz

    def brunt_vaisala(self, z, dz: float = 1.0) -> np.ndarray:
        """Brunt-Vaisala frequency N(z) = sqrt(max(N^2, 0)) [s^-1]."""
        return np.sqrt(np.maximum(self.n_squared(z, dz=dz), 0.0))

    def froude_number(self, h_barrier: float, z_max: float | None = None) -> float:
        """Bulk Froude number Fr = U_bulk / (N_bulk * h_barrier) over [0, z_max]."""
        if h_barrier <= 0:
            return float("inf")
        z_top = float(z_max if z_max is not None else max(h_barrier, 100.0))
        zg = np.linspace(0.0, z_top, 401)
        u_bulk = float(np.trapezoid(self.speed(zg), zg) / z_top)
        dth = float(self.theta(z_top) - self.theta(0.0))
        n2_bulk = self.g * self.beta * dth / z_top
        if n2_bulk <= 1e-12:
            return float("inf")
        return u_bulk / (math.sqrt(n2_bulk) * h_barrier)

    def p_rgh_bg(self, z) -> np.ndarray:
        """Exact hydrostatic modified pressure p_rgh = p - rhok * (g . x) [m^2/s^2].

        In hydrostatic balance (dp/dz = -rhok * g, hRef = 0):
            dp_rgh/dz = -g * beta * z * d(theta)/dz
        Integrating by parts gives the exact identity for any theta(z):
            p_rgh_bg(z) = g * beta * [ integral_0^z (theta(z') - T_ref) dz'
                                       - z * (theta(z) - T_ref) ]
        For constant N (theta = T_ref + Gamma * z), this equals -0.5 * N^2 * z^2.
        """
        za = np.asarray(z, dtype=np.float64)
        z_hi = float(max(np.max(za), 1.0))
        z_lo = float(min(np.min(za), 0.0))
        # Use a fine uniform quadrature grid (<= 1 m spacing up to 25 km, capped at 50k pts).
        n_pts = int(np.clip(math.ceil((z_hi - z_lo) / 1.0) + 1, 2001, 50001))
        zg = np.linspace(z_lo, z_hi, n_pts)
        dth_g = self.theta(zg) - self.T_ref
        # Cumulative integral from z_lo; shift so integral(0) == 0.
        dz = np.diff(zg)
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (dth_g[:-1] + dth_g[1:]) * dz)])
        if z_lo < 0.0:
            cum -= float(np.interp(0.0, zg, cum))
        integ = np.interp(za, zg, cum)
        dth = self.theta(za) - self.T_ref
        return self.g * self.beta * (integ - za * dth)


def _abl_wind_and_turb(
    U_aloft: float,
    z0: float | None,
    z_bl: float,
    kappa: float,
    Cmu: float,
    Lmax: float,
    k_bg: float = 1.0e-4,
):
    """Build smooth wind & Blackadar-capped ABL turbulence profiles (or laminar floors)."""
    if z0 is None:
        # Tier-1 inviscid / laminar analytical benchmarks: uniform wind, tiny turbulence floor.
        def u_fn(z):
            return np.full_like(np.asarray(z, dtype=np.float64), U_aloft)

        def k_fn(z):
            return np.full_like(np.asarray(z, dtype=np.float64), k_bg)

        def eps_fn(z):
            val = (Cmu ** 0.75) * (k_bg ** 1.5) / max(Lmax, 1.0)
            return np.full_like(np.asarray(z, dtype=np.float64), val)

        def omega_fn(z):
            val = math.sqrt(k_bg) / ((Cmu ** 0.25) * max(Lmax, 1.0))
            return np.full_like(np.asarray(z, dtype=np.float64), val)

        return u_fn, k_fn, eps_fn, omega_fn

    z0 = float(z0)
    z_bl = float(max(z_bl, 50.0))
    us = kappa * U_aloft / math.log((z_bl + z0) / z0)
    k_sfc = us ** 2 / math.sqrt(Cmu)

    def u_fn(z):
        za = np.maximum(np.asarray(z, dtype=np.float64), 0.0)
        z_eff = za / (1.0 + za / z_bl)
        return (us / kappa) * np.log((z_eff + z0) / z0)

    def k_fn(z):
        za = np.maximum(np.asarray(z, dtype=np.float64), 0.0)
        return k_bg + max(k_sfc - k_bg, 0.0) * np.exp(-((za / z_bl) ** 2))

    def _l_mix(z):
        za = np.maximum(np.asarray(z, dtype=np.float64), 0.0)
        kz = kappa * (za + z0)
        return kz / (1.0 + kz / max(Lmax, 1.0))

    def eps_fn(z):
        kv = k_fn(z)
        return (Cmu ** 0.75) * (kv ** 1.5) / _l_mix(z)

    def omega_fn(z):
        kv = k_fn(z)
        return np.sqrt(kv) / ((Cmu ** 0.25) * _l_mix(z))

    return u_fn, k_fn, eps_fn, omega_fn


def constant_n_profile(
    U0: float,
    N: float,
    T_ref: float = 300.0,
    g: float = 9.81,
    z0: float | None = None,
    z_bl: float = 1000.0,
    kappa: float = 0.40,
    Cmu: float = 0.09,
    Lmax: float = 80.0,
    name: str | None = None,
) -> AtmosphericProfile:
    """Constant Brunt-Vaisala frequency N [s^-1]: theta(z) = T_ref + (N^2 / (g*beta)) * z."""
    beta = 1.0 / T_ref
    gamma = (N ** 2) / (g * beta)
    u_fn, k_fn, eps_fn, omega_fn = _abl_wind_and_turb(U0, z0, z_bl, kappa, Cmu, Lmax)

    def v_fn(z):
        return np.zeros_like(np.asarray(z, dtype=np.float64))

    def theta_fn(z):
        return T_ref + gamma * np.asarray(z, dtype=np.float64)

    return AtmosphericProfile(
        name=name or f"constN_U{U0:g}_N{N:g}",
        u_fn=u_fn,
        v_fn=v_fn,
        theta_fn=theta_fn,
        k_fn=k_fn,
        eps_fn=eps_fn,
        omega_fn=omega_fn,
        U_ref=float(U0),
        T_ref=float(T_ref),
        beta=float(beta),
        g=float(g),
        z0=z0,
    )


def two_layer_profile(
    U0: float,
    N_lower: float,
    N_upper: float,
    z_inv: float,
    delta_theta: float = 0.0,
    inv_thickness: float = 300.0,
    T_ref: float = 300.0,
    g: float = 9.81,
    z0: float | None = None,
    z_bl: float = 1000.0,
    kappa: float = 0.40,
    Cmu: float = 0.09,
    Lmax: float = 80.0,
    name: str = "two_layer",
) -> AtmosphericProfile:
    """Two-layer stability profile with optional smooth tanh inversion jump at z_inv.

    Models Durran (1986) downslope windstorms / hydraulic jumps (e.g. high N_lower
    or sharp inversion delta_theta below z_inv, weaker N_upper above).
    """
    beta = 1.0 / T_ref
    g_lo = (N_lower ** 2) / (g * beta)
    g_hi = (N_upper ** 2) / (g * beta)
    w = max(float(inv_thickness), 10.0)
    u_fn, k_fn, eps_fn, omega_fn = _abl_wind_and_turb(U0, z0, z_bl, kappa, Cmu, Lmax)

    # Integral of 0.5*(1 + tanh((z - z_inv)/w)) gives C^inf slope transition; shift so theta(0) = T_ref.
    def _raw_theta(z):
        za = np.asarray(z, dtype=np.float64)
        s = (za - z_inv) / w
        # log(2*cosh(s)) computed overflow-safely: |s| + log(1 + exp(-2|s|))
        log2cosh = np.abs(s) + np.log1p(np.exp(-2.0 * np.abs(s)))
        slope_part = 0.5 * (g_lo + g_hi) * za + 0.5 * (g_hi - g_lo) * w * log2cosh
        jump_part = 0.5 * delta_theta * (1.0 + np.tanh(s))
        return slope_part + jump_part

    th0 = float(_raw_theta(0.0))

    def theta_fn(z):
        return T_ref + (_raw_theta(z) - th0)

    def v_fn(z):
        return np.zeros_like(np.asarray(z, dtype=np.float64))

    return AtmosphericProfile(
        name=name,
        u_fn=u_fn,
        v_fn=v_fn,
        theta_fn=theta_fn,
        k_fn=k_fn,
        eps_fn=eps_fn,
        omega_fn=omega_fn,
        U_ref=float(U0),
        T_ref=float(T_ref),
        beta=float(beta),
        g=float(g),
        z0=z0,
    )


def tabulated_profile(
    z_levels,
    u_levels,
    theta_levels,
    v_levels=None,
    T_ref: float | None = None,
    g: float = 9.81,
    z0: float | None = 0.1,
    z_bl: float = 1000.0,
    kappa: float = 0.40,
    Cmu: float = 0.09,
    Lmax: float = 80.0,
    name: str = "tabulated",
) -> AtmosphericProfile:
    """Piecewise-linear profile from tabulated (z, u, v, theta) levels (ERA5-ready)."""
    zg = np.asarray(z_levels, dtype=np.float64)
    ug = np.asarray(u_levels, dtype=np.float64)
    tg = np.asarray(theta_levels, dtype=np.float64)
    vg = np.zeros_like(ug) if v_levels is None else np.asarray(v_levels, dtype=np.float64)
    if zg.ndim != 1 or len(zg) < 2 or not np.all(np.diff(zg) > 0):
        raise ValueError("z_levels must be strictly increasing 1D array with >= 2 points")
    t_ref = float(tg[0] if T_ref is None else T_ref)
    beta = 1.0 / t_ref
    u_ref = float(max(np.hypot(np.interp(100.0, zg, ug), np.interp(100.0, zg, vg)), 1.0))
    _, k_fn, eps_fn, omega_fn = _abl_wind_and_turb(u_ref, z0, z_bl, kappa, Cmu, Lmax)

    def u_fn(z):
        return np.interp(np.asarray(z, dtype=np.float64), zg, ug)

    def v_fn(z):
        return np.interp(np.asarray(z, dtype=np.float64), zg, vg)

    def theta_fn(z):
        za = np.asarray(z, dtype=np.float64)
        out = np.interp(za, zg, tg)
        # Linearly extrapolate above top tabulated level using top lapse rate.
        above = za > zg[-1]
        if np.any(above):
            top_slope = (tg[-1] - tg[-2]) / (zg[-1] - zg[-2])
            out = np.where(above, tg[-1] + top_slope * (za - zg[-1]), out)
        return out

    return AtmosphericProfile(
        name=name,
        u_fn=u_fn,
        v_fn=v_fn,
        theta_fn=theta_fn,
        k_fn=k_fn,
        eps_fn=eps_fn,
        omega_fn=omega_fn,
        U_ref=u_ref,
        T_ref=t_ref,
        beta=beta,
        g=float(g),
        z0=z0,
    )
