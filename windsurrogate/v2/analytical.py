"""Exact and semi-analytical reference solutions for Phase F1 stratified benchmarks.

1. Linear hydrostatic mountain wave over a 2D Witch of Agnesi ridge (Queney 1948 / Smith 1979).
2. Non-hydrostatic multi-scale mountain wave of Schar et al. (2002) via Fourier synthesis.
3. Hunt & Snyder (1980) 3D dividing streamline reference z_div / h = max(0, 1 - Fr).
"""
from __future__ import annotations

import math

import numpy as np


# --------------------------------------------------------------------------- terrain shapes
def witch_of_agnesi(x: np.ndarray, h0: float, a: float) -> np.ndarray:
    """2D Witch of Agnesi ridge h(x) = h0 * a^2 / (x^2 + a^2)."""
    xa = np.asarray(x, dtype=np.float64)
    return h0 * (a ** 2) / (xa ** 2 + a ** 2)


def schar_terrain(x: np.ndarray, h0: float = 250.0, a: float = 5000.0, lam: float = 4000.0) -> np.ndarray:
    """Schar et al. (2002) multi-scale ridge: h0 * exp(-(x/a)^2) * cos^2(pi*x/lam)."""
    xa = np.asarray(x, dtype=np.float64)
    return h0 * np.exp(-((xa / a) ** 2)) * (np.cos(np.pi * xa / lam) ** 2)


def bell_hill_3d(x: np.ndarray, y: np.ndarray, h0: float = 500.0, a: float = 1500.0) -> np.ndarray:
    """3D axisymmetric bell hill h(r) = h0 / (1 + (r/a)^2)^(3/2)."""
    r2 = (np.asarray(x, dtype=np.float64) ** 2 + np.asarray(y, dtype=np.float64) ** 2) / (a ** 2)
    return h0 / np.power(1.0 + r2, 1.5)


# --------------------------------------------------------------------------- Witch of Agnesi
def agnesi_linear_hydrostatic(
    x: np.ndarray,
    z: np.ndarray,
    h0: float,
    a: float,
    U0: float,
    N: float,
    T_ref: float = 300.0,
    g: float = 9.81,
) -> dict[str, np.ndarray | float]:
    """Closed-form linear hydrostatic Boussinesq solution (upward radiation BC).

    Returns dict with eta, w, u_prime, theta_prime, lambda_z, and exact kinematic drag D.
    """
    xa = np.asarray(x, dtype=np.float64)
    za = np.asarray(z, dtype=np.float64)
    l = N / U0
    beta = 1.0 / T_ref
    gamma = (N ** 2) / (g * beta)
    r2 = xa ** 2 + a ** 2
    cos_lz = np.cos(l * za)
    sin_lz = np.sin(l * za)

    eta = h0 * a * (a * cos_lz - xa * sin_lz) / r2
    w = U0 * h0 * a * ((xa ** 2 - a ** 2) * sin_lz - 2.0 * a * xa * cos_lz) / (r2 ** 2)
    u_prime = N * h0 * a * (a * sin_lz + xa * cos_lz) / r2
    theta_prime = -gamma * eta
    drag_exact = 0.25 * math.pi * N * U0 * (h0 ** 2)
    return dict(
        eta=eta,
        w=w,
        u_prime=u_prime,
        theta_prime=theta_prime,
        lambda_z=2.0 * math.pi * U0 / N,
        drag_exact=drag_exact,
    )


# --------------------------------------------------------------------------- Schar et al. (2002)
def schar_fourier_solution(
    x: np.ndarray,
    z: np.ndarray,
    h0: float = 250.0,
    a: float = 5000.0,
    lam: float = 4000.0,
    U0: float = 10.0,
    N: float = 0.01,
    T_ref: float = 300.0,
    g: float = 9.81,
    pad_length_m: float = 400_000.0,
    n_fft: int = 4096,
) -> dict[str, np.ndarray]:
    """Semi-analytical linear non-hydrostatic Boussinesq solution for Schar et al. (2002).

    Evaluates the Fourier integral on a wide periodic grid (pad_length_m) handling both
    propagating modes (|k| < N/U0, upward radiation) and evanescent modes (|k| >= N/U0),
    then interpolates cleanly onto arbitrary (x, z) coordinates of shape (nz, nx).
    """
    xa = np.asarray(x, dtype=np.float64)
    za = np.asarray(z, dtype=np.float64)
    if xa.shape != za.shape:
        raise ValueError(f"x and z must have identical shape, got {xa.shape} vs {za.shape}")

    dx_f = pad_length_m / n_fft
    xf = (np.arange(n_fft) - n_fft // 2) * dx_f
    hf = schar_terrain(xf, h0=h0, a=a, lam=lam)
    h_hat = np.fft.fft(np.fft.ifftshift(hf))
    k = 2.0 * np.pi * np.fft.fftfreq(n_fft, d=dx_f)

    l = N / U0
    beta = 1.0 / T_ref
    gamma = (N ** 2) / (g * beta)

    prop = np.abs(k) < l
    m_prop = np.where(prop, np.sign(k) * np.sqrt(np.maximum(l ** 2 - k ** 2, 0.0)), 0.0)
    mu_evan = np.where(~prop, np.sqrt(np.maximum(k ** 2 - l ** 2, 0.0)), 0.0)

    # Evaluate on a clean vertical grid spanning [min(z), max(z)], then 2D-interpolate.
    z_min, z_max = float(max(za.min(), 0.0)), float(za.max())
    z_grid = np.linspace(z_min, z_max, 121)
    from scipy.interpolate import RegularGridInterpolator

    # Keep only the central x window needed to cover xa.
    x_lo, x_hi = float(xa.min()) - 2.0 * dx_f, float(xa.max()) + 2.0 * dx_f
    ix = np.where((xf >= x_lo) & (xf <= x_hi))[0]
    x_sub = xf[ix]

    eta_g = np.empty((len(z_grid), len(ix)), dtype=np.float64)
    w_g = np.empty_like(eta_g)
    u_g = np.empty_like(eta_g)
    for kz, zv in enumerate(z_grid):
        phase = np.where(prop, np.exp(1j * m_prop * zv), np.exp(-mu_evan * zv))
        dphase_dz = np.where(prop, 1j * m_prop * phase, -mu_evan * phase)
        eta_hat = h_hat * phase
        w_hat = 1j * k * U0 * eta_hat
        u_hat = -U0 * h_hat * dphase_dz
        eta_g[kz] = np.fft.fftshift(np.fft.ifft(eta_hat).real)[ix]
        w_g[kz] = np.fft.fftshift(np.fft.ifft(w_hat).real)[ix]
        u_g[kz] = np.fft.fftshift(np.fft.ifft(u_hat).real)[ix]

    pts = np.stack([np.clip(za, z_min, z_max), xa], axis=-1)
    eta = RegularGridInterpolator((z_grid, x_sub), eta_g, bounds_error=False, fill_value=0.0)(pts)
    w = RegularGridInterpolator((z_grid, x_sub), w_g, bounds_error=False, fill_value=0.0)(pts)
    u_prime = RegularGridInterpolator((z_grid, x_sub), u_g, bounds_error=False, fill_value=0.0)(pts)
    theta_prime = -gamma * eta
    return dict(eta=eta, w=w, u_prime=u_prime, theta_prime=theta_prime)


# --------------------------------------------------------------------------- Hunt & Snyder (1980)
def hunt_snyder_dividing_height(Fr: float) -> float:
    """Analytical dividing streamline ratio z_div / h0 = max(0, 1 - Fr)."""
    return max(0.0, 1.0 - float(Fr))


# --------------------------------------------------------------------------- Scoring helpers
def wave_comparison_metrics(
    x: np.ndarray,
    z: np.ndarray,
    w_cfd: np.ndarray,
    w_ref: np.ndarray,
    th_cfd: np.ndarray,
    th_ref: np.ndarray,
    x_window: tuple[float, float],
    z_phys_max: float,
    z_sponge_min: float,
) -> dict:
    """Quantitative metrics comparing CFD cross-section to analytical reference."""
    phys = (x >= x_window[0]) & (x <= x_window[1]) & (z >= 100.0) & (z <= z_phys_max)
    sponge = (x >= x_window[0]) & (x <= x_window[1]) & (z >= z_sponge_min)

    def _rel_rmse(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.sqrt(np.mean(b ** 2)))
        if denom < 1e-12:
            return float("nan")
        return float(np.sqrt(np.mean((a - b) ** 2)) / denom)

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return 0.0
        return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])

    w_phys_rms = float(np.sqrt(np.mean(w_cfd[phys] ** 2))) if np.any(phys) else 0.0
    w_top_rms = float(np.sqrt(np.mean(w_cfd[sponge] ** 2))) if np.any(sponge) else 0.0
    return dict(
        w_rel_rmse=round(_rel_rmse(w_cfd[phys], w_ref[phys]), 4),
        w_corr=round(_corr(w_cfd[phys], w_ref[phys]), 4),
        theta_rel_rmse=round(_rel_rmse(th_cfd[phys], th_ref[phys]), 4),
        theta_corr=round(_corr(th_cfd[phys], th_ref[phys]), 4),
        w_max_cfd=round(float(np.max(np.abs(w_cfd[phys]))), 4),
        w_max_ref=round(float(np.max(np.abs(w_ref[phys]))), 4),
        sponge_w_rms_ratio=round(w_top_rms / max(w_phys_rms, 1e-12), 4),
    )
