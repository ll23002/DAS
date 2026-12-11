from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.interpolate import interp1d, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq, least_squares


@dataclass
class RayleighInversionResult:
    edges_m: np.ndarray
    vs_layers_ms: np.ndarray
    vp_layers_ms: np.ndarray
    rho_layers_kgm3: np.ndarray
    z_grid_m: np.ndarray
    vs_grid_ms: np.ndarray
    f_eval: np.ndarray
    c_m0_ms: np.ndarray
    c_m1_ms: np.ndarray
    rms_misfit_ms: float
    f_fit_min_hz: float
    f_fit_max_hz: float
    rms_rel_pct: float = float("nan")
    domain_name: str = "global"
    vs30_ms: float = float("nan")


def compute_kf_grid(
    power_fk: np.ndarray,
    freqs: np.ndarray,
    wavenumbers: np.ndarray,
    fmax: float = 100.0,
    kmax_km: float = 25.0
):
    """
    Extracts positive wavenumbers k (1/km) and frequencies f (Hz) for dispersion analysis.
    Returns (P_kf, f_sel, k_sel_km) where P_kf has shape (len(k_sel_km), len(f_sel)).
    """
    f_mask = (freqs >= 0.0) & (freqs <= fmax)
    f_sel = freqs[f_mask]

    # Fold or select positive wavenumbers: k_km = k_m * 1000
    pos_k = wavenumbers >= 0.0
    k_pos_m = wavenumbers[pos_k]
    k_pos_km = k_pos_m * 1000.0

    k_mask = k_pos_km <= kmax_km
    k_sel_km = k_pos_km[k_mask]

    # Symmetric sum or positive branch
    p_subset = power_fk[f_mask, :][:, pos_k][:, k_mask]
    # Transpose so rows are wavenumber (Y-axis) and columns are frequency (X-axis)
    p_kf = p_subset.T.astype(np.float32)

    return p_kf, f_sel, k_sel_km


def compute_fv_spectrum(
    power_fk: np.ndarray,
    freqs: np.ndarray,
    wavenumbers: np.ndarray,
    fmin: float = 1.0,
    fmax: float = 95.0,
    vmin_kms: float = 0.15,
    vmax_kms: float = 4.0,
    nv: int = 220
):
    """
    Transforms (f, k) power spectrum into frequency-phase velocity (f, v) spectrum.
    v = f / k  =>  k = f / v
    Returns:
        p_fv: 2D array of shape (nv, len(f_sel)) with rows=velocity, cols=frequency
        f_sel: 1D array of frequencies (Hz)
        v_kms: 1D array of phase velocities (km/s)
    """
    f_mask = (freqs >= fmin) & (freqs <= fmax)
    f_sel = freqs[f_mask]
    v_kms = np.linspace(vmin_kms, vmax_kms, nv, dtype=np.float32)

    pos_k = wavenumbers > 0.0
    k_pos_m = wavenumbers[pos_k]
    k_pos_km = k_pos_m * 1000.0

    p_pos = power_fk[f_mask, :][:, pos_k]
    p_fv = np.zeros((nv, len(f_sel)), dtype=np.float32)

    for i, f_val in enumerate(f_sel):
        if f_val <= 0:
            continue
        # Interpolate power across k
        f_interp = interp1d(k_pos_km, p_pos[i], bounds_error=False, fill_value=0.0)
        # target k for each v: k_km = f / v_kms
        target_k = f_val / v_kms
        p_fv[:, i] = f_interp(target_k)

    return p_fv, f_sel, v_kms


def extract_dispersion_and_1d_profile(
    p_fv: np.ndarray,
    freqs: np.ndarray,
    v_kms: np.ndarray,
    depth_max_m: float = 1000.0,
    dx_m: float = 5.0,
    aperture_m: float = None,
    picks_out: dict = None,
    cr_vs_ratio: float = 0.92,
):
    """
    Extracts fundamental normal-dispersion curve v_phase(f) (dv/df <= 0) after
    suppressing stationary non-dispersive aerial-cable waveguide modes, and maps
    frequencies to a smooth monotonic 1D Vs(z) profile via PCHIP interpolation.
    z approx lambda / 2 = v / (2 * f), Vs approx v_phase / cr_vs_ratio.
    Returns (v_curve_kms, z_grid, vs_kms_profile, z_min_resolved, z_max_resolved).
    """
    z_grid = np.linspace(0.0, depth_max_m, 200)
    z_min_default = float(2.0 * dx_m)
    z_max_default = float(depth_max_m)
    fallback_vs = 0.35 + 0.0018 * z_grid + 0.8 * (1.0 - np.exp(-z_grid / 150.0))

    gmax = float(np.max(p_fv))
    if gmax <= 0.0:
        return np.full(len(freqs), np.nan, dtype=np.float32), z_grid, fallback_vs, z_min_default, z_max_default

    valid_c = np.max(p_fv, axis=0) > 1e-5 * gmax
    f_all_lo = max(1.05, float(freqs[0]))
    f_all_hi = min(88.0, float(freqs[-1]))
    if f_all_hi <= f_all_lo:
        return np.full(len(freqs), np.nan, dtype=np.float32), z_grid, fallback_vs, z_min_default, z_max_default

    f_edges = np.geomspace(f_all_lo, f_all_hi, 68)
    bf_all, lsnr_all = [], []
    for f0, f1 in zip(f_edges[:-1], f_edges[1:]):
        m = valid_c & (freqs >= f0) & (freqs < f1)
        if int(np.sum(m)) < 2:
            continue
        sub = p_fv[:, m]
        bg_c = np.percentile(sub, 40, axis=0, keepdims=True) + 1e-30
        ls = np.log1p(sub / bg_c)
        bf_all.append(float(np.sqrt(f0 * f1)))
        lsnr_all.append(np.median(ls, axis=1))

    if len(bf_all) < 6:
        return np.full(len(freqs), np.nan, dtype=np.float32), z_grid, fallback_vs, z_min_default, z_max_default

    bf_all = np.asarray(bf_all, dtype=np.float64)
    S_all = np.asarray(lsnr_all, dtype=np.float64)

    # Suppress stationary non-dispersive constant-v waveguide modes across octaves
    stat_v = np.percentile(S_all, 55, axis=0)
    cable_excess = np.maximum(stat_v - float(np.median(stat_v)), 0.0)
    has_aerial_mode = float(np.max(cable_excess)) > 1.0
    S_disp_all = gaussian_filter1d(np.maximum(S_all - 0.88 * cable_excess[None, :], 0.0), sigma=1.2, axis=1)

    # Aperture and aerial-span low-frequency resolution bound
    L_km = max(1.0, float(aperture_m if (aperture_m is not None and aperture_m > 0.0) else 3000.0) / 1000.0)
    f_lo_res = max(1.75 if has_aerial_mode else 1.05, min(2.2, (1.9 / L_km) * 2.8))
    keep_b = bf_all >= f_lo_res
    if int(np.sum(keep_b)) < 6:
        keep_b = np.ones(len(bf_all), dtype=bool)

    bf = bf_all[keep_b]
    S_disp = S_disp_all[keep_b]

    # Normal-mode corridor excluding high-f leaky/longitudinal cable sidelobes & low-f flexural drop
    v_upper = 1.22 + 2.25 / (1.0 + (bf / 7.5) ** 1.8)
    v_lower = np.where(bf < 5.0, 1.10 if has_aerial_mode else 0.45, 0.38)

    S_score = np.zeros_like(S_disp)
    proms = np.zeros(len(bf), dtype=np.float64)
    for bi in range(len(bf)):
        inside = (v_kms <= v_upper[bi]) & (v_kms >= v_lower[bi])
        proms[bi] = float(np.max(S_disp[bi, inside])) if np.any(inside) else 0.0

    pos_proms = proms[proms > 0]
    if len(pos_proms) == 0:
        return np.full(len(freqs), np.nan, dtype=np.float32), z_grid, fallback_vs, z_min_default, z_max_default
    med_prom = float(np.median(pos_proms)) + 1e-12

    for bi in range(len(bf)):
        inside = (v_kms <= v_upper[bi]) & (v_kms >= v_lower[bi])
        p_max = proms[bi] + 1e-12
        weight = np.clip(proms[bi] / med_prom, 0.20, 2.20)
        S_score[bi, inside] = (S_disp[bi, inside] / p_max) * weight
        S_score[bi, ~inside] = -2.0

    # Global Viterbi DP enforcing normal dispersion v[bi] <= v[bi - 1]
    nb, nv = S_score.shape
    dp = np.full((nb, nv), -1e18, dtype=np.float64)
    ptr = np.zeros((nb, nv), dtype=int)
    dp[0] = S_score[0]
    dv_grid = float(v_kms[1] - v_kms[0])

    for bi in range(1, nb):
        dlogf = float(np.log(bf[bi] / bf[bi - 1]))
        max_drop = max(0.35, 5.0 * dlogf)
        max_di = int(np.ceil(max_drop / dv_grid))
        for j in range(nv):
            k_hi = min(nv, j + max_di + 1)
            ks = np.arange(j, k_hi)
            dv = v_kms[ks] - v_kms[j]
            pen = 1.1 * (dv / max_drop) ** 2
            cand = dp[bi - 1, ks] - pen
            best = int(np.argmax(cand))
            dp[bi, j] = S_score[bi, j] + cand[best]
            ptr[bi, j] = int(ks[best])

    path_idx = np.zeros(nb, dtype=int)
    path_idx[-1] = int(np.argmax(dp[-1]))
    for bi in range(nb - 2, -1, -1):
        path_idx[bi] = ptr[bi + 1, path_idx[bi + 1]]

    v_bins = v_kms[path_idx].astype(np.float64)
    ratio = float(cr_vs_ratio) if cr_vs_ratio > 0 else 0.92
    v_mono = np.minimum.accumulate(v_bins)
    if picks_out is not None:
        # Picas crudas (sin suavizado ni interpolación): una por banda de frecuencia
        zp = (v_mono * 1000.0) / (2.0 * bf)
        vp = v_mono / ratio
        okp = (zp > 0.0) & (zp <= depth_max_m * 1.5) & (vp >= 0.1) & (vp <= 4.5)
        picks_out['z_m'] = zp[okp][::-1]
        picks_out['vs_ms'] = (vp[okp] * 1000.0)[::-1]
    v_mono = gaussian_filter1d(v_mono, sigma=2.8, mode='nearest')
    v_mono = np.minimum.accumulate(v_mono)

    v_curve_kms = np.interp(freqs, bf, v_mono, left=np.nan, right=np.nan).astype(np.float32)

    # Map tracked normal-dispersion curve to depth and shear velocity
    z_raw = (v_mono * 1000.0) / (2.0 * bf)
    vs_raw = v_mono / ratio
    z_inc = z_raw[::-1]
    vs_inc = vs_raw[::-1]

    valid = (z_inc > 0.0) & (z_inc <= depth_max_m * 1.5) & (vs_inc >= 0.1) & (vs_inc <= 4.5)
    z_inc, vs_inc = z_inc[valid], vs_inc[valid]
    if len(z_inc) < 2:
        return v_curve_kms, z_grid, fallback_vs, z_min_default, z_max_default

    z_min_resolved = float(max(2.0 * dx_m, z_inc[0]))
    z_max_resolved = float(min(depth_max_m, z_inc[-1]))

    pchip = PchipInterpolator(z_inc, vs_inc, extrapolate=False)
    vs_prof = pchip(z_grid)

    shallow_mask = z_grid < z_inc[0]
    if np.any(shallow_mask):
        i2 = min(3, len(z_inc) - 1)
        sl0 = np.clip((vs_inc[i2] - vs_inc[0]) / max(z_inc[i2] - z_inc[0], 1.0), 0.0, 0.015)
        vs_prof[shallow_mask] = np.maximum(0.25, vs_inc[0] - sl0 * (z_inc[0] - z_grid[shallow_mask]))

    deep_mask = z_grid > z_inc[-1]
    if np.any(deep_mask):
        i0 = max(0, len(z_inc) - 6)
        sl1 = np.clip((vs_inc[-1] - vs_inc[i0]) / max(z_inc[-1] - z_inc[i0], 1.0), 0.0002, 0.0010)
        vs_prof[deep_mask] = vs_inc[-1] + sl1 * (z_grid[deep_mask] - z_inc[-1])

    vs_kms_profile = np.maximum.accumulate(gaussian_filter1d(vs_prof, sigma=1.6, mode='nearest'))

    return v_curve_kms, z_grid, vs_kms_profile, z_min_resolved, z_max_resolved


def build_layered_profile(
    z_picks_m: np.ndarray,
    vs_picks_ms: np.ndarray,
    depth_max_m: float = 1000.0,
    z_first_m: float = 4.0,
    ratio: float = 1.35,
):
    """
    Perfil de capas a partir de las picas crudas de la curva de dispersión.
    Las capas se parametrizan con espesor geométricamente creciente (finas en
    superficie, gruesas en profundidad); la Vs de cada capa es la mediana de las
    picas que caen en ella. Capas sin picas se fusionan con la vecina y la Vs se
    fuerza a no decrecer con la profundidad. La última capa es un semiespacio.
    Devuelve (bordes_m [n+1], vs_capas_ms [n]).
    """
    z = np.asarray(z_picks_m, dtype=float)
    v = np.asarray(vs_picks_ms, dtype=float)
    # espesor geométrico: capa k mide z_first * ratio^k
    th = z_first_m * ratio ** np.arange(0, 60)
    edges = np.concatenate([[0.0], np.cumsum(th)])
    edges = edges[edges < depth_max_m]
    edges = np.concatenate([edges, [depth_max_m]])

    lows, ups, vals = [], [], []
    for lo, up in zip(edges[:-1], edges[1:]):
        m = (z >= lo) & (z < up)
        if np.any(m):
            lows.append(lo); ups.append(up); vals.append(float(np.median(v[m])))
    if not vals:
        return np.array([0.0, depth_max_m]), np.array([float(np.median(v))])
    bounds = [0.0] + [ups[i] for i in range(len(vals) - 1)] + [depth_max_m]
    vals = np.maximum.accumulate(np.asarray(vals))
    # fusiona capas consecutivas con igual velocidad
    b2, v2 = [0.0], []
    for i, val in enumerate(vals):
        if v2 and abs(val - v2[-1]) < 1e-9:
            b2[-1] = bounds[i + 1]
        else:
            v2.append(float(val)); b2.append(bounds[i + 1])
    return np.asarray(b2), np.asarray(v2)


def layered_to_grid(edges_m: np.ndarray, vals_ms: np.ndarray, z_grid_m: np.ndarray) -> np.ndarray:
    """Evalúa el perfil de capas (constante por tramos) en z_grid_m."""
    idx = np.clip(np.searchsorted(edges_m, z_grid_m, side='right') - 1, 0, len(vals_ms) - 1)
    return np.asarray(vals_ms)[idx]


def compute_vs30(depth_m: np.ndarray, vs_ms: np.ndarray) -> tuple:
    """
    Computes Vs30 (average shear wave velocity in top 30 m) using time-average formula:
    Vs30 = 30 / sum( dz_i / Vs_i )
    
    Returns:
        vs30: float in m/s
        site_class: string classification according to NEHRP / Eurocode 8
    """
    # Sample top 30 meters with fine resolution (e.g., 0.5 m steps)
    z_fine = np.linspace(0.0, 30.0, 61)
    dz = z_fine[1] - z_fine[0]
    
    # Interpolate Vs to fine grid
    f_interp = interp1d(depth_m, vs_ms, bounds_error=False, fill_value=(vs_ms[0], vs_ms[-1]))
    vs_fine = f_interp(z_fine)
    vs_fine = np.maximum(vs_fine, 50.0)  # Avoid division by zero
    
    # Harmonic mean
    tt = np.sum(dz / vs_fine)
    vs30 = 30.0 / tt
    
    # NEHRP Soil classification
    if vs30 > 1500.0:
        site_class = "Clase A (Roca dura)"
    elif vs30 > 760.0:
        site_class = "Clase B (Roca)"
    elif vs30 > 360.0:
        site_class = "Clase C (Suelo muy denso / roca blanda)"
    elif vs30 >= 180.0:
        site_class = "Clase D (Suelo rígido / cohesivo)"
    else:
        site_class = "Clase E (Suelo blando / arcillas)"
        
    return float(vs30), site_class


def compute_fs_spectrum(
    power_fk: np.ndarray,
    freqs: np.ndarray,
    wavenumbers: np.ndarray,
    fmin: float = 1.0,
    fmax: float = 95.0,
    smin_skm: float = 0.25,
    smax_skm: float = 2.0,
    ns: int = 180
):
    """
    Transforms (f, k) power spectrum into frequency-slowness (f, s) spectrum.
    s = 1 / v = k / f  =>  k = f * s
    Returns:
        p_fs: 2D array of shape (ns, len(f_sel)) with rows=slowness, cols=frequency
        f_sel: 1D array of frequencies (Hz)
        s_skm: 1D array of phase slowness (s/km)
    """
    f_mask = (freqs >= fmin) & (freqs <= fmax)
    f_sel = freqs[f_mask]
    s_skm = np.linspace(smin_skm, smax_skm, ns, dtype=np.float32)

    pos_k = wavenumbers > 0.0
    k_pos_m = wavenumbers[pos_k]
    k_pos_km = k_pos_m * 1000.0

    p_pos = power_fk[f_mask, :][:, pos_k]
    p_fs = np.zeros((ns, len(f_sel)), dtype=np.float32)

    for i, f_val in enumerate(f_sel):
        if f_val <= 0:
            continue
        f_interp = interp1d(k_pos_km, p_pos[i], bounds_error=False, fill_value=0.0)
        target_k = f_val * s_skm
        p_fs[:, i] = f_interp(target_k)

    return p_fs, f_sel, s_skm


_COMPOUND_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _trig_scaled_layer(c_vec: np.ndarray, vel: float, kh: np.ndarray):
    """Computes overflow-free scaled hyperbolic/trigonometric terms for P or S waves."""
    arg2 = 1.0 - (c_vec / vel) ** 2
    C = np.empty_like(c_vec)
    Sr = np.empty_like(c_vec)
    scale = np.ones_like(c_vec)

    ev = arg2 >= 0.0
    if np.any(ev):
        r = np.sqrt(arg2[ev])
        th = kh[ev] * r
        e2 = np.exp(-2.0 * th)
        C[ev] = 0.5 * (1.0 + e2)
        sm = th < 1e-4
        sr = np.empty_like(r)
        ns = ~sm
        if np.any(ns):
            sr[ns] = 0.5 * (1.0 - e2[ns]) / r[ns]
        if np.any(sm):
            sr[sm] = np.exp(-th[sm]) * kh[ev][sm] * (1.0 + th[sm] ** 2 / 6.0)
        Sr[ev] = sr
        scale[ev] = np.exp(-th)

    osc = ~ev
    if np.any(osc):
        rp = np.sqrt(-arg2[osc])
        th = kh[osc] * rp
        C[osc] = np.cos(th)
        sm = th < 1e-4
        sr = np.empty_like(rp)
        ns = ~sm
        if np.any(ns):
            sr[ns] = np.sin(th[ns]) / rp[ns]
        if np.any(sm):
            sr[sm] = kh[osc][sm] * (1.0 - th[osc][sm] ** 2 / 6.0)
        Sr[osc] = sr
        scale[osc] = 1.0

    return C, Sr, arg2, scale


def _wedge_self_4x4(M: np.ndarray) -> np.ndarray:
    W = np.empty((6, 6, M.shape[2]), dtype=np.float64)
    for ci, (p, q) in enumerate(_COMPOUND_PAIRS):
        for ri, (ra, rb) in enumerate(_COMPOUND_PAIRS):
            W[ri, ci] = M[ra, p] * M[rb, q] - M[ra, q] * M[rb, p]
    return W


def _wedge_cross_4x4(M1: np.ndarray, M2: np.ndarray) -> np.ndarray:
    W = np.empty((6, 6, M1.shape[2]), dtype=np.float64)
    for ci, (p, q) in enumerate(_COMPOUND_PAIRS):
        for ri, (ra, rb) in enumerate(_COMPOUND_PAIRS):
            W[ri, ci] = (
                M1[ra, p] * M2[rb, q] - M1[ra, q] * M2[rb, p]
                + M2[ra, p] * M1[rb, q] - M2[ra, q] * M1[rb, p]
            )
    return W


def rayleigh_dispersion_determinant(
    c_arr: np.ndarray,
    freq: float,
    h: np.ndarray,
    vs: np.ndarray,
    vp: np.ndarray,
    rho: np.ndarray,
) -> np.ndarray:
    """
    Evaluates the normalized Rayleigh-wave secular determinant across phase velocities c_arr
    using an analytical zero-cancellation compound (delta-matrix) propagator (Dunkin 1965 /
    Buchen & Ben-Hador 1996) capable of arbitrary layered models including low-velocity zones.
    """
    c = np.atleast_1d(np.asarray(c_arr, dtype=np.float64))
    k = (2.0 * np.pi * float(freq)) / c
    n_layers = len(vs)

    aN, bN, rN = float(vp[-1]), float(vs[-1]), float(rho[-1])
    rNv = np.sqrt(np.maximum(1.0 - (c / aN) ** 2, 0.0))
    sNv = np.sqrt(np.maximum(1.0 - (c / bN) ** 2, 0.0))
    muN = rN * bN ** 2
    tN = 2.0 - (c / bN) ** 2

    vP = np.array([-np.ones_like(c), -rNv, muN * tN, 2.0 * muN * rNv])
    vS = np.array([sNv, np.ones_like(c), -2.0 * muN * sNv, -muN * tN])
    X = np.empty((6, len(c)), dtype=np.float64)
    for ri, (i, j) in enumerate(_COMPOUND_PAIRS):
        X[ri] = vP[i] * vS[j] - vP[j] * vS[i]
    X /= np.max(np.abs(X), axis=0, keepdims=True) + 1e-300

    Z = np.zeros_like(c)
    for m in range(n_layers - 2, -1, -1):
        a, b, r0 = float(vp[m]), float(vs[m]), float(rho[m])
        mu = r0 * b ** 2
        rc2 = r0 * c ** 2
        t = 2.0 - (c / b) ** 2
        Ca, Sar, r2, sa = _trig_scaled_layer(c, a, k * float(h[m]))
        Cb, Sbr, s2, sb = _trig_scaled_layer(c, b, k * float(h[m]))

        mt = mu * t
        mut2 = mt ** 2
        m2t = 2.0 * (mu ** 2) * t
        fm2 = 4.0 * (mu ** 2)
        O = np.ones_like(c)

        Ea = np.array([
            [2.0 * mu * O, Z, O, Z],
            [Z, -mt, Z, -O],
            [-m2t, Z, -mt, Z],
            [Z, m2t, Z, 2.0 * mu * O],
        ]) / rc2
        Oa = np.array([
            [Z, -mt, Z, -O],
            [2.0 * mu * r2, Z, r2, Z],
            [Z, mut2, Z, mt],
            [-fm2 * r2, Z, -2.0 * mu * r2, Z],
        ]) / rc2
        Eb = np.array([
            [-mt, Z, -O, Z],
            [Z, 2.0 * mu * O, Z, O],
            [m2t, Z, 2.0 * mu * O, Z],
            [Z, -m2t, Z, -mt],
        ]) / rc2
        Ob = np.array([
            [Z, 2.0 * mu * s2, Z, s2],
            [-mt, Z, -O, Z],
            [Z, -fm2 * s2, Z, -2.0 * mu * s2],
            [mut2, Z, mt, Z],
        ]) / rc2

        Pa_s = Ca * Ea + Sar * Oa
        Pb_s = Cb * Eb + Sbr * Ob
        C_op = (sa * sb)[None, None, :] * (_wedge_self_4x4(Ea) + _wedge_self_4x4(Eb)) + _wedge_cross_4x4(Pa_s, Pb_s)
        X = np.einsum("ijk,jk->ik", C_op, X)
        X /= np.max(np.abs(X), axis=0, keepdims=True) + 1e-300

    return X[5]


def compute_rayleigh_dispersion_curves(
    freqs: np.ndarray,
    h: np.ndarray,
    vs: np.ndarray,
    vp: np.ndarray,
    rho: np.ndarray,
    n_modes: int = 2,
    c_min: Optional[float] = None,
    c_max: Optional[float] = None,
    nc: int = 240,
    xtol: float = 1e-2,
    max_brent_iter: int = 24,
) -> np.ndarray:
    """
    Computes Rayleigh-wave phase velocity curves M0..M(n_modes-1) at frequencies freqs (Hz).
    Returns array of shape (n_modes, len(freqs)) with NaN where higher modes are cut off.
    """
    freqs_arr = np.asarray(freqs, dtype=np.float64)
    vs_arr = np.asarray(vs, dtype=np.float64)
    vp_arr = np.asarray(vp, dtype=np.float64)
    rho_arr = np.asarray(rho, dtype=np.float64)
    h_arr = np.asarray(h, dtype=np.float64)

    lo = float(c_min) if c_min is not None else max(60.0, 0.85 * float(np.min(vs_arr)))
    hi = float(c_max) if c_max is not None else 0.996 * float(vs_arr[-1])
    if hi <= lo:
        return np.full((n_modes, len(freqs_arr)), np.nan, dtype=np.float64)

    c_grid = np.linspace(lo, hi, int(nc), dtype=np.float64)
    out = np.full((n_modes, len(freqs_arr)), np.nan, dtype=np.float64)

    for fi, fval in enumerate(freqs_arr):
        if fval <= 0.0:
            continue
        det = rayleigh_dispersion_determinant(c_grid, float(fval), h_arr, vs_arr, vp_arr, rho_arr)
        found = 0
        for ci in range(len(c_grid) - 1):
            d0, d1 = det[ci], det[ci + 1]
            if not (np.isfinite(d0) and np.isfinite(d1)):
                continue
            if d0 == 0.0:
                root = c_grid[ci]
            elif d0 * d1 < 0.0:
                try:
                    root = brentq(
                        lambda cv: float(rayleigh_dispersion_determinant(np.array([cv]), float(fval), h_arr, vs_arr, vp_arr, rho_arr)[0]),
                        c_grid[ci], c_grid[ci + 1], xtol=float(xtol), maxiter=int(max_brent_iter),
                    )
                except ValueError:
                    root = 0.5 * (c_grid[ci] + c_grid[ci + 1])
            else:
                continue
            out[found, fi] = root
            found += 1
            if found >= n_modes:
                break

    return out


def invert_rayleigh_dispersion_1d(
    freqs_obs: np.ndarray,
    c_obs_ms: np.ndarray,
    depth_max_m: float = 1000.0,
    use_borehole_prior: bool = True,
    f_fit_min_hz: float = 1.8,
    f_fit_max_hz: float = 14.5,
    domain: str = "global",
    max_nfev: int = 35,
) -> RayleighInversionResult:
    """
    Runs damped nonlinear least-squares inversion of Rayleigh-wave phase velocity dispersion
    allowing real velocity inversions (LVZs), anchored in the top 50 m to the Acajutla
    Down-Hole borehole measurements when use_borehole_prior=True, or configured for
    regional domains ('acajutla' or 'sonsonate').
    """
    from .borehole import borehole_prior_layers, domain_prior_layers

    dom = str(domain).strip().lower()
    f_obs = np.asarray(freqs_obs, dtype=np.float64)
    c_obs = np.asarray(c_obs_ms, dtype=np.float64)
    valid = np.isfinite(f_obs) & np.isfinite(c_obs) & (f_obs >= f_fit_min_hz) & (f_obs <= f_fit_max_hz)
    if int(np.sum(valid)) < 4:
        valid = np.isfinite(f_obs) & np.isfinite(c_obs) & (f_obs >= 1.2)

    f_v = f_obs[valid]
    c_v = c_obs[valid]
    if len(f_v) > 10:
        idx_sub = np.unique(np.linspace(0, len(f_v) - 1, 10, dtype=int))
        f_fit = f_v[idx_sub]
        c_fit = c_v[idx_sub]
    else:
        f_fit, c_fit = f_v, c_v

    z_obs = c_v / (2.0 * f_v)
    order = np.argsort(z_obs)

    if dom in ("acajutla", "sonsonate"):
        h, vs_template, vp_vs_all, rho_all, lb, ub, sigma_prior = domain_prior_layers(dom)
        edges = np.concatenate([[0.0], np.cumsum(h), [depth_max_m]])
        ratio_est = 0.941 if dom == "acajutla" else 0.930
        vs_obs_est = c_v / ratio_est
        if dom == "acajutla":
            n_bh = 5
            z_mids = 0.5 * (edges[n_bh:-1] + edges[n_bh + 1:])
            vs_deep_init = np.interp(z_mids, z_obs[order], vs_obs_est[order])
            vs_deep_init[0] = min(float(vs_deep_init[0]), 980.0)
            vs_deep_init[1] = min(float(vs_deep_init[1]), 0.92 * float(vs_deep_init[0]))
            vs_init = np.concatenate([vs_template[:n_bh], vs_deep_init])
            smooth_start_idx = 7
            c_search_min = max(300.0, 0.45 * float(np.min(c_fit)))
        else:
            z_mids = 0.5 * (edges[:-1] + edges[1:])
            vs_init = np.interp(z_mids, z_obs[order], vs_obs_est[order])
            vs_init[4] = min(float(vs_init[4]), 0.85 * float(vs_init[3]))
            smooth_start_idx = 6
            c_search_min = max(220.0, 0.45 * float(np.min(c_fit)))
    else:
        # Global parameterization: 5 shallow borehole strata (0-50 m) + 6 deep strata (50-1000 m)
        if use_borehole_prior:
            h_bh, vs_bh, vp_bh, rho_bh = borehole_prior_layers()
        else:
            h_bh = np.array([3.0, 7.0, 12.0, 13.0, 15.0], dtype=np.float64)
            vs_bh = np.array([650.0, 780.0, 880.0, 960.0, 1060.0], dtype=np.float64)
            vp_bh = vs_bh * 2.2
            rho_bh = np.array([2100.0, 2250.0, 2320.0, 2360.0, 2400.0], dtype=np.float64)

        h_deep = np.array([20.0, 60.0, 90.0, 130.0, 200.0], dtype=np.float64)  # 50->70, 70->130, 130->220, 220->350, 350->550, >550
        h = np.concatenate([h_bh, h_deep])
        edges = np.concatenate([[0.0], np.cumsum(h), [depth_max_m]])

        vs_obs_est = c_v / (0.941 if use_borehole_prior else 0.92)
        z_mids = 0.5 * (edges[len(h_bh):-1] + edges[len(h_bh) + 1:])
        vs_deep_init = np.interp(z_mids, z_obs[order], vs_obs_est[order])
        if use_borehole_prior:
            vs_deep_init[0] = min(float(vs_deep_init[0]), 980.0)
        vs_init = np.concatenate([vs_bh, vs_deep_init])

        vp_vs_deep = np.array([2.25, 2.05, 1.95, 1.88, 1.85, 1.85], dtype=np.float64)
        rho_deep = np.array([2320.0, 2400.0, 2460.0, 2500.0, 2540.0, 2580.0], dtype=np.float64)
        vp_vs_bh = vp_bh / vs_bh
        vp_vs_all = np.concatenate([vp_vs_bh, vp_vs_deep])
        rho_all = np.concatenate([rho_bh, rho_deep])

        lb = np.concatenate([0.80 * vs_bh if use_borehole_prior else np.full(5, 120.0), np.array([620.0, 900.0, 1200.0, 1400.0, 1600.0, 1750.0])])
        ub = np.concatenate([1.25 * vs_bh if use_borehole_prior else np.full(5, 2800.0), np.array([2200.0, 2600.0, 3000.0, 3300.0, 3600.0, 3800.0])])
        sigma_prior = np.concatenate([
            np.full(5, 0.08 if use_borehole_prior else 0.40),
            np.array([0.30, 0.30, 0.30, 0.30, 0.35, 0.35]),
        ])
        smooth_start_idx = 6
        c_search_min = max(350.0, 0.50 * float(np.min(c_fit))) if use_borehole_prior else 120.0

    vs_init = np.clip(vs_init, lb * 1.01, ub * 0.99)
    x0 = np.log(vs_init)
    x_prior = np.log(vs_init)

    # Weight fundamental dispersion heavily on 1.8-14 Hz
    w_freq = np.where(f_fit <= 10.0, 1.0, 0.65)
    scale_data = 80.0

    def residual(log_vs):
        vs_cur = np.exp(log_vs)
        vp_cur = vs_cur * vp_vs_all
        curves = compute_rayleigh_dispersion_curves(
            f_fit, h, vs_cur, vp_cur, rho_all, n_modes=1, c_min=c_search_min, nc=75,
            xtol=1.0, max_brent_iter=8,
        )
        m0 = curves[0]
        # Replace any missing/out-of-range point with penalized mismatch
        m0 = np.where(np.isfinite(m0), m0, 0.90 * vs_cur[-1])
        res_d = w_freq * (m0 - c_fit) / scale_data
        res_m = (log_vs - x_prior) / sigma_prior
        # Second-difference smoothness only over deep resolved layers below borehole depth
        if len(log_vs) - smooth_start_idx >= 3:
            res_s = 1.4 * np.diff(log_vs[smooth_start_idx:], n=2)
            return np.concatenate([res_d, res_m, res_s])
        return np.concatenate([res_d, res_m])

    sol = least_squares(
        residual, x0, bounds=(np.log(lb), np.log(ub)),
        method="trf", diff_step=0.015, max_nfev=int(max_nfev), ftol=3e-3, xtol=3e-3,
    )
    vs_opt = np.exp(sol.x)
    vp_opt = vs_opt * vp_vs_all

    f_eval = np.geomspace(max(1.2, float(np.min(f_v))), min(50.0, float(np.max(f_obs[np.isfinite(c_obs)]))), 40)
    curves_eval = compute_rayleigh_dispersion_curves(
        f_eval, h, vs_opt, vp_opt, rho_all, n_modes=2, c_min=110.0, nc=220,
        xtol=1e-2, max_brent_iter=24,
    )
    m0_fit = np.interp(f_fit, f_eval, curves_eval[0])
    ok_rms = np.isfinite(m0_fit)
    rms = float(np.sqrt(np.mean((m0_fit[ok_rms] - c_fit[ok_rms]) ** 2))) if np.any(ok_rms) else float("nan")
    mean_c_fit = float(np.mean(c_fit[ok_rms])) if np.any(ok_rms) else float("nan")
    rms_rel = float(100.0 * rms / mean_c_fit) if (np.isfinite(rms) and np.isfinite(mean_c_fit) and mean_c_fit > 0.0) else float("nan")

    z_grid = np.linspace(0.0, depth_max_m, 2001)
    vs_grid = layered_to_grid(edges, vs_opt, z_grid)
    vs30_inv, _ = compute_vs30(z_grid, vs_grid)

    return RayleighInversionResult(
        edges_m=edges,
        vs_layers_ms=vs_opt,
        vp_layers_ms=vp_opt,
        rho_layers_kgm3=rho_all,
        z_grid_m=z_grid,
        vs_grid_ms=vs_grid,
        f_eval=f_eval,
        c_m0_ms=curves_eval[0],
        c_m1_ms=curves_eval[1],
        rms_misfit_ms=rms,
        f_fit_min_hz=float(np.min(f_fit)),
        f_fit_max_hz=float(np.max(f_fit)),
        rms_rel_pct=rms_rel,
        domain_name=dom,
        vs30_ms=float(vs30_inv),
    )
