import numpy as np
from scipy.interpolate import interp1d, PchipInterpolator
from scipy.ndimage import gaussian_filter1d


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
):
    """
    Extracts fundamental normal-dispersion curve v_phase(f) (dv/df <= 0) after
    suppressing stationary non-dispersive aerial-cable waveguide modes, and maps
    frequencies to a smooth monotonic 1D Vs(z) profile via PCHIP interpolation.
    z approx lambda / 2 = v / (2 * f), Vs approx v_phase / 0.92.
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
    v_mono = np.minimum.accumulate(v_bins)
    if picks_out is not None:
        # Picas crudas (sin suavizado ni interpolación): una por banda de frecuencia
        zp = (v_mono * 1000.0) / (2.0 * bf)
        vp = v_mono / 0.92
        okp = (zp > 0.0) & (zp <= depth_max_m * 1.5) & (vp >= 0.1) & (vp <= 4.5)
        picks_out['z_m'] = zp[okp][::-1]
        picks_out['vs_ms'] = (vp[okp] * 1000.0)[::-1]
    v_mono = gaussian_filter1d(v_mono, sigma=2.8, mode='nearest')
    v_mono = np.minimum.accumulate(v_mono)

    v_curve_kms = np.interp(freqs, bf, v_mono, left=np.nan, right=np.nan).astype(np.float32)

    # Map tracked normal-dispersion curve to depth and shear velocity
    z_raw = (v_mono * 1000.0) / (2.0 * bf)
    vs_raw = v_mono / 0.92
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
