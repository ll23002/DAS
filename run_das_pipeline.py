import csv
import gc
import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "14")
import time

import matplotlib
matplotlib.use('Agg')
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter

from tsw_rtm.das_io import DASReader, DASFolderReader
from tsw_rtm.geometry import load_etesal_geometry
from tsw_rtm.borehole import (
    BOREHOLE_META,
    DOWNHOLE_LAYERS,
    LITHOLOGY_HORIZONS,
    WELL_CATALOG,
    rayleigh_vs_ratio,
    borehole_profile_on_grid,
    compute_borehole_vs30,
    borehole_harmonic_mean_vs,
    build_hybrid_vs_profile,
    project_wells_to_geometry,
    interpolate_water_table_along_x,
    interpolate_elevation_along_x,
    build_corridor_lava_fraction_grid,
)
from tsw_rtm.preprocessing import (
    bandpass_filter,
    decimate_time,
    detect_valid_channels,
    temporal_normalization,
    spectral_whitening,
    fk_filter
)
from tsw_rtm.interferometry import (
    compute_cross_correlation,
    build_virtual_shot_gather,
    full_green_function
)
from tsw_rtm.dispersion import (
    compute_kf_grid,
    compute_fv_spectrum,
    extract_dispersion_and_1d_profile,
    compute_vs30,
    build_layered_profile,
    layered_to_grid,
    compute_fs_spectrum,
    invert_rayleigh_dispersion_1d,
)
from tsw_rtm.doc_builder import build_das_guide_docx
from tsw_rtm.velocity_flood import generate_velocity_flood_models
from tsw_rtm.wave_energy import (
    quantify_2d_wave_energy_partition,
    quantify_real_das_fk_partition,
    save_wave_energy_csv,
    build_wave_energy_doc_rows
)
from tsw_rtm.wave_solver import WaveSolver2D, ricker_wavelet
from tsw_rtm.rtm_engine import TSWRTMEngine
from tsw_rtm.visualizer import (
    plot_etesal_cable_map,
    plot_das_raw_and_preprocessed,
    plot_virtual_shot_gather,
    plot_flood_models,
    plot_tsw_rtm_image,
    plot_tsw_rtm_comparison,
    save_wavefield_and_rtm_animation,
    plot_fk_spectra,
    plot_fk_spectra_batches,
    plot_ccf_and_green,
    plot_fk_dispersion_image_c,
    plot_fv_and_1d_profile,
    plot_depth_zoom_vs30,
    plot_borehole_local_validation,
    plot_fs_spectrum,
    plot_wave_energy_partition,
    plot_corridor_well_correlation,
    save_matrix_csv
)


def resample_gather_to_sim_dt(gather: np.ndarray, dt_orig: float, dt_sim: float, target_nt: int) -> np.ndarray:
    """Interpolates time axis of shot gather to numerical simulation dt."""
    nt_orig, n_rec = gather.shape
    t_orig = np.arange(nt_orig) * dt_orig
    t_sim = np.arange(target_nt) * dt_sim

    interp_func = interp1d(t_orig, gather, axis=0, kind='linear', bounds_error=False, fill_value=0.0)
    return interp_func(t_sim).astype(np.float32)


def compute_fk_power(data: np.ndarray, dt: float, dx: float):
    """
    Power spectrum |FFT2|^2 of (time, channel) data with a Hann taper in both axes.
    Returns (power[f>=0, k], freqs[f>=0], wavenumbers) with fixed FFT sizes (2^n) so files are comparable.
    """
    nt, nx = data.shape
    win = np.hanning(nt).astype(np.float32)[:, None] * np.hanning(nx).astype(np.float32)[None, :]
    windowed = (data.astype(np.float32, copy=False) - np.mean(data, axis=0, dtype=np.float32)) * win
    del win
    n_t = int(2 ** np.ceil(np.log2(nt)))
    n_x = int(2 ** np.ceil(np.log2(nx)))
    spec = np.fft.rfft(windowed, n=n_t, axis=0)[:n_t // 2, :].astype(np.complex64, copy=False)
    del windowed
    spec = np.fft.fftshift(np.fft.fft(spec, n=n_x, axis=1).astype(np.complex64, copy=False), axes=1)
    freqs = np.fft.fftfreq(n_t, d=dt)[:n_t // 2]
    ks = np.fft.fftshift(np.fft.fftfreq(n_x, d=dx))
    power = ((spec.real * spec.real + spec.imag * spec.imag) / np.float32(nt * nx)).astype(np.float32, copy=False)
    del spec
    return power, freqs, ks


def fk_metrics(power, freqs, ks, vmin, vmax, fmin, fmax):
    """Scalar F-K descriptors: fraction of band energy inside [vmin,vmax] and the +k / -k balance."""
    F, K = np.meshgrid(freqs, ks, indexing='ij')
    band = (F >= fmin) & (F <= fmax)
    with np.errstate(divide='ignore', invalid='ignore'):
        vapp = np.where(np.abs(K) > 0, F / np.abs(K), np.inf)
    inside = band & (vapp >= vmin) & (vapp <= vmax)
    tot = power[band].sum() + 1e-30
    pos_k = power[band & (K > 0)].sum()
    neg_k = power[band & (K < 0)].sum()
    return {
        "band_power": float(tot),
        "frac_in_velocity_window": float(power[inside].sum() / tot),
        "frac_slow_below_vmin": float(power[band & (vapp < vmin)].sum() / tot),
        "frac_fast_above_vmax": float(power[band & (vapp > vmax)].sum() / tot),
        "pos_k_over_neg_k": float(pos_k / (neg_k + 1e-30)),
    }


def build_velocity_model(nz: int, nx: int, dz: float, vm) -> tuple:
    """Two-block velocity model (sediment | rock) with a vertical fault at the center."""
    z = np.arange(nz)[:, None] * dz
    fault_x_idx = nx // 2
    base_vel = np.zeros((nz, nx), dtype=np.float32)
    v_sed = vm.sedimento_velocidad_ms + vm.sedimento_gradiente * z
    v_rock = vm.roca_velocidad_ms + vm.roca_gradiente * z
    left, right = (v_sed, v_rock) if vm.sedimento_a_la_izquierda else (v_rock, v_sed)
    base_vel[:, :fault_x_idx] = left
    base_vel[:, fault_x_idx:] = right
    fault_mask = np.zeros((nz, nx), dtype=bool)
    fault_mask[:, fault_x_idx] = True
    return base_vel, fault_mask, fault_x_idx


def _upscaled_borehole_cell_vs(z_centers_m: np.ndarray, dz: float) -> np.ndarray:
    """Backus / harmonic average Vs per finite-difference depth cell over the 0-50 m Down-Hole layers."""
    vs_cell = np.full(len(z_centers_m), np.nan, dtype=np.float64)
    for iz, zc in enumerate(z_centers_m):
        z0 = max(0.0, float(zc) - 0.5 * dz)
        z1 = min(50.0, float(zc) + 0.5 * dz)
        if z1 <= z0 or z0 >= 50.0:
            continue
        vs_cell[iz] = borehole_harmonic_mean_vs(z0, z1)
    return vs_cell


def build_pseudo2d_velocity_model(
    nz: int,
    nx: int,
    dx_sim: float,
    dz_sim: float,
    dx_ch: float,
    win_spectra: list,
    win_centers_m: list,
    fk_f_win: np.ndarray,
    fk_k_win: np.ndarray,
    ignore_freqs: list,
    ignore_bw: float,
    pozo_on: bool,
    cr_ratio: float,
    fallback_depth_m: np.ndarray,
    fallback_vs_ms: np.ndarray,
    x_bh_m: float = None,
    anchor_decay_m: float = 4000.0,
) -> tuple:
    """
    Constructs a data-driven pseudo-2D Vs(x, z) section from sliding-window F-V dispersion
    profiles along the DAS line, anchored in the shallow zone to Backus-upscaled Down-Hole
    velocities near Santa Agueda with Gaussian lateral decay (anchor_decay_m) when pozo_on=True.
    Also identifies the strongest lateral gradient horizon.
    """
    z_grid = np.arange(nz, dtype=np.float64) * dz_sim
    col_profiles = []
    valid_x_m = []

    bh_cell_vs = _upscaled_borehole_cell_vs(z_grid, dz_sim) if pozo_on else None

    for w_spec, x_ctr_m in zip(win_spectra, win_centers_m):
        w_clean = w_spec.copy()
        if ignore_freqs:
            for f_ign in ignore_freqs:
                w_clean[np.abs(fk_f_win - float(f_ign)) <= ignore_bw, :] = 0.0
        p_fv_w, f_w, v_w = compute_fv_spectrum(
            w_clean, fk_f_win, fk_k_win, fmin=1.0, fmax=95.0, vmin_kms=0.15, vmax_kms=4.0, nv=220
        )
        _, z_cont, vs_cont_kms, z_min_w, _ = extract_dispersion_and_1d_profile(
            p_fv_w, f_w, v_w, depth_max_m=float(nz * dz_sim),
            dx_m=dx_ch, aperture_m=600.0 * dx_ch, cr_vs_ratio=cr_ratio
        )
        vs_cap = min(2850.0, 1.15 * float(np.max(fallback_vs_ms)))
        vs_col = np.clip(np.interp(z_grid, z_cont, vs_cont_kms * 1000.0), 350.0, vs_cap)
        if bh_cell_vs is not None:
            if x_bh_m is not None and anchor_decay_m > 0.0:
                w_lat = float(np.exp(-0.5 * ((float(x_ctr_m) - float(x_bh_m)) / float(anchor_decay_m)) ** 2))
            else:
                w_lat = 1.0
            if w_lat >= 0.02:
                z_anchor = min(max(float(z_min_w), 12.0), 32.0)
                z_end = min(48.0, z_anchor + 14.0)
                fin = np.isfinite(bh_cell_vs)
                w_vert = np.zeros_like(z_grid)
                w_vert[z_grid <= z_anchor] = 1.0
                tr = (z_grid > z_anchor) & (z_grid <= z_end)
                if np.any(tr):
                    w_vert[tr] = 1.0 - 0.5 * (1.0 - np.cos(np.pi * (z_grid[tr] - z_anchor) / (z_end - z_anchor)))
                w_eff = w_lat * w_vert
                vs_col[fin] = (1.0 - w_eff[fin]) * vs_col[fin] + w_eff[fin] * bh_cell_vs[fin]
        col_profiles.append(vs_col)
        valid_x_m.append(float(x_ctr_m))

    if not col_profiles:
        vs_1d = np.interp(z_grid, fallback_depth_m, fallback_vs_ms)
        base_vel = np.repeat(vs_1d[:, None], nx, axis=1).astype(np.float32)
    else:
        prof_mat = np.column_stack(col_profiles)  # (nz, n_win)
        x_grid_m = np.arange(nx, dtype=np.float64) * dx_sim
        base_2d = np.empty((nz, nx), dtype=np.float64)
        for iz in range(nz):
            base_2d[iz, :] = np.interp(x_grid_m, valid_x_m, prof_mat[iz, :])
        base_2d = gaussian_filter(base_2d, sigma=(1.2, 16.0), mode="nearest")
        base_vel = base_2d.astype(np.float32)

    # Identify strongest lateral velocity contrast column in interior [38%, 75%] so pre_mask >= 33% always has receivers
    i_lo = max(25, int(0.38 * nx))
    i_hi = min(nx - 25, int(0.75 * nx))
    iz_top = max(5, min(nz, int(round(400.0 / dz_sim))))
    lat_grad = np.sum(np.abs(np.gradient(base_vel[:iz_top, :], axis=1)), axis=0)
    fault_x_idx = int(i_lo + np.argmax(lat_grad[i_lo:i_hi])) if i_hi > i_lo else (nx // 2)
    sed_is_left = bool(np.mean(base_vel[:iz_top, :fault_x_idx]) <= np.mean(base_vel[:iz_top, fault_x_idx:]))

    fault_mask = np.zeros((nz, nx), dtype=bool)
    fault_mask[:, fault_x_idx] = True
    return base_vel, fault_mask, fault_x_idx, sed_is_left


def build_calibrated_elastic_fields(
    vs_model: np.ndarray,
    dz_sim: float,
    vm,
    pozo_on: bool = True,
    x_grid_m: np.ndarray = None,
    s_start_m: float = 0.0,
    projected_wells: list = None,
    vp_vs_unsat: float = 1.85,
) -> tuple:
    """
    Constructs depth- and corridor-calibrated 2D Vp(x, z), rho(x, z), Vp/Vs(x, z), and z_NF(x).
    When corridor wells are provided, Vp/Vs transitions across the interpolated water table
    z_NF(x) and reduces toward vp_vs_unsat in mapped volcanic lava packages.
    """
    nz, nx = vs_model.shape
    z_1d = np.arange(nz, dtype=np.float64) * float(dz_sim)
    z = z_1d[:, None]
    x_ax = np.asarray(x_grid_m, dtype=np.float64) if x_grid_m is not None else np.arange(nx, dtype=np.float64)

    if pozo_on and projected_wells and any(pw.get("is_corridor", False) for pw in projected_wells):
        z_nf_x = interpolate_water_table_along_x(x_ax, s_start_m, projected_wells)
        lava_frac = build_corridor_lava_fraction_grid(x_ax, z_1d, s_start_m, projected_wells)

        w_shallow = 0.5 * (1.0 - np.tanh((z - 280.0) / 140.0))
        w_sat = 0.5 * (1.0 + np.tanh((z - z_nf_x[None, :]) / 8.0))
        vp_vs_uns = max(1.45, float(vp_vs_unsat))
        vp_vs_sat = float(vm.vp_vs_sedimento) * (1.0 - lava_frac) + vp_vs_uns * lava_frac
        vp_vs_near = vp_vs_uns + (vp_vs_sat - vp_vs_uns) * w_sat
        vp_vs_2d = np.maximum(float(vm.vp_vs_roca) + (vp_vs_near - float(vm.vp_vs_roca)) * w_shallow, 1.45).astype(np.float32)

        vp_model = (vs_model * vp_vs_2d).astype(np.float32)
        rho_gardner = (310.0 * (vp_model ** 0.25)).astype(np.float32)
        rho_near = (float(vm.densidad_superficie_kgm3) * (1.0 - 0.5 * lava_frac) + 2550.0 * (0.5 * lava_frac)).astype(np.float32)
        rho_model = (rho_gardner + (rho_near - rho_gardner) * w_shallow.astype(np.float32)).astype(np.float32)
    elif pozo_on:
        z_f = z.astype(np.float32)
        w_shallow = 0.5 * (1.0 - np.tanh((z_f - np.float32(280.0)) / np.float32(140.0)))
        vp_vs_col = np.float32(vm.vp_vs_roca) + (np.float32(vm.vp_vs_sedimento) - np.float32(vm.vp_vs_roca)) * w_shallow
        vp_vs_2d = np.repeat(vp_vs_col, nx, axis=1).astype(np.float32)
        vp_model = (vs_model * vp_vs_2d).astype(np.float32)
        rho_gardner = (310.0 * (vp_model ** 0.25)).astype(np.float32)
        rho_shallow = np.float32(vm.densidad_superficie_kgm3)
        rho_model = (rho_gardner + (rho_shallow - rho_gardner) * w_shallow).astype(np.float32)
        z_nf_x = np.full(nx, 28.0, dtype=np.float64)
    else:
        vp_vs_2d = np.full((nz, nx), 1.73, dtype=np.float32)
        vp_model = (vs_model * vp_vs_2d).astype(np.float32)
        rho_model = (310.0 * (vp_model ** 0.25)).astype(np.float32)
        z_nf_x = np.full(nx, 28.0, dtype=np.float64)

    return vp_model, rho_model, vp_vs_2d, z_nf_x


def run_pipeline(cfg):
    real = cfg.real
    output_dir = real.resultados
    os.makedirs(f"{output_dir}/csv", exist_ok=True)

    channel_start = real.cable.canal_inicial
    num_channels = real.cable.num_canales
    target_fs = real.filtrado.frecuencia_muestreo_hz
    fmin = real.filtrado.frecuencia_min_hz
    fmax = real.filtrado.frecuencia_max_hz
    max_lag_s = real.correlacion.retardo_max_s
    fk_vmin = real.filtro_fk.velocidad_min_ms
    fk_vmax = real.filtro_fk.velocidad_max_ms
    wf_offset = real.correlacion.offset_forma_onda_km
    wf_offset = None if wf_offset == "auto" else float(wf_offset)

    input_path = os.path.expanduser(real.datos)
    is_folder = os.path.isdir(input_path)
    print(f"\nProcesando datos DAS: {input_path}")
    print(f"Canales: [{channel_start} : {channel_start + num_channels}]")

    if is_folder:
        folder_reader = DASFolderReader(input_path)
        metadata = folder_reader.metadata
        file_list = folder_reader.file_list
    else:
        metadata = DASReader(input_path).metadata
        file_list = [input_path]
    if real.max_archivos is not None:
        file_list = file_list[:real.max_archivos]

    dx_fiber = float(metadata.dx)
    fs_orig = float(metadata.sampling_rate)

    geom_dir = getattr(real.cable, "archivo_geometria", None)
    use_opgw = bool(getattr(real.cable, "corregir_dx_opgw", True))
    geom = None
    if geom_dir:
        geom_path = os.path.expanduser(str(geom_dir))
        if os.path.exists(geom_path):
            geom = load_etesal_geometry(geom_path, n_channels_total=metadata.num_channels, dx_fiber=dx_fiber)

    if geom is not None and use_opgw:
        dx, slack_factor = geom.effective_dx_ground(channel_start, num_channels)
    else:
        dx, slack_factor = dx_fiber, 1.0

    pozo_cfg = getattr(real, "pozo", None)
    pozo_on = bool(getattr(pozo_cfg, "habilitar", True))
    multi_pozo_on = bool(getattr(pozo_cfg, "usar_multi_pozos", True))
    inv_on = bool(getattr(pozo_cfg, "inversion_dispersion", True))
    inv_dom_on = bool(getattr(pozo_cfg, "inversion_por_dominios", True))
    anchor_decay_m = float(getattr(pozo_cfg, "radio_anclaje_downhole_m", 4000.0))
    vp_vs_unsat = float(getattr(pozo_cfg, "vp_vs_no_saturado", 1.85))

    print(f"Archivos a procesar: {len(file_list)}")
    print(f"Fs={fs_orig} Hz, dx_fibra={dx_fiber:.3f} m, dx_terreno={dx:.3f} m (factor OPGW={slack_factor:.4f}), canales={metadata.num_channels}")

    bh_proj = None
    projected_wells = []
    s_win_start_m = 0.0
    s_win_end_m = float(num_channels * dx)
    loc_c0, loc_c1 = 0, min(num_channels, 800)
    sons_c0, sons_c1 = None, None
    bends_in_window = []
    if geom is not None:
        s_win_start_m = float(geom.channel_to_ground_distance(channel_start))
        s_win_end_m = float(geom.channel_to_ground_distance(channel_start + num_channels - 1))
        bends_in_window = [
            b for b in geom.detect_bends(15.0)
            if s_win_start_m <= float(b["s_ground_m"]) <= s_win_end_m
        ]
        bh_proj = geom.project_point_to_cable(BOREHOLE_META["lat"], BOREHOLE_META["lon"])
        loc_mid = int(round(bh_proj["approx_channel"])) - channel_start
        half_w = min(400, num_channels // 2)
        loc_c0 = max(0, min(num_channels - 2 * half_w, loc_mid - half_w))
        loc_c1 = min(num_channels, loc_c0 + 2 * half_w)

        if multi_pozo_on:
            projected_wells = project_wells_to_geometry(geom)
            with open(f"{output_dir}/csv/0_catalogo_pozos.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=[
                    "well_id", "nombre", "rol", "tipo_dato", "lat", "lon", "elev_msnm",
                    "prof_m", "nf_m", "dist_cable_m", "lado", "s_km", "ch_aprox",
                    "pct_lava", "techo_lava_m", "fosil_marino",
                ])
                w.writeheader()
                for pw in projected_wells:
                    well_obj = pw["well"]
                    w.writerow({
                        "well_id": well_obj.well_id,
                        "nombre": well_obj.name,
                        "rol": well_obj.role,
                        "tipo_dato": well_obj.data_type,
                        "lat": f"{well_obj.lat:.6f}",
                        "lon": f"{well_obj.lon:.6f}",
                        "elev_msnm": f"{well_obj.elevation_m:.1f}" if well_obj.elevation_m is not None else "",
                        "prof_m": f"{well_obj.total_depth_m:.2f}",
                        "nf_m": f"{well_obj.water_table_m:.2f}" if well_obj.water_table_m is not None else "",
                        "dist_cable_m": f"{pw['dist_m']:.0f}",
                        "lado": pw["side"],
                        "s_km": f"{pw['s_km']:.2f}",
                        "ch_aprox": f"{pw['approx_channel']:.0f}",
                        "pct_lava": f"{well_obj.lava_fraction_pct:.1f}",
                        "techo_lava_m": f"{well_obj.top_lava_m:.2f}" if well_obj.top_lava_m is not None else "",
                        "fosil_marino": "SI" if well_obj.has_marine_fossils else "NO",
                    })
            n_corr = sum(1 for pw in projected_wells if pw["is_corridor"])
            print(f"Catálogo multi-pozo cargado: {len(projected_wells)} pozos ({n_corr} en corredor <= 2.5 km, {len(projected_wells) - n_corr} control regional)")
            if pozo_on and s_win_end_m >= 16500.0:
                c_s0 = max(0, int(round(geom.ground_distance_to_channel(15000.0))) - channel_start)
                if num_channels - c_s0 >= 400:
                    sons_c0, sons_c1 = c_s0, num_channels
                    print(f"Ventana dominio NE Sonsonate/Izalco activada: ch {channel_start + sons_c0}-{channel_start + sons_c1 - 1}")

        print(
            f"Pozo Acajutla: a {bh_proj['dist_m']:.0f} m del trazado (s={bh_proj['s_ground_m']/1000:.2f} km, "
            f"ch ~{bh_proj['approx_channel']:.0f}); ventana local ch {channel_start + loc_c0}-{channel_start + loc_c1}"
        )
        plot_etesal_cable_map(
            geom=geom,
            ch_start=channel_start,
            num_channels=num_channels,
            borehole_meta=BOREHOLE_META,
            borehole_proj=bh_proj,
            save_path=f"{output_dir}/0_mapa_cable_etesal_pozo.png",
            projected_wells=projected_wells if multi_pozo_on else None,
        )

    vm_cfg = real.modelo_velocidad
    win_w = min(int(getattr(vm_cfg, "ventana_2d_canales", 600)), num_channels)
    win_step = max(150, win_w // 2)
    win_slices = [(c0, min(c0 + win_w, num_channels)) for c0 in range(0, max(1, num_channels - win_w + 1), win_step)]
    if win_slices and win_slices[-1][1] < num_channels and num_channels >= win_w:
        win_slices.append((num_channels - win_w, num_channels))
    win_accum = [None] * len(win_slices)
    win_f_axis = None
    win_k_axis = None
    fk_local_accum = None
    fk_local_f = None
    fk_local_k = None
    fk_sons_accum = None
    fk_sons_f = None
    fk_sons_k = None
    qc_diag = None
    qc_opgw_summary = []
    qc_valid_first = None
    qc_valid_counts = []

    n_srcs = real.correlacion.num_fuentes_virtuales
    v_src_local_indices = list(np.linspace(20, num_channels // 4, n_srcs, dtype=int))
    rec_local_indices = np.arange(num_channels // 3, num_channels - 20, real.correlacion.receptores_paso)

    stacked_ccfs = {src_idx: None for src_idx in v_src_local_indices}
    lags_axis = None
    dt_proc = 1.0 / target_fs
    qc_saved = False
    fk_store, fk_bb_batch_store, fk_rows = [], [], []
    fk_bb_accum = None
    fk_f_bb_axis = None
    fk_k_bb_axis = None

    t_stack_start = time.time()
    for f_idx, fpath in enumerate(file_list):
        fname = os.path.basename(fpath)
        print(f"  [{f_idx + 1}/{len(file_list)}] {fname}")
        reader = DASReader(fpath)
        raw_data, time_raw, _ = reader.read_window(
            channel_min=channel_start,
            channel_max=channel_start + num_channels
        )

        dec_data, dt_proc, fs_proc = decimate_time(raw_data, fs_orig, target_fs=target_fs)
        bp_data = bandpass_filter(dec_data, fs=fs_proc, fmin=fmin, fmax=fmax)
        valid_mask = detect_valid_channels(bp_data)
        norm_data = temporal_normalization(bp_data, method='1bit', valid_mask=valid_mask)
        white_data = spectral_whitening(
            norm_data, fs=fs_proc, fmin=fmin, fmax=fmax,
            water_level=0.05, valid_mask=valid_mask
        )
        n_valid_cur = int(np.sum(valid_mask))
        qc_valid_counts.append(n_valid_cur)
        if f_idx == 0:
            qc_valid_first = n_valid_cur
            print(f"    QC canales: {n_valid_cur}/{num_channels} válidos, {num_channels - n_valid_cur} enmascarados")
            if geom is not None:
                qc_diag = geom.classify_qc_channels(np.arange(channel_start, channel_start + num_channels), valid_mask)
                qc_opgw_summary = qc_diag["summary"]
                with open(f"{output_dir}/csv/1c_qc_opgw_diagnostics.csv", "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=["categoria", "canales", "porcentaje"])
                    w.writeheader()
                    w.writerows(qc_opgw_summary)
                for row in qc_opgw_summary:
                    if row["canales"] > 0:
                        print(f"      - {row['categoria']}: {row['canales']} ({row['porcentaje']:.1f}%)")

        fk_pow, fk_f, fk_k = compute_fk_power(bp_data, dt=dt_proc, dx=dx)
        fk_store.append((fname, fk_pow, fk_f, fk_k))

        # Broadband decimation for dispersion spectra and high-frequency display (Nyquist = 125 Hz)
        dec_bb, dt_bb, fs_bb = decimate_time(raw_data, fs_orig, target_fs=250.0)
        bp_bb = bandpass_filter(dec_bb, fs=fs_bb, fmin=0.8, fmax=98.0)
        fk_pow_bb, fk_f_bb, fk_k_bb = compute_fk_power(bp_bb, dt=dt_bb, dx=dx)
        if fk_bb_accum is None:
            fk_bb_accum = fk_pow_bb.copy()
            fk_f_bb_axis, fk_k_bb_axis = fk_f_bb, fk_k_bb
        else:
            fk_bb_accum += fk_pow_bb
        f_batch_mask = fk_f_bb <= 26.0
        fk_bb_batch_store.append((fname, fk_pow_bb[f_batch_mask, :].copy(), fk_f_bb[f_batch_mask], fk_k_bb))

        if pozo_on:
            lp_bb, lf_bb, lk_bb = compute_fk_power(bp_bb[:, loc_c0:loc_c1], dt=dt_bb, dx=dx)
            if fk_local_accum is None:
                fk_local_accum = lp_bb.copy()
                fk_local_f, fk_local_k = lf_bb, lk_bb
            else:
                fk_local_accum += lp_bb
            if sons_c0 is not None and sons_c1 is not None:
                sp_bb, sf_bb, sk_bb = compute_fk_power(bp_bb[:, sons_c0:sons_c1], dt=dt_bb, dx=dx)
                if fk_sons_accum is None:
                    fk_sons_accum = sp_bb.copy()
                    fk_sons_f, fk_sons_k = sf_bb, sk_bb
                else:
                    fk_sons_accum += sp_bb

        if getattr(vm_cfg, "origen_modelo", "manual") == "datos":
            for wi, (w0, w1) in enumerate(win_slices):
                wp_bb, wf_bb, wk_bb = compute_fk_power(bp_bb[:, w0:w1], dt=dt_bb, dx=dx)
                if win_accum[wi] is None:
                    win_accum[wi] = wp_bb.copy()
                    win_f_axis, win_k_axis = wf_bb, wk_bb
                else:
                    win_accum[wi] += wp_bb

        m = fk_metrics(fk_pow, fk_f, fk_k, fk_vmin, fk_vmax, fmin, fmax)
        m.update({
            "file": fname,
            "timestamp": reader.metadata.timestamp,
            "raw_peak_abs": float(np.max(np.abs(raw_data))),
            "raw_rms": float(np.sqrt(np.mean(raw_data ** 2))),
            "peak_over_rms": float(np.max(np.abs(raw_data)) / (np.sqrt(np.mean(raw_data ** 2)) + 1e-30)),
        })
        fk_rows.append(m)
        save_matrix_csv(f"{output_dir}/csv/6_fk_file{f_idx}.csv", 10 * np.log10(fk_pow + 1e-30), fk_f, fk_k,
                        "freq_Hz", "wavenumber_1_per_m")

        if not qc_saved:
            time_proc = np.arange(len(white_data)) * dt_proc
            total_dur = min(float(time_raw[-1]), float(time_proc[-1]))
            qc_start_s = 2.0 if total_dur >= 4.0 else 0.0
            qc_end_s = min(qc_start_s + 2.0, total_dur)
            raw_i0 = int(round(qc_start_s * fs_orig))
            raw_i1 = min(int(round(qc_end_s * fs_orig)), len(time_raw))
            proc_i0 = int(round(qc_start_s * fs_proc))
            proc_i1 = min(int(round(qc_end_s * fs_proc)), len(time_proc))
            dist_rel_qc = np.arange(num_channels) * dx
            plot_das_raw_and_preprocessed(
                raw_data=raw_data[raw_i0:raw_i1, :],
                proc_data=white_data[proc_i0:proc_i1, :],
                time_raw=time_raw[raw_i0:raw_i1],
                time_proc=time_proc[proc_i0:proc_i1],
                distance_axis=dist_rel_qc,
                save_path=f"{output_dir}/1_das_qc_preprocessing.png"
            )
            save_matrix_csv(f"{output_dir}/csv/1a_raw_das.csv", raw_data[raw_i0:raw_i1, :], time_raw[raw_i0:raw_i1],
                            dist_rel_qc, "time_s", "distance_m")
            save_matrix_csv(f"{output_dir}/csv/1b_preprocessed_das.csv", white_data[proc_i0:proc_i1, :],
                            time_proc[proc_i0:proc_i1], dist_rel_qc, "time_s", "distance_m")
            qc_saved = True

        if f_idx == 0 and any(not valid_mask[s] for s in v_src_local_indices) and np.any(valid_mask):
            valid_indices = np.where(valid_mask)[0]
            pre_rec = valid_indices[valid_indices < rec_local_indices[0]]
            pool = pre_rec if len(pre_rec) >= len(v_src_local_indices) else valid_indices
            used = {int(s) for s in v_src_local_indices if valid_mask[s]}
            updated = []
            for s in v_src_local_indices:
                if valid_mask[s]:
                    updated.append(int(s))
                else:
                    avail = [int(c) for c in pool if int(c) not in used]
                    chosen = min(avail, key=lambda c: abs(c - int(s))) if avail else int(pool[np.argmin(np.abs(pool - s))])
                    used.add(chosen)
                    updated.append(chosen)
            v_src_local_indices = updated
            stacked_ccfs = {src_idx: None for src_idx in v_src_local_indices}
            print(f"    Fuentes virtuales reubicadas a canales válidos: {[channel_start + s for s in v_src_local_indices]}")

        for src_local in v_src_local_indices:
            ccf, lags = compute_cross_correlation(
                data=white_data,
                source_channel_idx=src_local,
                max_lag_seconds=max_lag_s,
                dt=dt_proc,
                receiver_indices=rec_local_indices
            )
            if stacked_ccfs[src_local] is None:
                stacked_ccfs[src_local] = ccf
                lags_axis = lags
            else:
                stacked_ccfs[src_local] += ccf

        del raw_data, dec_data, bp_data, norm_data, white_data, dec_bb, bp_bb, fk_pow_bb
        gc.collect()

    plot_fk_spectra(
        spectra=[s[1] for s in fk_store], freqs=fk_store[0][2], wavenumbers=fk_store[0][3],
        titles=[s[0] for s in fk_store], save_path=f"{output_dir}/6_fk_per_file.png", fmax_plot=fmax + 1.0,
        vlines=(fk_vmin, fk_vmax)
    )
    # Batch F-K spectra for Word document displayed up to 25 Hz
    plot_fk_spectra_batches(
        spectra=[s[1] for s in fk_bb_batch_store], freqs=fk_bb_batch_store[0][2], wavenumbers=fk_bb_batch_store[0][3],
        titles=[s[0] for s in fk_bb_batch_store], save_prefix=f"{output_dir}/6_fk", fmax_plot=25.0,
        vlines=(fk_vmin, fk_vmax), batch_size=3
    )
    del fk_store, fk_bb_batch_store
    gc.collect()

    with open(f"{output_dir}/csv/6_fk_metrics_per_file.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fk_rows[0].keys()))
        w.writeheader()
        w.writerows(fk_rows)

    # 2.1, 2.2, 2.3 Dispersion Analysis: F-K Image C, F-V with 1D profile, zoom 400 m Vs30, F-S
    print("Calculando espectros de dispersión en banda ancha (F-K imagen c, F-V con 1D, zoom 400 m Vs30, F-S)...")
    fk_bb_accum /= np.float32(max(len(file_list), 1))
    mean_fk_bb = fk_bb_accum

    ignore_freqs = real.filtrado.frecuencias_ignorar_hz
    if ignore_freqs:
        half_bw = float(real.filtrado.ancho_banda_ignorar_hz)
        for f_ign in ignore_freqs:
            mean_fk_bb[np.abs(fk_f_bb_axis - float(f_ign)) <= half_bw, :] = 0.0
        print(f"  Frecuencias ignoradas (+/- {half_bw:g} Hz): {ignore_freqs}")

    # Numeral 2.1: Image c (k vs f, up to 100 Hz)
    p_kf, f_sel_c, k_sel_km = compute_kf_grid(
        mean_fk_bb, fk_f_bb_axis, fk_k_bb_axis, fmax=100.0, kmax_km=25.0
    )
    plot_fk_dispersion_image_c(f_sel_c, k_sel_km, p_kf, save_path=f"{output_dir}/2_1_fk_dispersion_c.png")
    save_matrix_csv(f"{output_dir}/csv/2_1_fk_dispersion_c.csv", p_kf, k_sel_km, f_sel_c, "wavenumber_1_per_km", "freq_Hz")

    # 2.2, 2.3 Dispersion Analysis: F-V with Rayleigh inversion & Borehole calibration, zoom 400 m Vs30, F-S
    cr_ratio = rayleigh_vs_ratio(0.40) if pozo_on else 0.92
    p_fv, f_sel_v, v_kms = compute_fv_spectrum(
        mean_fk_bb, fk_f_bb_axis, fk_k_bb_axis, fmin=1.0, fmax=95.0, vmin_kms=0.15, vmax_kms=4.0, nv=220
    )
    picks = {}
    v_curve, depth_cont, vs_cont, z_min_resolved, z_max_resolved = extract_dispersion_and_1d_profile(
        p_fv, f_sel_v, v_kms, depth_max_m=1000.0, dx_m=dx, aperture_m=num_channels * dx,
        picks_out=picks, cr_vs_ratio=cr_ratio
    )
    # Perfil de capas derivado directamente de las picas crudas (sin suavizado)
    layer_edges, layer_vs = None, None
    if len(picks.get('z_m', [])) >= 3:
        layer_edges, layer_vs = build_layered_profile(picks['z_m'], picks['vs_ms'], depth_max_m=1000.0)
        depth_m = np.linspace(0.0, 1000.0, 2001)
        vs_kms = layered_to_grid(layer_edges, layer_vs, depth_m) / 1000.0
        print("  Capas DAS (z_inicio-z_fin m: Vs m/s): " + "; ".join(
            f"{a:.0f}-{b:.0f}: {v:.0f}" for a, b, v in zip(layer_edges[:-1], layer_edges[1:], layer_vs)))
    else:
        depth_m, vs_kms = depth_cont, vs_cont

    inv_res = None
    if inv_on:
        print("Ejecutando inversión 1D no lineal de dispersión de Rayleigh (permitiendo inversiones LVZ)...")
        t_inv = time.time()
        inv_res = invert_rayleigh_dispersion_1d(
            f_sel_v, v_curve * 1000.0, depth_max_m=1000.0, use_borehole_prior=pozo_on
        )
        print(
            f"  Inversión Rayleigh completada en {time.time() - t_inv:.1f} s | "
            f"RMS({inv_res.f_fit_min_hz:.1f}-{inv_res.f_fit_max_hz:.1f} Hz) = {inv_res.rms_misfit_ms:.1f} m/s"
        )
        print("  Capas invertidas (z m: Vs m/s): " + "; ".join(
            f"{a:.0f}-{b:.0f}: {v:.0f}" for a, b, v in zip(inv_res.edges_m[:-1], inv_res.edges_m[1:], inv_res.vs_layers_ms)))

    bh_vs, bh_vp, bh_rho, bh_nu = borehole_profile_on_grid(depth_m)
    vs30_bh, site_class_bh = compute_borehole_vs30()
    vs_hybrid_ms = None
    vs30_hybrid, site_class_hybrid = None, None
    if pozo_on:
        vs_hybrid_ms, vs30_hybrid, site_class_hybrid = build_hybrid_vs_profile(
            depth_m, vs_kms * 1000.0, z_min_resolved_m=z_min_resolved
        )

    plot_fv_and_1d_profile(
        f_sel_v, v_kms, p_fv, depth_m, vs_kms,
        save_path=f"{output_dir}/2_2_fv_and_1d_profile.png",
        v_curve_kms=v_curve,
        z_min_resolved=z_min_resolved,
        z_max_resolved=z_max_resolved,
        inv_result=inv_res,
        hybrid_vs_ms=vs_hybrid_ms,
    )
    save_matrix_csv(f"{output_dir}/csv/2_2_fv_spectrum.csv", p_fv, v_kms, f_sel_v, "velocity_km_per_s", "freq_Hz")

    # Numeral 2.2 c: Zoom 0-400 m and Vs30 comparison (Pozo vs Hybrid vs Pure DAS)
    vs30_val, site_class = compute_vs30(depth_m, vs_kms * 1000.0)
    print(f"  Vs30 DAS puro ({z_min_resolved:.1f}-{z_max_resolved:.1f} m resuelto): {vs30_val:.1f} m/s ({site_class})")
    if pozo_on:
        print(f"  Vs30 Pozo Acajutla (medido 0-30 m): {vs30_bh:.1f} m/s ({site_class_bh})")
        print(f"  Vs30 Híbrido calibrado (Pozo+DAS): {vs30_hybrid:.1f} m/s ({site_class_hybrid})")

    plot_depth_zoom_vs30(
        depth_m, vs_kms, vs30_val, site_class,
        save_path=f"{output_dir}/2_2_c_vs30_depth_zoom.png",
        z_min_resolved=z_min_resolved,
        z_max_resolved=z_max_resolved,
        borehole_z=depth_m if pozo_on else None,
        borehole_vs=bh_vs if pozo_on else None,
        hybrid_vs=vs_hybrid_ms if pozo_on else None,
        inverted_z=inv_res.z_grid_m if inv_res is not None else None,
        inverted_vs=inv_res.vs_grid_ms if inv_res is not None else None,
        vs30_borehole=vs30_bh if pozo_on else None,
        site_class_borehole=site_class_bh if pozo_on else None,
        vs30_hybrid=vs30_hybrid if pozo_on else None,
        site_class_hybrid=site_class_hybrid if pozo_on else None,
        litho_horizons=LITHOLOGY_HORIZONS if pozo_on else None,
    )

    vs_local_ms = None
    inv_acaj = None
    inv_sons = None
    vs_sons_ms = None
    vs30_sons_das = float("nan")
    site_class_sons_das = ""
    cr_ratio_sons = rayleigh_vs_ratio(0.32)

    if pozo_on and fk_local_accum is not None:
        mean_fk_loc = fk_local_accum / max(len(file_list), 1)
        if ignore_freqs:
            half_bw = float(real.filtrado.ancho_banda_ignorar_hz)
            for f_ign in ignore_freqs:
                mean_fk_loc[np.abs(fk_local_f - float(f_ign)) <= half_bw, :] = 0.0
        p_fv_l, f_l, v_l = compute_fv_spectrum(
            mean_fk_loc, fk_local_f, fk_local_k, fmin=1.0, fmax=95.0, vmin_kms=0.15, vmax_kms=4.0, nv=220
        )
        loc_picks = {}
        v_curve_acaj, d_l, vs_l_kms, _, _ = extract_dispersion_and_1d_profile(
            p_fv_l, f_l, v_l, depth_max_m=1000.0, dx_m=dx, aperture_m=(loc_c1 - loc_c0) * dx,
            picks_out=loc_picks, cr_vs_ratio=cr_ratio
        )
        if len(loc_picks.get('z_m', [])) >= 3:
            le, lv = build_layered_profile(loc_picks['z_m'], loc_picks['vs_ms'], depth_max_m=1000.0)
            vs_local_ms = layered_to_grid(le, lv, depth_m)
        else:
            vs_local_ms = np.interp(depth_m, d_l, vs_l_kms * 1000.0)

        if inv_on and inv_dom_on:
            print("Ejecutando inversión 1D Rayleigh para Dominio SW (Acajutla)...")
            t_ac = time.time()
            inv_acaj = invert_rayleigh_dispersion_1d(
                f_l, v_curve_acaj * 1000.0, depth_max_m=1000.0, use_borehole_prior=True,
                domain="acajutla", max_nfev=35,
            )
            print(
                f"  Dominio Acajutla ({time.time() - t_ac:.1f} s): RMS={inv_acaj.rms_misfit_ms:.1f} m/s "
                f"({inv_acaj.rms_rel_pct:.1f}%), Vs30={inv_acaj.vs30_ms:.1f} m/s"
            )

        if inv_on and inv_dom_on and fk_sons_accum is not None and sons_c0 is not None and sons_c1 is not None:
            mean_fk_sons = fk_sons_accum / max(len(file_list), 1)
            if ignore_freqs:
                half_bw = float(real.filtrado.ancho_banda_ignorar_hz)
                for f_ign in ignore_freqs:
                    mean_fk_sons[np.abs(fk_sons_f - float(f_ign)) <= half_bw, :] = 0.0
            p_fv_s, f_s, v_s = compute_fv_spectrum(
                mean_fk_sons, fk_sons_f, fk_sons_k, fmin=1.0, fmax=95.0, vmin_kms=0.15, vmax_kms=4.0, nv=220
            )
            sons_picks = {}
            v_curve_sons, d_s, vs_s_kms, _, _ = extract_dispersion_and_1d_profile(
                p_fv_s, f_s, v_s, depth_max_m=1000.0, dx_m=dx, aperture_m=(sons_c1 - sons_c0) * dx,
                picks_out=sons_picks, cr_vs_ratio=cr_ratio_sons
            )
            if len(sons_picks.get('z_m', [])) >= 3:
                le_s, lv_s = build_layered_profile(sons_picks['z_m'], sons_picks['vs_ms'], depth_max_m=1000.0)
                vs_sons_ms = layered_to_grid(le_s, lv_s, depth_m)
            else:
                vs_sons_ms = np.interp(depth_m, d_s, vs_s_kms * 1000.0)
            vs30_sons_das, site_class_sons_das = compute_vs30(depth_m, vs_sons_ms)

            print("Ejecutando inversión 1D Rayleigh para Dominio NE (Sonsonate/Izalco)...")
            t_sn = time.time()
            inv_sons = invert_rayleigh_dispersion_1d(
                f_s, v_curve_sons * 1000.0, depth_max_m=1000.0, use_borehole_prior=False,
                domain="sonsonate", max_nfev=35,
            )
            print(
                f"  Dominio Sonsonate ({time.time() - t_sn:.1f} s): RMS={inv_sons.rms_misfit_ms:.1f} m/s "
                f"({inv_sons.rms_rel_pct:.1f}%), Vs30={inv_sons.vs30_ms:.1f} m/s"
            )

        plot_borehole_local_validation(
            z_fine=depth_m,
            bh_vs=bh_vs,
            bh_nu=bh_nu,
            bh_vp=bh_vp,
            local_das_vs=vs_local_ms,
            hybrid_vs=vs_hybrid_ms,
            inv_z=inv_res.z_grid_m if inv_res is not None else None,
            inv_vs=inv_res.vs_grid_ms if inv_res is not None else None,
            litho_horizons=LITHOLOGY_HORIZONS,
            ch_local_range=(channel_start + loc_c0, channel_start + loc_c1),
            borehole_proj=bh_proj or {"dist_m": 1553.0, "approx_channel": 426.0},
            save_path=f"{output_dir}/2_2_d_borehole_local_validation.png",
            inv_acaj=inv_acaj,
            inv_sons=inv_sons,
            sons_das_vs=vs_sons_ms,
            sons_ch_range=(channel_start + sons_c0, channel_start + sons_c1 - 1) if (sons_c0 is not None and sons_c1 is not None) else None,
            corridor_wells=projected_wells if (multi_pozo_on and projected_wells) else None,
        )

    # Numeral 2.3: F-S
    p_fs, f_sel_s, s_skm = compute_fs_spectrum(
        mean_fk_bb, fk_f_bb_axis, fk_k_bb_axis, fmin=1.0, fmax=95.0, smin_skm=0.25, smax_skm=2.0
    )
    plot_fs_spectrum(f_sel_s, s_skm, p_fs, save_path=f"{output_dir}/2_3_fs_spectrum.png")
    save_matrix_csv(f"{output_dir}/csv/2_3_fs_spectrum.csv", p_fs, s_skm, f_sel_s, "slowness_s_per_km", "freq_Hz")
    del mean_fk_bb, fk_bb_accum, p_kf, p_fv, p_fs, fk_local_accum, fk_sons_accum
    gc.collect()

    n_files_done = len(file_list)
    for src_local in v_src_local_indices:
        stacked_ccfs[src_local] /= n_files_done
    print(f"Apilado completado en {time.time() - t_stack_start:.1f} s ({n_files_done} archivos)")

    print("Extrayendo funciones de Green empíricas...")
    virtual_gathers = []
    causal_greens = []
    dist_rel = np.arange(num_channels) * dx

    for v_idx, src_local in enumerate(v_src_local_indices):
        ccf_i = stacked_ccfs[src_local]
        vshot = build_virtual_shot_gather(
            ccfs=ccf_i,
            lags=lags_axis,
            source_idx=v_idx,
            source_channel=src_local,
            channel_coords_x=dist_rel,
            receiver_indices=rec_local_indices,
            branch="causal",
            take_derivative=True
        )
        filtered_gather = fk_filter(vshot.shot_gather, dt=vshot.dt, dx=dx * real.correlacion.receptores_paso,
                                    vmin=fk_vmin, vmax=fk_vmax)
        virtual_gathers.append(filtered_gather)

        offs_km = (dist_rel[rec_local_indices] - dist_rel[src_local]) / 1000.0
        green_full = full_green_function(ccf_i, lags_axis)
        causal_greens.append(green_full[lags_axis >= 0, :])
        plot_ccf_and_green(
            ccf=ccf_i, green=green_full, lags=lags_axis, offsets_km=offs_km,
            title=f"Source channel #{channel_start + src_local} ({n_files_done} files stacked)",
            save_path=f"{output_dir}/5_ccf_green_src{v_idx}.png",
            waveform_offset_km=wf_offset
        )
        save_matrix_csv(f"{output_dir}/csv/5_ccf_src{v_idx}.csv", ccf_i, lags_axis, offs_km, "lag_s", "offset_km")
        save_matrix_csv(f"{output_dir}/csv/5_green_src{v_idx}.csv", green_full, lags_axis, offs_km,
                        "lag_s", "offset_km")
        save_matrix_csv(f"{output_dir}/csv/2_virtual_shot_gather_fkfiltered_src{v_idx}.csv", filtered_gather,
                        np.arange(filtered_gather.shape[0]) * dt_proc, offs_km, "time_s", "offset_km")

    del stacked_ccfs
    gc.collect()

    offs_first = (dist_rel[rec_local_indices] - dist_rel[v_src_local_indices[0]]) / 1000.0
    time_first = np.arange(virtual_gathers[0].shape[0]) * dt_proc
    plot_virtual_shot_gather(
        gather=virtual_gathers[0],
        time_axis=time_first,
        offsets_km=offs_first,
        title=f"Stacked Virtual Shot Gather ({n_files_done} files, Source #{channel_start + v_src_local_indices[0]})",
        save_path=f"{output_dir}/2_virtual_shot_gather.png"
    )
    save_matrix_csv(f"{output_dir}/csv/2_virtual_shot_gather.csv", virtual_gathers[0], time_first, offs_first,
                    "time_s", "offset_km")

    print("Construyendo modelo de velocidad e inundaciones...")
    vm = real.modelo_velocidad
    nx = num_channels // 2
    nz = vm.num_celdas_profundidad
    dx_sim = dx * 2.0
    dz_sim = vm.paso_profundidad_m

    origen_modelo = getattr(vm, "origen_modelo", "manual")
    x_bh_rel_m = (float(bh_proj["s_ground_m"]) - s_win_start_m) if bh_proj is not None else None
    if origen_modelo == "datos" and win_f_axis is not None:
        win_centers_m = [0.5 * (w0 + w1) * dx for (w0, w1) in win_slices]
        mean_wins = [wa / np.float32(n_files_done) for wa in win_accum]
        del win_accum
        prof_for_2d = vs_hybrid_ms if vs_hybrid_ms is not None else (vs_kms * 1000.0)
        base_vel, fault_mask, fault_x_idx, sed_is_left = build_pseudo2d_velocity_model(
            nz=nz, nx=nx, dx_sim=dx_sim, dz_sim=dz_sim, dx_ch=dx,
            win_spectra=mean_wins, win_centers_m=win_centers_m,
            fk_f_win=win_f_axis, fk_k_win=win_k_axis,
            ignore_freqs=list(ignore_freqs or []),
            ignore_bw=float(real.filtrado.ancho_banda_ignorar_hz),
            pozo_on=pozo_on, cr_ratio=cr_ratio,
            fallback_depth_m=depth_m, fallback_vs_ms=prof_for_2d,
            x_bh_m=x_bh_rel_m, anchor_decay_m=anchor_decay_m,
        )
        del mean_wins
        fault_label = "Máximo gradiente lateral"
        print(
            f"  Modelo pseudo-2D real ({len(win_slices)} ventanas): Vs min={base_vel.min():.0f} m/s, "
            f"max={base_vel.max():.0f} m/s; máximo gradiente en x={fault_x_idx * dx_sim / 1000.0:.2f} km"
        )
    else:
        del win_accum
        base_vel, fault_mask, fault_x_idx = build_velocity_model(nz, nx, dz_sim, vm)
        sed_is_left = bool(vm.sedimento_a_la_izquierda)
        fault_label = "Falla supuesta"
    gc.collect()

    x_sim_m = np.arange(nx, dtype=np.float64) * dx_sim
    flood_models = generate_velocity_flood_models(
        base_model=base_vel,
        fault_x_idx=fault_x_idx,
        sediment_is_left=sed_is_left,
        flood_offset_cells=vm.celdas_inundacion
    )
    vp_model, rho_model, vp_vs_2d, z_nf_x = build_calibrated_elastic_fields(
        base_vel, dz_sim=dz_sim, vm=vm, pozo_on=pozo_on,
        x_grid_m=x_sim_m, s_start_m=s_win_start_m,
        projected_wells=projected_wells if multi_pozo_on else None,
        vp_vs_unsat=vp_vs_unsat,
    )
    vp_flood = generate_velocity_flood_models(
        base_model=vp_model, fault_x_idx=fault_x_idx,
        sediment_is_left=sed_is_left, flood_offset_cells=vm.celdas_inundacion
    )
    rho_flood = generate_velocity_flood_models(
        base_model=rho_model, fault_x_idx=fault_x_idx,
        sediment_is_left=sed_is_left, flood_offset_cells=vm.celdas_inundacion
    )

    plot_flood_models(
        true_vel=base_vel,
        sed_flood=flood_models.sediment_flood,
        rock_flood=flood_models.rock_flood,
        dx=dx_sim,
        dz=dz_sim,
        fault_x_idx=fault_x_idx,
        save_path=f"{output_dir}/3_das_flood_models.png",
        fault_label=fault_label
    )
    for name, model in (("true_vel", base_vel), ("sediment_flood", flood_models.sediment_flood),
                        ("rock_flood", flood_models.rock_flood), ("vp_vs_2d", vp_vs_2d)):
        save_matrix_csv(f"{output_dir}/csv/3_{name}.csv", model, np.arange(nz) * dz_sim / 1000.0,
                        np.arange(nx) * dx_sim / 1000.0, "depth_km", "distance_km")

    mig = real.migracion
    dt_sim = mig.paso_tiempo_s
    sim_nt = int(round(max_lag_s / dt_sim))
    tipo_solver = getattr(mig, "tipo_solver", "acustico")
    formato_anim = getattr(mig, "formato_animacion", "gif" if getattr(mig, "generar_gif", True) else "ninguno")
    solvers_to_run = ["acustico", "elastico"] if tipo_solver == "ambos" else [tipo_solver]

    solver = WaveSolver2D(nx=nx, nz=nz, dx=dx_sim, dz=dz_sim, dt=dt_sim, n_sponge=mig.celdas_esponja)
    _, cfl_msg = solver.check_stability(float(base_vel.max()), float(base_vel.min()), fmax)
    print(f"Estabilidad numérica (acústico): {cfl_msg}")
    cfl_el_msg = ""
    if "elastico" in solvers_to_run:
        _, cfl_el_msg = solver.check_stability_elastic(
            float(base_vel.max()), float(base_vel.min()), fmax,
            max_vp=float(vp_model.max()), rayleigh_ratio=cr_ratio
        )
        print(f"Estabilidad numérica (elástico): {cfl_el_msg}")

    src_sim_ix = [int(round(s / 2)) for s in v_src_local_indices]
    rec_sim_ix = np.array([int(round(r / 2)) for r in rec_local_indices], dtype=int)
    src_sim_iz = [2] * len(src_sim_ix)

    resampled_gathers = [
        resample_gather_to_sim_dt(g, dt_orig=dt_proc, dt_sim=dt_sim, target_nt=sim_nt)
        for g in virtual_gathers
    ]

    src_wave, _ = ricker_wavelet(f0=mig.frecuencia_ricker_hz, dt=dt_sim, t_length=max_lag_s)
    source_waveforms = [src_wave] * len(src_sim_ix)
    probe_src_ix = max(mig.celdas_esponja + 14, min(fault_x_idx - 16, src_sim_ix[-1]))
    n_anim_frames = 55 if formato_anim != "ninguno" else 0

    if formato_anim == "mp4":
        for st_old in ("acustico", "elastico"):
            old_gif = f"{output_dir}/4_das_migrated_fault_image_{st_old}.gif"
            if os.path.exists(old_gif):
                os.remove(old_gif)

    rtm_results = {}
    rtm_runtimes = {}
    for stype in solvers_to_run:
        label_es = "Acústico 2D" if stype == "acustico" else "Elástico P-SV 2D (Levander)"
        print(f"Ejecutando migración TSW-RTM ({label_es})...")
        t_rtm_start = time.time()
        engine = TSWRTMEngine(solver, solver_type=stype)
        rtm_res = engine.migrate_multiple_shots(
            flood_models=flood_models,
            source_waveforms=source_waveforms,
            source_coords_ix=src_sim_ix,
            source_coords_iz=src_sim_iz,
            receiver_gathers=resampled_gathers,
            receiver_ix=rec_sim_ix,
            receiver_iz=2,
            snapshot_interval=mig.intervalo_instantaneas,
            mute_sponge=True,
            record_buildup_frames=n_anim_frames,
            vp_flood_sed=vp_flood.sediment_flood if stype == "elastico" else None,
            vp_flood_rock=vp_flood.rock_flood if stype == "elastico" else None,
            rho_flood_sed=rho_flood.sediment_flood if stype == "elastico" else None,
            rho_flood_rock=rho_flood.rock_flood if stype == "elastico" else None,
        )
        elapsed_rtm = time.time() - t_rtm_start
        rtm_runtimes[stype] = elapsed_rtm
        print(f"Migración {stype} completada en {elapsed_rtm:.1f} s")
        rtm_results[stype] = rtm_res

        fig_path_s = f"{output_dir}/4_das_migrated_fault_image_{stype}.png"
        csv_path_s = f"{output_dir}/csv/4_migrated_fault_image_{stype}.csv"
        plot_tsw_rtm_image(
            image=rtm_res.laplacian_image,
            true_vel=base_vel,
            fault_mask=fault_mask,
            dx=dx_sim,
            dz=dz_sim,
            title=f"TSW-RTM Fault Image ({label_es}, {n_files_done} files stacked)",
            save_path=fig_path_s,
            fault_label=fault_label
        )
        save_matrix_csv(csv_path_s, rtm_res.laplacian_image,
                        np.arange(nz) * dz_sim / 1000.0, np.arange(nx) * dx_sim / 1000.0, "depth_km", "distance_km")

        if stype == solvers_to_run[0]:
            plot_tsw_rtm_image(
                image=rtm_res.laplacian_image,
                true_vel=base_vel,
                fault_mask=fault_mask,
                dx=dx_sim,
                dz=dz_sim,
                title=f"TSW-RTM Fault Image from DAS Ambient Noise ({n_files_done} files stacked)",
                save_path=f"{output_dir}/4_das_migrated_fault_image.png",
                fault_label=fault_label
            )
            save_matrix_csv(f"{output_dir}/csv/4_migrated_fault_image.csv", rtm_res.laplacian_image,
                            np.arange(nz) * dz_sim / 1000.0, np.arange(nx) * dx_sim / 1000.0, "depth_km", "distance_km")

        if formato_anim != "ninguno":
            v_anim_ref = float(np.median(base_vel[:max(4, nz // 5), :]))
            max_gif_dist = 0.45 * max_lag_s * v_anim_ref
            gif_src_ix = probe_src_ix
            if (fault_x_idx - probe_src_ix) * dx_sim > max_gif_dist:
                gif_src_ix = max(mig.celdas_esponja + 14, min(fault_x_idx - 20, fault_x_idx - int(round(max_gif_dist / dx_sim))))
            gif_src_label = "Fuente virtual" if gif_src_ix == probe_src_ix else "Fuente de propagación"
            probe_rec = np.array([gif_src_ix], dtype=int)
            if stype == "elastico":
                _, wf_snaps = solver.forward_propagate_elastic(
                    velocity_model=base_vel,
                    source_ts=src_wave,
                    source_ix=gif_src_ix,
                    source_iz=2,
                    receiver_ix=probe_rec,
                    receiver_iz=2,
                    save_wavefield=True,
                    snapshot_interval=mig.intervalo_instantaneas,
                    vp_model=vp_model,
                    rho_model=rho_model,
                )
            else:
                _, wf_snaps = solver.forward_propagate_acoustic(
                    velocity_model=base_vel,
                    source_ts=src_wave,
                    source_ix=gif_src_ix,
                    source_iz=2,
                    receiver_ix=probe_rec,
                    receiver_iz=2,
                    save_wavefield=True,
                    snapshot_interval=mig.intervalo_instantaneas,
                )
            if wf_snaps is not None and len(wf_snaps) > 0:
                if rtm_res.buildup_times is not None:
                    cap_idx = np.clip(
                        np.round(rtm_res.buildup_times / (mig.intervalo_instantaneas * dt_sim)).astype(int),
                        0, len(wf_snaps) - 1
                    )
                    wave_frames = wf_snaps[cap_idx]
                    wave_times = rtm_res.buildup_times
                else:
                    sel = np.unique(np.linspace(0, len(wf_snaps) - 1, min(55, len(wf_snaps)), dtype=int))
                    wave_frames = wf_snaps[sel]
                    wave_times = sel * mig.intervalo_instantaneas * dt_sim
                save_wavefield_and_rtm_animation(
                    wave_frames=wave_frames,
                    wave_times=wave_times,
                    true_vel=base_vel,
                    fault_mask=fault_mask,
                    dx=dx_sim,
                    dz=dz_sim,
                    source_ix=gif_src_ix,
                    source_iz=2,
                    save_prefix_or_path=f"{output_dir}/4_das_migrated_fault_image_{stype}",
                    solver_label=label_es,
                    fault_label=fault_label,
                    source_label=gif_src_label,
                    rtm_buildup_frames=rtm_res.buildup_frames,
                    fps=10,
                    fmt=formato_anim,
                )

    if tipo_solver == "ambos" and "acustico" in rtm_results and "elastico" in rtm_results:
        plot_tsw_rtm_comparison(
            image_acoustic=rtm_results["acustico"].laplacian_image,
            image_elastic=rtm_results["elastico"].laplacian_image,
            true_vel=base_vel,
            fault_mask=fault_mask,
            dx=dx_sim,
            dz=dz_sim,
            title_prefix=f"TSW-RTM ({n_files_done} files)",
            save_path=f"{output_dir}/4_das_migrated_fault_comparison.png",
            fault_label=fault_label,
        )

    if geom is not None and multi_pozo_on and projected_wells:
        pref_solver = "elastico" if "elastico" in rtm_results else solvers_to_run[0]
        pref_label = "TSW-RTM Elástico P-SV 2D" if pref_solver == "elastico" else "TSW-RTM Acústico 2D"
        elev_x = interpolate_elevation_along_x(x_sim_m, s_win_start_m, projected_wells)
        plot_corridor_well_correlation(
            base_vel=base_vel,
            vp_vs_2d=vp_vs_2d,
            rtm_image=rtm_results[pref_solver].laplacian_image,
            dx=dx_sim,
            dz=dz_sim,
            s_start_m=s_win_start_m,
            fault_x_idx=fault_x_idx,
            z_nf_x=z_nf_x,
            elev_x=elev_x,
            projected_wells=projected_wells,
            bends_s_m=[float(b["s_ground_m"]) for b in bends_in_window],
            rtm_label=pref_label,
            fault_label=fault_label,
            save_path=f"{output_dir}/3_b_correlacion_pozos_vs2d.png",
        )

    print("Cuantificando porcentajes de ondas emitidas, transmitidas y reflejadas...")
    ref_vel = flood_models.sediment_flood if sed_is_left else flood_models.rock_flood
    sim_energy = quantify_2d_wave_energy_partition(
        solver=solver,
        base_vel=base_vel,
        ref_vel=ref_vel,
        fault_x_idx=fault_x_idx,
        source_ts=src_wave,
        source_ix=probe_src_ix,
        source_iz=2,
        snapshot_interval=mig.intervalo_instantaneas,
        sediment_is_left=sed_is_left
    )
    real_energy = quantify_real_das_fk_partition(
        causal_greens=causal_greens,
        dt=dt_proc,
        dx_rec=dx * real.correlacion.receptores_paso,
        rec_x_m=dist_rel[rec_local_indices],
        fault_x_m=fault_x_idx * dx_sim,
        vmin=fk_vmin,
        vmax=fk_vmax,
        source_labels=[f"#{channel_start + int(s)}" for s in v_src_local_indices]
    )
    print(
        f"  Simulación 2D (sobre emitida 100%): incidente={sim_energy['incident_of_emitted_pct']:.1f}%, "
        f"transmitida={sim_energy['transmitted_of_emitted_pct']:.1f}%, reflejada={sim_energy['reflected_of_emitted_pct']:.1f}%"
    )
    print(
        f"  Simulación 2D (plano falla 100% inc.): transmitida={sim_energy['transmitted_of_incident_pct']:.1f}%, "
        f"reflejada={sim_energy['reflected_of_incident_pct']:.1f}% "
        f"(Fresnel normal: T={sim_energy['fresnel_transmitted_pct']:.1f}%, R={sim_energy['fresnel_reflected_pct']:.1f}%)"
    )
    t_post_p = real_energy.get('mean_trans_post_over_pre_pct')
    r_pre_p = real_energy.get('mean_refl_pre_over_pre_pct')
    t_post_txt = f"{t_post_p:.1f}%" if t_post_p is not None else "N/A"
    r_pre_txt = f"{r_pre_p:.1f}%" if r_pre_p is not None else "N/A"
    print(
        f"  Datos reales DAS (F-K direccional): directa/transmitida(+x)={real_energy['mean_fwd_pct']:.1f}%, "
        f"reflejada/retro(-x)={real_energy['mean_bwd_pct']:.1f}% | "
        f"post/pre: T={t_post_txt}, R={r_pre_txt}"
    )
    save_wave_energy_csv(f"{output_dir}/csv/4_3_wave_energy_partition.csv", sim_energy, real_energy)
    plot_wave_energy_partition(
        sim_stats=sim_energy,
        real_stats=real_energy,
        save_path=f"{output_dir}/4_3_wave_energy_partition.png"
    )
    energy_rows = build_wave_energy_doc_rows(sim_energy, real_energy)

    vp_vs_min_2d = float(vp_vs_2d.min())
    vp_vs_max_2d = float(vp_vs_2d.max())
    z_nf_min_m = float(z_nf_x.min())
    z_nf_max_m = float(z_nf_x.max())

    well_catalog_rows = []
    for pw in projected_wells:
        w = pw["well"]
        well_catalog_rows.append({
            "well_id": w.well_id,
            "name": w.name,
            "short_name": w.short_name,
            "role": w.role,
            "data_type": w.data_type,
            "source": w.source,
            "is_corridor": bool(pw["is_corridor"]),
            "dist_m": float(pw["dist_m"]),
            "side": str(pw["side"]),
            "s_km": float(pw["s_km"]),
            "approx_channel": int(round(pw["approx_channel"])),
            "elevation_m": float(w.elevation_m) if w.elevation_m is not None else None,
            "total_depth_m": float(w.total_depth_m),
            "water_table_m": float(w.water_table_m) if w.water_table_m is not None else None,
            "water_table_note": str(w.water_table_note),
            "lava_pct": float(w.lava_fraction_pct),
            "compact_lava_pct": float(w.compact_lava_pct),
            "top_lava_m": float(w.top_lava_m) if w.top_lava_m is not None else None,
            "has_marine_fossils": bool(w.has_marine_fossils),
        })

    def _inv_summary(inv_obj):
        if inv_obj is None:
            return None
        return {
            "domain": str(getattr(inv_obj, "domain_name", "global")),
            "edges_m": inv_obj.edges_m.tolist(),
            "vs_layers_ms": inv_obj.vs_layers_ms.tolist(),
            "rms_ms": float(inv_obj.rms_misfit_ms),
            "rms_rel_pct": float(inv_obj.rms_rel_pct),
            "vs30_ms": float(getattr(inv_obj, "vs30_ms", float("nan"))),
            "f_fit_min_hz": float(inv_obj.f_fit_min_hz),
            "f_fit_max_hz": float(inv_obj.f_fit_max_hz),
        }

    # Sample lateral Vs(x, z) comparison between SW (first 2 km) and NE (last 2 km)
    nx_sw = max(2, min(nx // 4, int(round(2000.0 / dx_sim))))
    nx_ne = max(2, min(nx // 4, int(round(2000.0 / dx_sim))))
    pseudo2d_sw_ne = {}
    for z_chk in (30.0, 50.0, 100.0, 150.0, 200.0, 300.0):
        iz_chk = min(nz - 1, int(round(z_chk / dz_sim)))
        v_sw = float(np.mean(base_vel[iz_chk, :nx_sw]))
        v_ne = float(np.mean(base_vel[iz_chk, -nx_ne:]))
        pseudo2d_sw_ne[int(round(z_chk))] = (v_sw, v_ne, 100.0 * (v_ne / max(v_sw, 1.0) - 1.0))

    lado_sed = "izquierda" if sed_is_left else "derecha"
    parameters = [
        ("Cable y geometría", "Ventana de canales analizada", f"{channel_start} – {channel_start + num_channels - 1} ({num_channels} canales; s = {s_win_start_m/1000:.2f}–{s_win_end_m/1000:.2f} km)"),
        ("Cable y geometría", "Espaciado nominal fibra / efectivo terreno", f"{dx_fiber:.3f} m / {dx:.3f} m (factor OPGW = {slack_factor:.4f})"),
        ("Cable y geometría", "Calibración Down-Hole + red multi-pozo", f"Pozo N.º 1 d={bh_proj['dist_m']:.0f} m (ch ~{bh_proj['approx_channel']:.0f}); {len(well_catalog_rows)} pozos totales" if bh_proj else "Desactivada"),
        ("Modelo de velocidad", "Origen del modelo 2D", f"Pseudo-2D calibrado (anclaje DH decaído σ={anchor_decay_m/1000:.1f} km + DAS)" if origen_modelo == "datos" else "Manual (dos bloques)"),
        ("Modelo de velocidad", "Rango de velocidades Vs en malla", f"{base_vel.min():.0f} – {base_vel.max():.0f} m/s"),
        ("Modelo de velocidad", "Razón elástica Vp/Vs (2D nivel freático + lavas)", f"{vp_vs_min_2d:.2f} – {vp_vs_max_2d:.2f} (NF = {z_nf_min_m:.1f}–{z_nf_max_m:.1f} m)" if pozo_on else "1.73"),
        ("Modelo de velocidad", "Horizonte de referencia lateral", f"x = {fault_x_idx * dx_sim / 1000.0:.2f} km ({fault_label.lower()})"),
        ("Modelo de velocidad", "Lado de menor velocidad somera", lado_sed),
        ("Modelo de velocidad", "Tamaño de la malla y profundidad", f"{nx} × {nz} celdas de {dx_sim:.2f} m × {dz_sim:g} m ({nz * dz_sim / 1000.0:g} km)"),
        ("Migración", "Motores ejecutados y animación", f"{tipo_solver} (formato: {formato_anim})"),
        ("Migración", "Paso de tiempo y fuente Ricker", f"dt = {mig.paso_tiempo_s:g} s, f0 = {mig.frecuencia_ricker_hz:g} Hz, T = {max_lag_s:g} s"),
        ("Migración", "Celdas de borde absorbente / inundación", f"Cerjan = {mig.celdas_esponja}, margen inundación = {vm.celdas_inundacion}"),
        ("Migración", "Fuentes virtuales y receptores", f"{n_srcs} fuentes ({', '.join(str(channel_start + int(s)) for s in v_src_local_indices)}); {len(rec_local_indices)} receptores (paso {real.correlacion.receptores_paso})"),
        ("Migración", "Filtro direccional F-K", f"{fk_vmin:g} a {fk_vmax:g} m/s"),
    ]

    if geom is not None and len(geom.towers_s_m) > 0:
        on50 = np.sort(geom.towers_s_m[geom.towers_dist_m <= 50.0])
        spans = np.diff(on50)
        spans = spans[spans > 20.0]
        n_towers_online = int(len(on50))
        n_tower_spans = int(len(spans))
        n_tower_stations = n_tower_spans + 1 if n_tower_spans > 0 else n_towers_online
        tower_span_mean_m = float(np.mean(spans)) if len(spans) > 0 else 282.0
        tower_span_median_m = float(np.median(spans)) if len(spans) > 0 else 295.0
    else:
        n_towers_online = 0
        n_tower_spans = 0
        n_tower_stations = 0
        tower_span_mean_m = 0.0
        tower_span_median_m = 0.0
    qc_v_min = min(qc_valid_counts) if qc_valid_counts else num_channels
    qc_v_max = max(qc_valid_counts) if qc_valid_counts else num_channels
    qc_v_mean = float(np.mean(qc_valid_counts)) if qc_valid_counts else float(num_channels)
    file_dur_s = float(metadata.num_samples * metadata.dt)
    total_dur_min = float(n_files_done * file_dur_s / 60.0)
    ts_start = str(fk_rows[0]["timestamp"]) if fk_rows else ""
    ts_end = str(fk_rows[-1]["timestamp"]) if fk_rows else ""

    article_metrics = {
        "n_files": n_files_done,
        "total_channels_h5": int(metadata.num_channels),
        "channel_start": int(channel_start),
        "channel_end": int(channel_start + num_channels - 1),
        "num_channels": int(num_channels),
        "fs_orig": float(fs_orig),
        "fs_proc": float(target_fs),
        "fmin": float(fmin),
        "fmax": float(fmax),
        "file_duration_s": file_dur_s,
        "total_duration_min": total_dur_min,
        "timestamp_start": ts_start,
        "timestamp_end": ts_end,
        "dx_fiber": float(dx_fiber),
        "dx_ground": float(dx),
        "slack_factor": float(slack_factor),
        "opgw_corrected": bool(geom is not None and use_opgw),
        "total_ground_km": float(geom.total_ground_m / 1000.0) if geom is not None else float(metadata.num_channels * dx_fiber / 1000.0),
        "total_fiber_km": float(geom.total_fiber_m / 1000.0) if geom is not None else float(metadata.num_channels * dx_fiber / 1000.0),
        "n_towers": int(len(geom.towers_lonlat)) if geom is not None else 0,
        "n_towers_online": n_towers_online,
        "n_tower_stations": n_tower_stations,
        "n_tower_spans": n_tower_spans,
        "tower_span_mean_m": tower_span_mean_m,
        "tower_span_median_m": tower_span_median_m,
        "bh_dist_m": float(bh_proj["dist_m"]) if bh_proj is not None else 0.0,
        "bh_s_km": float(bh_proj["s_ground_m"] / 1000.0) if bh_proj is not None else 0.0,
        "bh_ch": int(round(bh_proj["approx_channel"])) if bh_proj is not None else 0,
        "qc_valid": int(qc_valid_first) if qc_valid_first is not None else num_channels,
        "qc_valid_min": int(qc_v_min),
        "qc_valid_max": int(qc_v_max),
        "qc_valid_mean": qc_v_mean,
        "qc_summary": qc_opgw_summary,
        "qc_top_runs": qc_diag["top_runs"] if qc_diag is not None else [],
        "z_min_resolved": float(z_min_resolved),
        "z_max_resolved": float(z_max_resolved),
        "vs30_das": float(vs30_val),
        "site_class_das": str(site_class),
        "vs30_bh": float(vs30_bh),
        "site_class_bh": str(site_class_bh),
        "vs30_hybrid": float(vs30_hybrid) if vs30_hybrid is not None else float(vs30_val),
        "site_class_hybrid": str(site_class_hybrid or site_class),
        "cr_ratio": float(cr_ratio),
        "layer_edges": layer_edges.tolist() if layer_edges is not None else [],
        "layer_vs": layer_vs.tolist() if layer_vs is not None else [],
        "inv_edges": inv_res.edges_m.tolist() if inv_res is not None else [],
        "inv_vs": inv_res.vs_layers_ms.tolist() if inv_res is not None else [],
        "inv_rms_ms": float(inv_res.rms_misfit_ms) if inv_res is not None else float("nan"),
        "inv_rms_rel_pct": float(inv_res.rms_rel_pct) if inv_res is not None else float("nan"),
        "origen_modelo": str(origen_modelo),
        "fault_label": str(fault_label),
        "fault_x_km": float(fault_x_idx * dx_sim / 1000.0),
        "nx": int(nx),
        "nz": int(nz),
        "dx_sim": float(dx_sim),
        "dz_sim": float(dz_sim),
        "dt_sim": float(dt_sim),
        "max_lag_s": float(max_lag_s),
        "base_vel_min": float(base_vel.min()),
        "base_vel_max": float(base_vel.max()),
        "vp_max": float(vp_model.max()),
        "cfl_ac_msg": str(cfl_msg),
        "cfl_el_msg": str(cfl_el_msg),
        "rtm_runtimes": rtm_runtimes,
        "formato_anim": str(formato_anim),
        "sim_energy": sim_energy,
        "real_energy": real_energy,
        "fk_rows": fk_rows,
        "ignore_freqs": list(ignore_freqs or []),
        "fk_vmin": float(fk_vmin),
        "fk_vmax": float(fk_vmax),
        "ricker_f0": float(mig.frecuencia_ricker_hz),
        "loc_ch_start": int(channel_start + loc_c0),
        "loc_ch_end": int(channel_start + loc_c1),
        "coil_ranges": list(geom.coil_ranges) if geom is not None else [],
        "s_win_start_km": float(s_win_start_m / 1000.0),
        "s_win_end_km": float(s_win_end_m / 1000.0),
        "multi_well_enabled": bool(multi_pozo_on and len(well_catalog_rows) > 0),
        "well_catalog": well_catalog_rows,
        "inv_acaj": _inv_summary(inv_acaj),
        "inv_sons": _inv_summary(inv_sons),
        "sons_ch_start": int(channel_start + sons_c0) if sons_c0 is not None else None,
        "sons_ch_end": int(channel_start + sons_c1 - 1) if sons_c1 is not None else None,
        "vs30_sons_das": float(vs30_sons_das),
        "site_class_sons_das": str(site_class_sons_das),
        "cr_ratio_sons": float(cr_ratio_sons),
        "z_nf_range_m": (z_nf_min_m, z_nf_max_m),
        "vp_vs_range_2d": (vp_vs_min_2d, vp_vs_max_2d),
        "anchor_decay_m": float(anchor_decay_m),
        "vp_vs_unsat": float(vp_vs_unsat),
        "bends_in_window": [
            {"s_km": float(b["s_ground_m"]) / 1000.0, "angle_deg": float(b["angle_deg"]), "ch": int(b.get("approx_channel", 0))}
            for b in bends_in_window
        ],
        "pseudo2d_sw_ne": pseudo2d_sw_ne,
    }

    print("\nGenerando documento científico publicable RESULTADOS_DAS.docx...")
    try:
        doc_file = build_das_guide_docx(
            output_dir, parameters=parameters, energy_rows=energy_rows, metrics=article_metrics
        )
        print(f"Artículo científico generado con éxito: '{doc_file}'")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Advertencia al generar documento .docx: {e}")

    print(f"\nProcesamiento DAS terminado. Resultados en '{output_dir}'.")
