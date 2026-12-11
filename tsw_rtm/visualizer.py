"""
Visualization Module for TSW-RTM and DAS data.
Generates:
- DAS strain-rate waterfalls and preprocessed comparisons
- Virtual shot gathers with apparent velocity lines
- Velocity models and dual-flood configurations
- Migrated RTM fault images overlayed on true velocity models
- F-K spectra per file, cross-correlation and Green's function panels
- CSV export of every image matrix
"""

import glob
import os
import shutil
import subprocess
import matplotlib
matplotlib.use('Agg')  # Headless backend
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from typing import Dict, List, Optional, Sequence, Tuple


def save_matrix_csv(
    path: str,
    matrix: np.ndarray,
    row_axis: np.ndarray,
    col_axis: np.ndarray,
    row_name: str = "row",
    col_name: str = "col"
):
    """
    Saves a 2D image matrix as CSV.
    Row 0: column-axis values (cell [0,0] = "row_name/col_name").
    Column 0: row-axis values. Remaining cells: image amplitude.
    """
    matrix = np.asarray(matrix)
    nr, nc = matrix.shape
    assert len(row_axis) == nr and len(col_axis) == nc, "Axis length mismatch"
    with open(path, "w") as fh:
        fh.write(f"{row_name}/{col_name}," + ",".join(f"{v:.6g}" for v in col_axis) + "\n")
        for i in range(nr):
            fh.write(f"{row_axis[i]:.6g}," + ",".join(f"{v:.6e}" for v in matrix[i]) + "\n")
    print(f"Saved CSV to {path}")


def plot_das_raw_and_preprocessed(
    raw_data: np.ndarray,
    proc_data: np.ndarray,
    time_raw: np.ndarray,
    time_proc: np.ndarray,
    distance_axis: np.ndarray,
    save_path: str = "das_preprocessing_qc.png"
):
    """Plots side-by-side comparison of raw DAS vs preprocessed strain rate (with colorbars)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=False)

    vmax_raw = float(np.percentile(np.abs(raw_data), 98))
    if vmax_raw == 0:
        vmax_raw = 1.0
    im_raw = axes[0].imshow(
        raw_data,
        aspect='auto',
        cmap='seismic',
        extent=[distance_axis[0]/1000, distance_axis[-1]/1000, time_raw[-1], time_raw[0]],
        vmin=-vmax_raw,
        vmax=vmax_raw
    )
    axes[0].set_title("Raw DAS Strain Rate")
    axes[0].set_xlabel("Distance along fiber (km)")
    axes[0].set_ylabel("Time (s)")
    fig.colorbar(im_raw, ax=axes[0], label="Strain rate (micro-strain/s)")

    nz_proc = np.abs(proc_data)[proc_data != 0]
    vmax_proc = float(np.percentile(nz_proc, 98)) if nz_proc.size > 0 else 1.0
    if vmax_proc == 0:
        vmax_proc = 1.0
    im_proc = axes[1].imshow(
        proc_data,
        aspect='auto',
        cmap='seismic',
        extent=[distance_axis[0]/1000, distance_axis[-1]/1000, time_proc[-1], time_proc[0]],
        vmin=-vmax_proc,
        vmax=vmax_proc
    )
    axes[1].set_title("Preprocessed DAS (Decimated, BP, QC, 1-bit, Whitened)")
    axes[1].set_xlabel("Distance along fiber (km)")
    axes[1].set_ylabel("Time (s)")
    fig.colorbar(im_proc, ax=axes[1], label="Normalized amplitude (a.u.)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved figure to {save_path}")


def plot_virtual_shot_gather(
    gather: np.ndarray,
    time_axis: np.ndarray,
    offsets_km: np.ndarray,
    title: str = "Virtual Common Shot Gather",
    save_path: str = "virtual_shot_gather.png"
):
    """Plots virtual shot gather reconstructed from ambient noise interferometry (with colorbar)."""
    fig, ax = plt.subplots(figsize=(9, 6))

    vmax = np.percentile(np.abs(gather), 98)
    if vmax == 0:
        vmax = 1.0

    im = ax.imshow(
        gather,
        aspect='auto',
        cmap='seismic',
        extent=[offsets_km[0], offsets_km[-1], time_axis[-1], time_axis[0]],
        vmin=-vmax,
        vmax=vmax
    )
    ax.set_title(title)
    ax.set_xlabel("Offset (km)")
    ax.set_ylabel("Travel Time (s)")
    ax.grid(alpha=0.3)
    fig.colorbar(im, ax=ax, label="Green's function amplitude (a.u.)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved figure to {save_path}")


def plot_fk_spectra(
    spectra: Sequence[np.ndarray],
    freqs: np.ndarray,
    wavenumbers: np.ndarray,
    titles: Sequence[str],
    save_path: str,
    fmax_plot: float = 5.0,
    vlines: Sequence[float] = (800.0, 3500.0)
):
    """Plots F-K power spectra (dB, common scale) in a clean 3-column grid."""
    n = len(spectra)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 4.2 * nrows), squeeze=False)
    db = [10 * np.log10(s + 1e-30) for s in spectra]
    fsel = (freqs >= 0) & (freqs <= fmax_plot)
    vmax = float(np.percentile(np.concatenate([d[fsel].ravel() for d in db]), 99.8))
    vmin = vmax - 25.0
    kmax = np.max(np.abs(wavenumbers))

    for idx, (d, t) in enumerate(zip(db, titles)):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        im = ax.imshow(
            d[fsel], aspect='auto', cmap='jet', origin='lower',
            extent=[wavenumbers[0], wavenumbers[-1], freqs[fsel][0], freqs[fsel][-1]],
            vmin=vmin, vmax=vmax
        )
        kk = np.linspace(-kmax, kmax, 2)
        for v in vlines:
            ax.plot(kk, np.abs(kk) * v, '--', color='white', lw=1.0, alpha=0.9)
        ax.set_xlim(wavenumbers[0], wavenumbers[-1])
        ax.set_ylim(0, fmax_plot)
        ax.set_title(t, fontsize=8)
        ax.set_xlabel("Wavenumber (1/m)", fontsize=9)
        ax.set_ylabel("Frequency (Hz)", fontsize=9)
        fig.colorbar(im, ax=ax, label="Power (dB)")

    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r, c].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved figure to {save_path}")


def plot_fk_spectra_batches(
    spectra: Sequence[np.ndarray],
    freqs: np.ndarray,
    wavenumbers: np.ndarray,
    titles: Sequence[str],
    save_prefix: str,
    fmax_plot: float = 5.0,
    vlines: Sequence[float] = (800.0, 3500.0),
    batch_size: int = 3
) -> List[str]:
    """
    Divides F-K spectra into separate image files of batch_size (default 3) panels each,
    so they can be embedded into documents with high legibility.
    """
    n = len(spectra)
    db = [10 * np.log10(s + 1e-30) for s in spectra]
    fsel = (freqs >= 0) & (freqs <= fmax_plot)
    vmax = float(np.percentile(np.concatenate([d[fsel].ravel() for d in db]), 99.8))
    vmin = vmax - 25.0
    kmax = np.max(np.abs(wavenumbers))

    for stale_path in glob.glob(f"{save_prefix}_batch*.png"):
        try:
            os.remove(stale_path)
        except OSError:
            pass

    saved_paths = []
    num_batches = int(np.ceil(n / batch_size))

    for b in range(num_batches):
        idx_start = b * batch_size
        idx_end = min(idx_start + batch_size, n)
        b_spectra = db[idx_start:idx_end]
        b_titles = titles[idx_start:idx_end]
        n_sub = len(b_spectra)

        fig, axes = plt.subplots(1, n_sub, figsize=(5.0 * n_sub, 4.3), squeeze=False)
        axes = axes[0]
        for ax, d, t in zip(axes, b_spectra, b_titles):
            im = ax.imshow(
                d[fsel], aspect='auto', cmap='jet', origin='lower',
                extent=[wavenumbers[0], wavenumbers[-1], freqs[fsel][0], freqs[fsel][-1]],
                vmin=vmin, vmax=vmax
            )
            kk = np.linspace(-kmax, kmax, 2)
            for v in vlines:
                ax.plot(kk, np.abs(kk) * v, '--', color='white', lw=1.0, alpha=0.9)
            ax.set_xlim(wavenumbers[0], wavenumbers[-1])
            ax.set_ylim(0, fmax_plot)
            ax.set_title(t, fontsize=8)
            ax.set_xlabel("Wavenumber (1/m)", fontsize=9)
            ax.set_ylabel("Frequency (Hz)", fontsize=9)
            fig.colorbar(im, ax=ax, label="Power (dB)")

        plt.tight_layout()
        batch_path = f"{save_prefix}_batch{b + 1}.png"
        plt.savefig(batch_path, dpi=200)
        plt.close()
        saved_paths.append(batch_path)
        print(f"Saved figure to {batch_path}")

    return saved_paths


def plot_ccf_and_green(
    ccf: np.ndarray,
    green: np.ndarray,
    lags: np.ndarray,
    offsets_km: np.ndarray,
    title: str,
    save_path: str,
    waveform_offset_km: Optional[float] = None
):
    """Cross-correlation, Green's function (-T..+T) and the waveform at one offset."""
    if waveform_offset_km is None:
        waveform_offset_km = float(np.median(offsets_km))
    trace_idx = int(np.argmin(np.abs(offsets_km - waveform_offset_km)))
    col_max = np.max(np.abs(green), axis=0)
    if col_max[trace_idx] <= 1e-12:
        active = np.where(col_max > 1e-12)[0]
        if active.size > 0:
            trace_idx = int(active[int(np.argmin(np.abs(offsets_km[active] - waveform_offset_km)))])
    trace_offset = float(offsets_km[trace_idx])
    extent = [offsets_km[0], offsets_km[-1], lags[-1], lags[0]]

    fig, axes = plt.subplots(
        1, 3, figsize=(17, 6), sharey=True, gridspec_kw={"width_ratios": [1, 1, 0.55]}
    )

    v1 = np.percentile(np.abs(ccf), 98) or 1.0
    im0 = axes[0].imshow(ccf, aspect='auto', cmap='seismic', extent=extent, vmin=-v1, vmax=v1)
    axes[0].set_title("Stacked cross-correlation C(t)")
    axes[0].set_ylabel("Lag (s)")
    fig.colorbar(im0, ax=axes[0], label="Correlation (a.u.)")

    v2 = np.percentile(np.abs(green), 98) or 1.0
    im1 = axes[1].imshow(green, aspect='auto', cmap='seismic', extent=extent, vmin=-v2, vmax=v2)
    axes[1].set_title("Empirical Green's function dC/dt (acausal | causal)")
    axes[1].axvline(trace_offset, color='k', ls='--', lw=0.8)
    fig.colorbar(im1, ax=axes[1], label="Amplitude (a.u.)")

    for ax in axes[:2]:
        ax.axhline(0.0, color='gray', lw=0.6)
        ax.set_xlabel("Offset (km)")

    trace = green[:, trace_idx]
    scale = np.max(np.abs(trace)) or 1.0
    axes[2].plot(trace / scale, lags, color='k', lw=0.9)
    axes[2].fill_betweenx(lags, 0, trace / scale, where=trace > 0, color='tab:red', alpha=0.4)
    axes[2].fill_betweenx(lags, 0, trace / scale, where=trace < 0, color='tab:blue', alpha=0.4)
    axes[2].axhline(0.0, color='gray', lw=0.6)
    axes[2].axvline(0.0, color='gray', lw=0.6)
    axes[2].set_xlim(-1.1, 1.1)
    axes[2].set_title(f"Waveform at offset {trace_offset:.2f} km")
    axes[2].set_xlabel("Normalized amplitude")
    axes[2].grid(alpha=0.3)
    axes[2].text(0.02, 0.02, "causal", transform=axes[2].transAxes, va='bottom', fontsize=9)
    axes[2].text(0.02, 0.98, "acausal", transform=axes[2].transAxes, va='top', fontsize=9)

    axes[0].set_ylim(lags[-1], lags[0])
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved figure to {save_path}")


def plot_flood_models(
    true_vel: np.ndarray,
    sed_flood: np.ndarray,
    rock_flood: np.ndarray,
    dx: float,
    dz: float,
    fault_x_idx: int,
    save_path: str = "velocity_flood_models.png",
    fault_label: str = "Máximo gradiente lateral"
):
    """Plots reference 2D Vs model alongside left and right velocity flood models."""
    nz, nx = true_vel.shape
    extent = [0, nx * dx / 1000, nz * dz / 1000, 0]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, sharey=True)

    vmin = min(np.min(true_vel), np.min(sed_flood), np.min(rock_flood))
    vmax = max(np.max(true_vel), np.max(sed_flood), np.max(rock_flood))

    im0 = axes[0].imshow(true_vel, aspect='auto', cmap='jet', extent=extent, vmin=vmin, vmax=vmax)
    axes[0].axvline(fault_x_idx * dx / 1000, color='black', linestyle='--', linewidth=2, label=fault_label)
    axes[0].set_title("(a) Modelo de referencia Vs(x, z)")
    axes[0].set_ylabel("Profundidad (km)")
    axes[0].legend(loc='upper right')

    axes[1].imshow(sed_flood, aspect='auto', cmap='jet', extent=extent, vmin=vmin, vmax=vmax)
    axes[1].set_title("(b) Modelo de inundación izquierda (vs) — propagación directa")
    axes[1].set_ylabel("Profundidad (km)")

    axes[2].imshow(rock_flood, aspect='auto', cmap='jet', extent=extent, vmin=vmin, vmax=vmax)
    axes[2].set_title("(c) Modelo de inundación derecha (vg) — retropropagación")
    axes[2].set_xlabel("Distancia (km)")
    axes[2].set_ylabel("Profundidad (km)")

    # Position colorbar explicitly on the right without overlapping any plot
    fig.subplots_adjust(left=0.10, right=0.85, top=0.94, bottom=0.08, hspace=0.32)
    cbar_ax = fig.add_axes([0.88, 0.12, 0.025, 0.78])
    fig.colorbar(im0, cax=cbar_ax, label='Velocidad Vs (m/s)')

    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved figure to {save_path}")


def plot_tsw_rtm_image(
    image: np.ndarray,
    true_vel: np.ndarray,
    fault_mask: np.ndarray,
    dx: float,
    dz: float,
    title: str = "TSW-RTM Fault Image",
    save_path: str = "tsw_rtm_image.png",
    fault_label: str = "True Fault Plane"
):
    """
    Plots migrated fault image overlayed on the reference velocity model,
    replicating the visualization style of Li et al. (2020) Figures 3, 4, 5.
    """
    nz, nx = image.shape
    extent = [0, nx * dx / 1000, nz * dz / 1000, 0]

    fig, ax = plt.subplots(figsize=(10, 5))

    # Background: true velocity model in color
    im_bg = ax.imshow(true_vel, aspect='auto', cmap='viridis', extent=extent, alpha=0.45)

    # Foreground: migrated image in grayscale with transparency
    vmax = np.percentile(np.abs(image), 99.5)
    if vmax == 0:
        vmax = 1.0

    im_fg = ax.imshow(
        image,
        aspect='auto',
        cmap='gray',
        extent=extent,
        vmin=-vmax,
        vmax=vmax,
        alpha=0.75
    )

    # Overlay true fault position
    fault_z, fault_x = np.where(fault_mask)
    if len(fault_x) > 0:
        ax.scatter(fault_x * dx / 1000, fault_z * dz / 1000, color='red', s=3, label=fault_label, alpha=0.6)

    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel("Distance (km)", fontsize=11)
    ax.set_ylabel("Depth (km)", fontsize=11)
    ax.legend(loc='upper right')

    cbar = fig.colorbar(im_bg, ax=ax, orientation='horizontal', fraction=0.05, pad=0.18)
    cbar.set_label('Background Velocity (m/s)')

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved figure to {save_path}")


def plot_fk_dispersion_image_c(
    freqs: np.ndarray,
    wavenumbers_km: np.ndarray,
    power_kf: np.ndarray,
    save_path: str = "2_1_fk_dispersion_c.png"
):
    """
    Plots Wavenumber (1/km) on Y-axis vs Frequency (Hz) on X-axis,
    with reference velocity lines (1 km/s and 4 km/s), replicating Figure c) from Numeral 2.1.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    # Log power for visualization
    db = 10.0 * np.log10(power_kf + 1e-30)
    vmax = np.percentile(db, 99.5)
    vmin = vmax - 40.0

    extent = [freqs[0], freqs[-1], wavenumbers_km[0], wavenumbers_km[-1]]
    im = ax.imshow(
        db,
        aspect='auto',
        origin='lower',
        cmap='jet',
        extent=extent,
        vmin=vmin,
        vmax=vmax
    )

    # Reference velocity slope lines: k = f / v (with v in km/s, f in Hz, k in 1/km)
    f_ref = np.linspace(freqs[0], freqs[-1], 100)
    k_1kms = f_ref / 1.0
    k_4kms = f_ref / 4.0

    line_stroke = [pe.withStroke(linewidth=2.4, foreground='black')]
    ax.plot(f_ref, k_1kms, 'w--', lw=1.2, path_effects=line_stroke, label="1 km/s")
    ax.plot(f_ref, k_4kms, 'w--', lw=1.2, path_effects=line_stroke, label="4 km/s")

    # Place text labels along slopes like figure c)
    if freqs[-1] >= 20:
        text_stroke = [pe.withStroke(linewidth=2.5, foreground='black')]
        idx_label1 = int(len(f_ref) * 0.22)
        if idx_label1 < len(f_ref) and k_1kms[idx_label1] <= wavenumbers_km[-1]:
            ax.text(f_ref[idx_label1] - 3.5, k_1kms[idx_label1] - 0.5, "1 km/s", rotation=68,
                    fontsize=10, fontweight='bold', color='white', path_effects=text_stroke)
        idx_label4 = int(len(f_ref) * 0.70)
        if idx_label4 < len(f_ref) and k_4kms[idx_label4] <= wavenumbers_km[-1]:
            ax.text(f_ref[idx_label4] + 1.0, k_4kms[idx_label4] + 0.3, "4 km/s", rotation=25,
                    fontsize=10, fontweight='bold', color='white', path_effects=text_stroke)

    ax.set_xlim(0.0, min(100.0, freqs[-1]))
    ax.set_ylim(0.0, min(25.0, wavenumbers_km[-1]))
    ax.set_xlabel("Frecuencia (Hz)", fontsize=11)
    ax.set_ylabel("Número de onda (1/km)", fontsize=11)
    ax.set_title("Espectro de dispersión F-K en banda ancha", fontsize=12, fontweight='bold', loc='left')
    fig.colorbar(im, ax=ax, label="Potencia relativa (dB)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved figure to {save_path}")


def _clean_site_class(raw_cls: str) -> str:
    """Replaces nested parentheses like 'Clase C (Suelo ...)' with 'Clase C: suelo ...'."""
    s = str(raw_cls or "").strip()
    if "(" in s and s.endswith(")"):
        head, tail = s.split("(", 1)
        tail = tail[:-1].strip()
        if tail:
            tail = tail[0].lower() + tail[1:]
        return f"{head.strip()}: {tail}"
    return s


def _draw_layered_profile(ax, depth_m, vs_ms, z_lo, z_hi, label, lw=2.2):
    """
    Dibuja el perfil de capas (constante por tramos, ya evaluado en una malla fina):
    trazo continuo en la zona resuelta y punteado en la zona extrapolada.
    """
    depth_m = np.asarray(depth_m)
    vs_ms = np.asarray(vs_ms)
    resolved = (depth_m >= z_lo) & (depth_m <= z_hi)
    ax.plot(vs_ms, depth_m, color='crimson', lw=1.6, linestyle='--')
    if np.any(resolved):
        ax.plot(vs_ms[resolved], depth_m[resolved], color='crimson', lw=lw, label=label)
    ax.fill_betweenx(depth_m, 0, vs_ms, color='crimson', alpha=0.15)


def plot_etesal_cable_map(
    geom,
    ch_start: int,
    num_channels: int,
    borehole_meta: dict,
    borehole_proj: dict,
    save_path: str = "0_mapa_cable_etesal_pozo.png",
    projected_wells: Optional[List[dict]] = None,
):
    """
    Plots regional ETESAL OPGW route (Acajutla -> Sonsonate -> Ateos) and local zooms
    showing substations, towers, bends, active DAS corridor, and all cataloged wells.
    """
    ch_end = ch_start + num_channels - 1
    lat_act, lon_act, s_act, _ = geom.channel_to_coords(np.arange(ch_start, ch_end + 1))
    _, slack = geom.effective_dx_ground(ch_start, num_channels)
    mean_lat_rad = np.radians(float(np.mean(geom.cable_coords[:, 1])))
    aspect_geo = 1.0 / max(np.cos(mean_lat_rad), 0.2)
    text_stroke = [pe.withStroke(linewidth=2.5, foreground="white")]

    sons_wells = [
        pw for pw in (projected_wells or [])
        if pw.get("is_corridor") and pw["well"].role == "corredor_sonsonate"
    ]
    acaj_wells = [
        pw for pw in (projected_wells or [])
        if pw.get("is_corridor") and pw["well"].role == "corredor_acajutla"
    ]
    reg_wells = [
        pw for pw in (projected_wells or [])
        if pw["well"].role == "control_regional"
    ]
    has_sons_panel = len(sons_wells) > 0
    ncols = 3 if has_sons_panel else 2
    fig, axes = plt.subplots(1, ncols, figsize=(17.0 if has_sons_panel else 13.6, 5.7))

    # Panel (a): Full ETESAL OPGW corridor
    ax = axes[0]
    ax.plot(geom.cable_coords[:, 0], geom.cable_coords[:, 1], color="#64748b", lw=2.0, label="Cable OPGW ETESAL (52.6 km)")
    ax.plot(lon_act, lat_act, color="#2563eb", lw=3.6, label=f"Tramo activo DAS (ch {ch_start}–{ch_end})")
    if len(geom.towers_lonlat) > 0:
        ax.scatter(geom.towers_lonlat[:, 0], geom.towers_lonlat[:, 1], marker="^", s=10, color="#94a3b8", alpha=0.50,
                   label=f"Torres corredor ETESAL ({len(geom.towers_lonlat)})")

    for idx_s, sub in enumerate(geom.substations):
        ax.scatter([sub["lon"]], [sub["lat"]], marker="D", s=62, color="#f59e0b", edgecolor="black", zorder=6,
                   label="Subestaciones ETESAL" if idx_s == 0 else None)
        if idx_s == 0:
            sx, sy, ha_s, va_s = sub["lon"] + 0.008, sub["lat"] - 0.013, "left", "top"
        elif idx_s == 1:
            sx, sy, ha_s, va_s = sub["lon"] + 0.020, sub["lat"] - 0.018, "left", "top"
        else:
            sx, sy, ha_s, va_s = sub["lon"], sub["lat"] + 0.009, "center", "bottom"
        ax.text(sx, sy, f"{sub['name']}\n({sub['s_ground_m']/1000:.1f} km)",
                fontsize=7.4, fontweight="bold", ha=ha_s, va=va_s,
                path_effects=text_stroke)

    bends = geom.detect_bends(15.0)
    if bends:
        ax.scatter([b["lon"] for b in bends], [b["lat"] for b in bends], marker="o", s=24, color="#ea580c",
                   alpha=0.85, zorder=5, label=f"Codos >15° ({len(bends)})")

    ax.scatter([borehole_meta["lon"]], [borehole_meta["lat"]], marker="*", s=190, color="#dc2626",
               edgecolor="black", zorder=9, label="Pozo Down-Hole N.° 1 (Acajutla)")

    if acaj_wells:
        other_acaj = [pw for pw in acaj_wells if pw["well_id"] != "santa_agueda"]
        if other_acaj:
            ax.scatter([pw["well"].lon for pw in other_acaj], [pw["well"].lat for pw in other_acaj],
                       marker="o", s=52, color="#0284c7", edgecolor="black", zorder=8,
                       label=f"Pozos ANDA Acajutla ({len(other_acaj)})")
    if sons_wells:
        ax.scatter([pw["well"].lon for pw in sons_wells], [pw["well"].lat for pw in sons_wells],
                   marker="s", s=50, color="#7c3aed", edgecolor="black", zorder=8,
                   label=f"Pozos ANDA Sonsonate/Izalco ({len(sons_wells)})")
    if reg_wells:
        ax.scatter([pw["well"].lon for pw in reg_wells], [pw["well"].lat for pw in reg_wells],
                   marker="P", s=70, color="#475569", edgecolor="black", zorder=8,
                   label=f"Control regional ({len(reg_wells)})")
        for pw in reg_wells:
            w = pw["well"]
            off = (-12, 10) if w.well_id == "metalio" else (8, 4)
            ax.annotate(w.short_name, xy=(w.lon, w.lat), xytext=off, textcoords="offset points",
                        fontsize=7.3, fontweight="bold", color="#334155", path_effects=text_stroke)

    ax.set_aspect(aspect_geo)
    ax.margins(x=0.08, y=0.17)
    ax.set_xlabel("Longitud (°W)", fontsize=10.0)
    ax.set_ylabel("Latitud (°N)", fontsize=10.0)
    ax.set_title("a) Trazado OPGW ETESAL y red de pozos", fontsize=10.5, fontweight="bold", loc="left")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=7.0, framealpha=0.93)

    # Panel (b): Local zoom around Acajutla (0 - 5.5 km)
    ax_z = axes[1]
    zoom_m = geom.cable_dist_m <= 5500.0
    if np.sum(zoom_m) < 2:
        zoom_m = np.arange(len(geom.cable_dist_m)) < 15
    ax_z.plot(geom.cable_coords[zoom_m, 0], geom.cable_coords[zoom_m, 1], color="#64748b", lw=2.2)

    coil_ch = np.arange(0, min(90, ch_start + 1))
    if len(coil_ch) > 1:
        clat, clon, _, _ = geom.channel_to_coords(coil_ch)
        ax_z.scatter(clon, clat, color="#9333ea", s=40, zorder=5, label=f"Bobina S/E (ch 0–{coil_ch[-1]})")

    z_act = s_act <= 5500.0
    if np.any(z_act):
        ax_z.plot(lon_act[z_act], lat_act[z_act], color="#2563eb", lw=3.6, label=f"Tramo activo (×{slack:.3f})")

    tw_z = (geom.towers_s_m <= 5500.0) & (geom.towers_dist_m <= 500.0)
    if np.any(tw_z):
        ax_z.scatter(geom.towers_lonlat[tw_z, 0], geom.towers_lonlat[tw_z, 1], marker="^", s=28, color="#334155",
                     zorder=5, label="Torres ETESAL")

    sub0 = geom.substations[0]
    ax_z.scatter([sub0["lon"]], [sub0["lat"]], marker="D", s=72, color="#f59e0b", edgecolor="black", zorder=7)
    ax_z.annotate("S/E Acajutla", xy=(sub0["lon"], sub0["lat"]), xytext=(4, -14), textcoords="offset points",
                  fontsize=8.0, fontweight="bold", path_effects=text_stroke)

    lat_s, lon_s, _, _ = geom.channel_to_coords([ch_start])
    ax_z.scatter([lon_s[0]], [lat_s[0]], marker="s", s=50, color="#0ea5e9", edgecolor="black", zorder=7, label=f"Inicio (ch {ch_start})")

    acaj_offsets = {
        "santa_agueda": (-28, -26, "top"),
        "ivu_acajutla": (-34, 16, "bottom"),
        "la_magdalena": (-12, 18, "bottom"),
        "acajutla_n5": (-18, -28, "top"),
    }
    if acaj_wells:
        for pw in acaj_wells:
            w = pw["well"]
            is_dh = (w.well_id == "santa_agueda")
            col = "#dc2626" if is_dh else "#0284c7"
            mk = "*" if is_dh else "o"
            sz = 200 if is_dh else 70
            ax_z.plot([w.lon, pw["proj_lon"]], [w.lat, pw["proj_lat"]], linestyle=":", color=col, lw=1.7, zorder=6)
            ax_z.scatter([pw["proj_lon"]], [pw["proj_lat"]], marker="o", s=38, color=col, edgecolor="white", zorder=7)
            ax_z.scatter([w.lon], [w.lat], marker=mk, s=sz, color=col, edgecolor="black", zorder=8)
            ox, oy, _ = acaj_offsets.get(w.well_id, (6, 8, "bottom"))
            lbl = f"{w.short_name}\n(d={pw['dist_m']:.0f} m, {w.total_depth_m:.0f} m)"
            ax_z.annotate(
                lbl, xy=(w.lon, w.lat), xytext=(ox, oy), textcoords="offset points",
                fontsize=7.3, fontweight="bold", color="#7f1d1d" if is_dh else "#0c4a6e",
                path_effects=text_stroke, arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7)
            )
    else:
        ax_z.plot([borehole_meta["lon"], borehole_proj["proj_lon"]], [borehole_meta["lat"], borehole_proj["proj_lat"]],
                  linestyle=":", color="#dc2626", lw=2.0, zorder=6)
        ax_z.scatter([borehole_proj["proj_lon"]], [borehole_proj["proj_lat"]], marker="o", s=45, color="#dc2626", edgecolor="white", zorder=7)
        ax_z.scatter([borehole_meta["lon"]], [borehole_meta["lat"]], marker="*", s=210, color="#dc2626", edgecolor="black", zorder=8)
        ax_z.text(
            borehole_meta["lon"] + 0.001, borehole_meta["lat"] + 0.0012,
            f"Pozo N.° 1 Acajutla\n(d = {borehole_proj['dist_m']:.0f} m de ch ~{borehole_proj['approx_channel']:.0f})",
            fontsize=8.0, fontweight="bold", color="#991b1b", path_effects=text_stroke,
        )

    ax_z.set_aspect(aspect_geo)
    ax_z.margins(x=0.28, y=0.20)
    ax_z.set_xlabel("Longitud (°W)", fontsize=10.0)
    ax_z.set_ylabel("Latitud (°N)", fontsize=10.0)
    ax_z.set_title("b) Zoom Cuenca Acajutla (0–5.5 km)", fontsize=10.5, fontweight="bold", loc="left")
    ax_z.grid(True, linestyle="--", alpha=0.35)
    ax_z.legend(loc="upper left", fontsize=7.2, framealpha=0.93)

    # Panel (c): Sonsonate / Izalco zoom (14.5 - 24.8 km)
    if has_sons_panel:
        ax_s = axes[2]
        zoom_s = (geom.cable_dist_m >= 14500.0) & (geom.cable_dist_m <= 24800.0)
        if np.sum(zoom_s) >= 2:
            ax_s.plot(geom.cable_coords[zoom_s, 0], geom.cable_coords[zoom_s, 1], color="#64748b", lw=2.2)

        s_act_mask = (s_act >= 14500.0) & (s_act <= 24800.0)
        if np.any(s_act_mask):
            ax_s.plot(lon_act[s_act_mask], lat_act[s_act_mask], color="#2563eb", lw=3.6, label="Tramo activo NE")

        tw_s = (geom.towers_s_m >= 14500.0) & (geom.towers_s_m <= 24800.0) & (geom.towers_dist_m <= 500.0)
        if np.any(tw_s):
            ax_s.scatter(geom.towers_lonlat[tw_s, 0], geom.towers_lonlat[tw_s, 1], marker="^", s=26, color="#334155",
                         zorder=5, label="Torres ETESAL")

        bends_s = [b for b in bends if 14500.0 <= float(b["s_ground_m"]) <= 24800.0]
        if bends_s:
            b_s_lo = min(float(b["s_ground_m"]) for b in bends_s) / 1000.0
            b_s_hi = max(float(b["s_ground_m"]) for b in bends_s) / 1000.0
            ax_s.scatter(
                [b["lon"] for b in bends_s], [b["lat"] for b in bends_s],
                marker="o", s=34, color="#ea580c", edgecolor="black", lw=0.4, zorder=7,
                label=f"Codos >15° ({b_s_lo:.1f}–{b_s_hi:.1f} km)",
            )

        if len(geom.substations) >= 2:
            sub1 = geom.substations[1]
            ax_s.scatter([sub1["lon"]], [sub1["lat"]], marker="D", s=74, color="#f59e0b", edgecolor="black", zorder=7)
            ax_s.annotate("S/E Sonsonate\n/ Izalco", xy=(sub1["lon"], sub1["lat"]), xytext=(8, -26),
                          textcoords="offset points", fontsize=7.5, fontweight="bold", path_effects=text_stroke,
                          arrowprops=dict(arrowstyle="-", color="#92400e", lw=0.6))

        sons_offsets = {
            "san_andres": (-78, -6),
            "san_felipe": (-84, -8),
            "jardines_sonsonate": (-68, 16),
            "las_victorias": (22, -26),
            "santa_eugenia_norte": (-86, 12),
            "las_palmeras": (-74, 14),
        }
        for pw in sons_wells:
            w = pw["well"]
            col = "#7c3aed"
            ax_s.plot([w.lon, pw["proj_lon"]], [w.lat, pw["proj_lat"]], linestyle=":", color=col, lw=1.6, zorder=6)
            ax_s.scatter([pw["proj_lon"]], [pw["proj_lat"]], marker="o", s=34, color=col, edgecolor="white", zorder=7)
            ax_s.scatter([w.lon], [w.lat], marker="s", s=62, color=col, edgecolor="black", zorder=8)
            ox, oy = sons_offsets.get(w.well_id, (-60, 8))
            lbl = f"{w.short_name}\n({pw['dist_m']:.0f} m | {w.total_depth_m:.0f} m)"
            ax_s.annotate(
                lbl, xy=(w.lon, w.lat), xytext=(ox, oy), textcoords="offset points",
                fontsize=7.2, fontweight="bold", color="#4c1d95", path_effects=text_stroke,
                arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7)
            )

        ax_s.set_aspect(aspect_geo)
        ax_s.margins(x=0.25, y=0.18)
        ax_s.set_xlabel("Longitud (°W)", fontsize=10.0)
        ax_s.set_ylabel("Latitud (°N)", fontsize=10.0)
        ax_s.set_title("c) Zoom Piedemonte Sonsonate–Izalco", fontsize=10.5, fontweight="bold", loc="left")
        ax_s.grid(True, linestyle="--", alpha=0.35)
        ax_s.legend(loc="lower right", fontsize=7.0, framealpha=0.93)

    fig.suptitle("Georreferenciación del cable OPGW ETESAL y red multi-pozo (Acajutla–Sonsonate)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure to {save_path}")


def plot_fv_and_1d_profile(
    freqs: np.ndarray,
    velocities_kms: np.ndarray,
    power_fv: np.ndarray,
    depth_m: np.ndarray,
    vs_kms: np.ndarray,
    save_path: str = "2_2_fv_and_1d_profile.png",
    v_curve_kms: Optional[np.ndarray] = None,
    z_min_resolved: Optional[float] = None,
    z_max_resolved: Optional[float] = None,
    inv_result=None,
    hybrid_vs_ms: Optional[np.ndarray] = None,
):
    """
    Plots 2-panel figure:
    (a) Phase Velocity (km/s) vs Frequency (Hz) with extracted curve & theoretical Rayleigh modes
    (b) 1D Shear-wave velocity (Vs) vs depth (m) comparing empirical, hybrid, and inverted models.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.1), gridspec_kw={"width_ratios": [1.4, 0.95]})

    # Panel a: f-v spectrum with normalized energy
    col_max = np.max(power_fv, axis=0, keepdims=True)
    global_max = np.max(power_fv)
    pos_cols = col_max[col_max > 0]
    ref_max = float(np.percentile(pos_cols, 90)) if pos_cols.size > 0 else float(global_max)
    valid_cols = (col_max > 0.01 * ref_max)
    norm_fv = np.where(valid_cols, power_fv / (col_max + 1e-12), 0.0)
    norm_fv = np.clip(norm_fv, 0.0, 1.0)

    extent = [freqs[0], freqs[-1], velocities_kms[0], velocities_kms[-1]]
    im = axes[0].imshow(
        norm_fv,
        aspect='auto',
        origin='lower',
        cmap='jet',
        extent=extent,
        vmin=0.0,
        vmax=1.0
    )
    if v_curve_kms is not None:
        finite_c = np.isfinite(v_curve_kms) & (freqs <= min(60.0, freqs[-1]))
        if np.any(finite_c):
            axes[0].plot(
                freqs[finite_c], v_curve_kms[finite_c],
                color='white', lw=2.1,
                path_effects=[pe.withStroke(linewidth=3.4, foreground='black')],
                label="Curva extraída v(f)"
            )
    if inv_result is not None:
        f_th = inv_result.f_eval
        ok0 = np.isfinite(inv_result.c_m0_ms)
        if np.any(ok0):
            axes[0].plot(
                f_th[ok0], inv_result.c_m0_ms[ok0] / 1000.0,
                color='#22d3ee', lw=2.0, linestyle='-',
                path_effects=[pe.withStroke(linewidth=3.0, foreground='black')],
                label=f"M0 teórico (RMS {inv_result.rms_misfit_ms:.0f} m/s)"
            )
        ok1 = np.isfinite(inv_result.c_m1_ms)
        if np.any(ok1):
            axes[0].plot(
                f_th[ok1], inv_result.c_m1_ms[ok1] / 1000.0,
                color='#fde047', lw=1.7, linestyle='--',
                path_effects=[pe.withStroke(linewidth=2.8, foreground='black')],
                label="M1 teórico (1.er modo sup.)"
            )
    if (v_curve_kms is not None) or (inv_result is not None):
        axes[0].legend(loc='upper right', fontsize=8.5, framealpha=0.90)

    axes[0].set_xlim(0.0, min(60.0, freqs[-1]))
    axes[0].set_ylim(velocities_kms[0], velocities_kms[-1])
    axes[0].set_xlabel("Frecuencia (Hz)", fontsize=11)
    axes[0].set_ylabel("Velocidad de fase (km/s)", fontsize=11)
    axes[0].set_title("a) Espectro F-V (Velocidad de fase)", fontsize=11, fontweight='bold', loc='left')
    fig.colorbar(im, ax=axes[0], label="Energía normalizada")

    # Annotations (Normal modes, Leaky modes) anchored dynamically to actual spectral energy
    f_plot_max = min(60.0, float(freqs[-1]))
    if f_plot_max >= 35.0:
        # 1) Normal modes: point directly onto the extracted dispersion ridge around ~22 Hz
        f_norm, v_norm = 22.0, 1.1
        if v_curve_kms is not None:
            fc_mask = np.isfinite(v_curve_kms) & (freqs >= 12.0) & (freqs <= min(32.0, f_plot_max))
            if np.any(fc_mask):
                f_norm = float(np.clip(22.0, freqs[fc_mask][0], freqs[fc_mask][-1]))
                v_norm = float(np.interp(f_norm, freqs[fc_mask], v_curve_kms[fc_mask]))
        else:
            fm = (freqs >= 14.0) & (freqs <= 30.0)
            vm = (velocities_kms >= 0.6) & (velocities_kms <= 1.8)
            if np.any(fm) and np.any(vm):
                sub = norm_fv[np.ix_(vm, fm)]
                vi, fi = np.unravel_index(int(np.argmax(sub)), sub.shape)
                f_norm = float(freqs[fm][fi])
                v_norm = float(velocities_kms[vm][vi])

        axes[0].annotate(
            "Modos normales",
            xy=(f_norm, v_norm),
            xytext=(min(f_norm + 6.0, f_plot_max - 16.0), min(v_norm + 0.68, 2.05)),
            arrowprops=dict(color='white', arrowstyle='->', lw=1.6),
            fontsize=9.5,
            fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.88),
        )

        # 2) Leaky modes: point to the strongest high-velocity energy patch (Vs < v_phase < Vp)
        fm_l = (freqs >= 12.0) & (freqs <= min(32.0, f_plot_max - 12.0))
        vm_l = (velocities_kms >= 2.5) & (velocities_kms <= min(3.82, float(velocities_kms[-1]) - 0.12))
        if np.any(fm_l) and np.any(vm_l):
            sub_l = norm_fv[np.ix_(vm_l, fm_l)]
            # Smooth locally so the arrow targets the center of an energy patch, not an isolated pixel
            k_v = min(7, sub_l.shape[0])
            k_f = min(7, sub_l.shape[1])
            if k_v >= 3 and k_f >= 3:
                ker_v = np.ones(k_v) / k_v
                ker_f = np.ones(k_f) / k_f
                sm_l = np.apply_along_axis(lambda a: np.convolve(a, ker_f, mode='same'), 1, sub_l)
                sm_l = np.apply_along_axis(lambda a: np.convolve(a, ker_v, mode='same'), 0, sm_l)
            else:
                sm_l = sub_l
            if float(np.max(sm_l)) >= 0.35:
                vi_l, fi_l = np.unravel_index(int(np.argmax(sm_l)), sm_l.shape)
                f_leak = float(freqs[fm_l][fi_l])
                v_leak = float(velocities_kms[vm_l][vi_l])
                txt_f = min(max(f_leak + 7.0, 24.0), f_plot_max - 16.0)
                txt_v = max(2.35, min(v_leak - 0.85, 2.95))
                axes[0].annotate(
                    "Modos con fuga",
                    xy=(f_leak, v_leak),
                    xytext=(txt_f, txt_v),
                    arrowprops=dict(color='white', arrowstyle='->', lw=1.6),
                    fontsize=9.5,
                    fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.88),
                )

    # Panel b: 1D Vs profile in depth
    if len(depth_m) > 0 and len(vs_kms) > 0:
        vs_ms = vs_kms * 1000.0
        z_max_d = float(np.max(depth_m))
        z_lo = float(z_min_resolved) if (z_min_resolved is not None and z_min_resolved > 0.0) else 0.0
        z_hi = float(z_max_resolved) if (z_max_resolved is not None and z_max_resolved < z_max_d) else z_max_d
        has_deep_extrap = z_hi < z_max_d - 1e-3
        has_extrap = (z_lo > 0.0) or has_deep_extrap

        if has_extrap:
            _draw_layered_profile(axes[1], depth_m, vs_ms, z_lo, z_hi, "DAS puro (λ/2)", lw=2.0)
            if z_lo > 0.0:
                axes[1].axhspan(0.0, z_lo, color='gray', alpha=0.14,
                                label=None if has_deep_extrap else "Zona extrapolada")
            if has_deep_extrap:
                axes[1].axhspan(z_hi, z_max_d, color='gray', alpha=0.14,
                                label=f"Zona extrapolada ($>\\lambda_{{\\max}}/2 \\approx {z_hi:.0f}$ m)")
        else:
            _draw_layered_profile(axes[1], depth_m, vs_ms, 0.0, z_max_d, "DAS puro (λ/2)", lw=2.0)

        if z_max_resolved is not None and float(z_max_resolved) > 0.0:
            z_cons = float(z_max_resolved) * (2.0 / 3.0)
            if 0.0 < z_cons < z_max_d - 30.0:
                axes[1].axhline(z_cons, color='#64748b', linestyle=':', lw=1.2,
                                label=f"Sensibilidad $\\lambda_{{\\max}}/3 \\approx {z_cons:.0f}$ m")

        all_v = [vs_ms]
        if hybrid_vs_ms is not None:
            axes[1].plot(hybrid_vs_ms, depth_m, color='#0f766e', lw=2.0, label="Híbrido Pozo+DAS")
            all_v.append(hybrid_vs_ms)
        if inv_result is not None:
            has_deep_lvz = (
                hasattr(inv_result, "vs_layers_ms")
                and len(inv_result.vs_layers_ms) >= 6
                and float(inv_result.vs_layers_ms[5]) < float(inv_result.vs_layers_ms[4])
            )
            inv_lbl = "Inversión 1D Rayleigh (LVZ 50–70 m)" if has_deep_lvz else "Inversión 1D Rayleigh (no monótona)"
            axes[1].plot(inv_result.vs_grid_ms, inv_result.z_grid_m, color='#1d4ed8', lw=2.2, linestyle='-', label=inv_lbl)
            all_v.append(inv_result.vs_grid_ms)

        v_cat = np.concatenate(all_v)
        v_lo, v_hi = float(np.min(v_cat)), float(np.max(v_cat))
        pad = max(120.0, 0.12 * (v_hi - v_lo))
        x_min = max(0.0, float(np.floor((v_lo - pad) / 100.0) * 100.0))
        x_max = float(np.ceil((v_hi + pad) / 100.0) * 100.0)
        axes[1].set_xlim(x_min, x_max)
        axes[1].set_ylim(z_max_d, 0.0)
        axes[1].set_xlabel("Vs (m/s)", fontsize=11)
        axes[1].set_ylabel("Profundidad z (m)", fontsize=11)
        axes[1].set_title("b) Modelo 1D regional (0 – 1000 m)", fontsize=11, fontweight='bold', loc='left')
        axes[1].grid(True, linestyle='--', alpha=0.5)
        axes[1].legend(loc='lower left' if np.mean(vs_ms[depth_m > 0.7 * z_max_d]) > 0.5 * (x_min + x_max) else 'lower right', fontsize=8.2, framealpha=0.92)
    else:
        axes[1].text(0.5, 0.5, "Datos de profundidad insuficientes", ha='center', va='center')

    fig.suptitle("Espectro frecuencia–velocidad de fase, inversión Rayleigh 1D y modelo regional", fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved figure to {save_path}")


def plot_depth_zoom_vs30(
    depth_m: np.ndarray,
    vs_kms: np.ndarray,
    vs30_val: float,
    site_class: str,
    save_path: str = "2_2_c_vs30_depth_zoom.png",
    z_min_resolved: Optional[float] = None,
    z_max_resolved: Optional[float] = None,
    borehole_z: Optional[np.ndarray] = None,
    borehole_vs: Optional[np.ndarray] = None,
    hybrid_vs: Optional[np.ndarray] = None,
    inverted_z: Optional[np.ndarray] = None,
    inverted_vs: Optional[np.ndarray] = None,
    vs30_borehole: Optional[float] = None,
    site_class_borehole: Optional[str] = None,
    vs30_hybrid: Optional[float] = None,
    site_class_hybrid: Optional[str] = None,
    litho_horizons: Optional[Sequence[Tuple[float, str]]] = None,
):
    """
    Plots zoomed 1D shear-wave velocity profile down to 400 m, comparing pure DAS,
    hybrid borehole+DAS calibration, inverted 1D Rayleigh model, and measured Down-Hole data.
    """
    fig, ax = plt.subplots(figsize=(7.6, 6.2))

    mask400 = (depth_m >= 0.0) & (depth_m <= 400.0)
    z_sub = depth_m[mask400]
    vs_sub = vs_kms[mask400] * 1000.0

    z_lo = float(z_min_resolved) if (z_min_resolved is not None and z_min_resolved > 0.0) else 0.0
    z_hi = min(400.0, float(z_max_resolved)) if z_max_resolved is not None else 400.0
    has_extrap = (z_lo > 0.0) or (z_hi < 399.0)

    if has_extrap:
        _draw_layered_profile(ax, z_sub, vs_sub, z_lo, z_hi, "DAS puro (0–400 m)", lw=2.0)
        extrap_labeled = False
        if z_lo > 0.0:
            ax.axhspan(0.0, z_lo, color='gray', alpha=0.14, label="Zona ciega DAS (extrapolada)")
            extrap_labeled = True
        if z_hi < 399.0:
            ax.axhspan(z_hi, 400.0, color='gray', alpha=0.14,
                       label=None if extrap_labeled else "Zona extrapolada")
    else:
        _draw_layered_profile(ax, z_sub, vs_sub, 0.0, 400.0, "DAS puro (0–400 m)", lw=2.0)

    v_sets = [vs_sub]
    if hybrid_vs is not None:
        hyb_sub = np.asarray(hybrid_vs)[mask400]
        ax.plot(hyb_sub, z_sub, color='#0f766e', lw=2.2, label="Perfil híbrido (Pozo + DAS)")
        v_sets.append(hyb_sub)
    if inverted_z is not None and inverted_vs is not None:
        m_inv = (inverted_z >= 0.0) & (inverted_z <= 400.0)
        if np.any(m_inv):
            ax.plot(inverted_vs[m_inv], inverted_z[m_inv], color='#1d4ed8', lw=2.1, label="Inversión 1D Rayleigh")
            v_sets.append(inverted_vs[m_inv])
    if borehole_z is not None and borehole_vs is not None:
        fin = np.isfinite(borehole_vs) & (borehole_z <= 50.0)
        if np.any(fin):
            ax.plot(borehole_vs[fin], borehole_z[fin], color='#15803d', lw=2.4, linestyle='-', zorder=6,
                    label="Pozo Down-Hole medido (0–50 m)")
            v_sets.append(borehole_vs[fin])

    if litho_horizons:
        for z_h, _ in litho_horizons:
            if 0.0 < z_h <= 100.0:
                ax.axhline(z_h, color='#94a3b8', linestyle=':', lw=0.9, alpha=0.8)

    ax.axhline(30.0, color='blue', linestyle='--', lw=1.8, label="Horizonte 30 m (Vs30)")
    ax.set_ylim(400.0, 0.0)

    v_cat = np.concatenate(v_sets)
    v_lo, v_hi = float(np.min(v_cat)), float(np.max(v_cat))
    pad = max(120.0, 0.10 * (v_hi - v_lo))
    x_min = max(0.0, float(np.floor((v_lo - pad) / 100.0) * 100.0))
    x_max = float(np.ceil((v_hi + pad) / 100.0) * 100.0)
    ax.set_xlim(x_min, x_max)
    ax.set_xlabel("Velocidad de onda de corte Vs (m/s)", fontsize=11)
    ax.set_ylabel("Profundidad z (m)", fontsize=11)
    ax.set_title("Perfil 1D somero (0 – 400 m) y calibración de Vs30", fontsize=11.5, fontweight='bold', loc='left')
    ax.grid(True, linestyle='--', alpha=0.5)

    lines = [f"Vs30 DAS puro = {vs30_val:.1f} m/s ({_clean_site_class(site_class)})"]
    if vs30_hybrid is not None and site_class_hybrid is not None:
        lines.insert(0, f"Vs30 Híbrido = {vs30_hybrid:.1f} m/s ({_clean_site_class(site_class_hybrid)})")
    if vs30_borehole is not None and site_class_borehole is not None:
        lines.insert(0, f"Vs30 Pozo (directo) = {vs30_borehole:.1f} m/s ({_clean_site_class(site_class_borehole)})")
    text_info = "\n".join(lines)

    ax.text(
        0.04, 0.50, text_info,
        transform=ax.transAxes, fontsize=9.2, fontweight='bold',
        va='center', ha='left',
        bbox=dict(boxstyle='round,pad=0.45', facecolor='aliceblue', edgecolor='#2563eb', alpha=0.94)
    )
    ax.legend(loc='lower left', fontsize=8.3, framealpha=0.94)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved figure to {save_path}")


def _draw_litho_column(
    ax,
    x_center: float,
    width: float,
    well,
    top_ref: float = 0.0,
    z_sign: float = 1.0,
    max_depth_m: Optional[float] = None,
    alpha: float = 0.92,
    lw: float = 0.45,
    show_water_table: bool = True,
):
    """Draws a color-coded stratigraphic well column using FACIES_META."""
    from .borehole import FACIES_META

    x0 = float(x_center) - 0.5 * float(width)
    for iv in well.intervals:
        zt = float(iv.z_top_m)
        zb = float(iv.z_bot_m)
        if max_depth_m is not None:
            if zt >= max_depth_m:
                break
            zb = min(zb, float(max_depth_m))
        y_a = top_ref + z_sign * zt
        y_b = top_ref + z_sign * zb
        y_lo = min(y_a, y_b)
        h_val = abs(y_b - y_a)
        meta = FACIES_META.get(iv.facies, {"color": "#94a3b8"})
        rect = Rectangle(
            (x0, y_lo),
            float(width),
            h_val,
            facecolor=meta["color"],
            edgecolor="#1e293b",
            linewidth=lw,
            alpha=alpha,
            zorder=5,
        )
        ax.add_patch(rect)

    if show_water_table and well.water_table_m is not None:
        if max_depth_m is None or well.water_table_m <= max_depth_m:
            y_nf = top_ref + z_sign * float(well.water_table_m)
            ax.plot([x0 - 0.18 * width, x0 + 1.18 * width], [y_nf, y_nf],
                    color="#0284c7", lw=1.5, zorder=7)
            ax.scatter([x_center], [y_nf], marker="v", s=26, color="#0284c7",
                       edgecolor="white", lw=0.4, zorder=8)


def _spread_column_positions(
    x_vals: Sequence[float],
    min_sep: float,
    x_min: float,
    x_max: float,
) -> List[float]:
    """Computes minimally displaced horizontal plot centers so adjacent well columns never overlap."""
    n = len(x_vals)
    if n == 0:
        return []
    pos = sorted((float(v), i) for i, v in enumerate(x_vals))
    coords = [float(np.clip(p[0], x_min, x_max)) for p in pos]
    for _ in range(25):
        changed = False
        for k in range(1, n):
            if coords[k] - coords[k - 1] < min_sep:
                diff = min_sep - (coords[k] - coords[k - 1])
                coords[k - 1] -= 0.5 * diff
                coords[k] += 0.5 * diff
                changed = True
        if coords[0] < x_min:
            coords[0] = x_min
            for k in range(1, n):
                if coords[k] - coords[k - 1] < min_sep:
                    coords[k] = coords[k - 1] + min_sep
            changed = True
        if coords[-1] > x_max:
            coords[-1] = x_max
            for k in range(n - 2, -1, -1):
                if coords[k + 1] - coords[k] < min_sep:
                    coords[k] = coords[k + 1] - min_sep
            changed = True
        if not changed:
            break
    out = [0.0] * n
    for (_, orig_i), xc in zip(pos, coords):
        out[orig_i] = float(np.clip(xc, x_min, x_max))
    return out


def plot_borehole_local_validation(
    z_fine: np.ndarray,
    bh_vs: np.ndarray,
    bh_nu: np.ndarray,
    bh_vp: np.ndarray,
    local_das_vs: np.ndarray,
    hybrid_vs: np.ndarray,
    inv_z: Optional[np.ndarray],
    inv_vs: Optional[np.ndarray],
    litho_horizons: Sequence[Tuple[float, str]],
    ch_local_range: Tuple[int, int],
    borehole_proj: dict,
    save_path: str = "2_2_d_borehole_local_validation.png",
    inv_acaj=None,
    inv_sons=None,
    sons_das_vs: Optional[np.ndarray] = None,
    sons_ch_range: Optional[Tuple[int, int]] = None,
    corridor_wells: Optional[Sequence[dict]] = None,
):
    """
    Detailed comparison between Acajutla Down-Hole measurements (Vs, Vp/Vs, Poisson nu),
    local DAS dispersion near Acajutla (and Sonsonate/Izalco when covered), hybrid profile,
    domain-specific 1D Rayleigh inversions, and stratigraphic well columns.
    """
    from .borehole import FACIES_META

    has_dual_domains = (inv_sons is not None) and (sons_das_vs is not None)

    if has_dual_domains:
        fig, axes = plt.subplots(
            1, 3, figsize=(16.8, 6.8),
            gridspec_kw={"width_ratios": [1.28, 1.32, 0.84]}
        )
    else:
        fig, axes = plt.subplots(
            1, 2, figsize=(12.8, 6.0), sharey=True,
            gridspec_kw={"width_ratios": [1.35, 0.85]}
        )

    # Panel (a): SW Acajutla Domain
    z_lim_a = 150.0 if (has_dual_domains or corridor_wells) else 80.0
    ma = z_fine <= z_lim_a
    zf_a = z_fine[ma]
    ax = axes[0]

    fin_bh = np.isfinite(bh_vs[ma])
    if np.any(fin_bh):
        ax.plot(bh_vs[ma][fin_bh], zf_a[fin_bh], color="#15803d", lw=2.6, label="Down-Hole medido (0–50 m)")
        ax.fill_betweenx(zf_a[fin_bh], 0.0, bh_vs[ma][fin_bh], color="#22c55e", alpha=0.11)

    ax.plot(local_das_vs[ma], zf_a, color="#ea580c", lw=1.9, linestyle="--",
            label=f"DAS local SW (ch {ch_local_range[0]}–{ch_local_range[1]})")
    ax.plot(hybrid_vs[ma], zf_a, color="#0f766e", lw=2.0, linestyle="-.",
            label="Perfil híbrido (Pozo + DAS)")

    inv_use_a = inv_acaj if inv_acaj is not None else None
    if inv_use_a is not None:
        mi = inv_use_a.z_grid_m <= z_lim_a
        if np.any(mi):
            ax.plot(inv_use_a.vs_grid_ms[mi], inv_use_a.z_grid_m[mi], color="#1d4ed8", lw=2.2,
                    label=f"Inv. 1D Acajutla (RMS {inv_use_a.rms_misfit_ms:.0f} m/s)")
    elif inv_z is not None and inv_vs is not None:
        mi = inv_z <= z_lim_a
        if np.any(mi):
            m_above = (inv_z >= 30.0) & (inv_z < 50.0)
            m_lvz = (inv_z >= 50.0) & (inv_z <= 70.0)
            has_lvz_50_70 = (
                np.any(m_above) and np.any(m_lvz)
                and float(np.mean(inv_vs[m_lvz])) < float(np.mean(inv_vs[m_above]))
            )
            inv_lbl = "Inversión 1D Rayleigh (LVZ 50–70 m)" if has_lvz_50_70 else "Inversión 1D Rayleigh"
            ax.plot(inv_vs[mi], inv_z[mi], color="#1d4ed8", lw=2.2, label=inv_lbl)

    for z_h, lbl in litho_horizons:
        if z_h <= min(80.0, z_lim_a):
            ax.axhline(z_h, color="#475569", linestyle=":", lw=0.95, alpha=0.75)
            if 29.0 <= z_h <= 30.5:
                y_txt, va_txt = z_h + 1.2, "top"
            else:
                y_txt, va_txt = z_h - 0.8, "bottom"
            ax.text(1780.0 if corridor_wells else 1680.0, y_txt, lbl, fontsize=6.9, color="#334155",
                    ha="right", va=va_txt, bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.80))

    acaj_cols = [
        pw["well"] for pw in (corridor_wells or [])
        if pw["well"].role == "corredor_acajutla"
    ]
    if acaj_cols:
        ax.axhline(0.0, color="#0f172a", lw=0.8)
        x_cols = np.linspace(2220.0, 2760.0, len(acaj_cols))
        short_lbls = {
            "santa_agueda": "S.Ág.",
            "ivu_acajutla": "IVU",
            "la_magdalena": "Magd.",
            "acajutla_n5": "Acaj.5",
        }
        for xc, w in zip(x_cols, acaj_cols):
            _draw_litho_column(ax, float(xc), 115.0, w, top_ref=0.0, z_sign=1.0, max_depth_m=z_lim_a)
            ax.text(float(xc), -3.0, short_lbls.get(w.well_id, w.short_name[:6]),
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1e293b")
        ax.set_xlim(0.0, 2900.0)
        ax.set_ylim(z_lim_a + 4.0, -17.0)
        ax.set_yticks(np.arange(0, int(z_lim_a) + 1, 25))
    else:
        ax.set_xlim(0.0, 1750.0)
        ax.set_ylim(z_lim_a, 0.0)

    ax.set_xlabel("Velocidad de onda de corte Vs (m/s)", fontsize=10.0)
    ax.set_ylabel("Profundidad z (m)", fontsize=10.0)
    ax.set_title(
        f"a) Dominio SW Acajutla (d = {borehole_proj['dist_m']:.0f} m, ch {ch_local_range[0]}–{ch_local_range[1]})",
        fontsize=10.0, fontweight="bold", loc="left"
    )
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower left", fontsize=7.2, framealpha=0.93)

    # Panel (b): NE Sonsonate/Izalco Domain (if dual)
    if has_dual_domains:
        ax_ne = axes[1]
        z_lim_b = 300.0
        mb = z_fine <= z_lim_b
        zf_b = z_fine[mb]

        ch_s_lbl = f"ch {sons_ch_range[0]}–{sons_ch_range[1]}" if sons_ch_range else "tramo NE"
        ax_ne.plot(sons_das_vs[mb], zf_b, color="#ea580c", lw=2.0, linestyle="--",
                   label=f"DAS local NE ({ch_s_lbl})")
        if inv_sons is not None:
            mi_s = inv_sons.z_grid_m <= z_lim_b
            if np.any(mi_s):
                ax_ne.plot(inv_sons.vs_grid_ms[mi_s], inv_sons.z_grid_m[mi_s], color="#1d4ed8", lw=2.3,
                           label=f"Inv. 1D Sonsonate (RMS {inv_sons.rms_misfit_ms:.0f} m/s)")

        ax_ne.axhspan(153.0, 219.0, color="#fbbf24", alpha=0.14, label="Horiz. ceniza/arcilla Sta. Eugenia (153–219 m)")
        ax_ne.axhline(153.0, color="#b45309", linestyle=":", lw=1.0, alpha=0.8)
        ax_ne.axhline(219.0, color="#b45309", linestyle=":", lw=1.0, alpha=0.8)

        sons_pick_ids = ("san_andres", "las_victorias", "santa_eugenia_norte", "las_palmeras")
        well_map = {pw["well_id"]: pw["well"] for pw in (corridor_wells or [])}
        sons_cols = [well_map[wid] for wid in sons_pick_ids if wid in well_map]
        if sons_cols:
            ax_ne.axhline(0.0, color="#0f172a", lw=0.8)
            x_cols_b = np.linspace(3800.0, 4580.0, len(sons_cols))
            short_b = {
                "san_andres": "S.And.",
                "las_victorias": "Vict.",
                "santa_eugenia_norte": "S.Eug.",
                "las_palmeras": "Palm.",
            }
            for xc, w in zip(x_cols_b, sons_cols):
                _draw_litho_column(ax_ne, float(xc), 185.0, w, top_ref=0.0, z_sign=1.0, max_depth_m=z_lim_b)
                ax_ne.text(float(xc), -6.0, short_b.get(w.well_id, w.short_name[:6]),
                           ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1e293b")
            ax_ne.set_xlim(0.0, 4800.0)
            ax_ne.set_ylim(z_lim_b + 6.0, -34.0)
            ax_ne.set_yticks(np.arange(0, int(z_lim_b) + 1, 50))
        else:
            ax_ne.set_xlim(0.0, 3800.0)
            ax_ne.set_ylim(z_lim_b, 0.0)

        ax_ne.set_xlabel("Velocidad de onda de corte Vs (m/s)", fontsize=10.0)
        ax_ne.set_ylabel("Profundidad z (m)", fontsize=10.0)
        ax_ne.set_title("b) Dominio NE Sonsonate–Izalco (0–300 m)", fontsize=10.0, fontweight="bold", loc="left")
        ax_ne.grid(True, linestyle="--", alpha=0.45)
        ax_ne.legend(loc="lower left", fontsize=7.0, framealpha=0.93)

        ax2 = axes[2]
    else:
        ax2 = axes[1]

    # Elastic Vp/Vs and Poisson ratio panel (0-80 m)
    m80 = z_fine <= 80.0
    zf80 = z_fine[m80]
    fin_80 = np.isfinite(bh_vs[m80])
    vp_vs_bh = bh_vp[m80][fin_80] / bh_vs[m80][fin_80]
    nu_vals = bh_nu[m80][fin_80]
    ax2.plot(vp_vs_bh, zf80[fin_80], color="#7c3aed", lw=2.3, label="Vp/Vs Down-Hole (Acajutla)")
    ax2.axvline(1.73, color="#94a3b8", linestyle="--", lw=1.2, label="Roca seca (1.73)")
    ax2.axhline(28.0, color="#0284c7", linestyle=":", lw=1.4, label="NF Sta. Águeda (28 m)")
    if has_dual_domains:
        ax2.axhspan(18.3, 36.3, color="#38bdf8", alpha=0.10, label="Rango NF Acajutla (18–36 m)")
        ax2.set_ylim(80.0, 0.0)
    ax2.set_xlim(1.3, 3.2)
    ax2.set_xlabel("Razón Vp/Vs (adimensional)", fontsize=10.0)
    panel_lbl = "c)" if has_dual_domains else "b)"
    ax2.set_title(f"{panel_lbl} Vp/Vs y Poisson ν (0–80 m)", fontsize=10.0, fontweight="bold", loc="left")
    ax2.grid(True, linestyle="--", alpha=0.45)

    ax2_top = ax2.twiny()
    ax2_top.plot(nu_vals, zf80[fin_80], color="#0284c7", lw=1.7, linestyle="-.", label="Poisson ν")
    ax2_top.set_xlim(0.10, 0.48)
    ax2_top.set_xlabel("Coeficiente de Poisson ν", fontsize=9.2, color="#0284c7")
    ax2_top.tick_params(axis="x", labelcolor="#0284c7")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_top.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.0, framealpha=0.93)

    if corridor_wells:
        handles = [Patch(facecolor=m["color"], edgecolor="#1e293b", lw=0.6, label=m["label"])
                   for m in FACIES_META.values()]
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.0,
                   framealpha=0.95, bbox_to_anchor=(0.5, 0.01))
        fig.suptitle("Validación multi-pozo e inversión Rayleigh 1D por dominios geológicos", fontsize=12.0, fontweight="bold")
        fig.tight_layout(rect=[0.0, 0.09, 1.0, 0.95])
    else:
        fig.suptitle("Validación directa con Sondeo Geológico y Down-Hole Acajutla (Pozo N.° 1)", fontsize=12.0, fontweight="bold")
        plt.tight_layout()

    plt.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure to {save_path}")


def plot_corridor_well_correlation(
    base_vel: np.ndarray,
    vp_vs_2d: np.ndarray,
    rtm_image: np.ndarray,
    dx: float,
    dz: float,
    s_start_m: float,
    fault_x_idx: int,
    z_nf_x: np.ndarray,
    elev_x: np.ndarray,
    projected_wells: Sequence[dict],
    bends_s_m: Optional[Sequence[float]] = None,
    rtm_label: str = "TSW-RTM Elástico P-SV 2D",
    fault_label: str = "Máximo gradiente lateral",
    save_path: str = "3_b_correlacion_pozos_vs2d.png",
):
    """
    3-panel geological-geophysical correlation along the ETESAL OPGW corridor:
    (a) Depth 0-350 m: pseudo-2D Vs(x,z) + well columns + interpolated water table z_NF(x)
    (b) Absolute elevation (msnm): topographic profile + lithology columns + piezometric surface
    (c) Depth 0-500 m: TSW-RTM migrated image + Vp/Vs contours + well columns.
    """
    from .borehole import FACIES_META

    nz, nx = base_vel.shape
    x_km = np.arange(nx, dtype=np.float64) * dx / 1000.0
    L_km = float(nx * dx / 1000.0)
    fault_km = float(fault_x_idx * dx / 1000.0)
    text_stroke = [pe.withStroke(linewidth=2.3, foreground="white")]

    corridor = [
        pw for pw in projected_wells
        if pw.get("is_corridor", False)
        and (-0.5 <= (float(pw["s_ground_m"]) - s_start_m) / 1000.0 <= L_km + 0.9)
    ]
    raw_x_km = [(float(pw["s_ground_m"]) - s_start_m) / 1000.0 for pw in corridor]
    col_w_km = max(0.36, 0.019 * L_km)
    spread_x_km = _spread_column_positions(raw_x_km, min_sep=max(0.68, col_w_km * 1.55), x_min=0.35, x_max=max(0.6, L_km - 0.35))
    short_map = {
        "acajutla_n5": "Acaj. 5",
        "ivu_acajutla": "IVU",
        "santa_agueda": "Sta. Águeda",
        "la_magdalena": "La Magd.",
        "san_andres": "San Andrés",
        "san_felipe": "San Felipe",
        "jardines_sonsonate": "Jardines",
        "las_victorias": "Las Vict.",
        "santa_eugenia_norte": "Sta. Eugenia",
        "las_palmeras": "Las Palm.",
    }

    fig, axes = plt.subplots(3, 1, figsize=(14.8, 12.6))

    # Panel (a): Depth 0 - 350 m on Vs(x, z)
    ax_a = axes[0]
    iz_a = min(nz, max(6, int(round(350.0 / dz)) + 1))
    z_max_a = iz_a * dz
    ext_a = [0.0, L_km, z_max_a, 0.0]
    im_vs = ax_a.imshow(base_vel[:iz_a, :], aspect="auto", cmap="viridis", extent=ext_a, vmin=350.0, vmax=2800.0, alpha=0.88)
    ax_a.plot(x_km, z_nf_x, color="#0284c7", lw=2.1, linestyle="--",
              path_effects=[pe.withStroke(linewidth=3.2, foreground="white")],
              label="Nivel freático interpolado z_NF(x)", zorder=6)
    ax_a.axvline(fault_km, color="#dc2626", lw=1.8, linestyle="--", label=f"{fault_label} ({fault_km:.2f} km)", zorder=6)

    for b_s in (bends_s_m or []):
        bx = (float(b_s) - s_start_m) / 1000.0
        if 0.0 <= bx <= L_km:
            ax_a.axvline(bx, color="#f97316", lw=0.85, linestyle=":", alpha=0.75, zorder=4)

    for pw, x_true, x_plt in zip(corridor, raw_x_km, spread_x_km):
        w = pw["well"]
        _draw_litho_column(ax_a, x_plt, col_w_km, w, top_ref=0.0, z_sign=1.0, max_depth_m=z_max_a)
        if abs(x_plt - x_true) > 0.08:
            ax_a.plot([np.clip(x_true, 0.0, L_km), x_plt], [4.0, 0.0], color="#0f172a", lw=0.7, zorder=6)
        lbl_s = short_map.get(w.well_id, w.short_name)
        is_right_edge = (x_plt > L_km - 1.3)
        ax_a.text(
            x_plt + (0.08 if is_right_edge else -0.06),
            -8.0,
            lbl_s,
            ha="right" if is_right_edge else "left",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            rotation=-36 if is_right_edge else 38,
            color="#0f172a",
            path_effects=text_stroke,
        )

    ax_a.set_xlim(0.0, L_km)
    ax_a.set_ylim(z_max_a, -82.0)
    ax_a.set_yticks(np.arange(0, int(z_max_a) + 1, 50))
    ax_a.set_ylabel("Profundidad z (m)", fontsize=10.0)
    ax_a.set_title("a) Correlación litológica y nivel freático sobre Vs(x, z) pseudo-2D (0–350 m)",
                   fontsize=10.8, fontweight="bold", loc="left")
    ax_a.legend(loc="lower left", fontsize=8.0, framealpha=0.92)
    cbar_a = fig.colorbar(im_vs, ax=ax_a, pad=0.015, fraction=0.022)
    cbar_a.set_label("Vs (m/s)", fontsize=9.0)

    # Panel (b): Absolute elevation msnm
    ax_b = axes[1]
    ax_b.fill_between(x_km, -180.0, elev_x, color="#f1f5f9", zorder=1)
    ax_b.plot(x_km, elev_x, color="#475569", lw=1.8, label="Perfil topográfico interpolado (msnm)", zorder=4)
    ax_b.plot(x_km, elev_x - z_nf_x, color="#0284c7", lw=1.8, linestyle="--",
              label="Superficie piezométrica N.E. (msnm)", zorder=6)
    ax_b.axhline(0.0, color="#0369a1", lw=1.0, linestyle="-.", alpha=0.65, label="Nivel medio del mar (0 msnm)", zorder=3)
    ax_b.axvline(fault_km, color="#dc2626", lw=1.6, linestyle="--", alpha=0.8, zorder=4)

    for pw, x_plt in zip(corridor, spread_x_km):
        w = pw["well"]
        if w.elevation_m is None:
            continue
        _draw_litho_column(ax_b, x_plt, col_w_km, w, top_ref=float(w.elevation_m), z_sign=-1.0)
        lbl_s = short_map.get(w.well_id, w.short_name)
        is_right_edge = (x_plt > L_km - 1.3)
        if w.well_id == "san_felipe":
            y_lbl = float(w.elevation_m) - float(w.total_depth_m) - 12.0
            ax_b.text(x_plt, y_lbl, lbl_s, ha="center", va="top", fontsize=7.3,
                      fontweight="bold", color="#1e293b", path_effects=text_stroke)
        else:
            ax_b.text(
                x_plt + (0.08 if is_right_edge else -0.06),
                float(w.elevation_m) + 12.0,
                lbl_s,
                ha="right" if is_right_edge else "left",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                rotation=-36 if is_right_edge else 38,
                color="#1e293b",
                path_effects=text_stroke,
            )

    ax_b.set_xlim(0.0, L_km)
    y_hi = max(540.0, float(np.max(elev_x)) + 145.0)
    ax_b.set_ylim(-150.0, y_hi)
    ax_b.set_ylabel("Cota absoluta (msnm)", fontsize=10.0)
    ax_b.set_title("b) Sección estructural en cota absoluta (msnm): relieve costero–piedemonte y columnas litológicas",
                   fontsize=10.8, fontweight="bold", loc="left")
    ax_b.grid(True, linestyle="--", alpha=0.35)
    ax_b.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    # Panel (c): Migrated TSW-RTM image (0 - 500 m) + Vp/Vs contours + wells
    ax_c = axes[2]
    iz_c = min(nz, max(6, int(round(500.0 / dz)) + 1))
    z_max_c = iz_c * dz
    ext_c = [0.0, L_km, z_max_c, 0.0]
    ax_c.imshow(base_vel[:iz_c, :], aspect="auto", cmap="viridis", extent=ext_c, alpha=0.40)
    vmax_r = float(np.percentile(np.abs(rtm_image[:iz_c, :]), 99.5)) or 1.0
    ax_c.imshow(rtm_image[:iz_c, :], aspect="auto", cmap="gray", extent=ext_c, vmin=-vmax_r, vmax=vmax_r, alpha=0.72)

    z_c_ax = np.arange(iz_c, dtype=np.float64) * dz
    if float(np.max(vp_vs_2d[:iz_c, :])) > 2.02 and float(np.min(vp_vs_2d[:iz_c, :])) < 2.18:
        cs = ax_c.contour(x_km, z_c_ax, vp_vs_2d[:iz_c, :], levels=[2.0, 2.2],
                          colors=["#fde047", "#38bdf8"], linewidths=1.2, linestyles=["--", "-"], zorder=6)
        ax_c.clabel(cs, fmt="Vp/Vs=%.1f", fontsize=7.5, inline=True)

    ax_c.plot(x_km, z_nf_x, color="#38bdf8", lw=1.4, linestyle=":", zorder=6)
    ax_c.axvline(fault_km, color="#dc2626", lw=1.6, linestyle="--", zorder=6)

    for pw, x_plt in zip(corridor, spread_x_km):
        _draw_litho_column(ax_c, x_plt, col_w_km * 0.88, pw["well"], top_ref=0.0, z_sign=1.0,
                           max_depth_m=z_max_c, alpha=0.80, lw=0.35, show_water_table=False)

    ax_c.set_xlim(0.0, L_km)
    ax_c.set_ylim(z_max_c, 0.0)
    ax_c.set_xlabel("Distancia relativa en ventana DAS (km)", fontsize=10.5)
    ax_c.set_ylabel("Profundidad z (m)", fontsize=10.0)
    ax_c.set_title(f"c) Imagen migrada {rtm_label} (0–500 m) con contornos Vp/Vs(x, z) y control de pozos",
                   fontsize=10.8, fontweight="bold", loc="left")

    facies_handles = [Patch(facecolor=m["color"], edgecolor="#1e293b", lw=0.6, label=m["label"])
                      for m in FACIES_META.values()]
    fig.legend(handles=facies_handles, loc="lower center", ncol=3, fontsize=8.5,
               framealpha=0.95, bbox_to_anchor=(0.5, 0.008))
    fig.suptitle("Correlación geológica–geofísica integrada a lo largo del corredor OPGW Acajutla–Sonsonate",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.065, 1.0, 0.965])
    plt.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure to {save_path}")


def plot_fs_spectrum(
    freqs: np.ndarray,
    slowness_skm: np.ndarray,
    power_fs: np.ndarray,
    save_path: str = "2_3_fs_spectrum.png"
):
    """
    Plots Phase Slowness (s/km) on Y-axis vs Frequency (Hz) on X-axis,
    with reference slowness dashed lines. Replicates Numeral 2.3.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    col_max = np.max(power_fs, axis=0, keepdims=True)
    global_max = np.max(power_fs)
    pos_cols = col_max[col_max > 0]
    ref_max = float(np.percentile(pos_cols, 90)) if pos_cols.size > 0 else float(global_max)
    valid_cols = (col_max > 0.01 * ref_max)
    norm_fs = np.where(valid_cols, power_fs / (col_max + 1e-12), 0.0)
    norm_fs = np.clip(norm_fs, 0.0, 1.0)

    extent = [freqs[0], freqs[-1], slowness_skm[0], slowness_skm[-1]]
    im = ax.imshow(
        norm_fs,
        aspect='auto',
        origin='lower',
        cmap='jet',
        extent=extent,
        vmin=0.0,
        vmax=1.0
    )

    # Reference slowness guide lines (dashed lines as in Figure 1 of page 3)
    ax.axhline(0.33, color='white', linestyle='--', linewidth=1.0, alpha=0.85)
    ax.axhline(0.5, color='white', linestyle='--', linewidth=1.0, alpha=0.85)
    ax.axhline(1.0, color='white', linestyle='--', linewidth=1.0, alpha=0.85)

    ax.set_xlim(0.0, min(60.0, freqs[-1]))
    ax.set_ylim(slowness_skm[0], slowness_skm[-1])
    ax.set_xlabel("Frecuencia (Hz)", fontsize=11)
    ax.set_ylabel("Lentitud de fase (s/km)", fontsize=11)
    ax.set_title("Espectro frecuencia–lentitud de fase (f-s)", fontsize=12, fontweight='bold')
    fig.colorbar(im, ax=ax, label="Energía normalizada")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved figure to {save_path}")


def plot_wave_energy_partition(
    sim_stats: dict,
    real_stats: dict,
    save_path: str = "4_3_wave_energy_partition.png"
):
    """
    Plots 2-panel summary of wave energy partitioning (emitted, transmitted, reflected):
    (a) 2D acoustic Poynting energy flux balance across the fault (+ Fresnel reference)
    (b) Real DAS directional F-K energy split (+x forward/transmitted vs -x reflected)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6))

    # Panel (a): 2D Simulation Poynting Flux
    ax = axes[0]
    labels_a = [
        "Emitida\n(total)",
        "Incidente\nen falla",
        "Transmitida\n(s/emitida)",
        "Reflejada\n(s/emitida)",
        "Transmitida\n(s/incidente)",
        "Reflejada\n(s/incidente)",
    ]
    vals_a = [
        float(sim_stats["emitted_pct"]),
        float(sim_stats["incident_of_emitted_pct"]),
        float(sim_stats["transmitted_of_emitted_pct"]),
        float(sim_stats["reflected_of_emitted_pct"]),
        float(sim_stats["transmitted_of_incident_pct"]),
        float(sim_stats["reflected_of_incident_pct"]),
    ]
    colors_a = ["#4c566a", "#5e81ac", "#2a9d8f", "#e76f51", "#1d7874", "#d62828"]
    x_a = np.arange(len(labels_a))
    bars_a = ax.bar(x_a, vals_a, width=0.62, color=colors_a, edgecolor="black", linewidth=0.6)
    ax.axvline(3.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.8)

    for bar, val in zip(bars_a, vals_a):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    crit = sim_stats.get("critical_angle_deg")
    depth_f = float(sim_stats.get("fresnel_depth_m", 400.0))
    crit_txt = f" | θc={crit:.1f}°" if crit is not None else ""
    info_a = (
        f"Fresnel somero (0–{depth_f:.0f} m): T={sim_stats['fresnel_transmitted_pct']:.1f}%, "
        f"R={sim_stats['fresnel_reflected_pct']:.1f}%\n"
        f"v1={sim_stats['v1_mean_ms']:.0f} m/s, v2={sim_stats['v2_mean_ms']:.0f} m/s{crit_txt}"
    )
    ax.text(
        0.98, 0.96, info_a,
        transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="aliceblue", edgecolor="steelblue", alpha=0.92)
    )
    ax.set_xticks(x_a)
    ax.set_xticklabels(labels_a, fontsize=8.5)
    ax.set_ylim(0.0, 118.0)
    ax.set_ylabel("Porcentaje de energía (%)", fontsize=10.5)
    ax.set_title("a) Simulación 2D acústica (Flujo de Poynting en la falla)", fontsize=11, fontweight="bold", loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel (b): Real DAS Directional F-K
    ax_b = axes[1]
    per_src = real_stats.get("per_source", [])
    src_labels = [s["source"] for s in per_src] + ["Promedio"]
    fwd_vals = [float(s["fwd_pct"]) for s in per_src] + [float(real_stats["mean_fwd_pct"])]
    bwd_vals = [float(s["bwd_pct"]) for s in per_src] + [float(real_stats["mean_bwd_pct"])]

    x_b = np.arange(len(src_labels))
    w = 0.36
    bars_fwd = ax_b.bar(x_b - w / 2, fwd_vals, width=w, color="#2a9d8f", edgecolor="black", linewidth=0.6,
                        label="Directa / Transmitida (+x)")
    bars_bwd = ax_b.bar(x_b + w / 2, bwd_vals, width=w, color="#e76f51", edgecolor="black", linewidth=0.6,
                        label="Reflejada / Retrodispersada (-x)")

    for bar, val in zip(bars_fwd, fwd_vals):
        ax_b.text(bar.get_x() + bar.get_width() / 2.0, val + 1.8, f"{val:.1f}%",
                  ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    for bar, val in zip(bars_bwd, bwd_vals):
        ax_b.text(bar.get_x() + bar.get_width() / 2.0, val + 1.8, f"{val:.1f}%",
                  ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    if len(x_b) > 1:
        ax_b.axvline(len(x_b) - 1.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.8)

    t_post = real_stats.get("mean_trans_post_over_pre_pct")
    r_pre = real_stats.get("mean_refl_pre_over_pre_pct")
    t_post_s = f"{t_post:.1f}%" if t_post is not None else "N/A"
    r_pre_s = f"{r_pre:.1f}%" if r_pre is not None else "N/A"
    info_b = (
        f"Razón post/pre falla (energía media/canal):\n"
        f"Transmitida post / Incidente pre = {t_post_s}\n"
        f"Reflejada pre / Incidente pre = {r_pre_s}"
    )
    ax_b.text(
        0.02, 0.96, info_b,
        transform=ax_b.transAxes, ha="left", va="top", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="floralwhite", edgecolor="peru", alpha=0.92)
    )
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(src_labels, fontsize=9.0)
    ax_b.set_ylim(0.0, 118.0)
    ax_b.set_ylabel("Porcentaje de energía direccional (%)", fontsize=10.5)
    ax_b.set_title("b) Datos reales DAS (Separación direccional F-K)", fontsize=11, fontweight="bold", loc="left")
    ax_b.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    ax_b.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Cuantificación de ondas emitidas, transmitidas y reflejadas", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved figure to {save_path}")


def plot_tsw_rtm_comparison(
    image_acoustic: np.ndarray,
    image_elastic: np.ndarray,
    true_vel: np.ndarray,
    fault_mask: np.ndarray,
    dx: float,
    dz: float,
    title_prefix: str = "TSW-RTM Fault Image",
    save_path: str = "tsw_rtm_comparison.png",
    fault_label: str = "Falla supuesta"
):
    """Plots Acoustic 2D (top) vs Elastic P-SV (bottom) TSW-RTM images side by side vertically."""
    nz, nx = image_acoustic.shape
    extent = [0.0, nx * dx / 1000.0, nz * dz / 1000.0, 0.0]
    fault_z, fault_x = np.where(fault_mask)

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 8.2), sharex=True, sharey=True)
    panels = [
        (axes[0], image_acoustic, f"{title_prefix} — Acústico 2D"),
        (axes[1], image_elastic, f"{title_prefix} — Elástico P-SV 2D (Levander)"),
    ]

    im_bg = None
    for ax, img, panel_title in panels:
        im_bg = ax.imshow(true_vel, aspect='auto', cmap='viridis', extent=extent, alpha=0.45)
        vmax = float(np.percentile(np.abs(img), 99.5)) or 1.0
        ax.imshow(img, aspect='auto', cmap='gray', extent=extent, vmin=-vmax, vmax=vmax, alpha=0.75)
        if len(fault_x) > 0:
            ax.scatter(fault_x * dx / 1000.0, fault_z * dz / 1000.0, color='red', s=3, label=fault_label, alpha=0.65)
        ax.set_title(panel_title, fontsize=11.5, fontweight='bold', loc='left')
        ax.set_ylabel("Depth (km)", fontsize=10.5)
        ax.legend(loc='upper right', fontsize=9.0, framealpha=0.9)

    axes[1].set_xlabel("Distance (km)", fontsize=10.5)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.93, bottom=0.14, hspace=0.20)
    cbar_ax = fig.add_axes([0.22, 0.055, 0.56, 0.025])
    cbar = fig.colorbar(im_bg, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('Background Velocity Vs (m/s)', fontsize=10.0)
    plt.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure to {save_path}")


def _wavefront_transparent_rdbu():
    """Creates a symmetric blue-white-red colormap that is transparent near zero amplitude."""
    colors = [
        (0.0, (0.05, 0.22, 0.72, 0.92)),
        (0.32, (0.20, 0.55, 0.95, 0.65)),
        (0.50, (1.00, 1.00, 1.00, 0.00)),
        (0.68, (0.95, 0.32, 0.20, 0.65)),
        (1.0, (0.68, 0.02, 0.12, 0.92)),
    ]
    return LinearSegmentedColormap.from_list("wavefront_rdbu", colors)


def save_wavefield_and_rtm_animation(
    wave_frames: np.ndarray,
    wave_times: np.ndarray,
    true_vel: np.ndarray,
    fault_mask: np.ndarray,
    dx: float,
    dz: float,
    source_ix: int,
    source_iz: int,
    save_prefix_or_path: str,
    solver_label: str,
    fault_label: str = "Falla supuesta",
    source_label: str = "Fuente virtual",
    rtm_buildup_frames: Optional[np.ndarray] = None,
    fps: int = 10,
    fmt: str = "mp4",
) -> List[str]:
    """
    Renders animated visualization showing:
      (a) Real-time 2D wave propagation across the velocity model
      (b) Progressive TSW-RTM migrated image buildup (if rtm_buildup_frames is given)
    Supports fmt = 'mp4' (24-bit full color H.264 matching PNG fidelity), 'gif', or 'ambos'.
    """
    fmt_norm = str(fmt).strip().lower()
    if fmt_norm == "ninguno":
        return []
    want_mp4 = fmt_norm in ("mp4", "ambos")
    want_gif = fmt_norm in ("gif", "ambos")

    stem = save_prefix_or_path[:-4] if save_prefix_or_path.lower().endswith((".mp4", ".gif")) else save_prefix_or_path
    nz, nx = true_vel.shape
    extent = [0.0, nx * dx / 1000.0, nz * dz / 1000.0, 0.0]
    fault_z, fault_x = np.where(fault_mask)
    has_rtm = rtm_buildup_frames is not None and len(rtm_buildup_frames) == len(wave_frames)

    n_rows = 2 if has_rtm else 1
    fig_h = 7.2 if has_rtm else 4.4
    render_dpi = 175 if want_mp4 else 95
    fig, axes = plt.subplots(n_rows, 1, figsize=(9.6, fig_h), dpi=render_dpi, squeeze=False)
    axes_list = [axes[r, 0] for r in range(n_rows)]

    # Robust scale using post-injection wave propagation
    late_start = min(len(wave_frames) - 1, max(1, len(wave_frames) // 7))
    w_vmax = float(np.percentile(np.abs(wave_frames[late_start:]), 99.3))
    if w_vmax <= 0.0:
        w_vmax = float(np.max(np.abs(wave_frames))) or 1.0

    wf_cmap = _wavefront_transparent_rdbu()

    # Top panel: propagating wavefield on velocity model
    ax_w = axes_list[0]
    im_bg = ax_w.imshow(true_vel, aspect='auto', cmap='viridis', extent=extent, alpha=0.55)
    im_wave = ax_w.imshow(
        wave_frames[0], aspect='auto', cmap=wf_cmap, extent=extent,
        vmin=-w_vmax, vmax=w_vmax, interpolation='bilinear'
    )
    if len(fault_x) > 0:
        ax_w.scatter(fault_x * dx / 1000.0, fault_z * dz / 1000.0, color='red', s=2.5, label=fault_label, alpha=0.8)
    ax_w.scatter([source_ix * dx / 1000.0], [source_iz * dz / 1000.0],
                 color='gold', edgecolor='black', marker='*', s=95, zorder=5, label=source_label)
    ax_w.set_title(f"a) Propagación de ondas 2D — {solver_label}", fontsize=10.5, fontweight='bold', loc='left')
    ax_w.set_ylabel("Depth (km)", fontsize=9.5)
    ax_w.legend(loc='upper right', fontsize=8.0, framealpha=0.88)
    time_txt = ax_w.text(
        0.015, 0.90, f"t = {float(wave_times[0]):.2f} s", transform=ax_w.transAxes,
        fontsize=9.5, fontweight='bold', color='black',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='gray', alpha=0.88)
    )

    # Bottom panel: progressive RTM fault buildup
    im_rtm = None
    if has_rtm:
        ax_r = axes_list[1]
        ax_r.imshow(true_vel, aspect='auto', cmap='viridis', extent=extent, alpha=0.45)
        rtm_vmax = float(np.percentile(np.abs(rtm_buildup_frames[-1]), 99.5)) or 1.0
        im_rtm = ax_r.imshow(
            rtm_buildup_frames[0], aspect='auto', cmap='gray', extent=extent,
            vmin=-rtm_vmax, vmax=rtm_vmax, alpha=0.75
        )
        if len(fault_x) > 0:
            ax_r.scatter(fault_x * dx / 1000.0, fault_z * dz / 1000.0, color='red', s=2.5, alpha=0.65)
        ax_r.set_title(f"b) Formación progresiva de imagen TSW-RTM — {solver_label}", fontsize=10.5, fontweight='bold', loc='left')
        ax_r.set_ylabel("Depth (km)", fontsize=9.5)
        ax_r.set_xlabel("Distance (km)", fontsize=9.5)
    else:
        ax_w.set_xlabel("Distance (km)", fontsize=9.5)

    fig.subplots_adjust(left=0.09, right=0.97, top=0.93, bottom=0.16 if has_rtm else 0.24, hspace=0.28)
    cbar_ax = fig.add_axes([0.24, 0.065 if has_rtm else 0.09, 0.52, 0.024])
    cbar = fig.colorbar(im_bg, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('Velocity (m/s)', fontsize=9.0)

    ffmpeg_bin = shutil.which("ffmpeg")
    if want_mp4 and ffmpeg_bin is None:
        print("Advertencia: 'ffmpeg' no encontrado; exportando animación en formato GIF.")
        want_mp4 = False
        want_gif = True

    proc = None
    mp4_path = f"{stem}.mp4"
    gif_path = f"{stem}.gif"
    out_paths: List[str] = []
    pil_frames = [] if want_gif else None

    for i in range(len(wave_frames)):
        im_wave.set_data(wave_frames[i])
        time_txt.set_text(f"t = {float(wave_times[i]):.2f} s")
        if im_rtm is not None:
            im_rtm.set_data(rtm_buildup_frames[i])
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        h_px, w_px, _ = rgb.shape
        even_h = h_px - (h_px % 2)
        even_w = w_px - (w_px % 2)
        rgb_even = np.ascontiguousarray(rgb[:even_h, :even_w, :])

        if want_mp4:
            if proc is None:
                n_ff_threads = str(int(os.environ.get("OMP_NUM_THREADS", "14")))
                proc = subprocess.Popen(
                    [
                        ffmpeg_bin, "-y", "-loglevel", "error",
                        "-f", "rawvideo", "-vcodec", "rawvideo",
                        "-s", f"{even_w}x{even_h}", "-pix_fmt", "rgb24",
                        "-r", str(fps), "-i", "-",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "17", "-preset", "medium", "-threads", n_ff_threads,
                        "-movflags", "+faststart",
                        mp4_path,
                    ],
                    stdin=subprocess.PIPE,
                )
            repeat = 12 if i == len(wave_frames) - 1 else 1
            raw_bytes = rgb_even.tobytes()
            for _ in range(repeat):
                proc.stdin.write(raw_bytes)

        if want_gif and pil_frames is not None:
            img_pil = Image.fromarray(rgb_even)
            if render_dpi > 110:
                img_pil = img_pil.resize((874, 674), Image.Resampling.LANCZOS)
            pil_frames.append(img_pil.quantize(colors=128))

    plt.close(fig)

    if want_mp4 and proc is not None:
        proc.stdin.close()
        rc = proc.wait()
        if rc == 0:
            print(f"Saved animated MP4 to {mp4_path} ({len(wave_frames)} unique frames @ {fps} fps, {even_w}x{even_h})")
            out_paths.append(mp4_path)
        else:
            raise RuntimeError(f"ffmpeg failed with exit code {rc} creating {mp4_path}")

    if want_gif and pil_frames:
        frame_ms = max(40, int(round(1000.0 / fps)))
        durations = [frame_ms] * len(pil_frames)
        durations[-1] = 1200
        pil_frames[0].save(
            gif_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=durations,
            loop=0,
            optimize=False,
        )
        print(f"Saved animated GIF to {gif_path} ({len(pil_frames)} frames)")
        out_paths.append(gif_path)

    return out_paths


def save_wavefield_and_rtm_gif(
    wave_frames: np.ndarray,
    wave_times: np.ndarray,
    true_vel: np.ndarray,
    fault_mask: np.ndarray,
    dx: float,
    dz: float,
    source_ix: int,
    source_iz: int,
    save_path: str,
    solver_label: str,
    fault_label: str = "Falla supuesta",
    source_label: str = "Fuente virtual",
    rtm_buildup_frames: Optional[np.ndarray] = None,
    fps: int = 10,
):
    """Backward-compatible wrapper defaulting to GIF unless fmt is passed via save_wavefield_and_rtm_animation."""
    save_wavefield_and_rtm_animation(
        wave_frames=wave_frames,
        wave_times=wave_times,
        true_vel=true_vel,
        fault_mask=fault_mask,
        dx=dx,
        dz=dz,
        source_ix=source_ix,
        source_iz=source_iz,
        save_prefix_or_path=save_path,
        solver_label=solver_label,
        fault_label=fault_label,
        source_label=source_label,
        rtm_buildup_frames=rtm_buildup_frames,
        fps=fps,
        fmt="gif",
    )
