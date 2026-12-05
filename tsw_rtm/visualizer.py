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

import matplotlib
matplotlib.use('Agg')  # Headless backend
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from typing import List, Optional, Sequence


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
    fault_label: str = "True Fault"
):
    """Plots true velocity model alongside sediment and metamorphic rock flood models."""
    nz, nx = true_vel.shape
    extent = [0, nx * dx / 1000, nz * dz / 1000, 0]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, sharey=True)

    vmin = min(np.min(true_vel), np.min(sed_flood), np.min(rock_flood))
    vmax = max(np.max(true_vel), np.max(sed_flood), np.max(rock_flood))

    im0 = axes[0].imshow(true_vel, aspect='auto', cmap='jet', extent=extent, vmin=vmin, vmax=vmax)
    axes[0].axvline(fault_x_idx * dx / 1000, color='black', linestyle='--', linewidth=2, label=fault_label)
    axes[0].set_title("(a) True Velocity Model")
    axes[0].set_ylabel("Depth (km)")
    axes[0].legend(loc='upper right')

    axes[1].imshow(sed_flood, aspect='auto', cmap='jet', extent=extent, vmin=vmin, vmax=vmax)
    axes[1].set_title("(b) Sediment Flood Model (vs) - Forward Propagation")
    axes[1].set_ylabel("Depth (km)")

    axes[2].imshow(rock_flood, aspect='auto', cmap='jet', extent=extent, vmin=vmin, vmax=vmax)
    axes[2].set_title("(c) Metamorphic Rock Flood Model (vg) - Backward Propagation")
    axes[2].set_xlabel("Distance (km)")
    axes[2].set_ylabel("Depth (km)")

    # Position colorbar explicitly on the right without overlapping any plot
    fig.subplots_adjust(left=0.10, right=0.85, top=0.94, bottom=0.08, hspace=0.32)
    cbar_ax = fig.add_axes([0.88, 0.12, 0.025, 0.78])
    fig.colorbar(im0, cax=cbar_ax, label='Velocity (m/s)')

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
    ax.set_xlabel("Frequency (Hz)", fontsize=11)
    ax.set_ylabel("Wavenumber (1/km)", fontsize=11)
    ax.set_title("c) F-K Dispersion Spectrum (Energy ridge)", fontsize=12, fontweight='bold', loc='left')
    fig.colorbar(im, ax=ax, label="Relative Power (dB)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved figure to {save_path}")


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


def plot_fv_and_1d_profile(
    freqs: np.ndarray,
    velocities_kms: np.ndarray,
    power_fv: np.ndarray,
    depth_m: np.ndarray,
    vs_kms: np.ndarray,
    save_path: str = "2_2_fv_and_1d_profile.png",
    v_curve_kms: Optional[np.ndarray] = None,
    z_min_resolved: Optional[float] = None,
    z_max_resolved: Optional[float] = None
):
    """
    Plots 2-panel figure:
    (a) Phase Velocity (km/s) vs Frequency (Hz) (Normal modes and Leaky modes)
    (b) 1D Shear-wave velocity (Vs) vs depth (m).
    Replicates Numeral 2.2 Figure b).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1.4, 0.9]})

    # Panel a: f-v spectrum with normalized energy
    col_max = np.max(power_fv, axis=0, keepdims=True)
    global_max = np.max(power_fv)
    pos_cols = col_max[col_max > 0]
    ref_max = float(np.percentile(pos_cols, 90)) if pos_cols.size > 0 else float(global_max)
    # Mask frequencies where signal is negligible (below 1% of 90th-percentile peak) to avoid amplifying numerical noise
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
                color='white', lw=2.0,
                path_effects=[pe.withStroke(linewidth=3.4, foreground='black')],
                label="Curva extraída v(f)"
            )
            axes[0].legend(loc='upper right', fontsize=9, framealpha=0.88)

    axes[0].set_xlim(0.0, min(60.0, freqs[-1]))
    axes[0].set_ylim(velocities_kms[0], velocities_kms[-1])
    axes[0].set_xlabel("Frequency (Hz)", fontsize=11)
    axes[0].set_ylabel("Phase Velocity (km/s)", fontsize=11)
    axes[0].set_title("a) Espectro F-V (Velocidad de fase)", fontsize=11, fontweight='bold', loc='left')
    fig.colorbar(im, ax=axes[0], label="Normalized energy")

    # Annotations like paper (Normal modes, Leaky modes)
    if freqs[-1] >= 40:
        axes[0].annotate("Normal modes", xy=(25, 1.4), xytext=(35, 1.1),
                         arrowprops=dict(color='white', arrowstyle='->', lw=1.4),
                         fontsize=10, fontweight='bold', bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.85))
        axes[0].annotate("Leaky modes", xy=(55, 2.7), xytext=(45, 3.3),
                         arrowprops=dict(color='white', arrowstyle='->', lw=1.4),
                         fontsize=10, fontweight='bold', bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.85))

    # Panel b: 1D Vs profile in depth
    if len(depth_m) > 0 and len(vs_kms) > 0:
        vs_ms = vs_kms * 1000.0
        z_max_d = float(np.max(depth_m))
        z_lo = float(z_min_resolved) if (z_min_resolved is not None and z_min_resolved > 0.0) else 0.0
        z_hi = float(z_max_resolved) if (z_max_resolved is not None and z_max_resolved < z_max_d) else z_max_d
        has_extrap = (z_lo > 0.0) or (z_hi < z_max_d - 1e-3)

        if has_extrap:
            _draw_layered_profile(axes[1], depth_m, vs_ms, z_lo, z_hi, "Vs estimado (1D)", lw=2.2)
            extrap_labeled = False
            if z_lo > 0.0:
                axes[1].axhspan(0.0, z_lo, color='gray', alpha=0.15, label="Zona extrapolada")
                extrap_labeled = True
            if z_hi < z_max_d - 1e-3:
                axes[1].axhspan(z_hi, z_max_d, color='gray', alpha=0.15,
                                label=None if extrap_labeled else "Zona extrapolada")
        else:
            _draw_layered_profile(axes[1], depth_m, vs_ms, 0.0, z_max_d, "Vs estimado (1D)", lw=2.2)

        v_lo, v_hi = float(np.min(vs_ms)), float(np.max(vs_ms))
        pad = max(120.0, 0.12 * (v_hi - v_lo))
        x_min = max(0.0, float(np.floor((v_lo - pad) / 100.0) * 100.0))
        x_max = float(np.ceil((v_hi + pad) / 100.0) * 100.0)
        axes[1].set_xlim(x_min, x_max)
        axes[1].set_ylim(z_max_d, 0.0)  # Inverted depth axis (0 at top)
        axes[1].set_xlabel("Vs (m/s)", fontsize=11)
        axes[1].set_ylabel("Profundidad z (m)", fontsize=11)
        axes[1].set_title("b) Modelo 1D regional (0 - 1000 m)", fontsize=11, fontweight='bold', loc='left')
        axes[1].grid(True, linestyle='--', alpha=0.5)
        axes[1].legend(loc='lower right' if np.mean(vs_ms[depth_m > 0.7 * z_max_d]) < 0.5 * (x_min + x_max) else 'lower left')
    else:
        axes[1].text(0.5, 0.5, "Datos de profundidad insuficientes", ha='center', va='center')

    fig.suptitle("2.2 Espectros frecuencia-velocidad y modelo 1D en profundidad", fontsize=12, fontweight='bold')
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
    z_max_resolved: Optional[float] = None
):
    """
    Plots zoomed 1D shear-wave velocity profile down to 400 m,
    highlighting the 30 m depth horizon and the calculated Vs30.
    """
    fig, ax = plt.subplots(figsize=(7, 6))

    mask400 = (depth_m >= 0.0) & (depth_m <= 400.0)
    z_sub = depth_m[mask400]
    vs_sub = vs_kms[mask400] * 1000.0  # convert to m/s

    z_lo = float(z_min_resolved) if (z_min_resolved is not None and z_min_resolved > 0.0) else 0.0
    z_hi = min(400.0, float(z_max_resolved)) if z_max_resolved is not None else 400.0
    has_extrap = (z_lo > 0.0) or (z_hi < 399.0)

    if has_extrap:
        _draw_layered_profile(ax, z_sub, vs_sub, z_lo, z_hi, "Perfil Vs (0 - 400 m)", lw=2.3)
        extrap_labeled = False
        if z_lo > 0.0:
            ax.axhspan(0.0, z_lo, color='gray', alpha=0.15, label="Zona extrapolada")
            extrap_labeled = True
        if z_hi < 399.0:
            ax.axhspan(z_hi, 400.0, color='gray', alpha=0.15,
                       label=None if extrap_labeled else "Zona extrapolada")
    else:
        _draw_layered_profile(ax, z_sub, vs_sub, 0.0, 400.0, "Perfil Vs (0 - 400 m)", lw=2.2)

    # 30 m horizontal reference line
    ax.axhline(30.0, color='blue', linestyle='--', lw=2.0, label="Profundidad 30 m (Vs30)")

    # Inverted depth axis (0 at top, 400 at bottom)
    ax.set_ylim(400.0, 0.0)
    v_lo, v_hi = float(np.min(vs_sub)), float(np.max(vs_sub))
    pad = max(120.0, 0.12 * (v_hi - v_lo))
    x_min = max(0.0, float(np.floor((v_lo - pad) / 100.0) * 100.0))
    x_max = float(np.ceil((v_hi + pad) / 100.0) * 100.0)
    ax.set_xlim(x_min, x_max)
    ax.set_xlabel("Velocidad de onda de corte Vs (m/s)", fontsize=11)
    ax.set_ylabel("Profundidad z (m)", fontsize=11)
    ax.set_title("c) Perfil 1D somero (0 - 400 m) y estimación de Vs30", fontsize=12, fontweight='bold', loc='left')
    ax.grid(True, linestyle='--', alpha=0.5)

    # Place Vs30 box and legend on whichever side has more open space
    mid_x = 0.5 * (x_min + x_max)
    idx_220 = int(np.argmin(np.abs(z_sub - 220.0)))
    idx_350 = int(np.argmin(np.abs(z_sub - 350.0)))
    box_on_right = vs_sub[idx_220] < mid_x
    legend_on_right = vs_sub[idx_350] < mid_x

    text_info = f"Vs30 = {vs30_val:.1f} m/s\n{site_class}"
    ax.text(
        0.96 if box_on_right else 0.04,
        0.45,
        text_info,
        transform=ax.transAxes,
        fontsize=11,
        fontweight='bold',
        va='center',
        ha='right' if box_on_right else 'left',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='aliceblue', edgecolor='blue', alpha=0.92)
    )

    ax.legend(loc='lower right' if legend_on_right else 'lower left', framealpha=0.92)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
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
    ax.set_xlabel("Frequency (Hz)", fontsize=11)
    ax.set_ylabel("Phase Slowness (s/km)", fontsize=11)
    ax.set_title("2.3 Espectros f-s (Lentitud de fase vs frecuencia)", fontsize=12, fontweight='bold')
    fig.colorbar(im, ax=ax, label="Normalized energy")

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
    crit_txt = f" | θc={crit:.1f}°" if crit is not None else ""
    info_a = (
        f"Fresnel normal: T={sim_stats['fresnel_transmitted_pct']:.1f}%, "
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

    info_b = (
        f"Razón post/pre falla (energía media/canal):\n"
        f"Transmitida post / Incidente pre = {real_stats['mean_trans_post_over_pre_pct']:.1f}%\n"
        f"Reflejada pre / Incidente pre = {real_stats['mean_refl_pre_over_pre_pct']:.1f}%"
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

    fig.suptitle("4.3 Cuantificación de ondas emitidas, transmitidas y reflejadas", fontsize=12.5, fontweight="bold")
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
    """
    Renders an animated GIF showing:
      (a) Real-time 2D wave propagation across the fault block model
      (b) Progressive TSW-RTM migrated image buildup (if rtm_buildup_frames is given)
    """
    nz, nx = true_vel.shape
    extent = [0.0, nx * dx / 1000.0, nz * dz / 1000.0, 0.0]
    fault_z, fault_x = np.where(fault_mask)
    has_rtm = rtm_buildup_frames is not None and len(rtm_buildup_frames) == len(wave_frames)

    n_rows = 2 if has_rtm else 1
    fig_h = 7.1 if has_rtm else 4.3
    fig, axes = plt.subplots(n_rows, 1, figsize=(9.2, fig_h), dpi=95, squeeze=False)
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

    pil_frames = []
    for i in range(len(wave_frames)):
        im_wave.set_data(wave_frames[i])
        time_txt.set_text(f"t = {float(wave_times[i]):.2f} s")
        if im_rtm is not None:
            im_rtm.set_data(rtm_buildup_frames[i])
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        pil_frames.append(Image.fromarray(rgba[..., :3].copy()).quantize(colors=128))

    plt.close(fig)

    frame_ms = max(40, int(round(1000.0 / fps)))
    durations = [frame_ms] * len(pil_frames)
    if durations:
        durations[-1] = 1200  # Pause on final completed frame

    pil_frames[0].save(
        save_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
    )
    print(f"Saved animated GIF to {save_path} ({len(pil_frames)} frames)")
