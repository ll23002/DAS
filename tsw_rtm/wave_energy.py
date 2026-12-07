"""
Wave Energy Partitioning Module.
Quantifies emitted, transmitted, and reflected wave energy percentages using:
1. Exact 2D acoustic Poynting flux balance across a fault discontinuity
2. Directional F-K decomposition (+x transmitted/direct vs -x reflected/backscattered)
   on empirical Green's functions from real DAS ambient noise interferometry.
"""

import csv
import numpy as np
from typing import Dict, List, Optional, Sequence, Tuple

from .preprocessing import fk_filter
from .wave_solver import WaveSolver2D


def _poynting_flux_x(snaps: np.ndarray, ix: int, z_slice: slice, dx: float, dt_s: float) -> np.ndarray:
    """Computes horizontal acoustic energy flux Jx = -(dp/dt)*(dp/dx) along column ix."""
    dp_dt = np.gradient(snaps[:, z_slice, ix], dt_s, axis=0)
    dp_dx = (snaps[:, z_slice, ix + 1] - snaps[:, z_slice, ix - 1]) / (2.0 * dx)
    return -dp_dt * dp_dx


def _poynting_flux_z(snaps: np.ndarray, iz: int, x_slice: slice, dz: float, dt_s: float) -> np.ndarray:
    """Computes vertical acoustic energy flux Jz = -(dp/dt)*(dp/dz) along row iz."""
    dp_dt = np.gradient(snaps[:, iz, x_slice], dt_s, axis=0)
    dp_dz = (snaps[:, iz + 1, x_slice] - snaps[:, iz - 1, x_slice]) / (2.0 * dz)
    return -dp_dt * dp_dz


def quantify_2d_wave_energy_partition(
    solver: WaveSolver2D,
    base_vel: np.ndarray,
    ref_vel: np.ndarray,
    fault_x_idx: int,
    source_ts: np.ndarray,
    source_ix: int,
    source_iz: int = 2,
    snapshot_interval: int = 4,
    sediment_is_left: bool = True
) -> Dict[str, Optional[float]]:
    """
    Quantifies 2D emitted, incident, transmitted, and reflected energy percentages
    across the fault plane using Poynting energy flux on reference (no-fault) vs.
    fault velocity models on an extended padded domain with gentle Cerjan absorbing
    boundaries (preventing spurious boundary reflections from re-crossing the fault),
    alongside normal-incidence Fresnel analytical reference.
    """
    dx, dz = solver.dx, solver.dz
    nz, nx = solver.nz, solver.nx
    dt_s = solver.dt * snapshot_interval

    pad = 60
    bv_p = np.ascontiguousarray(np.pad(base_vel, ((0, pad), (pad, pad)), mode='edge'), dtype=np.float32)
    rv_p = np.ascontiguousarray(np.pad(ref_vel, ((0, pad), (pad, pad)), mode='edge'), dtype=np.float32)
    nz_p, nx_p = bv_p.shape
    fx_p = fault_x_idx + pad
    sx_p = source_ix + pad

    probe_solver = WaveSolver2D(
        nx=nx_p,
        nz=nz_p,
        dx=dx,
        dz=dz,
        dt=solver.dt,
        n_sponge=pad,
        sponge_alpha=0.0006,
        free_surface_top=solver.free_surface_top,
    )
    probe_rec = np.array([sx_p], dtype=int)
    _, snaps_nf = probe_solver.forward_propagate_acoustic(
        velocity_model=rv_p,
        source_ts=source_ts,
        source_ix=sx_p,
        source_iz=source_iz,
        receiver_ix=probe_rec,
        receiver_iz=source_iz,
        save_wavefield=True,
        snapshot_interval=snapshot_interval
    )
    _, snaps_f = probe_solver.forward_propagate_acoustic(
        velocity_model=bv_p,
        source_ts=source_ts,
        source_ix=sx_p,
        source_iz=source_iz,
        receiver_ix=probe_rec,
        receiver_iz=source_iz,
        save_wavefield=True,
        snapshot_interval=snapshot_interval
    )

    # Closed source control box in reference model (top is free surface p = 0)
    bx0 = max(pad, sx_p - 12)
    bx1 = min(fx_p - 5, sx_p + 12)
    if bx1 <= bx0 + 2:
        bx0 = max(pad, sx_p - 8)
        bx1 = min(nx_p - pad - 2, sx_p + 8)
    bz0 = 2
    bz1 = min(nz - 2, source_iz + 15)

    e_box_right = float(np.sum(_poynting_flux_x(snaps_nf, bx1, slice(bz0, bz1), dx, dt_s)) * dz * dt_s)
    e_box_left = float(np.sum(-_poynting_flux_x(snaps_nf, bx0, slice(bz0, bz1), dx, dt_s)) * dz * dt_s)
    e_box_bot = float(np.sum(_poynting_flux_z(snaps_nf, bz1, slice(bx0, bx1), dz, dt_s)) * dx * dt_s)
    e_emit = max(e_box_right + e_box_left + e_box_bot, 0.0)

    # Vertical control planes just before and after the fault over full physical depth
    zs = slice(2, nz)
    x_pre = max(pad + 1, fx_p - 2)
    x_post = min(nx_p - pad - 2, fx_p + 2)

    # Shallow zone (<= 400 m) outside transition smoothing for scalar Fresnel reference
    iz_sh = max(4, min(nz, int(round(400.0 / dz))))
    zs_sh = slice(2, iz_sh)
    off = max(8, min(25, (nx_p - 2 * pad) // 10))
    x_l = max(pad + 1, fx_p - off)
    x_r = min(nx_p - pad - 2, fx_p + off)

    if source_ix <= fault_x_idx:
        e_inc = max(float(np.sum(_poynting_flux_x(snaps_nf, x_pre, zs, dx, dt_s)) * dz * dt_s), 0.0)
        e_net_pre = float(np.sum(_poynting_flux_x(snaps_f, x_pre, zs, dx, dt_s)) * dz * dt_s)
        e_trans = max(float(np.sum(_poynting_flux_x(snaps_f, x_post, zs, dx, dt_s)) * dz * dt_s), 0.0)
        e_refl = max(e_inc - e_net_pre, 0.0)
        v1 = float(np.mean(bv_p[zs_sh, x_l]))
        v2 = float(np.mean(bv_p[zs_sh, x_r]))
    else:
        e_inc = max(float(np.sum(-_poynting_flux_x(snaps_nf, x_post, zs, dx, dt_s)) * dz * dt_s), 0.0)
        e_net_post = float(np.sum(-_poynting_flux_x(snaps_f, x_post, zs, dx, dt_s)) * dz * dt_s)
        e_trans = max(float(np.sum(-_poynting_flux_x(snaps_f, x_pre, zs, dx, dt_s)) * dz * dt_s), 0.0)
        e_refl = max(e_inc - e_net_post, 0.0)
        v1 = float(np.mean(bv_p[zs_sh, x_r]))
        v2 = float(np.mean(bv_p[zs_sh, x_l]))

    inc_of_emit = 100.0 * e_inc / e_emit if e_emit > 0 else 0.0
    trans_of_emit = 100.0 * e_trans / e_emit if e_emit > 0 else 0.0
    refl_of_emit = 100.0 * e_refl / e_emit if e_emit > 0 else 0.0
    rad_away = max(0.0, 100.0 - inc_of_emit)

    trans_of_inc = 100.0 * e_trans / e_inc if e_inc > 0 else 0.0
    refl_of_inc = 100.0 * e_refl / e_inc if e_inc > 0 else 0.0
    loss_of_inc = 100.0 - trans_of_inc - refl_of_inc

    r_fresnel = 100.0 * ((v2 - v1) / (v2 + v1)) ** 2 if (v1 + v2) > 0 else 0.0
    t_fresnel = 100.0 - r_fresnel
    crit_deg = float(np.degrees(np.arcsin(v1 / v2))) if v1 < v2 else None

    return {
        "emitted_pct": 100.0,
        "incident_of_emitted_pct": inc_of_emit,
        "transmitted_of_emitted_pct": trans_of_emit,
        "reflected_of_emitted_pct": refl_of_emit,
        "radiated_away_of_emitted_pct": rad_away,
        "transmitted_of_incident_pct": trans_of_inc,
        "reflected_of_incident_pct": refl_of_inc,
        "boundary_loss_of_incident_pct": loss_of_inc,
        "fresnel_transmitted_pct": t_fresnel,
        "fresnel_reflected_pct": r_fresnel,
        "critical_angle_deg": crit_deg,
        "v1_mean_ms": v1,
        "v2_mean_ms": v2,
        "fresnel_depth_m": float(iz_sh * dz),
        "source_x_km": source_ix * dx / 1000.0,
        "fault_x_km": fault_x_idx * dx / 1000.0,
    }


def quantify_real_das_fk_partition(
    causal_greens: Sequence[np.ndarray],
    dt: float,
    dx_rec: float,
    rec_x_m: np.ndarray,
    fault_x_m: float,
    vmin: float,
    vmax: float,
    source_labels: Optional[Sequence[str]] = None
) -> Dict[str, object]:
    """
    Quantifies directional (+x forward/transmitted vs -x reflected/backscattered)
    surface-wave energy percentages on real DAS causal empirical Green's functions.
    Note: in 2D FFT sign convention used by fk_filter, +x waves map to direction='negative'
    and -x waves map to direction='positive'.
    """
    per_source = []
    pre_count, post_count = 0, 0

    for idx, g in enumerate(causal_greens):
        label = source_labels[idx] if source_labels and idx < len(source_labels) else f"src{idx}"
        # Verified sign convention: +x (away from source) -> direction='negative'; -x -> direction='positive'
        fwd = fk_filter(g, dt=dt, dx=dx_rec, vmin=vmin, vmax=vmax, direction="negative")
        bwd = fk_filter(g, dt=dt, dx=dx_rec, vmin=vmin, vmax=vmax, direction="positive")

        e_fwd = float(np.sum(fwd ** 2))
        e_bwd = float(np.sum(bwd ** 2))
        e_tot = e_fwd + e_bwd
        fwd_pct = 100.0 * e_fwd / e_tot if e_tot > 0 else 0.0
        bwd_pct = 100.0 * e_bwd / e_tot if e_tot > 0 else 0.0

        active = np.sum(g ** 2, axis=0) > 0.0
        pre_mask = active & (rec_x_m < fault_x_m)
        post_mask = active & (rec_x_m >= fault_x_m)
        if idx == 0:
            pre_count = int(np.sum(pre_mask))
            post_count = int(np.sum(post_mask))

        e_inc_pre = float(np.mean(np.sum(fwd[:, pre_mask] ** 2, axis=0))) if np.any(pre_mask) else 0.0
        e_trans_post = float(np.mean(np.sum(fwd[:, post_mask] ** 2, axis=0))) if np.any(post_mask) else 0.0
        e_refl_pre = float(np.mean(np.sum(bwd[:, pre_mask] ** 2, axis=0))) if np.any(pre_mask) else 0.0

        has_pre_post = bool(np.any(pre_mask) and np.any(post_mask) and e_inc_pre > 0.0)
        trans_post_pct = (100.0 * e_trans_post / e_inc_pre) if has_pre_post else None
        refl_pre_pct = (100.0 * e_refl_pre / e_inc_pre) if has_pre_post else None

        per_source.append({
            "source": label,
            "fwd_pct": fwd_pct,
            "bwd_pct": bwd_pct,
            "trans_post_over_pre_pct": trans_post_pct,
            "refl_pre_over_pre_pct": refl_pre_pct,
        })

    mean_fwd = float(np.mean([s["fwd_pct"] for s in per_source])) if per_source else 0.0
    mean_bwd = float(np.mean([s["bwd_pct"] for s in per_source])) if per_source else 0.0
    valid_trans = [s["trans_post_over_pre_pct"] for s in per_source if s["trans_post_over_pre_pct"] is not None]
    valid_refl = [s["refl_pre_over_pre_pct"] for s in per_source if s["refl_pre_over_pre_pct"] is not None]
    mean_trans_post = float(np.mean(valid_trans)) if valid_trans else None
    mean_refl_pre = float(np.mean(valid_refl)) if valid_refl else None

    return {
        "per_source": per_source,
        "mean_fwd_pct": mean_fwd,
        "mean_bwd_pct": mean_bwd,
        "mean_trans_post_over_pre_pct": mean_trans_post,
        "mean_refl_pre_over_pre_pct": mean_refl_pre,
        "n_pre_receivers": pre_count,
        "n_post_receivers": post_count,
    }


def save_wave_energy_csv(path: str, sim_stats: Dict[str, Optional[float]], real_stats: Dict[str, object]):
    """Exports 2D simulation and real DAS directional wave energy percentages to CSV."""
    rows = [
        ("Simulacion_2D", "Emitida_total", f"{sim_stats['emitted_pct']:.2f}", "%"),
        ("Simulacion_2D", "Incidente_en_falla_sobre_emitida", f"{sim_stats['incident_of_emitted_pct']:.2f}", "%"),
        ("Simulacion_2D", "Transmitida_sobre_emitida", f"{sim_stats['transmitted_of_emitted_pct']:.2f}", "%"),
        ("Simulacion_2D", "Reflejada_sobre_emitida", f"{sim_stats['reflected_of_emitted_pct']:.2f}", "%"),
        ("Simulacion_2D", "Radiada_fuera_de_falla_sobre_emitida", f"{sim_stats['radiated_away_of_emitted_pct']:.2f}", "%"),
        ("Simulacion_2D", "Transmitida_sobre_incidente", f"{sim_stats['transmitted_of_incident_pct']:.2f}", "%"),
        ("Simulacion_2D", "Reflejada_sobre_incidente", f"{sim_stats['reflected_of_incident_pct']:.2f}", "%"),
        ("Simulacion_2D", "Fresnel_normal_transmitida", f"{sim_stats['fresnel_transmitted_pct']:.2f}", "%"),
        ("Simulacion_2D", "Fresnel_normal_reflejada", f"{sim_stats['fresnel_reflected_pct']:.2f}", "%"),
        (
            "Simulacion_2D",
            "Angulo_critico_Snell",
            f"{sim_stats['critical_angle_deg']:.2f}" if sim_stats["critical_angle_deg"] is not None else "N/A",
            "deg",
        ),
        ("Real_DAS_FK", "Promedio_directa_transmitida_k_pos", f"{real_stats['mean_fwd_pct']:.2f}", "%"),
        ("Real_DAS_FK", "Promedio_reflejada_retro_k_neg", f"{real_stats['mean_bwd_pct']:.2f}", "%"),
        ("Real_DAS_FK", "Transmitida_post_sobre_incidente_pre",
         f"{real_stats['mean_trans_post_over_pre_pct']:.2f}" if real_stats.get("mean_trans_post_over_pre_pct") is not None else "N/A", "%"),
        ("Real_DAS_FK", "Reflejada_pre_sobre_incidente_pre",
         f"{real_stats['mean_refl_pre_over_pre_pct']:.2f}" if real_stats.get("mean_refl_pre_over_pre_pct") is not None else "N/A", "%"),
    ]
    for src in real_stats["per_source"]:
        rows.append(("Real_DAS_FK_Fuente", f"{src['source']}_directa_pos", f"{src['fwd_pct']:.2f}", "%"))
        rows.append(("Real_DAS_FK_Fuente", f"{src['source']}_reflejada_neg", f"{src['bwd_pct']:.2f}", "%"))

    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["dominio", "metrica", "valor", "unidad"])
        writer.writerows(rows)
    print(f"Saved CSV to {path}")


def build_wave_energy_doc_rows(
    sim_stats: Dict[str, Optional[float]],
    real_stats: Dict[str, object]
) -> List[Tuple[str, str, str]]:
    """Builds Spanish table rows for RESULTADOS_DAS.docx Section 4.3."""
    crit_str = (
        f"{sim_stats['critical_angle_deg']:.1f}°"
        if sim_stats["critical_angle_deg"] is not None
        else "N/A"
    )
    depth_m = float(sim_stats.get("fresnel_depth_m", 400.0))
    trans_post = real_stats.get("mean_trans_post_over_pre_pct")
    refl_pre = real_stats.get("mean_refl_pre_over_pre_pct")
    trans_str = f"{trans_post:.1f} %" if trans_post is not None else "N/A (sin receptores pre-gradiente)"
    refl_str = f"{refl_pre:.1f} %" if refl_pre is not None else "N/A (sin receptores pre-gradiente)"
    return [
        ("Simulación 2D (sobre emitida)", "Energía total emitida por la fuente", f"{sim_stats['emitted_pct']:.1f} %"),
        ("Simulación 2D (sobre emitida)", "Energía incidente que alcanza la falla", f"{sim_stats['incident_of_emitted_pct']:.1f} %"),
        ("Simulación 2D (sobre emitida)", "Energía transmitida al bloque derecho", f"{sim_stats['transmitted_of_emitted_pct']:.1f} %"),
        ("Simulación 2D (sobre emitida)", "Energía reflejada por la falla", f"{sim_stats['reflected_of_emitted_pct']:.1f} %"),
        ("Simulación 2D (plano de falla)", "Transmitida / Incidente en falla", f"{sim_stats['transmitted_of_incident_pct']:.1f} %"),
        ("Simulación 2D (plano de falla)", "Reflejada / Incidente en falla", f"{sim_stats['reflected_of_incident_pct']:.1f} %"),
        (f"Cota escalar 1D (Fresnel, 0–{depth_m:.0f} m)",
         f"Contraste lateral medio somero (v1={sim_stats['v1_mean_ms']:.0f}, v2={sim_stats['v2_mean_ms']:.0f} m/s; θc={crit_str})",
         f"T={sim_stats['fresnel_transmitted_pct']:.1f} % | R={sim_stats['fresnel_reflected_pct']:.1f} %"),
        ("Datos reales DAS (F-K global)", "Energía propagada adelante (+x, directa/transmitida)", f"{real_stats['mean_fwd_pct']:.1f} %"),
        ("Datos reales DAS (F-K global)", "Energía propagada atrás (-x, reflejada/retrodispersada)", f"{real_stats['mean_bwd_pct']:.1f} %"),
        ("Datos reales DAS (razón post/pre)", "Energía media/canal transmitida post / incidente pre", trans_str),
        ("Datos reales DAS (razón post/pre)", "Energía media/canal reflejada pre / incidente pre", refl_str),
    ]
