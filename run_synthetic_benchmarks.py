import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "14")
import time

import numpy as np

from tsw_rtm.synthetic_models import create_vertical_fault_model, create_dipping_fault_model
from tsw_rtm.velocity_flood import generate_velocity_flood_models
from tsw_rtm.wave_solver import WaveSolver2D, ricker_wavelet
from tsw_rtm.rtm_engine import TSWRTMEngine
from tsw_rtm.visualizer import (
    plot_flood_models,
    plot_tsw_rtm_image,
    plot_tsw_rtm_comparison,
    save_wavefield_and_rtm_animation,
)


def build_benchmark(caso, malla):
    args = dict(nx=malla.celdas_x, nz=malla.celdas_z, dx=malla.paso_x_m, dz=malla.paso_z_m)
    if caso.tipo == "vertical":
        return create_vertical_fault_model(fault_x_idx=caso.falla_x, **args)
    return create_dipping_fault_model(dip_angle_deg=caso.angulo, surface_fault_x_idx=caso.falla_x, **args)


def run_benchmark_case(benchmark, sint, output_prefix: str, perturb_sed: float = 0.0, perturb_rock: float = 0.0):
    print(f"\nCaso sintético: {benchmark.name} (sedimento {perturb_sed:+.0%}, roca {perturb_rock:+.0%})")

    nx, nz = benchmark.nx, benchmark.nz
    dx, dz = benchmark.dx, benchmark.dz
    dt = sint.paso_tiempo_s

    solver = WaveSolver2D(nx=nx, nz=nz, dx=dx, dz=dz, dt=dt, n_sponge=sint.celdas_esponja)

    fault_idx = int(round(benchmark.fault_x_surface / dx))
    flood_models = generate_velocity_flood_models(
        base_model=benchmark.velocity_model,
        fault_x_idx=fault_idx,
        sediment_is_left=True,
        flood_offset_cells=sint.celdas_inundacion,
        perturb_sediment=perturb_sed,
        perturb_rock=perturb_rock
    )

    plot_flood_models(
        true_vel=benchmark.velocity_model,
        sed_flood=flood_models.sediment_flood,
        rock_flood=flood_models.rock_flood,
        dx=dx,
        dz=dz,
        fault_x_idx=fault_idx,
        save_path=f"{output_prefix}_flood_models.png"
    )

    src_x_indices = np.linspace(35, fault_idx - 15, sint.num_fuentes, dtype=int)
    rec_x_indices = np.linspace(fault_idx + 15, nx - 35, sint.num_receptores, dtype=int)
    src_z_idx = 3
    rec_z_idx = 3

    src_ts, _ = ricker_wavelet(f0=sint.frecuencia_ricker_hz, dt=dt, t_length=sint.duracion_s)

    tipo_solver = getattr(sint, "tipo_solver", "acustico")
    formato_anim = getattr(sint, "formato_animacion", "gif" if getattr(sint, "generar_gif", True) else "ninguno")
    solvers_to_run = ["acustico", "elastico"] if tipo_solver == "ambos" else [tipo_solver]
    n_gif_frames = 45 if formato_anim != "ninguno" else 0

    suffix = ""
    if perturb_sed != 0 or perturb_rock != 0:
        suffix = f" (Sed: {perturb_sed:+.0%}, Rock: {perturb_rock:+.0%})"

    rtm_results = {}
    for stype in solvers_to_run:
        label_es = "Acústico 2D" if stype == "acustico" else "Elástico P-SV 2D (Levander)"
        print(f"Generando registros ({label_es}) en el modelo verdadero...")
        gathers = []
        t_start = time.time()
        for six in src_x_indices:
            if stype == "elastico":
                rec_data, _ = solver.forward_propagate_elastic(
                    velocity_model=benchmark.velocity_model,
                    source_ts=src_ts,
                    source_ix=int(six),
                    source_iz=src_z_idx,
                    receiver_ix=rec_x_indices,
                    receiver_iz=rec_z_idx,
                    save_wavefield=False,
                )
            else:
                rec_data, _ = solver.forward_propagate_acoustic(
                    velocity_model=benchmark.velocity_model,
                    source_ts=src_ts,
                    source_ix=int(six),
                    source_iz=src_z_idx,
                    receiver_ix=rec_x_indices,
                    receiver_iz=rec_z_idx,
                    save_wavefield=False,
                )
            gathers.append(rec_data)
        print(f"Simulación {stype} completada en {time.time() - t_start:.1f} s")

        print(f"Ejecutando migración TSW-RTM ({label_es})...")
        t_rtm = time.time()
        engine = TSWRTMEngine(solver, solver_type=stype)
        rtm_res = engine.migrate_multiple_shots(
            flood_models=flood_models,
            source_waveforms=[src_ts] * len(src_x_indices),
            source_coords_ix=[int(x) for x in src_x_indices],
            source_coords_iz=[src_z_idx] * len(src_x_indices),
            receiver_gathers=gathers,
            receiver_ix=rec_x_indices,
            receiver_iz=rec_z_idx,
            snapshot_interval=sint.intervalo_instantaneas,
            mute_sponge=True,
            record_buildup_frames=n_gif_frames,
        )
        print(f"Migración {stype} completada en {time.time() - t_rtm:.1f} s")
        rtm_results[stype] = rtm_res

        title = f"TSW-RTM: {benchmark.name} [{label_es}]{suffix}"
        plot_tsw_rtm_image(
            image=rtm_res.laplacian_image,
            true_vel=benchmark.velocity_model,
            fault_mask=benchmark.fault_mask,
            dx=dx,
            dz=dz,
            title=title,
            save_path=f"{output_prefix}_migrated_image_{stype}.png",
        )
        if stype == solvers_to_run[0]:
            plot_tsw_rtm_image(
                image=rtm_res.laplacian_image,
                true_vel=benchmark.velocity_model,
                fault_mask=benchmark.fault_mask,
                dx=dx,
                dz=dz,
                title=f"TSW-RTM: {benchmark.name}{suffix}",
                save_path=f"{output_prefix}_migrated_image.png",
            )

        if formato_anim != "ninguno":
            probe_six = int(src_x_indices[-1])
            probe_rec = np.array([probe_six], dtype=int)
            if stype == "elastico":
                _, wf_snaps = solver.forward_propagate_elastic(
                    velocity_model=benchmark.velocity_model,
                    source_ts=src_ts,
                    source_ix=probe_six,
                    source_iz=src_z_idx,
                    receiver_ix=probe_rec,
                    receiver_iz=rec_z_idx,
                    save_wavefield=True,
                    snapshot_interval=sint.intervalo_instantaneas,
                )
            else:
                _, wf_snaps = solver.forward_propagate_acoustic(
                    velocity_model=benchmark.velocity_model,
                    source_ts=src_ts,
                    source_ix=probe_six,
                    source_iz=src_z_idx,
                    receiver_ix=probe_rec,
                    receiver_iz=rec_z_idx,
                    save_wavefield=True,
                    snapshot_interval=sint.intervalo_instantaneas,
                )
            if wf_snaps is not None and len(wf_snaps) > 0:
                if rtm_res.buildup_times is not None:
                    cap_idx = np.clip(
                        np.round(rtm_res.buildup_times / (sint.intervalo_instantaneas * dt)).astype(int),
                        0, len(wf_snaps) - 1,
                    )
                    wave_frames = wf_snaps[cap_idx]
                    wave_times = rtm_res.buildup_times
                else:
                    sel = np.unique(np.linspace(0, len(wf_snaps) - 1, min(45, len(wf_snaps)), dtype=int))
                    wave_frames = wf_snaps[sel]
                    wave_times = sel * sint.intervalo_instantaneas * dt
                save_wavefield_and_rtm_animation(
                    wave_frames=wave_frames,
                    wave_times=wave_times,
                    true_vel=benchmark.velocity_model,
                    fault_mask=benchmark.fault_mask,
                    dx=dx,
                    dz=dz,
                    source_ix=probe_six,
                    source_iz=src_z_idx,
                    save_prefix_or_path=f"{output_prefix}_migrated_image_{stype}",
                    solver_label=f"{benchmark.name} | {label_es}",
                    fault_label="True Fault Plane",
                    rtm_buildup_frames=rtm_res.buildup_frames,
                    fps=10,
                    fmt=formato_anim,
                )

    if tipo_solver == "ambos" and "acustico" in rtm_results and "elastico" in rtm_results:
        plot_tsw_rtm_comparison(
            image_acoustic=rtm_results["acustico"].laplacian_image,
            image_elastic=rtm_results["elastico"].laplacian_image,
            true_vel=benchmark.velocity_model,
            fault_mask=benchmark.fault_mask,
            dx=dx,
            dz=dz,
            title_prefix=f"TSW-RTM: {benchmark.name}{suffix}",
            save_path=f"{output_prefix}_migrated_comparison.png",
            fault_label="True Fault Plane",
        )


def run_synthetic(cfg):
    sint = cfg.sintetico
    os.makedirs(sint.resultados, exist_ok=True)

    for i, caso in enumerate(sint.casos, 1):
        benchmark = build_benchmark(caso, sint.malla)
        run_benchmark_case(
            benchmark,
            sint,
            f"{sint.resultados}/{i}_{caso.nombre}",
            perturb_sed=getattr(caso, "error_sedimento", 0.0),
            perturb_rock=getattr(caso, "error_roca", 0.0)
        )

    print(f"\nCasos sintéticos terminados. Resultados en '{sint.resultados}'.")
