"""
TSW-RTM Engine Module.
Orchestrates Reverse Time Migration with Velocity Flood for Transmitted Surface Waves.
Computes Zero-Lag Cross-Correlation Imaging Condition, Illumination Normalization,
and Laplacian Filtering.
"""

import numpy as np
from scipy import signal
from dataclasses import dataclass
from typing import List, Optional, Tuple
from .wave_solver import WaveSolver2D, ricker_wavelet
from .velocity_flood import FloodModels


@dataclass
class RTMResult:
    raw_image: np.ndarray
    laplacian_image: np.ndarray
    normalized_image: np.ndarray
    grid_x: np.ndarray
    grid_z: np.ndarray
    dx: float
    dz: float
    buildup_frames: Optional[np.ndarray] = None
    buildup_times: Optional[np.ndarray] = None


def apply_laplacian_filter(image: np.ndarray, dx: float, dz: float) -> np.ndarray:
    """
    Applies 2D Laplacian filter to remove low-frequency acquisition artifacts.
    """
    lap_kernel = np.array([
        [0.0,  1.0 / (dz * dz), 0.0],
        [1.0 / (dx * dx), -2.0 / (dx * dx) - 2.0 / (dz * dz), 1.0 / (dx * dx)],
        [0.0,  1.0 / (dz * dz), 0.0]
    ], dtype=np.float32)

    filtered = signal.convolve2d(image, lap_kernel, mode='same', boundary='symm')
    return filtered


class TSWRTMEngine:
    """
    Transmitted Surface Wave Reverse Time Migration Engine.
    Supports both 2D Acoustic and 2D Elastic P-SV propagators.
    """

    def __init__(self, solver: WaveSolver2D, solver_type: str = "acustico"):
        self.solver = solver
        norm = str(solver_type).strip().lower()
        if norm in ("acustico", "acoustic"):
            self.solver_type = "acustico"
        elif norm in ("elastico", "elastic"):
            self.solver_type = "elastico"
        else:
            raise ValueError(f"Unsupported solver_type: {solver_type!r}")

    def _migrate_shot_internal(
        self,
        flood_models: FloodModels,
        source_ts: np.ndarray,
        source_ix: int,
        source_iz: int,
        receiver_data: np.ndarray,
        receiver_ix: np.ndarray,
        receiver_iz: int = 2,
        snapshot_interval: int = 2,
        capture_snap_indices: Optional[List[int]] = None,
        vp_flood_sed: Optional[np.ndarray] = None,
        vp_flood_rock: Optional[np.ndarray] = None,
        rho_flood_sed: Optional[np.ndarray] = None,
        rho_flood_rock: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[dict], int]:
        if self.solver_type == "elastico":
            _, fwd_snaps = self.solver.forward_propagate_elastic(
                velocity_model=flood_models.sediment_flood,
                source_ts=source_ts,
                source_ix=source_ix,
                source_iz=source_iz,
                receiver_ix=receiver_ix,
                receiver_iz=receiver_iz,
                save_wavefield=True,
                snapshot_interval=snapshot_interval,
                vp_model=vp_flood_sed,
                rho_model=rho_flood_sed,
            )
            illumination = np.sum(fwd_snaps ** 2, axis=0) * (self.solver.dt * snapshot_interval)
            shot_image = np.zeros((self.solver.nz, self.solver.nx), dtype=np.float32)
            captured = self.solver.backward_propagate_elastic_and_correlate(
                velocity_model=flood_models.rock_flood,
                receiver_data=receiver_data,
                receiver_ix=receiver_ix,
                receiver_iz=receiver_iz,
                forward_wavefields=fwd_snaps,
                image_out=shot_image,
                snapshot_interval=snapshot_interval,
                capture_snap_indices=capture_snap_indices,
                vp_model=vp_flood_rock,
                rho_model=rho_flood_rock,
            )
        else:
            _, fwd_snaps = self.solver.forward_propagate_acoustic(
                velocity_model=flood_models.sediment_flood,
                source_ts=source_ts,
                source_ix=source_ix,
                source_iz=source_iz,
                receiver_ix=receiver_ix,
                receiver_iz=receiver_iz,
                save_wavefield=True,
                snapshot_interval=snapshot_interval,
            )
            illumination = np.sum(fwd_snaps ** 2, axis=0) * (self.solver.dt * snapshot_interval)
            shot_image = np.zeros((self.solver.nz, self.solver.nx), dtype=np.float32)
            captured = self.solver.backward_propagate_and_correlate(
                velocity_model=flood_models.rock_flood,
                receiver_data=receiver_data,
                receiver_ix=receiver_ix,
                receiver_iz=receiver_iz,
                forward_wavefields=fwd_snaps,
                image_out=shot_image,
                snapshot_interval=snapshot_interval,
                capture_snap_indices=capture_snap_indices,
            )
        return shot_image, illumination, captured, len(fwd_snaps)

    def migrate_shot(
        self,
        flood_models: FloodModels,
        source_ts: np.ndarray,
        source_ix: int,
        source_iz: int,
        receiver_data: np.ndarray,
        receiver_ix: np.ndarray,
        receiver_iz: int = 2,
        snapshot_interval: int = 2
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Executes TSW-RTM for a single virtual shot gather."""
        shot_image, illumination, _, _ = self._migrate_shot_internal(
            flood_models=flood_models,
            source_ts=source_ts,
            source_ix=source_ix,
            source_iz=source_iz,
            receiver_data=receiver_data,
            receiver_ix=receiver_ix,
            receiver_iz=receiver_iz,
            snapshot_interval=snapshot_interval,
        )
        return shot_image, illumination

    def migrate_multiple_shots(
        self,
        flood_models: FloodModels,
        source_waveforms: List[np.ndarray],
        source_coords_ix: List[int],
        source_coords_iz: List[int],
        receiver_gathers: List[np.ndarray],
        receiver_ix: np.ndarray,
        receiver_iz: int = 2,
        snapshot_interval: int = 2,
        mute_sponge: bool = True,
        record_buildup_frames: int = 0,
        vp_flood_sed: Optional[np.ndarray] = None,
        vp_flood_rock: Optional[np.ndarray] = None,
        rho_flood_sed: Optional[np.ndarray] = None,
        rho_flood_rock: Optional[np.ndarray] = None,
    ) -> RTMResult:
        """
        Runs multi-shot TSW-RTM and stacks the results.
        If record_buildup_frames > 0, reconstructs exact progressive forward-in-time
        migrated images from backward correlation checkpoints.
        """
        n_shots = len(source_coords_ix)
        stacked_image = np.zeros((self.solver.nz, self.solver.nx), dtype=np.float32)
        total_illumination = np.zeros((self.solver.nz, self.solver.nx), dtype=np.float32)

        cap_indices = None
        req_bwd = None
        buildup_raw = None
        buildup_times = None
        if record_buildup_frames > 0 and n_shots > 0:
            n_snaps_est = (len(source_waveforms[0]) - 1) // snapshot_interval + 1
            n_cap = min(int(record_buildup_frames), n_snaps_est)
            cap_indices = np.unique(np.linspace(0, n_snaps_est - 1, n_cap, dtype=int))
            req_bwd = sorted({int(k + 1) for k in cap_indices if k + 1 < n_snaps_est})
            buildup_raw = np.zeros((len(cap_indices), self.solver.nz, self.solver.nx), dtype=np.float32)
            buildup_times = (cap_indices * snapshot_interval * self.solver.dt).astype(np.float32)

        for s_idx in range(n_shots):
            src_ts = source_waveforms[s_idx]
            six = source_coords_ix[s_idx]
            siz = source_coords_iz[s_idx]
            rec_gather = receiver_gathers[s_idx]

            shot_img, shot_illum, bwd_cap, n_snaps = self._migrate_shot_internal(
                flood_models=flood_models,
                source_ts=src_ts,
                source_ix=six,
                source_iz=siz,
                receiver_data=rec_gather,
                receiver_ix=receiver_ix,
                receiver_iz=receiver_iz,
                snapshot_interval=snapshot_interval,
                capture_snap_indices=req_bwd,
                vp_flood_sed=vp_flood_sed,
                vp_flood_rock=vp_flood_rock,
                rho_flood_sed=rho_flood_sed,
                rho_flood_rock=rho_flood_rock,
            )

            stacked_image += shot_img
            total_illumination += shot_illum

            if buildup_raw is not None and bwd_cap is not None:
                for ci, k in enumerate(cap_indices):
                    if int(k) + 1 >= n_snaps or (int(k) + 1) not in bwd_cap:
                        buildup_raw[ci] += shot_img
                    else:
                        buildup_raw[ci] += shot_img - bwd_cap[int(k) + 1]

        sp_mask = self.solver.sponge < 0.99
        interior = ~sp_mask if mute_sponge else np.ones_like(sp_mask, dtype=bool)

        # Illumination normalization (2% water-level on interior sqrt illumination),
        # keeping sponge margins continuous before post-processing to avoid edge cliffs.
        sqrt_illum = np.sqrt(np.maximum(total_illumination, 0.0))
        max_sqrt_illum = float(np.max(sqrt_illum[interior])) if np.any(interior) else float(np.max(sqrt_illum))
        eps = 0.02 * max_sqrt_illum if max_sqrt_illum > 0 else 1e-12
        denom = (sqrt_illum + eps).astype(np.float32)
        unmuted_norm = (stacked_image / denom).astype(np.float32)

        row_scale = None
        if self.solver_type == "elastico":
            # Li et al. (2020) Sec. 3.1: damped horizontal normalization per depth row
            # instead of 2D Laplacian (which blows up at the free-surface ghost boundary).
            work_norm = unmuted_norm.copy()
            if mute_sponge:
                work_norm[sp_mask] = 0.0
            work_norm[:2, :] = 0.0
            row_max = np.max(np.abs(work_norm), axis=1)
            gmax = float(np.max(row_max)) if row_max.size > 0 else 0.0
            if gmax > 0.0:
                row_scale = (row_max + 0.30 * gmax).astype(np.float32)
                final_image = (work_norm / row_scale[:, None]).astype(np.float32)
            else:
                row_scale = np.ones(self.solver.nz, dtype=np.float32)
                final_image = work_norm
            if mute_sponge:
                final_image[sp_mask] = 0.0
            final_image[:2, :] = 0.0
        else:
            # Laplacian filtering on continuous illumination-normalized image to balance blocks
            final_image = apply_laplacian_filter(unmuted_norm, self.solver.dx, self.solver.dz)
            if mute_sponge:
                final_image[sp_mask] = 0.0

        normalized_image = unmuted_norm.copy()
        if mute_sponge:
            stacked_image[sp_mask] = 0.0
            normalized_image[sp_mask] = 0.0
        if self.solver_type == "elastico":
            stacked_image[:2, :] = 0.0
            normalized_image[:2, :] = 0.0

        buildup_frames = None
        if buildup_raw is not None:
            buildup_frames = np.empty_like(buildup_raw)
            for ci in range(len(buildup_raw)):
                norm_f = (buildup_raw[ci] / denom).astype(np.float32)
                if self.solver_type == "elastico":
                    img_f = (norm_f / row_scale[:, None]).astype(np.float32)
                    if mute_sponge:
                        img_f[sp_mask] = 0.0
                    img_f[:2, :] = 0.0
                else:
                    img_f = apply_laplacian_filter(norm_f, self.solver.dx, self.solver.dz)
                    if mute_sponge:
                        img_f[sp_mask] = 0.0
                buildup_frames[ci] = img_f

        grid_x = np.arange(self.solver.nx) * self.solver.dx
        grid_z = np.arange(self.solver.nz) * self.solver.dz

        return RTMResult(
            raw_image=stacked_image,
            laplacian_image=final_image,
            normalized_image=normalized_image,
            grid_x=grid_x,
            grid_z=grid_z,
            dx=self.solver.dx,
            dz=self.solver.dz,
            buildup_frames=buildup_frames,
            buildup_times=buildup_times,
        )
