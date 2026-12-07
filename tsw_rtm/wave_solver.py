"""
Python wrapper for high-performance C 2D wave propagation engine.
Supports both 2D Elastic (staggered grid with free-surface Rayleigh waves)
and 2D Acoustic wave propagation and reverse-time migration.
"""

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "14")
import ctypes
import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, List


# Load shared library
_lib_path = os.path.join(os.path.dirname(__file__), "c_engine", "libwave2d.so")
if not os.path.exists(_lib_path):
    raise FileNotFoundError(f"Shared library not found at {_lib_path}. Please compile libwave2d.so first.")

_lib = ctypes.CDLL(_lib_path)

_lib.set_omp_threads.argtypes = [ctypes.c_int]
_lib.set_omp_threads.restype = None
_lib.get_omp_max_threads.argtypes = []
_lib.get_omp_max_threads.restype = ctypes.c_int

_DEFAULT_THREADS = int(os.environ.get("OMP_NUM_THREADS", "14"))
_lib.set_omp_threads(_DEFAULT_THREADS)

# Declare C function signatures
_lib.acoustic_2d_step.argtypes = [
    ctypes.c_void_p,  # p_curr
    ctypes.c_void_p,  # p_prev
    ctypes.c_void_p,  # p_next
    ctypes.c_void_p,  # vel
    ctypes.c_void_p,  # sponge
    ctypes.c_int,     # nx
    ctypes.c_int,     # nz
    ctypes.c_float,   # dx
    ctypes.c_float,   # dz
    ctypes.c_float,   # dt
    ctypes.c_int      # free_surface_top
]

_lib.elastic_2d_step.argtypes = [
    ctypes.c_void_p,  # vx
    ctypes.c_void_p,  # vz
    ctypes.c_void_p,  # sxx
    ctypes.c_void_p,  # szz
    ctypes.c_void_p,  # sxz
    ctypes.c_void_p,  # lambda
    ctypes.c_void_p,  # mu
    ctypes.c_void_p,  # buo_x
    ctypes.c_void_p,  # buo_z
    ctypes.c_void_p,  # sponge
    ctypes.c_int,     # nx
    ctypes.c_int,     # nz
    ctypes.c_float,   # dx
    ctypes.c_float,   # dz
    ctypes.c_float,   # dt
    ctypes.c_int      # free_surface_top
]

_lib.correlate_imaging_condition.argtypes = [
    ctypes.c_void_p,  # src_wavefield
    ctypes.c_void_p,  # rec_wavefield
    ctypes.c_void_p,  # image
    ctypes.c_int,     # nx
    ctypes.c_int,     # nz
    ctypes.c_float    # dt
]

_lib.build_cerjan_sponge.argtypes = [
    ctypes.c_void_p,  # sponge
    ctypes.c_int,     # nx
    ctypes.c_int,     # nz
    ctypes.c_int,     # n_sponge
    ctypes.c_float,   # alpha
    ctypes.c_int      # free_surface_top
]


def ricker_wavelet(f0: float, dt: float, t_length: float) -> Tuple[np.ndarray, np.ndarray]:
    """Generates a zero-phase Ricker wavelet."""
    nt = int(round(t_length / dt))
    t = np.arange(nt) * dt
    t0 = 1.0 / f0
    tau = t - t0
    w = (1.0 - 2.0 * (np.pi * f0 * tau) ** 2) * np.exp(-(np.pi * f0 * tau) ** 2)
    return w.astype(np.float32), t


def _build_elastic_params(
    vs_model: np.ndarray,
    vp_vs_ratio: float = 1.73,
    vp_model: Optional[np.ndarray] = None,
    rho_model: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes Lame parameters (lambda, mu) and staggered buoyancies (1/rho) from Vs(x, z),
    using explicit 2D Vp(x, z) and rho(x, z) when provided (e.g. calibrated from borehole
    data) or falling back to constant Vp/Vs and Gardner's relation.
    """
    vs = np.maximum(vs_model.astype(np.float32), 100.0)
    if vp_model is not None:
        vp = np.maximum(vp_model.astype(np.float32), vs * np.float32(1.42))
    else:
        vp = vs * np.float32(vp_vs_ratio)

    if rho_model is not None:
        rho = np.maximum(rho_model.astype(np.float32), 500.0)
    else:
        rho = (310.0 * (vp ** 0.25)).astype(np.float32)

    mu = (rho * vs * vs).astype(np.float32)
    lam = np.maximum(rho * (vp * vp - 2.0 * vs * vs), 0.0).astype(np.float32)

    buo_x = np.empty_like(rho)
    buo_x[:, :-1] = 2.0 / (rho[:, :-1] + rho[:, 1:])
    buo_x[:, -1] = 1.0 / rho[:, -1]

    buo_z = np.empty_like(rho)
    buo_z[:-1, :] = 2.0 / (rho[:-1, :] + rho[1:, :])
    buo_z[-1, :] = 1.0 / rho[-1, :]

    return (
        np.ascontiguousarray(lam, dtype=np.float32),
        np.ascontiguousarray(mu, dtype=np.float32),
        np.ascontiguousarray(buo_x, dtype=np.float32),
        np.ascontiguousarray(buo_z, dtype=np.float32),
    )


class WaveSolver2D:
    """
    2D Wavefield Propagator using compiled C OpenMP engine.
    """

    def __init__(
        self,
        nx: int,
        nz: int,
        dx: float,
        dz: float,
        dt: float,
        n_sponge: int = 30,
        sponge_alpha: float = 0.0015,
        free_surface_top: bool = True,
        solver_type: str = "acoustic"
    ):
        self.nx = nx
        self.nz = nz
        self.dx = float(dx)
        self.dz = float(dz)
        self.dt = float(dt)
        self.n_sponge = n_sponge
        self.sponge_alpha = float(sponge_alpha)
        self.free_surface_top = free_surface_top
        self.solver_type = solver_type

        # Build sponge absorbing boundary
        self.sponge = np.ones((nz, nx), dtype=np.float32)
        _lib.build_cerjan_sponge(
            self.sponge.ctypes.data,
            nx, nz, n_sponge, sponge_alpha,
            1 if free_surface_top else 0
        )

    def check_stability(self, max_vel: float, min_vel: float, max_freq: float) -> Tuple[bool, str]:
        """Validates CFL stability and numerical dispersion."""
        cfl = max_vel * self.dt * np.sqrt(1.0 / (self.dx ** 2) + 1.0 / (self.dz ** 2))
        grid_pts_per_wl = (min_vel / max_freq) / max(self.dx, self.dz)

        msg = f"CFL number: {cfl:.3f} (target < 0.6). Grid pts per min wavelength: {grid_pts_per_wl:.1f} (target >= 5)."
        stable = (cfl < 0.65) and (grid_pts_per_wl >= 4.0)
        return stable, msg

    def compute_elastic_substeps(
        self,
        max_vs: float,
        vp_vs_ratio: float = 1.73,
        target_cfl: float = 0.48,
        max_vp: Optional[float] = None,
    ) -> Tuple[int, float, float]:
        """Computes temporal substepping factor so Vp stays CFL-stable in the elastic P-SV solver."""
        eff_max_vp = float(max_vp) if max_vp is not None else float(max_vs) * float(vp_vs_ratio)
        inv_ds = np.sqrt(1.0 / (self.dx ** 2) + 1.0 / (self.dz ** 2))
        cfl_base = eff_max_vp * self.dt * inv_ds
        substeps = max(1, int(np.ceil(cfl_base / target_cfl)))
        dt_el = self.dt / substeps
        cfl_p = eff_max_vp * dt_el * inv_ds
        return substeps, float(dt_el), float(cfl_p)

    def check_stability_elastic(
        self,
        max_vs: float,
        min_vs: float,
        max_freq: float,
        vp_vs_ratio: float = 1.73,
        max_vp: Optional[float] = None,
        rayleigh_ratio: float = 0.92,
    ) -> Tuple[bool, str]:
        """Validates P-wave CFL (with substepping) and S-wave wavelength sampling for elastic solver."""
        substeps, dt_el, cfl_p = self.compute_elastic_substeps(
            max_vs, vp_vs_ratio=vp_vs_ratio, max_vp=max_vp
        )
        grid_pts_per_wl = (rayleigh_ratio * min_vs / max_freq) / max(self.dx, self.dz)
        msg = (
            f"Elastic P-SV substeps={substeps} (dt_el={dt_el:.5f} s, CFL_P={cfl_p:.3f} < 0.606). "
            f"Grid pts per min Rayleigh wl: {grid_pts_per_wl:.1f}."
        )
        return (cfl_p < 0.58) and (grid_pts_per_wl >= 4.0), msg

    def forward_propagate_elastic(
        self,
        velocity_model: np.ndarray,
        source_ts: np.ndarray,
        source_ix: int,
        source_iz: int,
        receiver_ix: np.ndarray,
        receiver_iz: int = 2,
        save_wavefield: bool = False,
        snapshot_interval: int = 1,
        vp_vs_ratio: float = 1.73,
        vp_model: Optional[np.ndarray] = None,
        rho_model: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Runs forward 2D elastic P-SV staggered-grid simulation (Levander, 1988),
        injecting a vertical surface force on vz near z = 0 to excite Rayleigh waves.
        """
        nt = len(source_ts)
        lam, mu, buo_x, buo_z = _build_elastic_params(
            velocity_model, vp_vs_ratio=vp_vs_ratio, vp_model=vp_model, rho_model=rho_model
        )
        max_vp = float(np.max(vp_model)) if vp_model is not None else None
        substeps, dt_el, _ = self.compute_elastic_substeps(
            float(np.max(velocity_model)), vp_vs_ratio=vp_vs_ratio, max_vp=max_vp
        )

        vx = np.zeros((self.nz, self.nx), dtype=np.float32)
        vz = np.zeros((self.nz, self.nx), dtype=np.float32)
        sxx = np.zeros((self.nz, self.nx), dtype=np.float32)
        szz = np.zeros((self.nz, self.nx), dtype=np.float32)
        sxz = np.zeros((self.nz, self.nx), dtype=np.float32)

        iz_s = max(2, int(source_iz))
        iz_r = max(2, int(receiver_iz))
        rec_ix = np.asarray(receiver_ix, dtype=int)
        rec_data = np.zeros((nt, len(rec_ix)), dtype=np.float32)
        snaps = [] if save_wavefield else None

        if substeps > 1:
            t_outer = np.arange(nt, dtype=np.float64)
            t_sub = np.arange(nt * substeps, dtype=np.float64) / substeps
            src_sub = np.interp(t_sub, t_outer, source_ts.astype(np.float64)).astype(np.float32)
        else:
            src_sub = np.asarray(source_ts, dtype=np.float32)

        src_scale = np.float32(dt_el * buo_z[iz_s, source_ix])
        free_flag = 1 if self.free_surface_top else 0

        for it in range(nt):
            base = it * substeps
            for sub in range(substeps):
                vz[iz_s, source_ix] += src_scale * src_sub[base + sub]
                _lib.elastic_2d_step(
                    vx.ctypes.data,
                    vz.ctypes.data,
                    sxx.ctypes.data,
                    szz.ctypes.data,
                    sxz.ctypes.data,
                    lam.ctypes.data,
                    mu.ctypes.data,
                    buo_x.ctypes.data,
                    buo_z.ctypes.data,
                    self.sponge.ctypes.data,
                    self.nx,
                    self.nz,
                    self.dx,
                    self.dz,
                    dt_el,
                    free_flag,
                )

            rec_data[it, :] = vz[iz_r, rec_ix]
            if save_wavefield and (it % snapshot_interval == 0):
                snaps.append(vz.copy())

        wavefields_arr = np.array(snaps) if save_wavefield else None
        return rec_data, wavefields_arr

    def forward_propagate_acoustic(
        self,
        velocity_model: np.ndarray,
        source_ts: np.ndarray,
        source_ix: int,
        source_iz: int,
        receiver_ix: np.ndarray,
        receiver_iz: int = 2,
        save_wavefield: bool = False,
        snapshot_interval: int = 1
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Runs forward acoustic simulation with source injection and receiver recording.

        Returns:
            recorded_traces: shape (nt, n_receivers)
            wavefields: optional shape (n_snaps, nz, nx)
        """
        nt = len(source_ts)
        vel = np.ascontiguousarray(velocity_model, dtype=np.float32)
        p_prev = np.zeros((self.nz, self.nx), dtype=np.float32)
        p_curr = np.zeros((self.nz, self.nx), dtype=np.float32)
        p_next = np.zeros((self.nz, self.nx), dtype=np.float32)

        n_rec = len(receiver_ix)
        rec_data = np.zeros((nt, n_rec), dtype=np.float32)

        snaps = [] if save_wavefield else None

        for it in range(nt):
            # Inject source
            p_curr[source_iz, source_ix] += source_ts[it] * (self.dt ** 2)

            # Step wavefield
            _lib.acoustic_2d_step(
                p_curr.ctypes.data,
                p_prev.ctypes.data,
                p_next.ctypes.data,
                vel.ctypes.data,
                self.sponge.ctypes.data,
                self.nx,
                self.nz,
                self.dx,
                self.dz,
                self.dt,
                1 if self.free_surface_top else 0
            )

            # Record receivers
            rec_data[it, :] = p_next[receiver_iz, receiver_ix]

            if save_wavefield and (it % snapshot_interval == 0):
                snaps.append(p_curr.copy())

            # Rotate buffers
            p_prev, p_curr, p_next = p_curr, p_next, p_prev

        wavefields_arr = np.array(snaps) if save_wavefield else None
        return rec_data, wavefields_arr

    def backward_propagate_and_correlate(
        self,
        velocity_model: np.ndarray,
        receiver_data: np.ndarray,
        receiver_ix: np.ndarray,
        receiver_iz: int,
        forward_wavefields: np.ndarray,
        image_out: np.ndarray,
        snapshot_interval: int = 1,
        capture_snap_indices: Optional[Sequence[int]] = None
    ) -> Optional[Dict[int, np.ndarray]]:
        """
        Backpropagates time-reversed receiver traces and correlates with forward wavefields.
        Optionally captures intermediate backward correlation images at capture_snap_indices.
        """
        nt, n_rec = receiver_data.shape
        vel = np.ascontiguousarray(velocity_model, dtype=np.float32)
        p_prev = np.zeros((self.nz, self.nx), dtype=np.float32)
        p_curr = np.zeros((self.nz, self.nx), dtype=np.float32)
        p_next = np.zeros((self.nz, self.nx), dtype=np.float32)

        snap_idx = (nt - 1) // snapshot_interval
        cap_set = set(capture_snap_indices) if capture_snap_indices is not None else None
        captured: Optional[Dict[int, np.ndarray]] = {} if cap_set is not None else None

        # Loop backward in time: it from nt-1 down to 0
        for it in range(nt - 1, -1, -1):
            # Inject time-reversed receiver data
            for ir in range(n_rec):
                p_curr[receiver_iz, receiver_ix[ir]] += receiver_data[it, ir] * (self.dt ** 2)

            _lib.acoustic_2d_step(
                p_curr.ctypes.data,
                p_prev.ctypes.data,
                p_next.ctypes.data,
                vel.ctypes.data,
                self.sponge.ctypes.data,
                self.nx,
                self.nz,
                self.dx,
                self.dz,
                self.dt,
                1 if self.free_surface_top else 0
            )

            # Correlate with forward wavefield at matching snapshot
            if it % snapshot_interval == 0 and snap_idx >= 0 and snap_idx < len(forward_wavefields):
                fwd_snap = forward_wavefields[snap_idx]
                _lib.correlate_imaging_condition(
                    fwd_snap.ctypes.data,
                    p_curr.ctypes.data,
                    image_out.ctypes.data,
                    self.nx,
                    self.nz,
                    self.dt * snapshot_interval
                )
                if cap_set is not None and snap_idx in cap_set:
                    captured[snap_idx] = image_out.copy()
                snap_idx -= 1

            p_prev, p_curr, p_next = p_curr, p_next, p_prev

        return captured

    def backward_propagate_elastic_and_correlate(
        self,
        velocity_model: np.ndarray,
        receiver_data: np.ndarray,
        receiver_ix: np.ndarray,
        receiver_iz: int,
        forward_wavefields: np.ndarray,
        image_out: np.ndarray,
        snapshot_interval: int = 1,
        vp_vs_ratio: float = 1.73,
        capture_snap_indices: Optional[Sequence[int]] = None,
        vp_model: Optional[np.ndarray] = None,
        rho_model: Optional[np.ndarray] = None,
    ) -> Optional[Dict[int, np.ndarray]]:
        """
        Backpropagates time-reversed traces using the 2D elastic P-SV solver and
        correlates vertical particle velocity vz against forward_wavefields.
        """
        nt, n_rec = receiver_data.shape
        lam, mu, buo_x, buo_z = _build_elastic_params(
            velocity_model, vp_vs_ratio=vp_vs_ratio, vp_model=vp_model, rho_model=rho_model
        )
        max_vp = float(np.max(vp_model)) if vp_model is not None else None
        substeps, dt_el, _ = self.compute_elastic_substeps(
            float(np.max(velocity_model)), vp_vs_ratio=vp_vs_ratio, max_vp=max_vp
        )

        vx = np.zeros((self.nz, self.nx), dtype=np.float32)
        vz = np.zeros((self.nz, self.nx), dtype=np.float32)
        sxx = np.zeros((self.nz, self.nx), dtype=np.float32)
        szz = np.zeros((self.nz, self.nx), dtype=np.float32)
        sxz = np.zeros((self.nz, self.nx), dtype=np.float32)

        iz_r = max(2, int(receiver_iz))
        rec_ix = np.asarray(receiver_ix, dtype=int)
        rec_scales = np.float32(dt_el) * buo_z[iz_r, rec_ix]
        free_flag = 1 if self.free_surface_top else 0

        if substeps > 1:
            t_outer = np.arange(nt, dtype=np.float64)
            t_sub = np.arange(nt * substeps, dtype=np.float64) / substeps
            rec_sub = np.empty((nt * substeps, n_rec), dtype=np.float32)
            for ir in range(n_rec):
                rec_sub[:, ir] = np.interp(t_sub, t_outer, receiver_data[:, ir].astype(np.float64)).astype(np.float32)
        else:
            rec_sub = np.asarray(receiver_data, dtype=np.float32)

        snap_idx = (nt - 1) // snapshot_interval
        cap_set = set(capture_snap_indices) if capture_snap_indices is not None else None
        captured: Optional[Dict[int, np.ndarray]] = {} if cap_set is not None else None

        for it in range(nt - 1, -1, -1):
            base = it * substeps
            for sub in range(substeps - 1, -1, -1):
                vz[iz_r, rec_ix] += rec_scales * rec_sub[base + sub]
                _lib.elastic_2d_step(
                    vx.ctypes.data,
                    vz.ctypes.data,
                    sxx.ctypes.data,
                    szz.ctypes.data,
                    sxz.ctypes.data,
                    lam.ctypes.data,
                    mu.ctypes.data,
                    buo_x.ctypes.data,
                    buo_z.ctypes.data,
                    self.sponge.ctypes.data,
                    self.nx,
                    self.nz,
                    self.dx,
                    self.dz,
                    dt_el,
                    free_flag,
                )

            if it % snapshot_interval == 0 and snap_idx >= 0 and snap_idx < len(forward_wavefields):
                fwd_snap = forward_wavefields[snap_idx]
                _lib.correlate_imaging_condition(
                    fwd_snap.ctypes.data,
                    vz.ctypes.data,
                    image_out.ctypes.data,
                    self.nx,
                    self.nz,
                    self.dt * snapshot_interval
                )
                if cap_set is not None and snap_idx in cap_set:
                    captured[snap_idx] = image_out.copy()
                snap_idx -= 1

        return captured
