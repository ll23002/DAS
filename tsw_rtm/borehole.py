"""
Acajutla Borehole (Pozo N. 1 - C.E. Santa Agueda) Reference Data Module.
Encodes measured Down-Hole P & S seismic velocities, densities, Poisson's ratios,
and lithological contacts from:
- SGG-CA / Dr. M. Mondet (2019): Downhole_report-Acajutla.pdf (0-50 m)
- MARN / W. Hernandez (2019): Geological_Borehole_Report_Acajutla.pdf (0-70 m)
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class DownholeLayer:
    z_top_m: float
    z_bot_m: float
    vp_ms: float
    vs_ms: float
    gamma_knm3: float
    nu: float
    lithology: str

    @property
    def rho_kgm3(self) -> float:
        return self.gamma_knm3 * 1000.0 / 9.81

    @property
    def vp_vs(self) -> float:
        return self.vp_ms / self.vs_ms


BOREHOLE_META: Dict[str, object] = {
    "name": "Pozo N. 1 - C.E. Santa Águeda (Acajutla)",
    "lat": 13.580053,
    "lon": -89.804306,
    "elevation_m": 37.0,
    "water_table_m": 28.0,
    "downhole_depth_m": 50.0,
    "core_depth_m": 70.0,
}

# Exact Tabla 3 values (Downhole_report-Acajutla.pdf, p. 14) cross-referenced with core log
DOWNHOLE_LAYERS: List[DownholeLayer] = [
    DownholeLayer(0.0, 1.9, 322.1, 137.3, 17.9, 0.39, "Suelo orgánico y sedimentos lacustrinos (Qf)"),
    DownholeLayer(1.9, 5.2, 2426.4, 1534.8, 25.0, 0.17, "Horizonte / bloque lávico rígido somero (Qf)"),
    DownholeLayer(5.2, 10.3, 2399.0, 953.3, 23.3, 0.41, "Flujo de detritos / lahares (Qf)"),
    DownholeLayer(10.3, 14.4, 2281.7, 791.1, 23.0, 0.43, "Flujo de detritos matriz arenosa-limosa (Qf)"),
    DownholeLayer(14.4, 19.4, 1996.0, 778.6, 22.8, 0.41, "Flujo de detritos poco consolidado (Qf)"),
    DownholeLayer(19.4, 29.6, 1976.6, 915.1, 23.2, 0.36, "Base flujo de detritos; NF a 28.0 m (Qf)"),
    DownholeLayer(29.6, 50.0, 2563.9, 1063.4, 23.7, 0.40, "Avalancha de escombros Volcán de Santa Ana (s3a)"),
]

LITHOLOGY_HORIZONS: List[Tuple[float, str]] = [
    (1.9, "Base suelo orgánico/lacustrino (1.9 m)"),
    (28.0, "Nivel freático (28.0 m)"),
    (29.3, "Techo avalancha de escombros s3a (29.3 m)"),
    (53.5, "Techo paleosuelos y tefras Congo/Arce/Chocoyos (53.5 m)"),
    (61.8, "Sedimentos aluviales basales (61.8 m)"),
]


def rayleigh_vs_ratio(nu: float = 0.40) -> float:
    """Viktorov (1967) high-accuracy approximation for c_R / Vs as function of Poisson's ratio nu."""
    return float((0.862 + 1.14 * nu) / (1.0 + nu))


def borehole_profile_on_grid(
    z_grid_m: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluates measured Down-Hole Vs, Vp, rho, and nu on z_grid_m (NaN below 50 m)."""
    z = np.asarray(z_grid_m, dtype=np.float64)
    vs = np.full_like(z, np.nan)
    vp = np.full_like(z, np.nan)
    rho = np.full_like(z, np.nan)
    nu = np.full_like(z, np.nan)

    for layer in DOWNHOLE_LAYERS:
        if layer.z_bot_m >= 50.0:
            mask = (z >= layer.z_top_m) & (z <= layer.z_bot_m)
        else:
            mask = (z >= layer.z_top_m) & (z < layer.z_bot_m)
        vs[mask] = layer.vs_ms
        vp[mask] = layer.vp_ms
        rho[mask] = layer.rho_kgm3
        nu[mask] = layer.nu

    return vs, vp, rho, nu


def _nehrp_class(vs30_ms: float) -> str:
    if vs30_ms > 1500.0:
        return "Clase A (Roca dura)"
    if vs30_ms > 760.0:
        return "Clase B (Roca)"
    if vs30_ms > 360.0:
        return "Clase C (Suelo muy denso / roca blanda)"
    if vs30_ms > 180.0:
        return "Clase D (Suelo rígido)"
    return "Clase E (Suelo blando)"


def compute_borehole_vs30() -> Tuple[float, str]:
    """Exact time-averaged Vs30 from the 0-30 m Down-Hole layers."""
    tt = 0.0
    for layer in DOWNHOLE_LAYERS:
        h = max(0.0, min(layer.z_bot_m, 30.0) - layer.z_top_m)
        tt += h / layer.vs_ms
    vs30 = 30.0 / tt
    return float(vs30), _nehrp_class(vs30)


def borehole_harmonic_mean_vs(z_min_m: float = 0.0, z_max_m: float = 50.0) -> float:
    """Travel-time weighted harmonic mean Vs across [z_min_m, z_max_m] <= 50 m."""
    z_lo = max(0.0, float(z_min_m))
    z_hi = min(50.0, float(z_max_m))
    if z_hi <= z_lo:
        return DOWNHOLE_LAYERS[-1].vs_ms
    tt = 0.0
    for layer in DOWNHOLE_LAYERS:
        h = max(0.0, min(layer.z_bot_m, z_hi) - max(layer.z_top_m, z_lo))
        tt += h / layer.vs_ms
    return float((z_hi - z_lo) / tt)


def build_hybrid_vs_profile(
    z_grid_m: np.ndarray,
    das_vs_ms: np.ndarray,
    z_min_resolved_m: float,
    blend_width_m: float = 6.0,
) -> Tuple[np.ndarray, float, str]:
    """
    Constructs a calibrated hybrid Vs(z) profile by anchoring the shallow DAS blind zone
    (0 to z_min_resolved_m) to the direct Acajutla Down-Hole measurements and smoothly
    blending into the deeper DAS surface-wave profile.
    """
    z = np.asarray(z_grid_m, dtype=np.float64)
    das_vs = np.asarray(das_vs_ms, dtype=np.float64)
    dh_vs, _, _, _ = borehole_profile_on_grid(z)

    z_anchor = min(max(float(z_min_resolved_m), 5.0), 42.0)
    z_end = min(50.0, z_anchor + max(2.0, float(blend_width_m)))

    hybrid = das_vs.copy()
    valid_dh = np.isfinite(dh_vs)
    shallow = (z <= z_anchor) & valid_dh
    hybrid[shallow] = dh_vs[shallow]

    trans = (z > z_anchor) & (z <= z_end) & valid_dh
    if np.any(trans):
        w_das = 0.5 * (1.0 - np.cos(np.pi * (z[trans] - z_anchor) / (z_end - z_anchor)))
        hybrid[trans] = (1.0 - w_das) * dh_vs[trans] + w_das * das_vs[trans]

    # Exact time-average Vs30 on fine 0.25 m sampling
    z_fine = np.linspace(0.0, 30.0, 121)
    h_fine = np.interp(z_fine, z, hybrid)
    dh_fine, _, _, _ = borehole_profile_on_grid(z_fine)
    shallow_f = (z_fine <= z_anchor) & np.isfinite(dh_fine)
    h_fine[shallow_f] = dh_fine[shallow_f]
    vs30_h = float(1.0 / np.mean(1.0 / np.maximum(h_fine, 50.0)))
    return hybrid, vs30_h, _nehrp_class(vs30_h)


def borehole_prior_layers() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns shallow 0-50 m prior thicknesses, Vs, Vp, and density from Tabla 3."""
    # Merge the middle Qf sublayers into 5 representative strata so 0-50 m inversion is well conditioned
    h = np.array([1.9, 3.3, 14.2, 10.2, 20.4], dtype=np.float64)
    # 5.2-19.4 m travel-time harmonic averages:
    vs_q = 14.2 / (5.1 / 953.3 + 4.1 / 791.1 + 5.0 / 778.6)
    vp_q = 14.2 / (5.1 / 2399.0 + 4.1 / 2281.7 + 5.0 / 1996.0)
    rho_q = (5.1 * 2375.0 + 4.1 * 2345.0 + 5.0 * 2324.0) / 14.2

    vs = np.array([137.3, 1534.8, vs_q, 915.1, 1063.4], dtype=np.float64)
    vp = np.array([322.1, 2426.4, vp_q, 1976.6, 2563.9], dtype=np.float64)
    rho = np.array([1825.0, 2548.0, rho_q, 2365.0, 2416.0], dtype=np.float64)
    return h, vs, vp, rho
