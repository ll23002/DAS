"""
Acajutla Borehole (Pozo N. 1 - C.E. Santa Agueda) Reference Data Module.
Encodes measured Down-Hole P & S seismic velocities, densities, Poisson's ratios,
and lithological contacts from:
- SGG-CA / Dr. M. Mondet (2019): Downhole_report-Acajutla.pdf (0-50 m)
- MARN / W. Hernandez (2019): Geological_Borehole_Report_Acajutla.pdf (0-70 m)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d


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


# =============================================================================
# Multi-well catalog (Acajutla - Sonsonate - Izalco corridor & regional wells)
# =============================================================================

FACIES_META: Dict[str, Dict[str, object]] = {
    "suelo_arcilla": {
        "label": "Suelo / arcilla eluvial",
        "color": "#d97706",
        "hatch": "..",
        "lava_weight": 0.0,
        "vs_ref_range_ms": (140.0, 400.0),
    },
    "aluvial_marino": {
        "label": "Sedimento marino / aluvial / pómez",
        "color": "#38bdf8",
        "hatch": "--",
        "lava_weight": 0.0,
        "vs_ref_range_ms": (380.0, 850.0),
    },
    "piroclasto": {
        "label": "Piroclasto retrabajado / lahar",
        "color": "#a3e635",
        "hatch": "oo",
        "lava_weight": 0.0,
        "vs_ref_range_ms": (700.0, 1050.0),
    },
    "toba_avalancha": {
        "label": "Toba / avalancha s3a / aglomerado",
        "color": "#c084fc",
        "hatch": "//",
        "lava_weight": 0.0,
        "vs_ref_range_ms": (900.0, 1350.0),
    },
    "arenisca_escoria": {
        "label": "Arenisca fracturada / lava escoriácea",
        "color": "#fb7185",
        "hatch": "xx",
        "lava_weight": 0.5,
        "vs_ref_range_ms": (1150.0, 1750.0),
    },
    "lava_compacta": {
        "label": "Lava basáltica / andesítica compacta",
        "color": "#334155",
        "hatch": "++",
        "lava_weight": 1.0,
        "vs_ref_range_ms": (1450.0, 2450.0),
    },
}


@dataclass(frozen=True)
class LithoInterval:
    z_top_m: float
    z_bot_m: float
    facies: str
    description: str

    @property
    def thickness_m(self) -> float:
        return float(self.z_bot_m - self.z_top_m)


@dataclass(frozen=True)
class WellRecord:
    well_id: str
    name: str
    short_name: str
    lat: float
    lon: float
    elevation_m: Optional[float]
    water_table_m: Optional[float]
    water_table_note: str
    total_depth_m: float
    role: str
    data_type: str
    source: str
    intervals: Tuple[LithoInterval, ...]

    @property
    def lava_fraction_pct(self) -> float:
        if self.total_depth_m <= 0.0:
            return 0.0
        thick = sum(
            iv.thickness_m for iv in self.intervals
            if iv.facies in ("lava_compacta", "arenisca_escoria")
        )
        return float(100.0 * thick / self.total_depth_m)

    @property
    def compact_lava_pct(self) -> float:
        if self.total_depth_m <= 0.0:
            return 0.0
        thick = sum(iv.thickness_m for iv in self.intervals if iv.facies == "lava_compacta")
        return float(100.0 * thick / self.total_depth_m)

    @property
    def top_lava_m(self) -> Optional[float]:
        for iv in self.intervals:
            if iv.facies in ("lava_compacta", "arenisca_escoria"):
                return float(iv.z_top_m)
        return None

    @property
    def has_marine_fossils(self) -> bool:
        keywords = ("marino", "conchas", "crustáceos", "crustaceos")
        return any(any(k in iv.description.lower() for k in keywords) for iv in self.intervals)

    @property
    def water_table_elev_m(self) -> Optional[float]:
        if self.elevation_m is None or self.water_table_m is None:
            return None
        return float(self.elevation_m - self.water_table_m)

    def facies_at_depth(self, z_m: float) -> Optional[str]:
        if z_m < 0.0 or z_m > self.total_depth_m:
            return None
        for idx, iv in enumerate(self.intervals):
            if idx == len(self.intervals) - 1:
                if iv.z_top_m <= z_m <= iv.z_bot_m:
                    return iv.facies
            elif iv.z_top_m <= z_m < iv.z_bot_m:
                return iv.facies
        return None


WELL_CATALOG: Tuple[WellRecord, ...] = (
    WellRecord(
        well_id="santa_agueda",
        name="Pozo N.º 1 C.E. Santa Águeda",
        short_name="Santa Águeda (DH)",
        lat=13.580053,
        lon=-89.804306,
        elevation_m=37.0,
        water_table_m=28.0,
        water_table_note="Medido (28.0 m)",
        total_depth_m=70.0,
        role="corredor_acajutla",
        data_type="downhole_sismico",
        source="MARN / SGG-CA (2019)",
        intervals=(
            LithoInterval(0.0, 1.9, "suelo_arcilla", "Suelo orgánico y lacustrino (Qf)"),
            LithoInterval(1.9, 5.2, "lava_compacta", "Bloque/horizonte lávico somero (Vs=1535 m/s)"),
            LithoInterval(5.2, 29.3, "piroclasto", "Flujos de detritos / lahares (Qf; NF 28 m)"),
            LithoInterval(29.3, 53.5, "toba_avalancha", "Avalancha de escombros Volcán Santa Ana (s3a)"),
            LithoInterval(53.5, 61.8, "aluvial_marino", "Paleosuelos y tefras Congo/Arce/Chocoyos/ignimbritas"),
            LithoInterval(61.8, 70.0, "aluvial_marino", "Sedimentos aluviales basales gruesos y finos"),
        ),
    ),
    WellRecord(
        well_id="acajutla_n5",
        name="Pozo Acajutla N.º 5",
        short_name="Acajutla N.º 5",
        lat=13.588333,
        lon=-89.831667,
        elevation_m=30.0,
        water_table_m=18.29,
        water_table_note="N.E. 60 pies (18.29 m)",
        total_depth_m=133.20,
        role="corredor_acajutla",
        data_type="litologia_anda",
        source="ANDA Hidrogeología (1974)",
        intervals=(
            LithoInterval(0.0, 12.19, "suelo_arcilla", "Arcilla café con bloques y arena"),
            LithoInterval(12.19, 18.29, "aluvial_marino", "Arena gruesa con grava"),
            LithoInterval(18.29, 24.38, "suelo_arcilla", "Arcilla gris oscuro con arena"),
            LithoInterval(24.38, 33.53, "aluvial_marino", "Grava y arena gruesa-fina con limo"),
            LithoInterval(33.53, 39.62, "suelo_arcilla", "Arcilla gris oscuro mediana plasticidad"),
            LithoInterval(39.62, 54.86, "aluvial_marino", "Arena gruesa/fina, grava y limo"),
            LithoInterval(54.86, 64.01, "aluvial_marino", "Limo y arena fina gris-café"),
            LithoInterval(64.01, 82.30, "aluvial_marino", "Arena gruesa-fina, grava y limo-arcilloso"),
            LithoInterval(82.30, 91.44, "aluvial_marino", "Limo con arena fina y restos de conchas (marino)"),
            LithoInterval(91.44, 100.58, "suelo_arcilla", "Limo-arcilloso gris"),
            LithoInterval(100.58, 106.68, "aluvial_marino", "Arena de pómez dacítico"),
            LithoInterval(106.68, 131.06, "aluvial_marino", "Arena fina con gravas y grava gris"),
            LithoInterval(131.06, 133.20, "arenisca_escoria", "Arena gruesa a fina cementada"),
        ),
    ),
    WellRecord(
        well_id="ivu_acajutla",
        name="Pozo N.º 1 P.B. IVU, Acajutla",
        short_name="IVU Acajutla",
        lat=13.588950,
        lon=-89.826583,
        elevation_m=30.0,
        water_table_m=30.48,
        water_table_note="N.E. 30.48 m",
        total_depth_m=138.0,
        role="corredor_acajutla",
        data_type="litologia_anda",
        source="ANDA GERH (UES)",
        intervals=(
            LithoInterval(0.0, 4.0, "piroclasto", "Piroclastos retrabajados"),
            LithoInterval(4.0, 8.0, "toba_avalancha", "Toba lítica andesítica"),
            LithoInterval(8.0, 10.0, "piroclasto", "Piroclastos basalto-andesita"),
            LithoInterval(10.0, 14.0, "toba_avalancha", "Toba lítica andesítica"),
            LithoInterval(14.0, 26.0, "piroclasto", "Piroclastos basalto-andesita"),
            LithoInterval(26.0, 32.0, "toba_avalancha", "Toba aglomerada (NF 30.48 m)"),
            LithoInterval(32.0, 36.0, "aluvial_marino", "Sedimentos marinos con conchas y limos"),
            LithoInterval(36.0, 38.0, "toba_avalancha", "Toba aglomerada"),
            LithoInterval(38.0, 40.0, "aluvial_marino", "Sedimentos marinos con conchas"),
            LithoInterval(40.0, 44.0, "piroclasto", "Piroclastos basalto-andesita"),
            LithoInterval(44.0, 54.0, "aluvial_marino", "Sedimentos marinos con conchas"),
            LithoInterval(54.0, 56.0, "toba_avalancha", "Toba aglomerada"),
            LithoInterval(56.0, 58.0, "aluvial_marino", "Sedimentos marinos con conchas"),
            LithoInterval(58.0, 60.0, "toba_avalancha", "Toba lítica"),
            LithoInterval(60.0, 64.0, "aluvial_marino", "Sedimentos marinos con conchas"),
            LithoInterval(64.0, 68.0, "piroclasto", "Piroclastos basalto-andesita"),
            LithoInterval(68.0, 84.0, "aluvial_marino", "Sedimentos marinos con conchas"),
            LithoInterval(84.0, 90.0, "toba_avalancha", "Toba aglomerada"),
            LithoInterval(90.0, 94.0, "toba_avalancha", "Toba lítica"),
            LithoInterval(94.0, 96.0, "aluvial_marino", "Sedimentos marinos con conchas"),
            LithoInterval(96.0, 98.0, "piroclasto", "Piroclastos basalto-andesita"),
            LithoInterval(98.0, 100.0, "aluvial_marino", "Sedimentos marinos con conchas"),
            LithoInterval(100.0, 102.0, "toba_avalancha", "Toba aglomerada"),
            LithoInterval(102.0, 118.0, "aluvial_marino", "Sedimentos marinos con conchas"),
            LithoInterval(118.0, 122.0, "toba_avalancha", "Toba aglomerada"),
            LithoInterval(122.0, 138.0, "toba_avalancha", "Toba lítica en matriz de cenizas pumíticas"),
        ),
    ),
    WellRecord(
        well_id="la_magdalena",
        name="Pozo N.º 1 P.B. Col. La Magdalena, Acajutla",
        short_name="La Magdalena",
        lat=13.594444,
        lon=-89.820972,
        elevation_m=40.0,
        water_table_m=36.32,
        water_table_note="N.E. 36.32 m",
        total_depth_m=141.0,
        role="corredor_acajutla",
        data_type="litologia_anda",
        source="ANDA (Franco Medina, 2013; UES)",
        intervals=(
            LithoInterval(0.0, 3.0, "suelo_arcilla", "Sedimento eluvial arcilla esméctica"),
            LithoInterval(3.0, 39.0, "toba_avalancha", "Toba volcánica / piroclastos soldados (NF 36.32 m)"),
            LithoInterval(39.0, 54.0, "piroclasto", "Piroclastos retrabajados sueltos"),
            LithoInterval(54.0, 57.0, "suelo_arcilla", "Sedimento eluvial arcilloso"),
            LithoInterval(57.0, 68.0, "piroclasto", "Piroclastos retrabajados con pómez"),
            LithoInterval(68.0, 99.0, "aluvial_marino", "Sedimento aluvial-fluvial con 40% pómez"),
            LithoInterval(99.0, 117.0, "aluvial_marino", "Sedimento arcilloso con fósiles marinos (crustáceos)"),
            LithoInterval(117.0, 141.0, "piroclasto", "Piroclastos retrabajados semi-compactos"),
        ),
    ),
    WellRecord(
        well_id="san_andres",
        name="Pozo N.º 2 P.B. San Andrés, Sonsonate",
        short_name="San Andrés",
        lat=13.692371,
        lon=-89.740425,
        elevation_m=171.0,
        water_table_m=None,
        water_table_note="0.00 m en gráfico sin confirmar",
        total_depth_m=91.46,
        role="corredor_sonsonate",
        data_type="litologia_anda",
        source="ANDA GERH (UES)",
        intervals=(
            LithoInterval(0.0, 3.05, "lava_compacta", "Lava basáltica laminar"),
            LithoInterval(3.05, 6.10, "toba_avalancha", "Toba lítica semi-compacta"),
            LithoInterval(6.10, 12.20, "lava_compacta", "Lava andesita basáltica"),
            LithoInterval(12.20, 42.68, "piroclasto", "Piroclastos retrabajados sueltos"),
            LithoInterval(42.68, 45.73, "lava_compacta", "Lava basáltica compacta"),
            LithoInterval(45.73, 50.30, "piroclasto", "Piroclastos retrabajados"),
            LithoInterval(50.30, 57.93, "lava_compacta", "Lava andesita porfirítica"),
            LithoInterval(57.93, 64.02, "piroclasto", "Piroclastos retrabajados"),
            LithoInterval(64.02, 70.12, "piroclasto", "Piroclastos sueltos"),
            LithoInterval(70.12, 91.46, "piroclasto", "Piroclastos retrabajados"),
        ),
    ),
    WellRecord(
        well_id="san_felipe",
        name="Pozo N.º 2 P.B. San Felipe, Sonsonate",
        short_name="San Felipe",
        lat=13.703817,
        lon=-89.730550,
        elevation_m=198.0,
        water_table_m=0.62,
        water_table_note="N.E. 0.62 m",
        total_depth_m=109.76,
        role="corredor_sonsonate",
        data_type="litologia_anda",
        source="ANDA GERH (UES)",
        intervals=(
            LithoInterval(0.0, 18.29, "piroclasto", "Piroclastos sueltos (NF 0.62 m)"),
            LithoInterval(18.29, 35.06, "piroclasto", "Piroclastos retrabajados"),
            LithoInterval(35.06, 57.93, "piroclasto", "Piroclastos sueltos con bloques"),
            LithoInterval(57.93, 64.02, "lava_compacta", "Lava andesita-basáltica compacta"),
            LithoInterval(64.02, 85.37, "piroclasto", "Piroclastos sueltos"),
            LithoInterval(85.37, 94.51, "toba_avalancha", "Toba lítica semi-compacta"),
            LithoInterval(94.51, 109.76, "piroclasto", "Piroclastos retrabajados"),
        ),
    ),
    WellRecord(
        well_id="jardines_sonsonate",
        name="Pozo N.º 1 P.B. Jardines de Sonsonate",
        short_name="Jardines Sons.",
        lat=13.712908,
        lon=-89.735000,
        elevation_m=337.0,
        water_table_m=None,
        water_table_note="0.00 m en gráfico sin confirmar",
        total_depth_m=152.44,
        role="corredor_sonsonate",
        data_type="litologia_anda",
        source="ANDA GERH (UES)",
        intervals=(
            LithoInterval(0.0, 3.05, "suelo_arcilla", "Materia orgánica suelta"),
            LithoInterval(3.05, 9.15, "piroclasto", "Piroclastos retrabajados"),
            LithoInterval(9.15, 18.29, "aluvial_marino", "Sedimento aluvial suelto"),
            LithoInterval(18.29, 48.78, "piroclasto", "Piroclastos retrabajados"),
            LithoInterval(48.78, 85.37, "aluvial_marino", "Sedimento aluvial suelto"),
            LithoInterval(85.37, 115.85, "piroclasto", "Piroclastos retrabajados"),
            LithoInterval(115.85, 121.95, "aluvial_marino", "Sedimento aluvial-fluvial limoso"),
            LithoInterval(121.95, 140.24, "piroclasto", "Piroclastos retrabajados"),
            LithoInterval(140.24, 146.34, "aluvial_marino", "Sedimento aluvial suelto"),
            LithoInterval(146.34, 152.44, "piroclasto", "Piroclastos retrabajados"),
        ),
    ),
    WellRecord(
        well_id="las_victorias",
        name="Pozo N.º 1 P.B. Las Victorias, Sonsonate",
        short_name="Las Victorias",
        lat=13.711517,
        lon=-89.720383,
        elevation_m=223.0,
        water_table_m=8.80,
        water_table_note="N.E. 8.80 m",
        total_depth_m=138.0,
        role="corredor_sonsonate",
        data_type="litologia_anda",
        source="ANDA GERH (UES)",
        intervals=(
            LithoInterval(0.0, 4.0, "suelo_arcilla", "Suelo café suelto"),
            LithoInterval(4.0, 6.0, "toba_avalancha", "Toba café claro"),
            LithoInterval(6.0, 12.0, "aluvial_marino", "Sedimento arenoso (NF 8.80 m)"),
            LithoInterval(12.0, 17.0, "lava_compacta", "Lava gris compacta laminar"),
            LithoInterval(17.0, 51.0, "aluvial_marino", "Sedimentos arenosos medios-gruesos"),
            LithoInterval(51.0, 57.0, "lava_compacta", "Lava gris"),
            LithoInterval(57.0, 72.0, "aluvial_marino", "Sedimentos arenosos"),
            LithoInterval(72.0, 75.0, "lava_compacta", "Lava gris negro"),
            LithoInterval(75.0, 132.0, "aluvial_marino", "Sedimentos arenosos finos-medios"),
            LithoInterval(132.0, 138.0, "lava_compacta", "Lava negra"),
        ),
    ),
    WellRecord(
        well_id="santa_eugenia_norte",
        name="Pozo N.º 2 P.B. Santa Eugenia Norte, Sonsonate",
        short_name="Sta. Eugenia N.",
        lat=13.730768,
        lon=-89.710311,
        elevation_m=273.0,
        water_table_m=25.00,
        water_table_note="N.E. 25.00 m",
        total_depth_m=288.0,
        role="corredor_sonsonate",
        data_type="litologia_anda",
        source="ANDA GERH (UES)",
        intervals=(
            LithoInterval(0.0, 3.0, "aluvial_marino", "Sedimento aluvial"),
            LithoInterval(3.0, 9.0, "suelo_arcilla", "Sedimento aluvial en matriz arcillosa"),
            LithoInterval(9.0, 18.0, "aluvial_marino", "Sedimento aluvial"),
            LithoInterval(18.0, 36.0, "lava_compacta", "Lava basáltica (NF 25.0 m)"),
            LithoInterval(36.0, 55.0, "arenisca_escoria", "Lava basáltica + escorias"),
            LithoInterval(55.0, 70.0, "lava_compacta", "Lava andesítica"),
            LithoInterval(70.0, 114.0, "arenisca_escoria", "Lava basáltica + escorias"),
            LithoInterval(114.0, 125.0, "toba_avalancha", "Toba volcánica"),
            LithoInterval(125.0, 132.0, "toba_avalancha", "Toba volcánica + lava andesítica"),
            LithoInterval(132.0, 153.0, "lava_compacta", "Lava andesítica"),
            LithoInterval(153.0, 156.0, "aluvial_marino", "Ceniza volcánica (techo LVZ)"),
            LithoInterval(156.0, 183.0, "suelo_arcilla", "Zona arcillosa (LVZ profunda)"),
            LithoInterval(183.0, 219.0, "aluvial_marino", "Ceniza volcánica (base LVZ)"),
            LithoInterval(219.0, 237.0, "arenisca_escoria", "Lava basáltica + escorias"),
            LithoInterval(237.0, 252.0, "lava_compacta", "Lava andesítica"),
            LithoInterval(252.0, 288.0, "lava_compacta", "Lava basáltica"),
        ),
    ),
    WellRecord(
        well_id="las_palmeras",
        name="Pozo N.º 1 P.B. Las Palmeras, Izalco",
        short_name="Las Palmeras",
        lat=13.746183,
        lon=-89.682933,
        elevation_m=429.0,
        water_table_m=38.11,
        water_table_note="N.E. 38.11 m",
        total_depth_m=213.41,
        role="corredor_sonsonate",
        data_type="litologia_anda",
        source="ANDA GERH (UES)",
        intervals=(
            LithoInterval(0.0, 3.05, "suelo_arcilla", "Materia orgánica suelta"),
            LithoInterval(3.05, 6.10, "piroclasto", "Piroclastos sueltos"),
            LithoInterval(6.10, 12.20, "arenisca_escoria", "Lava basáltica + escoria fracturada"),
            LithoInterval(12.20, 30.49, "lava_compacta", "Lava andesítica compacta sin fracturamiento"),
            LithoInterval(30.49, 36.59, "arenisca_escoria", "Lava basáltica + escoria fracturada"),
            LithoInterval(36.59, 42.68, "lava_compacta", "Lava andesítica compacta (NF 38.11 m)"),
            LithoInterval(42.68, 48.78, "piroclasto", "Piroclastos semi-compactos"),
            LithoInterval(48.78, 60.98, "piroclasto", "Piroclastos de caída (30–60% pómez)"),
            LithoInterval(60.98, 70.12, "toba_avalancha", "Toba aglomerada fracturada"),
            LithoInterval(70.12, 137.20, "arenisca_escoria", "Areniscas fracturadas semi-compactas"),
            LithoInterval(137.20, 167.68, "piroclasto", "Piroclastos fracturados"),
            LithoInterval(167.68, 170.73, "aluvial_marino", "Sedimento aluvial suelto"),
            LithoInterval(170.73, 179.88, "suelo_arcilla", "Sedimento aluvial-fluvial arcillo-limoso"),
            LithoInterval(179.88, 213.41, "aluvial_marino", "Sedimento aluvial con lentes limo-arcillosos"),
        ),
    ),
    WellRecord(
        well_id="metalio",
        name="Pozo El Caulote, Cantón Metalío",
        short_name="Metalío (SP/Res)",
        lat=13.644967,
        lon=-89.865850,
        elevation_m=None,
        water_table_m=None,
        water_table_note="Nivel de lodos 15 pies; Reg. Eléctrico SP+Res 0–128 m",
        total_depth_m=125.0,
        role="control_regional",
        data_type="litologia_registro_electrico",
        source="Perforaciones Vivas / Machuca Gómez",
        intervals=(
            LithoInterval(0.0, 12.20, "piroclasto", "Piroclástico en descomposición"),
            LithoInterval(12.20, 18.29, "lava_compacta", "Lava andesítica fisurada (pico resistivo ~60 Ohm·pie)"),
            LithoInterval(18.29, 24.39, "toba_avalancha", "Toba volcánica semi-compacta"),
            LithoInterval(24.39, 41.16, "piroclasto", "Piroclástico retrabajado"),
            LithoInterval(41.16, 47.26, "aluvial_marino", "Sedimento aluvial"),
            LithoInterval(47.26, 56.40, "piroclasto", "Piroclástico retrabajado"),
            LithoInterval(56.40, 83.84, "piroclasto", "Piroclásticos semi-compactos"),
            LithoInterval(83.84, 89.94, "suelo_arcilla", "Sedimento aluvial-eluvial arcilloso (baja resistividad)"),
            LithoInterval(89.94, 114.33, "aluvial_marino", "Piroclásticos 80% pómez sueltos (baja resistividad)"),
            LithoInterval(114.33, 125.00, "aluvial_marino", "Sedimento aluvial"),
        ),
    ),
    WellRecord(
        well_id="san_alfonso",
        name="Pozo N.º 1 P.B. San Alfonso, Nahuizalco",
        short_name="San Alfonso",
        lat=13.777366,
        lon=-89.740749,
        elevation_m=570.0,
        water_table_m=71.01,
        water_table_note="N.E. 71.01 m",
        total_depth_m=146.34,
        role="control_regional",
        data_type="litologia_anda",
        source="ANDA GERH (UES)",
        intervals=(
            LithoInterval(0.0, 24.39, "toba_avalancha", "Toba lítica arcillosa semi-suelta"),
            LithoInterval(24.39, 36.59, "toba_avalancha", "Aglomerados compactos con lava"),
            LithoInterval(36.59, 42.68, "toba_avalancha", "Toba aglomerada"),
            LithoInterval(42.68, 47.26, "piroclasto", "Piroclastos retrabajados"),
            LithoInterval(47.26, 54.88, "toba_avalancha", "Toba lítica semi-suelta"),
            LithoInterval(54.88, 60.98, "arenisca_escoria", "Lava escoriácea compacta"),
            LithoInterval(60.98, 67.07, "toba_avalancha", "Toba lítica con pómez"),
            LithoInterval(67.07, 85.37, "arenisca_escoria", "Lava escoriácea (NF 71.01 m)"),
            LithoInterval(85.37, 106.71, "toba_avalancha", "Toba aglomerada"),
            LithoInterval(106.71, 125.00, "piroclasto", "Piroclastos retrabajados"),
            LithoInterval(125.00, 146.34, "toba_avalancha", "Toba aglomerada"),
        ),
    ),
)


def project_wells_to_geometry(
    geom,
    max_corridor_dist_m: float = 2500.0,
) -> List[Dict[str, object]]:
    """Projects all cataloged wells onto the ETESAL OPGW route, sorted by along-cable distance."""
    projected: List[Dict[str, object]] = []
    for well in WELL_CATALOG:
        proj = geom.project_point_to_cable(well.lat, well.lon)
        dist_m = float(proj["dist_m"])
        s_ground_m = float(proj["s_ground_m"])
        side = "NW" if float(well.lon) < float(proj["proj_lon"]) else "SE"
        is_corridor = (well.role != "control_regional") and (dist_m <= float(max_corridor_dist_m))
        projected.append({
            "well": well,
            "well_id": well.well_id,
            "dist_m": dist_m,
            "s_ground_m": s_ground_m,
            "s_km": s_ground_m / 1000.0,
            "approx_channel": float(proj["approx_channel"]),
            "proj_lat": float(proj["proj_lat"]),
            "proj_lon": float(proj["proj_lon"]),
            "side": side,
            "is_corridor": bool(is_corridor),
        })
    projected.sort(key=lambda r: float(r["s_ground_m"]))
    return projected


def _sorted_unique_xy(xs: Sequence[float], ys: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(np.asarray(xs, dtype=np.float64))
    x_arr = np.asarray(xs, dtype=np.float64)[order]
    y_arr = np.asarray(ys, dtype=np.float64)[order]
    ux, uy = [], []
    for xv, yv in zip(x_arr, y_arr):
        if ux and abs(xv - ux[-1]) < 1.0:
            uy[-1] = 0.5 * (uy[-1] + yv)
        else:
            ux.append(float(xv))
            uy.append(float(yv))
    return np.asarray(ux, dtype=np.float64), np.asarray(uy, dtype=np.float64)


def interpolate_water_table_along_x(
    x_rel_m: np.ndarray,
    s_start_m: float,
    projected_wells: Sequence[Dict[str, object]],
) -> np.ndarray:
    """Smoothly interpolates measured corridor water-table depth z_NF(x) along relative offset x_rel_m."""
    x_arr = np.asarray(x_rel_m, dtype=np.float64)
    xs, ys = [], []
    for pw in projected_wells:
        if not pw.get("is_corridor", False):
            continue
        well: WellRecord = pw["well"]  # type: ignore[assignment]
        if well.water_table_m is None:
            continue
        xs.append(float(pw["s_ground_m"]) - float(s_start_m))
        ys.append(float(well.water_table_m))

    if not xs:
        return np.full_like(x_arr, 28.0, dtype=np.float64)

    ux, uy = _sorted_unique_xy(xs, ys)
    z_nf = np.interp(x_arr, ux, uy)
    if len(z_nf) >= 6:
        z_nf = gaussian_filter1d(z_nf, sigma=max(2.0, len(z_nf) / 35.0), mode="nearest")
    return np.maximum(z_nf, 0.5)


def interpolate_elevation_along_x(
    x_rel_m: np.ndarray,
    s_start_m: float,
    projected_wells: Sequence[Dict[str, object]],
) -> np.ndarray:
    """Smoothly interpolates corridor topographic surface elevation (msnm) along x_rel_m."""
    x_arr = np.asarray(x_rel_m, dtype=np.float64)
    xs, ys = [], []
    for pw in projected_wells:
        if not pw.get("is_corridor", False):
            continue
        well: WellRecord = pw["well"]  # type: ignore[assignment]
        if well.elevation_m is None:
            continue
        xs.append(float(pw["s_ground_m"]) - float(s_start_m))
        ys.append(float(well.elevation_m))

    if not xs:
        return np.full_like(x_arr, 37.0, dtype=np.float64)

    ux, uy = _sorted_unique_xy(xs, ys)
    elev = np.interp(x_arr, ux, uy)
    if len(elev) >= 6:
        elev = gaussian_filter1d(elev, sigma=max(2.0, len(elev) / 35.0), mode="nearest")
    return elev


def build_corridor_lava_fraction_grid(
    x_rel_m: np.ndarray,
    z_grid_m: np.ndarray,
    s_start_m: float,
    projected_wells: Sequence[Dict[str, object]],
    decay_x_m: float = 3500.0,
) -> np.ndarray:
    """
    Constructs a smooth [0, 1] volcanic-rock / lava fraction field (nz, nx) from corridor
    wells where z <= well.total_depth_m, decaying smoothly to 0 away from well control.
    """
    x_arr = np.asarray(x_rel_m, dtype=np.float64)
    z_arr = np.asarray(z_grid_m, dtype=np.float64)
    nz, nx = len(z_arr), len(x_arr)
    w_sum = np.zeros((nz, nx), dtype=np.float64)
    w_lava = np.zeros((nz, nx), dtype=np.float64)

    corridor_entries = [pw for pw in projected_wells if pw.get("is_corridor", False)]
    if not corridor_entries:
        return np.zeros((nz, nx), dtype=np.float64)

    sig = max(float(decay_x_m), 500.0)
    for pw in corridor_entries:
        well: WellRecord = pw["well"]  # type: ignore[assignment]
        x_w = float(pw["s_ground_m"]) - float(s_start_m)
        w_x = np.exp(-0.5 * ((x_arr - x_w) / sig) ** 2)
        if float(np.max(w_x)) < 1e-4:
            continue

        lava_z = np.zeros(nz, dtype=np.float64)
        valid_z = np.zeros(nz, dtype=np.float64)
        for iz, zv in enumerate(z_arr):
            if zv <= well.total_depth_m:
                fac = well.facies_at_depth(float(zv))
                if fac is not None:
                    valid_z[iz] = 1.0
                    lava_z[iz] = float(FACIES_META[fac]["lava_weight"])
            elif zv <= well.total_depth_m + 30.0:
                # Smooth vertical taper over 30 m below well bottom so there is no hard step
                fac = well.facies_at_depth(well.total_depth_m)
                if fac is not None:
                    taper = max(0.0, 1.0 - (zv - well.total_depth_m) / 30.0)
                    valid_z[iz] = taper
                    lava_z[iz] = taper * float(FACIES_META[fac]["lava_weight"])

        w_2d = valid_z[:, None] * w_x[None, :]
        w_sum += w_2d
        w_lava += (lava_z[:, None] * w_x[None, :])

    mean_lava = np.divide(w_lava, w_sum, out=np.zeros_like(w_lava), where=w_sum > 1e-9)
    coverage = 1.0 - np.exp(-w_sum / 0.15)
    return np.clip(mean_lava * coverage, 0.0, 1.0)


def domain_prior_layers(
    domain: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns domain-specific 1D inversion parameterization:
    (h, vs_init, vp_vs, rho, lb, ub, sigma_prior).
    """
    dom = str(domain).strip().lower()
    if dom == "acajutla":
        h_bh, vs_bh, vp_bh, rho_bh = borehole_prior_layers()
        h_deep = np.array([20.0, 50.0, 40.0, 100.0, 160.0, 230.0], dtype=np.float64)
        h = np.concatenate([h_bh, h_deep])
        vs_deep = np.array([980.0, 920.0, 1250.0, 1700.0, 2200.0, 2700.0, 3100.0], dtype=np.float64)
        vs_init = np.concatenate([vs_bh, vs_deep])
        vp_vs_deep = np.array([2.25, 2.35, 2.15, 1.98, 1.90, 1.85, 1.85], dtype=np.float64)
        vp_vs = np.concatenate([vp_bh / vs_bh, vp_vs_deep])
        rho_deep = np.array([2320.0, 2240.0, 2380.0, 2460.0, 2520.0, 2560.0, 2600.0], dtype=np.float64)
        rho = np.concatenate([rho_bh, rho_deep])
        lb = np.concatenate([0.80 * vs_bh, np.array([620.0, 500.0, 850.0, 1200.0, 1450.0, 1650.0, 1800.0])])
        ub = np.concatenate([1.25 * vs_bh, np.array([2200.0, 2200.0, 2600.0, 3000.0, 3400.0, 3600.0, 3850.0])])
        sigma_prior = np.concatenate([np.full(5, 0.08), np.array([0.35, 0.42, 0.35, 0.30, 0.30, 0.35, 0.35])])
        return h, vs_init, vp_vs, rho, lb, ub, sigma_prior

    if dom == "sonsonate":
        h = np.array([18.0, 37.0, 59.0, 39.0, 66.0, 69.0, 162.0, 250.0], dtype=np.float64)
        vs_init = np.array([850.0, 1400.0, 1550.0, 1750.0, 1450.0, 2150.0, 2550.0, 2950.0, 3250.0], dtype=np.float64)
        vp_vs = np.array([2.05, 1.92, 1.95, 2.00, 2.25, 1.90, 1.88, 1.85, 1.85], dtype=np.float64)
        rho = np.array([2050.0, 2480.0, 2440.0, 2380.0, 2180.0, 2520.0, 2550.0, 2580.0, 2600.0], dtype=np.float64)
        lb = np.array([250.0, 650.0, 750.0, 700.0, 500.0, 1000.0, 1300.0, 1550.0, 1750.0], dtype=np.float64)
        ub = np.array([1800.0, 2600.0, 2800.0, 2800.0, 2800.0, 3400.0, 3600.0, 3800.0, 3900.0], dtype=np.float64)
        sigma_prior = np.array([0.45, 0.40, 0.40, 0.40, 0.45, 0.40, 0.40, 0.40, 0.40], dtype=np.float64)
        return h, vs_init, vp_vs, rho, lb, ub, sigma_prior

    raise ValueError(f"Unknown geological domain for Rayleigh prior: {domain!r}")
