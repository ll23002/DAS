"""
ETESAL OPGW Geometry & Georeferencing Module.
Pure-Python reader for ESRI Shapefiles (.shp / .dbf) mapping DAS optical channel
indices along the Acajutla - Sonsonate - Ateos OPGW line to geographic coordinates,
ground distances, tower locations, substations, and cable bends.
"""

import math
import os
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


def _haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    earth_r = 6371000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * earth_r * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def _bearing_deg(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _read_dbf_rows(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, "rb") as fh:
        hdr = fh.read(32)
        nrec, hdr_len, rec_len = struct.unpack("<IHH", hdr[4:12])
        fields = []
        while fh.tell() < hdr_len - 1:
            fd = fh.read(32)
            if not fd or fd[0] == 0x0D:
                break
            name = fd[:11].split(b"\x00")[0].decode("latin1").strip()
            fields.append((name, fd[16]))
        fh.seek(hdr_len)
        rows = []
        for _ in range(nrec):
            rec = fh.read(rec_len)
            if not rec or rec[0] == 0x2A:
                continue
            pos = 1
            row = {}
            for name, flen in fields:
                row[name] = rec[pos:pos + flen].decode("utf-8", errors="replace").strip()
                pos += flen
            rows.append(row)
    return rows


def _read_shp_shapes(path: str) -> List[List[Tuple[float, float]]]:
    shapes: List[List[Tuple[float, float]]] = []
    with open(path, "rb") as fh:
        fh.read(100)
        while True:
            rh = fh.read(8)
            if len(rh) < 8:
                break
            _, rlen = struct.unpack(">2i", rh)
            content = fh.read(rlen * 2)
            st = struct.unpack("<i", content[0:4])[0]
            if st in (1, 11, 21):
                lon, lat = struct.unpack("<2d", content[4:20])
                shapes.append([(lon, lat)])
            elif st in (3, 5, 13, 15, 23, 25):
                nparts, npts = struct.unpack("<2i", content[36:44])
                off = 44 + 4 * nparts
                pts = [
                    struct.unpack("<2d", content[off + 16 * i:off + 16 * (i + 1)])
                    for i in range(npts)
                ]
                shapes.append(pts)
    return shapes


def _project_point_to_polyline(
    lon: float,
    lat: float,
    poly_pts: np.ndarray,
    poly_dists: np.ndarray,
) -> Tuple[float, float, float, float]:
    """Returns (perpendicular_dist_m, along_ground_m, proj_lon, proj_lat)."""
    lat0 = math.radians(lat)
    kx = 111320.0 * math.cos(lat0)
    ky = 110540.0

    best_dist = float("inf")
    best_along = 0.0
    best_lon = float(poly_pts[0, 0])
    best_lat = float(poly_pts[0, 1])

    for i in range(len(poly_pts) - 1):
        lon1, lat1 = float(poly_pts[i, 0]), float(poly_pts[i, 1])
        lon2, lat2 = float(poly_pts[i + 1, 0]), float(poly_pts[i + 1, 1])
        x1, y1 = (lon1 - lon) * kx, (lat1 - lat) * ky
        x2, y2 = (lon2 - lon) * kx, (lat2 - lat) * ky
        dx, dy = x2 - x1, y2 - y1
        seg2 = dx * dx + dy * dy
        t = 0.0 if seg2 <= 1e-12 else max(0.0, min(1.0, -(x1 * dx + y1 * dy) / seg2))
        d = math.hypot(x1 + t * dx, y1 + t * dy)
        if d < best_dist:
            best_dist = d
            seg_len = float(poly_dists[i + 1] - poly_dists[i])
            best_along = float(poly_dists[i]) + t * seg_len
            best_lon = lon1 + t * (lon2 - lon1)
            best_lat = lat1 + t * (lat2 - lat1)

    return best_dist, best_along, best_lon, best_lat


@dataclass
class ETESALGeometry:
    """Georeferenced OPGW fiber layout between Acajutla, Sonsonate, and Ateos substations."""

    cable_coords: np.ndarray       # (npts, 2) -> (lon, lat)
    cable_dist_m: np.ndarray       # (npts,) cumulative ground distance (m)
    cable_az_deg: np.ndarray       # (npts - 1,) segment azimuths (deg)
    substations: List[Dict[str, object]]
    towers_lonlat: np.ndarray      # (ntowers, 2)
    towers_s_m: np.ndarray         # (ntowers,) along-cable ground distance
    towers_dist_m: np.ndarray      # (ntowers,) perpendicular distance to cable
    n_channels_total: int
    dx_fiber: float
    anchor_channels: np.ndarray
    anchor_s_m: np.ndarray
    coil_ranges: List[Tuple[int, int, str]]
    bends: List[Dict[str, object]]

    @property
    def total_ground_m(self) -> float:
        return float(self.cable_dist_m[-1])

    @property
    def total_fiber_m(self) -> float:
        return float(self.n_channels_total * self.dx_fiber)

    def channel_to_ground_distance(self, channels) -> np.ndarray:
        ch = np.asarray(channels, dtype=np.float64)
        return np.interp(ch, self.anchor_channels, self.anchor_s_m)

    def ground_distance_to_channel(self, s_ground_m: float) -> float:
        return float(np.interp(float(s_ground_m), self.anchor_s_m, self.anchor_channels))

    def effective_dx_ground(self, ch_start: int, num_channels: int) -> Tuple[float, float]:
        """
        Computes effective horizontal channel spacing on the ground and the OPGW
        optical-to-ground slack factor (dx_fiber / dx_ground) across [ch_start, ch_start + num_channels - 1].
        """
        c0 = max(0, int(ch_start))
        c1 = min(self.n_channels_total - 1, int(ch_start) + int(num_channels) - 1)
        if c1 <= c0:
            return float(self.dx_fiber), 1.0
        s0 = float(self.channel_to_ground_distance(c0))
        s1 = float(self.channel_to_ground_distance(c1))
        dx_g = max(0.5, (s1 - s0) / float(c1 - c0))
        return dx_g, float(self.dx_fiber / dx_g)

    def channel_to_coords(self, channels) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s_m = self.channel_to_ground_distance(channels)
        lon = np.interp(s_m, self.cable_dist_m, self.cable_coords[:, 0])
        lat = np.interp(s_m, self.cable_dist_m, self.cable_coords[:, 1])
        seg_idx = np.clip(
            np.searchsorted(self.cable_dist_m, s_m, side="right") - 1,
            0, len(self.cable_az_deg) - 1,
        )
        az = self.cable_az_deg[seg_idx]
        return lat, lon, s_m, az

    def project_point_to_cable(self, lat: float, lon: float) -> Dict[str, float]:
        dist_m, along_m, p_lon, p_lat = _project_point_to_polyline(
            lon, lat, self.cable_coords, self.cable_dist_m
        )
        approx_ch = self.ground_distance_to_channel(along_m)
        return {
            "dist_m": float(dist_m),
            "s_ground_m": float(along_m),
            "approx_channel": float(approx_ch),
            "proj_lat": float(p_lat),
            "proj_lon": float(p_lon),
        }

    def detect_bends(self, min_angle_deg: float = 15.0) -> List[Dict[str, object]]:
        return [b for b in self.bends if float(b["angle_deg"]) >= min_angle_deg]

    def classify_qc_channels(
        self,
        ch_indices: np.ndarray,
        valid_mask: np.ndarray,
        max_tower_dist_m: float = 20.0,
        min_bend_deg: float = 15.0,
        bend_half_width_m: float = 60.0,
    ) -> Dict[str, object]:
        """
        Attributes masked (invalid/anomalous) DAS channels to physical OPGW structures:
        substation fiber coils, route bends (>15 deg), transmission tower anchor points,
        or suspended aerial OPGW spans between towers.
        """
        ch = np.asarray(ch_indices, dtype=int)
        vmask = np.asarray(valid_mask, dtype=bool)
        s_m = self.channel_to_ground_distance(ch)

        in_coil = np.zeros(len(ch), dtype=bool)
        for c0, c1, _ in self.coil_ranges:
            in_coil |= (ch >= c0) & (ch <= c1)

        near_bend = np.zeros(len(ch), dtype=bool)
        for b in self.detect_bends(min_angle_deg=min_bend_deg):
            near_bend |= np.abs(s_m - float(b["s_ground_m"])) <= bend_half_width_m

        near_tower = np.zeros(len(ch), dtype=bool)
        if len(self.towers_s_m) > 0:
            # Nearest tower ground distance along the main corridor
            on_line = self.towers_s_m[self.towers_dist_m <= 150.0]
            if len(on_line) > 0:
                idx_r = np.searchsorted(on_line, s_m)
                d_left = np.where(idx_r > 0, np.abs(s_m - on_line[np.maximum(idx_r - 1, 0)]), 1e9)
                d_right = np.where(idx_r < len(on_line), np.abs(on_line[np.minimum(idx_r, len(on_line) - 1)] - s_m), 1e9)
                near_tower = np.minimum(d_left, d_right) <= max_tower_dist_m

        labels = np.full(len(ch), "Activo (acoplado)", dtype=object)
        inv = ~vmask
        labels[inv & in_coil] = "Bobina / Subestación ETESAL"
        m_bend = inv & (~in_coil) & near_bend
        labels[m_bend] = "Codo de trazado (>15°)"
        m_tower = inv & (~in_coil) & (~near_bend) & near_tower
        labels[m_tower] = "Torre de alta tensión OPGW"
        m_span = inv & (~in_coil) & (~near_bend) & (~near_tower)
        labels[m_span] = "Vano aéreo OPGW / baja SNR"

        # Summarize contiguous masked runs
        runs = []
        bad_pos = np.where(inv)[0]
        if len(bad_pos) > 0:
            s0 = p = bad_pos[0]
            for idx in bad_pos[1:]:
                if idx == p + 1:
                    p = idx
                else:
                    runs.append((s0, p))
                    s0 = p = idx
            runs.append((s0, p))

        def _dominant_cause(a: int, b: int) -> str:
            vals, counts = np.unique(labels[a:b + 1], return_counts=True)
            return str(vals[int(np.argmax(counts))])

        top_runs = []
        for a, b in runs:
            n_run = int(b - a + 1)
            if n_run >= 2:
                top_runs.append({
                    "ch_inicio": int(ch[a]),
                    "ch_fin": int(ch[b]),
                    "n_canales": n_run,
                    "dist_terreno_km": f"{s_m[a] / 1000.0:.2f}-{s_m[b] / 1000.0:.2f}",
                    "causa_opgw": _dominant_cause(a, b),
                })
        top_runs.sort(key=lambda r: r["n_canales"], reverse=True)

        categories = [
            "Activo (acoplado)",
            "Bobina / Subestación ETESAL",
            "Codo de trazado (>15°)",
            "Torre de alta tensión OPGW",
            "Vano aéreo OPGW / baja SNR",
        ]
        summary = []
        n_tot = len(ch)
        for cat in categories:
            cnt = int(np.sum(labels == cat))
            summary.append({
                "categoria": cat,
                "canales": cnt,
                "porcentaje": 100.0 * cnt / max(n_tot, 1),
            })

        return {
            "labels": labels,
            "summary": summary,
            "top_runs": top_runs[:12],
            "n_valid": int(np.sum(vmask)),
            "n_invalid": int(np.sum(inv)),
        }


def load_etesal_geometry(
    etesal_dir: str = "ETESAL_data",
    n_channels_total: int = 10891,
    dx_fiber: float = 5.1334324,
) -> Optional[ETESALGeometry]:
    """Loads ETESAL OPGW shapefiles and builds calibrated channel-to-ground geometry."""
    cable_shp = os.path.join(etesal_dir, "Cable_Fibra_Oprtica.shp")
    sub_shp = os.path.join(etesal_dir, "Sub_Estacion_ETESAL_Ateos.shp")
    tower_shp = os.path.join(etesal_dir, "Torres_ETESAL.shp")
    if not os.path.exists(cable_shp):
        return None

    cable_parts = _read_shp_shapes(cable_shp)
    if not cable_parts:
        return None
    pts = np.asarray(cable_parts[0], dtype=np.float64)

    dists = np.zeros(len(pts), dtype=np.float64)
    az_list = []
    for i in range(len(pts) - 1):
        d = _haversine_m(pts[i, 0], pts[i, 1], pts[i + 1, 0], pts[i + 1, 1])
        dists[i + 1] = dists[i] + d
        az_list.append(_bearing_deg(pts[i, 0], pts[i, 1], pts[i + 1, 0], pts[i + 1, 1]))
    az_arr = np.asarray(az_list, dtype=np.float64)

    # Detect route bends along the corridor
    bends = []
    prev_b = None
    for i in range(len(pts) - 1):
        if (dists[i + 1] - dists[i]) < 50.0:
            continue
        b = float(az_arr[i])
        if prev_b is not None:
            diff = abs(((b - prev_b + 180.0) % 360.0) - 180.0)
            if diff >= 5.0:
                bends.append({
                    "vertex_idx": int(i),
                    "s_ground_m": float(dists[i]),
                    "lat": float(pts[i, 1]),
                    "lon": float(pts[i, 0]),
                    "az_before": float(prev_b),
                    "az_after": float(b),
                    "angle_deg": float(diff),
                })
        prev_b = b

    # Load substations and project onto cable
    subs = []
    if os.path.exists(sub_shp):
        sub_shapes = _read_shp_shapes(sub_shp)
        sub_rows = _read_dbf_rows(os.path.join(etesal_dir, "Sub_Estacion_ETESAL_Ateos.dbf"))
        for idx, sp in enumerate(sub_shapes):
            arr = np.asarray(sp, dtype=np.float64)
            cx, cy = float(np.mean(arr[:, 0])), float(np.mean(arr[:, 1]))
            d_perp, along_m, _, _ = _project_point_to_polyline(cx, cy, pts, dists)
            raw_name = sub_rows[idx].get("Sub Estaci", "") if idx < len(sub_rows) else ""
            subs.append({
                "raw_name": raw_name,
                "lon": cx,
                "lat": cy,
                "s_ground_m": along_m,
                "dist_to_cable_m": d_perp,
            })
        subs.sort(key=lambda s: float(s["s_ground_m"]))
        default_names = ["S/E Acajutla", "S/E Sonsonate / Izalco", "S/E Ateos"]
        for i, s in enumerate(subs):
            if not s["raw_name"]:
                s["name"] = default_names[i] if i < len(default_names) else f"Subestación {i + 1}"
            elif i == len(subs) - 1:
                s["name"] = f"S/E {s['raw_name']}"
            else:
                s["name"] = str(s["raw_name"])

    # Load 355 towers
    towers_ll = np.zeros((0, 2), dtype=np.float64)
    towers_s = np.zeros(0, dtype=np.float64)
    towers_d = np.zeros(0, dtype=np.float64)
    if os.path.exists(tower_shp):
        t_shapes = _read_shp_shapes(tower_shp)
        if t_shapes:
            towers_ll = np.asarray([sh[0] for sh in t_shapes], dtype=np.float64)
            ts_list, td_list = [], []
            for lon, lat in towers_ll:
                d_perp, along_m, _, _ = _project_point_to_polyline(float(lon), float(lat), pts, dists)
                ts_list.append(along_m)
                td_list.append(d_perp)
            towers_s = np.asarray(ts_list, dtype=np.float64)
            towers_d = np.asarray(td_list, dtype=np.float64)

    # Piecewise channel <-> ground distance anchors grounded in optical fiber meters (independent of dx_fiber)
    total_m = float(dists[-1])
    mid_s_m = float(subs[1]["s_ground_m"]) if len(subs) >= 3 else 0.444 * total_m
    total_fiber_m = float(n_channels_total) * float(dx_fiber)
    if total_fiber_m >= 50000.0 and dx_fiber > 0.0:
        max_ch = float(n_channels_total - 1)
        ch_acaj = min(436.0 / float(dx_fiber), max_ch)
        ch_sons_start = min(25700.0 / float(dx_fiber), max_ch)
        ch_sons_end = min(26337.0 / float(dx_fiber), max_ch)
        ch_ateos = min(55820.0 / float(dx_fiber), max_ch)

        if ch_ateos < max_ch:
            anchor_ch = np.array([0.0, ch_acaj, ch_sons_start, ch_sons_end, ch_ateos, max_ch], dtype=np.float64)
            anchor_s = np.array([0.0, 0.0, mid_s_m, mid_s_m, total_m, total_m], dtype=np.float64)
        else:
            anchor_ch = np.array([0.0, ch_acaj, ch_sons_start, ch_sons_end, max_ch], dtype=np.float64)
            anchor_s = np.array([0.0, 0.0, mid_s_m, mid_s_m, total_m], dtype=np.float64)

        coils = [
            (0, int(round(ch_acaj)), "S/E Acajutla (entrada/bobina)"),
            (int(round(23614.0 / float(dx_fiber))), int(round(23691.0 / float(dx_fiber))), "Caja de empalme / reserva ~23.6 km"),
            (int(round(ch_sons_start)), int(round(ch_sons_end)), "S/E Sonsonate / Izalco (bobina)"),
            (int(round(ch_ateos)), int(n_channels_total - 1), "S/E Ateos (terminación)"),
        ]
    else:
        anchor_ch = np.array([0.0, float(n_channels_total - 1)], dtype=np.float64)
        anchor_s = np.array([0.0, total_m], dtype=np.float64)
        coils = []

    geom = ETESALGeometry(
        cable_coords=pts,
        cable_dist_m=dists,
        cable_az_deg=az_arr,
        substations=subs,
        towers_lonlat=towers_ll,
        towers_s_m=towers_s,
        towers_dist_m=towers_d,
        n_channels_total=int(n_channels_total),
        dx_fiber=float(dx_fiber),
        anchor_channels=anchor_ch,
        anchor_s_m=anchor_s,
        coil_ranges=coils,
        bends=bends,
    )
    for b in geom.bends:
        b["approx_channel"] = int(round(geom.ground_distance_to_channel(float(b["s_ground_m"]))))
    return geom
