"""
Appendix 0: Geolife GPS Trajectories v1.3 Data Preparation & Kinematic Feature Extraction.

Implements the strict anti-leakage, physics-preserving pipeline:
1. Auto-discovers raw Geolife Data/<user_id>/ directory (or accepts --raw-dir).
2. Scans only labeled users (those with labels.txt) and resolves overlapping intervals cleanly.
3. Parses .plt trajectory files (skipping 6 header lines, using GMT date_str + time_str),
   performs vectorized temporal inner join via np.searchsorted, and maps Option A classes:
       0: walk, 1: bike, 2: bus, 3: car (+ taxi merged per User Guide Sec. 4.2).
4. Projects (lat, lon) -> metric (x_m, y_m) via analytical WGS84 local tangent plane
   centered at the Beijing urban box center (lat0, lon0).
5. Computes kinematic features [x_m, y_m, v_ms, a_ms2, dtheta_rad, z_m] strictly INSIDE
   each contiguous segment (user_id, plt_file, interval_idx) broken at dt > 60s,
   BEFORE any spatial cropping or subsampling.
6. Removes ONLY non-physical telemetry glitches (first 2 pts of segment, dt <= 0, dt > 60s,
   NaN/Inf, alt_ft == -777 or z outside [-100, 3000]m, v > 45 m/s or |a| > 15 m/s^2),
   preserving urban traffic stops (v ~ 0) and real GPS altitude jitter.
7. Crops to Beijing 5th-Ring urban bounding box, records natural_class_props prior to
   subsampling, and performs trajectory-coherent uniform-stride subsampling to build a
   master pool of 5000-6000 points saved in data/geolife_processed.npz.
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import bisect
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


CLASS_NAMES = ["walk", "bike", "bus", "car"]
FEATURE_NAMES = ["x_m", "y_m", "v_ms", "a_ms2", "dtheta_rad", "z_m"]
MODE_TO_CLASS = {
    "walk": 0,
    "bike": 1,
    "bus": 2,
    "car": 3,
    "taxi": 3,
}

# Primary Beijing urban quadrant inside 5th Ring (Haidian / Central Beijing)
# Fallback expansion within 5th Ring if any class has < 1000 points or < 15 trajectories
BBOX_CANDIDATES = [
    {"name": "Beijing_Haidian_Center_5thRing", "lat_min": 39.88, "lat_max": 40.02, "lon_min": 116.27, "lon_max": 116.45},
    {"name": "Beijing_Inner_5thRing_Expanded", "lat_min": 39.83, "lat_max": 40.04, "lon_min": 116.23, "lon_max": 116.50},
    {"name": "Beijing_Full_5thRing", "lat_min": 39.80, "lat_max": 40.06, "lon_min": 116.20, "lon_max": 116.55},
]


def discover_raw_geolife_dir(cli_raw_dir: str | None = None) -> Path:
    """Locate the raw Geolife Data directory containing user folders 000..181."""
    checked: list[Path] = []
    if cli_raw_dir is not None:
        p = Path(cli_raw_dir)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        checked.append(p)
        if p.is_dir() and any((p / uid).is_dir() for uid in ("000", "010", "020")):
            return p
        raise FileNotFoundError(
            f"Provided --raw-dir '{p}' does not exist or does not contain Geolife user folders."
        )

    candidates = [
        PROJECT_ROOT / "data" / "raw" / "Geolife Trajectories 1.3" / "Data",
        PROJECT_ROOT / "data" / "Geolife Trajectories 1.3" / "Data",
        PROJECT_ROOT / "Geolife Trajectories 1.3" / "Data",
        PROJECT_ROOT / "data" / "geolife" / "Data",
        PROJECT_ROOT / "geolife" / "Data",
        PROJECT_ROOT / "data" / "Data",
    ]
    for base in (PROJECT_ROOT / "data" / "raw", PROJECT_ROOT / "data", PROJECT_ROOT):
        if base.is_dir():
            for sub in base.iterdir():
                if sub.is_dir() and "geolife" in sub.name.lower():
                    candidates.append(sub / "Data")
                    candidates.append(sub)

    seen: set[Path] = set()
    for c in candidates:
        c_res = c.resolve()
        if c_res in seen:
            continue
        seen.add(c_res)
        checked.append(c)
        if c.is_dir() and any((c / uid).is_dir() for uid in ("000", "010", "020")):
            return c

    raise FileNotFoundError(
        "Raw Geolife Data directory not found. Checked paths:\n  - "
        + "\n  - ".join(str(p) for p in checked)
    )


def _wgs84_local_projection(
    lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Analytical WGS84 local tangent-plane projection centered at (lat0, lon0),
    accurate to < 1 m over the Beijing urban area.
    """
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)

    phi0 = math.radians(lat0)
    sin_phi0 = math.sin(phi0)
    cos_phi0 = math.cos(phi0)
    denom = 1.0 - e2 * (sin_phi0 ** 2)
    M_phi0 = a * (1.0 - e2) / (denom ** 1.5)
    N_phi0 = a / math.sqrt(denom)

    dlat_rad = np.radians(lat - lat0)
    dlon_rad = np.radians(lon - lon0)
    x_m = N_phi0 * cos_phi0 * dlon_rad
    y_m = M_phi0 * dlat_rad
    return x_m, y_m


def _parse_labels_clean(labels_path: Path) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """
    Parse labels.txt and resolve overlapping intervals via sweep-line:
    - Same-mode overlaps are merged cleanly.
    - Multi-mode conflicting overlaps are discarded as ambiguous.
    Returns strictly sorted, strictly disjoint (starts, ends, modes, n_raw_intervals).
    """
    raw_ivs: list[tuple[int, int, str]] = []
    for ln in labels_path.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
        ln_s = ln.strip()
        if not ln_s:
            continue
        parts = ln_s.split("\t")
        if len(parts) < 3:
            continue
        ts_s = int(datetime.strptime(parts[0].strip(), "%Y/%m/%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
        ts_e = int(datetime.strptime(parts[1].strip(), "%Y/%m/%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
        mode = parts[2].strip().lower()
        if ts_e >= ts_s:
            raw_ivs.append((ts_s, ts_e, mode))

    if not raw_ivs:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), [], 0

    events: list[tuple[int, int, int, str]] = []
    for idx, (s, e, m) in enumerate(raw_ivs):
        events.append((s, 1, idx, m))
        events.append((e + 1, -1, idx, m))
    events.sort(key=lambda x: x[0])

    active: dict[int, str] = {}
    clean_ivs: list[tuple[int, int, str]] = []
    n_ev = len(events)
    i = 0
    while i < n_ev:
        t_cur = events[i][0]
        while i < n_ev and events[i][0] == t_cur:
            _, delta, iv_idx, mode = events[i]
            if delta == 1:
                active[iv_idx] = mode
            else:
                active.pop(iv_idx, None)
            i += 1
        if i < n_ev and active:
            t_next = events[i][0] - 1
            if t_next >= t_cur:
                distinct_modes = set(active.values())
                if len(distinct_modes) == 1:
                    mode_u = next(iter(distinct_modes))
                    if clean_ivs and clean_ivs[-1][2] == mode_u and clean_ivs[-1][1] + 1 == t_cur:
                        clean_ivs[-1] = (clean_ivs[-1][0], t_next, mode_u)
                    else:
                        clean_ivs.append((t_cur, t_next, mode_u))

    if not clean_ivs:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), [], len(raw_ivs)

    starts = np.array([iv[0] for iv in clean_ivs], dtype=np.int64)
    ends = np.array([iv[1] for iv in clean_ivs], dtype=np.int64)
    modes = [iv[2] for iv in clean_ivs]
    return starts, ends, modes, len(raw_ivs)


def run_appendix0_geolife_prep(raw_dir: str | None = None, seed: int = 42) -> Path:
    t_start = time.perf_counter()
    print("=" * 92)
    print("APPENDIX 0: Geolife GPS Trajectories v1.3 — Data Preparation & Kinematic Features")
    print("=" * 92)

    data_root = discover_raw_geolife_dir(raw_dir)
    print(f"[Setup] Raw Geolife Data directory: {data_root}")

    out_npz = PROJECT_ROOT / "data" / "geolife_processed.npz"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figures_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Reference projection center (center of primary Haidian/Central Beijing box)
    lat0 = 39.95
    lon0 = 116.36

    labeled_users = [
        d for d in sorted(data_root.iterdir())
        if d.is_dir() and (d / "labels.txt").exists() and (d / "Trajectory").is_dir()
    ]
    print(f"  Found {len(labeled_users)} labeled users with labels.txt.")

    date_cache: dict[str, int] = {}

    def _fast_parse_ts(d_str: str, t_str: str) -> int:
        day_ts = date_cache.get(d_str)
        if day_ts is None:
            day_ts = int(datetime.strptime(d_str, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
            date_cache[d_str] = day_ts
        return day_ts + int(t_str[0:2]) * 3600 + int(t_str[3:5]) * 60 + int(t_str[6:8])

    audit: dict[str, Any] = {
        "raw_data_dir": str(data_root),
        "labeled_users_count": len(labeled_users),
        "plt_files_total": 0,
        "plt_files_overlapping_labels": 0,
        "raw_gps_points_in_labeled_users": 0,
        "points_outside_target_label_intervals": 0,
        "points_non_target_modes_discarded": 0,
        "points_matched_target_4class_before_clean": 0,
        "car_vs_taxi_raw_matched_counts": {"car": 0, "taxi": 0},
        "cleaning_discards": {
            "non_monotonic_or_duplicate_dt_le_0": 0,
            "segment_too_short_lt_3": 0,
            "first_2_points_per_segment": 0,
            "invalid_altitude_or_sentinel_777": 0,
            "nan_inf_features": 0,
            "unphysical_kinematics_v45_or_a15": 0,
            "gap_splits_dt_gt_60s": 0,
        },
        "points_clean_global": 0,
    }

    # Accumulators for clean global points (before bbox crop)
    feat_chunks: list[np.ndarray] = []
    latlon_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    raw_mode_chunks: list[np.ndarray] = []  # 0=walk, 1=bike, 2=bus, 3=car, 4=taxi (for audit)
    traj_chunks: list[np.ndarray] = []
    user_chunks: list[np.ndarray] = []
    ds_chunks: list[np.ndarray] = []
    dt_chunks: list[np.ndarray] = []

    next_traj_id = 0

    print("\n[1/4] Parsing .plt files, performing temporal inner join & computing kinematics...")
    for u_dir in labeled_users:
        uid_int = int(u_dir.name)
        starts, ends, modes, _ = _parse_labels_clean(u_dir / "labels.txt")
        if len(starts) == 0:
            plt_files = list((u_dir / "Trajectory").glob("*.plt"))
            audit["plt_files_total"] += len(plt_files)
            for pf in plt_files:
                with open(pf, "rb") as fh:
                    n_pts = max(0, sum(1 for _ in fh) - 6)
                audit["raw_gps_points_in_labeled_users"] += n_pts
                audit["points_outside_target_label_intervals"] += n_pts
            continue

        # Target-only interval arrays for fast check
        target_mask_iv = np.array([m in MODE_TO_CLASS for m in modes], dtype=bool)
        if not np.any(target_mask_iv):
            plt_files = list((u_dir / "Trajectory").glob("*.plt"))
            audit["plt_files_total"] += len(plt_files)
            for pf in plt_files:
                with open(pf, "rb") as fh:
                    n_pts = max(0, sum(1 for _ in fh) - 6)
                audit["raw_gps_points_in_labeled_users"] += n_pts
                audit["points_non_target_modes_discarded"] += n_pts
            continue

        iv_class = np.array([MODE_TO_CLASS.get(m, -1) for m in modes], dtype=np.int64)
        iv_raw_mode = np.array(
            [4 if m == "taxi" else MODE_TO_CLASS.get(m, -1) for m in modes], dtype=np.int64
        )
        t_iv_min = int(starts[0])
        t_iv_max = int(ends[-1])

        plt_files = sorted((u_dir / "Trajectory").glob("*.plt"))
        audit["plt_files_total"] += len(plt_files)

        for pf in plt_files:
            lines = pf.read_text(encoding="utf-8", errors="ignore").splitlines()[6:]
            n_lines = len(lines)
            audit["raw_gps_points_in_labeled_users"] += n_lines
            if n_lines == 0:
                continue

            # Quick boundary check using first & last lines (with fallback if out-of-order)
            p_first = lines[0].split(",")
            p_last = lines[-1].split(",")
            if len(p_first) >= 7 and len(p_last) >= 7:
                t_a = _fast_parse_ts(p_first[5], p_first[6])
                t_b = _fast_parse_ts(p_last[5], p_last[6])
                lo_f, hi_f = min(t_a, t_b), max(t_a, t_b)
                if hi_f < t_iv_min or lo_f > t_iv_max:
                    audit["points_outside_target_label_intervals"] += n_lines
                    continue
                idx_hi = int(np.searchsorted(starts, hi_f, side="right")) - 1
                # If sorted and interval doesn't intersect any [starts, ends]
                if t_a <= t_b and (idx_hi < 0 or ends[idx_hi] < lo_f):
                    # Check if any interval falls inside [lo_f, hi_f]
                    idx_lo = int(np.searchsorted(ends, lo_f, side="left"))
                    if idx_lo >= len(starts) or starts[idx_lo] > hi_f:
                        audit["points_outside_target_label_intervals"] += n_lines
                        continue

            audit["plt_files_overlapping_labels"] += 1

            lats = np.empty(n_lines, dtype=np.float64)
            lons = np.empty(n_lines, dtype=np.float64)
            alts_ft = np.empty(n_lines, dtype=np.float64)
            ts_arr = np.empty(n_lines, dtype=np.int64)

            valid_parse = 0
            for ln in lines:
                parts = ln.split(",")
                if len(parts) < 7:
                    continue
                try:
                    lats[valid_parse] = float(parts[0])
                    lons[valid_parse] = float(parts[1])
                    alts_ft[valid_parse] = float(parts[3])
                    ts_arr[valid_parse] = _fast_parse_ts(parts[5], parts[6])
                    valid_parse += 1
                except ValueError:
                    continue

            if valid_parse < n_lines:
                audit["cleaning_discards"]["nan_inf_features"] += (n_lines - valid_parse)
            if valid_parse == 0:
                continue

            lats = lats[:valid_parse]
            lons = lons[:valid_parse]
            alts_ft = alts_ft[:valid_parse]
            ts_arr = ts_arr[:valid_parse]

            # Vectorized temporal inner join via np.searchsorted
            iv_idx = np.searchsorted(starts, ts_arr, side="right") - 1
            in_iv = (iv_idx >= 0)
            valid_iv_idx = np.where(in_iv, iv_idx, 0)
            in_iv &= (ts_arr <= ends[valid_iv_idx])

            n_outside = int(np.sum(~in_iv))
            audit["points_outside_target_label_intervals"] += n_outside

            if not np.any(in_iv):
                continue

            matched_iv = iv_idx[in_iv]
            matched_cls = iv_class[matched_iv]
            is_target = matched_cls >= 0
            audit["points_non_target_modes_discarded"] += int(np.sum(~is_target))

            if not np.any(is_target):
                continue

            # Keep indices belonging to target 4 classes
            keep_pos = np.flatnonzero(in_iv)[is_target]
            keep_iv = iv_idx[keep_pos]
            keep_cls = iv_class[keep_iv]
            keep_raw_m = iv_raw_mode[keep_iv]

            n_matched = len(keep_pos)
            audit["points_matched_target_4class_before_clean"] += n_matched
            audit["car_vs_taxi_raw_matched_counts"]["car"] += int(np.sum(keep_raw_m == 3))
            audit["car_vs_taxi_raw_matched_counts"]["taxi"] += int(np.sum(keep_raw_m == 4))

            # Contiguous runs of identical label interval index AND contiguous in file
            # (break segment if keep_pos jumps or keep_iv changes)
            pos_jumps = np.diff(keep_pos) != 1
            iv_jumps = np.diff(keep_iv) != 0
            seg_breaks = np.flatnonzero(pos_jumps | iv_jumps) + 1
            seg_starts = np.concatenate(([0], seg_breaks))
            seg_ends = np.concatenate((seg_breaks, [n_matched]))

            for sb, se in zip(seg_starts, seg_ends):
                idx_seg = keep_pos[sb:se]
                cls_seg = int(keep_cls[sb])
                raw_m_seg = keep_raw_m[sb:se]

                lat_s = lats[idx_seg]
                lon_s = lons[idx_seg]
                alt_s = alts_ft[idx_seg]
                t_s = ts_arr[idx_seg]

                # Remove NaN/Inf in coordinates/time before kinematics
                fin_mask = np.isfinite(lat_s) & np.isfinite(lon_s) & np.isfinite(alt_s)
                if not np.all(fin_mask):
                    audit["cleaning_discards"]["nan_inf_features"] += int(np.sum(~fin_mask))
                    lat_s, lon_s, alt_s, t_s, raw_m_seg = (
                        lat_s[fin_mask], lon_s[fin_mask], alt_s[fin_mask], t_s[fin_mask], raw_m_seg[fin_mask]
                    )

                if len(t_s) < 3:
                    audit["cleaning_discards"]["segment_too_short_lt_3"] += len(t_s)
                    continue

                # Enforce strictly increasing timestamps (discard dt <= 0)
                mono_keep = np.ones(len(t_s), dtype=bool)
                t_max_so_far = t_s[0]
                for k in range(1, len(t_s)):
                    if t_s[k] <= t_max_so_far:
                        mono_keep[k] = False
                    else:
                        t_max_so_far = t_s[k]
                n_non_mono = int(np.sum(~mono_keep))
                if n_non_mono > 0:
                    audit["cleaning_discards"]["non_monotonic_or_duplicate_dt_le_0"] += n_non_mono
                    lat_s, lon_s, alt_s, t_s, raw_m_seg = (
                        lat_s[mono_keep], lon_s[mono_keep], alt_s[mono_keep], t_s[mono_keep], raw_m_seg[mono_keep]
                    )

                if len(t_s) < 3:
                    audit["cleaning_discards"]["segment_too_short_lt_3"] += len(t_s)
                    continue

                # Split on dt > 60s into distinct contiguous sub-segments
                dt_all = np.diff(t_s).astype(np.float64)
                gap_breaks = np.flatnonzero(dt_all > 60.0) + 1
                audit["cleaning_discards"]["gap_splits_dt_gt_60s"] += len(gap_breaks)
                sub_starts = np.concatenate(([0], gap_breaks))
                sub_ends = np.concatenate((gap_breaks, [len(t_s)]))

                for gb, ge in zip(sub_starts, sub_ends):
                    seg_len = int(ge - gb)
                    if seg_len < 3:
                        audit["cleaning_discards"]["segment_too_short_lt_3"] += seg_len
                        continue

                    la = lat_s[gb:ge]
                    lo = lon_s[gb:ge]
                    al = alt_s[gb:ge]
                    tt = t_s[gb:ge]
                    rm = raw_m_seg[gb:ge]

                    xm, ym = _wgs84_local_projection(la, lo, lat0, lon0)
                    dt_k = np.diff(tt).astype(np.float64)  # len = seg_len - 1
                    dx_k = np.diff(xm)
                    dy_k = np.diff(ym)
                    ds_k = np.hypot(dx_k, dy_k)
                    v_k = ds_k / dt_k
                    theta_k = np.arctan2(dy_k, dx_k)

                    # Acceleration & angular turn defined from k >= 2 (index 1 in diff arrays)
                    dt_2 = dt_k[1:]
                    a_2 = (v_k[1:] - v_k[:-1]) / dt_2
                    dth_raw = np.abs(theta_k[1:] - theta_k[:-1])
                    dth_2 = np.minimum(dth_raw, 2.0 * np.pi - dth_raw)
                    zero_step = (ds_k[1:] == 0.0) | (ds_k[:-1] == 0.0)
                    dth_2[zero_step] = 0.0

                    # Discard first 2 points of the contiguous segment
                    audit["cleaning_discards"]["first_2_points_per_segment"] += 2

                    xm_2 = xm[2:]
                    ym_2 = ym[2:]
                    v_2 = v_k[1:]
                    ds_2 = ds_k[1:]
                    la_2 = la[2:]
                    lo_2 = lo[2:]
                    al_2 = al[2:]
                    z_2 = al_2 * 0.3048
                    rm_2 = rm[2:]

                    # Targeted physical glitch filters
                    fin2 = (
                        np.isfinite(xm_2) & np.isfinite(ym_2)
                        & np.isfinite(v_2) & np.isfinite(a_2)
                        & np.isfinite(dth_2) & np.isfinite(z_2)
                    )
                    n_nan2 = int(np.sum(~fin2))
                    audit["cleaning_discards"]["nan_inf_features"] += n_nan2

                    alt_ok = (np.abs(al_2 + 777.0) > 1e-6) & (z_2 >= -100.0) & (z_2 <= 3000.0)
                    n_alt_bad = int(np.sum(fin2 & (~alt_ok)))
                    audit["cleaning_discards"]["invalid_altitude_or_sentinel_777"] += n_alt_bad

                    kin_ok = (v_2 <= 45.0) & (np.abs(a_2) <= 15.0)
                    n_kin_bad = int(np.sum(fin2 & alt_ok & (~kin_ok)))
                    audit["cleaning_discards"]["unphysical_kinematics_v45_or_a15"] += n_kin_bad

                    good = fin2 & alt_ok & kin_ok
                    n_good = int(np.sum(good))
                    if n_good == 0:
                        continue

                    tid = next_traj_id
                    next_traj_id += 1

                    feat_chunks.append(
                        np.column_stack([xm_2[good], ym_2[good], v_2[good], a_2[good], dth_2[good], z_2[good]])
                    )
                    latlon_chunks.append(np.column_stack([la_2[good], lo_2[good]]))
                    y_chunks.append(np.full(n_good, cls_seg, dtype=np.int64))
                    raw_mode_chunks.append(rm_2[good])
                    traj_chunks.append(np.full(n_good, tid, dtype=np.int64))
                    user_chunks.append(np.full(n_good, uid_int, dtype=np.int64))
                    ds_chunks.append(ds_2[good])
                    dt_chunks.append(dt_2[good])

    X_all = np.vstack(feat_chunks)
    latlon_all = np.vstack(latlon_chunks)
    y_all = np.concatenate(y_chunks)
    raw_mode_all = np.concatenate(raw_mode_chunks)
    traj_all = np.concatenate(traj_chunks)
    user_all = np.concatenate(user_chunks)
    ds_all = np.concatenate(ds_chunks)
    dt_all = np.concatenate(dt_chunks)

    audit["points_clean_global"] = int(len(y_all))
    print(f"  Global clean GPS points (pre-bbox): {len(y_all):,} across {next_traj_id:,} segments.")

    # -------------------------------------------------------------------------
    # [2/4] Urban Beijing Bounding Box Selection & Natural Proportions
    # -------------------------------------------------------------------------
    print("\n[2/4] Cropping Beijing 5th-Ring urban bounding box...")
    chosen_bbox = None
    in_box_mask = None
    for cand in BBOX_CANDIDATES:
        m = (
            (latlon_all[:, 0] >= cand["lat_min"]) & (latlon_all[:, 0] <= cand["lat_max"])
            & (latlon_all[:, 1] >= cand["lon_min"]) & (latlon_all[:, 1] <= cand["lon_max"])
        )
        ok = True
        for c in range(4):
            cm = m & (y_all == c)
            n_pts_c = int(np.sum(cm))
            n_tr_c = len(np.unique(traj_all[cm]))
            if n_pts_c < 1000 or n_tr_c < 15:
                ok = False
                break
        if ok:
            chosen_bbox = cand
            in_box_mask = m
            break

    if chosen_bbox is None or in_box_mask is None:
        raise RuntimeError("No Beijing bounding box candidate satisfied >= 1000 pts & >= 15 trajectories per class.")

    X_box = X_all[in_box_mask]
    y_box = y_all[in_box_mask]
    raw_mode_box = raw_mode_all[in_box_mask]
    traj_box = traj_all[in_box_mask]
    user_box = user_all[in_box_mask]
    ds_box = ds_all[in_box_mask]
    dt_box = dt_all[in_box_mask]

    n_box = len(y_box)
    box_counts = [int(np.sum(y_box == c)) for c in range(4)]
    natural_class_props = np.array([cnt / float(n_box) for cnt in box_counts], dtype=np.float64)
    box_trajs = [len(np.unique(traj_box[y_box == c])) for c in range(4)]

    audit["projection"] = {
        "method": "WGS84_analytical_local_tangent_plane",
        "lat0": lat0,
        "lon0": lon0,
    }
    audit["bounding_box"] = {
        **chosen_bbox,
        "points_in_box": n_box,
        "class_counts_in_box": {CLASS_NAMES[c]: box_counts[c] for c in range(4)},
        "class_trajectories_in_box": {CLASS_NAMES[c]: box_trajs[c] for c in range(4)},
        "natural_class_props": {CLASS_NAMES[c]: float(natural_class_props[c]) for c in range(4)},
        "car_vs_taxi_in_box": {
            "car": int(np.sum(raw_mode_box == 3)),
            "taxi": int(np.sum(raw_mode_box == 4)),
        },
    }
    print(f"  Chosen bbox: {chosen_bbox['name']} ({chosen_bbox['lat_min']}..{chosen_bbox['lat_max']}, {chosen_bbox['lon_min']}..{chosen_bbox['lon_max']})")
    print(f"  Points in box: {n_box:,} | Counts: {dict(zip(CLASS_NAMES, box_counts))}")
    print(f"  Natural proportions: {[round(float(p), 4) for p in natural_class_props]}")
    print(f"  Distinct traj_id in box: {dict(zip(CLASS_NAMES, box_trajs))}")

    # -------------------------------------------------------------------------
    # [3/4] Trajectory-Coherent Subsampling into Master Pool (n_master in [5000, 6000])
    # -------------------------------------------------------------------------
    print("\n[3/4] Performing trajectory-coherent subsampling to build master pool...")
    rng = np.random.default_rng(seed)

    # Target per-class budget in master pool (~5600 points total):
    # Ensure each class >= 1100 (supports Geolife_bin=2200, Geolife_4_Balanced=4000,
    # and Geolife_4_Natural_Imbalanced=3600..4000 without running out of majority class).
    n_master_target = 5600
    # Compute natural counts for n=4000 and add safety margin so each class >= 1150
    nat_4000 = np.ceil(4000.0 * natural_class_props).astype(int)
    class_targets = np.maximum(1150, nat_4000 + 250)
    # Rescale excess slightly so sum sits cleanly in [5200, 5800] while preserving minimums
    if int(np.sum(class_targets)) > 5800:
        # Keep at least max(1100, nat_3600 + 80)
        nat_3600 = np.ceil(3600.0 * natural_class_props).astype(int)
        class_targets = np.maximum(1100, nat_3600 + 80)
        while int(np.sum(class_targets)) < 5400:
            # Top up proportionally to 5500
            add_idx = int(np.argmax(natural_class_props / class_targets))
            class_targets[add_idx] += 50

    # Group indices by traj_box in O(N log N) instead of O(N * n_trajs)
    box_order = np.argsort(traj_box, kind="mergesort")
    traj_sorted = traj_box[box_order]
    y_sorted = y_box[box_order]
    u_tids, t_starts, t_counts = np.unique(traj_sorted, return_index=True, return_counts=True)
    t_classes = y_sorted[t_starts]

    selected_indices_list: list[np.ndarray] = []

    for c in range(4):
        target_c = int(class_targets[c])
        # Filter out micro-fragments (< 10 points in box)
        valid_trajs: list[tuple[int, np.ndarray]] = []
        c_pos_list = np.flatnonzero((t_classes == c) & (t_counts >= 10))
        for p in c_pos_list:
            st = int(t_starts[p])
            cnt = int(t_counts[p])
            t_idx = np.sort(box_order[st : st + cnt])
            valid_trajs.append((int(u_tids[p]), t_idx))

        if len(valid_trajs) < 15:
            raise RuntimeError(f"Class {CLASS_NAMES[c]} has only {len(valid_trajs)} trajectories >= 10 pts.")

        # Shuffle trajectories deterministically and select enough trajectories
        # applying uniform stride to long trajectories (~40-80 pts/trajectory)
        order = rng.permutation(len(valid_trajs))
        chosen_for_c: list[np.ndarray] = []
        total_c = 0
        # Target ~35-55 trajectories per class for rich trajectory diversity
        max_pts_per_traj = 65
        for pos_idx in order:
            _, t_idx = valid_trajs[int(pos_idx)]
            if len(t_idx) > max_pts_per_traj:
                stride = int(math.ceil(len(t_idx) / float(max_pts_per_traj)))
                sub_idx = t_idx[::stride]
            else:
                sub_idx = t_idx
            if len(sub_idx) < 8:
                continue
            chosen_for_c.append(sub_idx)
            total_c += len(sub_idx)
            if total_c >= target_c and len(chosen_for_c) >= 25:
                break

        c_pool = np.concatenate(chosen_for_c)
        # Exact water-filling trim when total_c exceeds target_c (keeps every traj >= 10 pts)
        if len(c_pool) > target_c:
            lengths = [len(arr) for arr in chosen_for_c]
            lo_c, hi_c = 10, max(lengths)
            best_cap = hi_c
            while lo_c <= hi_c:
                mid_c = (lo_c + hi_c) // 2
                if sum(min(L, mid_c) for L in lengths) >= target_c:
                    best_cap = mid_c
                    hi_c = mid_c - 1
                else:
                    lo_c = mid_c + 1
            capped_lens = [min(L, best_cap) for L in lengths]
            excess = sum(capped_lens) - target_c
            # Trim remaining excess 1 point at a time from longest trajectories (> 10 pts)
            order_trim = sorted(range(len(capped_lens)), key=lambda i: capped_lens[i], reverse=True)
            idx_t = 0
            while excess > 0 and idx_t < len(order_trim) * 20:
                j = order_trim[idx_t % len(order_trim)]
                if capped_lens[j] > 10:
                    capped_lens[j] -= 1
                    excess -= 1
                idx_t += 1
            rebuilt = []
            for idx_arr, new_len in zip(chosen_for_c, capped_lens):
                if new_len < len(idx_arr):
                    sel = np.linspace(0, len(idx_arr) - 1, new_len, dtype=int)
                    rebuilt.append(idx_arr[sel])
                else:
                    rebuilt.append(idx_arr)
            c_pool = np.concatenate(rebuilt)

        selected_indices_list.append(c_pool)

    master_idx = np.sort(np.concatenate(selected_indices_list))
    X_raw = X_box[master_idx].astype(np.float64)
    y_4class = y_box[master_idx].astype(np.int64)
    raw_mode_master = raw_mode_box[master_idx]
    traj_id = traj_box[master_idx].astype(np.int64)
    user_id = user_box[master_idx].astype(np.int64)
    ds_m = ds_box[master_idx].astype(np.float64)
    dt_s = dt_box[master_idx].astype(np.float64)

    # Z-score standardization
    scaler_mean = np.mean(X_raw, axis=0)
    scaler_std = np.std(X_raw, axis=0)
    scaler_std = np.where(scaler_std > 1e-12, scaler_std, 1.0)
    X_std = (X_raw - scaler_mean) / scaler_std

    np.savez(
        out_npz,
        X_raw=X_raw,
        X_std=X_std,
        y_4class=y_4class,
        traj_id=traj_id,
        user_id=user_id,
        ds_m=ds_m,
        dt_s=dt_s,
        feature_names=np.array(FEATURE_NAMES),
        class_names=np.array(CLASS_NAMES),
        scaler_mean=scaler_mean,
        scaler_std=scaler_std,
        natural_class_props=natural_class_props,
    )

    # Master pool audit & per-class descriptive stats
    master_counts = {CLASS_NAMES[c]: int(np.sum(y_4class == c)) for c in range(4)}
    master_trajs = {CLASS_NAMES[c]: int(len(np.unique(traj_id[y_4class == c]))) for c in range(4)}
    master_users = {CLASS_NAMES[c]: int(len(np.unique(user_id[y_4class == c]))) for c in range(4)}

    feature_stats: dict[str, dict[str, dict[str, float]]] = {}
    for c in range(4):
        cname = CLASS_NAMES[c]
        Xc = X_raw[y_4class == c]
        feature_stats[cname] = {}
        for f_idx, fname in enumerate(FEATURE_NAMES):
            col = Xc[:, f_idx]
            q25, q50, q75 = np.percentile(col, [25.0, 50.0, 75.0])
            feature_stats[cname][fname] = {
                "mean": float(np.mean(col)),
                "std": float(np.std(col)),
                "median": float(q50),
                "iqr": float(q75 - q25),
            }

    audit["master_pool"] = {
        "n_master": int(len(y_4class)),
        "n_features": int(X_raw.shape[1]),
        "class_counts": master_counts,
        "class_trajectories": master_trajs,
        "class_users": master_users,
        "car_vs_taxi_in_master": {
            "car": int(np.sum(raw_mode_master == 3)),
            "taxi": int(np.sum(raw_mode_master == 4)),
        },
        "scaler_mean": [float(v) for v in scaler_mean],
        "scaler_std": [float(v) for v in scaler_std],
        "feature_stats_by_class": feature_stats,
    }
    audit["elapsed_sec"] = float(time.perf_counter() - t_start)

    audit_path = metrics_dir / "appendix_geolife_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(
            audit,
            f,
            indent=2,
            default=lambda o: int(o) if isinstance(o, np.integer)
            else float(o) if isinstance(o, np.floating)
            else str(o),
        )

    print(f"  Master pool saved to {out_npz} (n_master={len(y_4class):,})")
    print(f"  Master counts: {master_counts}")
    print(f"  Master trajs:  {master_trajs}")
    print(f"  Audit saved to {audit_path}")

    # -------------------------------------------------------------------------
    # [4/4] Figure: appendix0_geolife_eda_map.{png,pdf} (1x2)
    # -------------------------------------------------------------------------
    print("\n[4/4] Generating appendix0_geolife_eda_map.{png,pdf}...")
    fig, (ax_map, ax_box) = plt.subplots(1, 2, figsize=(15.5, 6.2))
    palette = {0: "#1f77b4", 1: "#2ca02c", 2: "#ff7f0e", 3: "#d62728"}
    labels_pretty = {0: "Walk", 1: "Bike", 2: "Bus", 3: "Car / Taxi"}

    for c in range(4):
        m = (y_4class == c)
        ax_map.scatter(
            X_raw[m, 0] / 1000.0,
            X_raw[m, 1] / 1000.0,
            s=8,
            alpha=0.55,
            color=palette[c],
            label=f"{labels_pretty[c]} ($n={np.sum(m)}$)",
            edgecolors="none",
        )
    ax_map.set_xlabel("East-West Coordinate $x_m$ [km] (Beijing Local WGS84)", fontsize=10.5)
    ax_map.set_ylabel("North-South Coordinate $y_m$ [km] (Beijing Local WGS84)", fontsize=10.5)
    ax_map.set_title(
        f"Geolife Master Pool ($n={len(y_4class)}$): Beijing 5th-Ring Spatial Map",
        fontsize=11.5, fontweight="bold",
    )
    ax_map.legend(loc="upper right", fontsize=9.0, markerscale=2.2)
    ax_map.set_aspect("equal")
    ax_map.grid(True, alpha=0.28)

    # Right panel: side-by-side boxplots of speed v (left axis) and altitude z (right axis)
    pos_v = np.array([1.0, 2.2, 3.4, 4.6]) - 0.18
    pos_z = np.array([1.0, 2.2, 3.4, 4.6]) + 0.18
    v_data = [X_raw[y_4class == c, 2] for c in range(4)]
    z_data = [X_raw[y_4class == c, 5] for c in range(4)]

    bp_v = ax_box.boxplot(
        v_data, positions=pos_v, widths=0.30, patch_artist=True,
        showfliers=False, medianprops=dict(color="black", linewidth=1.6),
    )
    for patch, c in zip(bp_v["boxes"], range(4)):
        patch.set_facecolor(palette[c])
        patch.set_alpha(0.75)

    ax_box.set_ylabel("Instantaneous Speed $v$ [m/s]", color="darkblue", fontsize=10.5)
    ax_box.tick_params(axis="y", labelcolor="darkblue")

    ax_box_z = ax_box.twinx()
    bp_z = ax_box_z.boxplot(
        z_data, positions=pos_z, widths=0.30, patch_artist=True,
        showfliers=False, medianprops=dict(color="black", linewidth=1.6),
    )
    for patch in bp_z["boxes"]:
        patch.set_facecolor("lightgray")
        patch.set_edgecolor("dimgray")
        patch.set_hatch("//")
        patch.set_alpha(0.70)
    ax_box_z.set_ylabel("Raw GPS Altitude $z$ [m]", color="dimgray", fontsize=10.5)
    ax_box_z.tick_params(axis="y", labelcolor="dimgray")

    ax_box.set_xticks([1.0, 2.2, 3.4, 4.6])
    ax_box.set_xticklabels(["Walk", "Bike", "Bus", "Car/Taxi"], fontsize=10)
    ax_box.set_title("Speed $v$ (colored) vs Raw Altitude $z$ (hatched gray)", fontsize=11.5, fontweight="bold")
    ax_box.grid(True, axis="y", alpha=0.28)

    plt.tight_layout()
    fig.savefig(figures_dir / "appendix0_geolife_eda_map.png", dpi=300, bbox_inches="tight")
    fig.savefig(figures_dir / "appendix0_geolife_eda_map.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"  Saved {figures_dir / 'appendix0_geolife_eda_map.png'} and .pdf")
    print(f"\n[OK] Appendix 0 completed in {time.perf_counter() - t_start:.2f}s.")
    return out_npz


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Appendix 0: Prepare Geolife GPS Trajectories dataset.")
    parser.add_argument("--raw-dir", type=str, default=None, help="Path to raw Geolife Data directory.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for subsampling.")
    args = parser.parse_args()
    run_appendix0_geolife_prep(raw_dir=args.raw_dir, seed=args.seed)
