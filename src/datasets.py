"""
Centralized dataset generation, loading, and splitting utilities.

Datasets:
1. Two Spirals
2. Two Moons
3. Concentric Circles
4. MNIST Binary ("1" vs "2")
5. MNIST Multiclass (digits 0..9, balanced & imbalanced)
6. Geolife GPS Trajectories (Binary & 4-Class Transportation Modes)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.datasets import fetch_openml, make_circles, make_moons


def make_two_spirals(
    n_samples: int = 400,
    noise: float = 0.35,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate two intertwined spirals dataset.

    Parameters
    ----------
    n_samples : int, default=400
        Total number of samples (split equally between the two spirals).
    noise : float, default=0.35
        Standard deviation of Gaussian noise added to coordinates.
    seed : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    X : np.ndarray of shape (n_samples, 2), dtype=float64
    y : np.ndarray of shape (n_samples,), dtype=int
    """
    rng = np.random.default_rng(seed)
    n = n_samples // 2
    theta = np.sqrt(rng.uniform(0, 1, n)) * 3 * np.pi
    r_a = 2 * theta + np.pi
    data_a = np.column_stack([np.cos(theta) * r_a, np.sin(theta) * r_a]) + rng.normal(0, noise, (n, 2))
    data_b = np.column_stack([-np.cos(theta) * r_a, -np.sin(theta) * r_a]) + rng.normal(0, noise, (n, 2))
    X = np.vstack([data_a, data_b]).astype(np.float64)
    y = np.hstack([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    return X, y


def make_two_moons(
    n_samples: int = 400,
    noise: float = 0.08,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate two interleaving half circles (Moons)."""
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    return X.astype(np.float64), y.astype(int)


def make_concentric_circles(
    n_samples: int = 400,
    factor: float = 0.45,
    noise: float = 0.06,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate two concentric circles dataset."""
    X, y = make_circles(n_samples=n_samples, factor=factor, noise=noise, random_state=seed)
    return X.astype(np.float64), y.astype(int)


# Global cache for raw MNIST to avoid re-downloading across calls
_MNIST_RAW_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def _get_raw_mnist() -> tuple[np.ndarray, np.ndarray]:
    """Internal cached loader for full MNIST dataset."""
    global _MNIST_RAW_CACHE
    if _MNIST_RAW_CACHE is not None:
        return _MNIST_RAW_CACHE

    try:
        X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False, parser="liac-arff")
    except Exception:
        # Fallback without explicit parser if parser is unsupported
        X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)

    y = y.astype(int)
    X = X.astype(np.float64) / 255.0
    _MNIST_RAW_CACHE = (X, y)
    return _MNIST_RAW_CACHE


def load_mnist_binary(
    digits: tuple[int, int] = (1, 2),
    n_samples: int = 2200,
    seed: int = 42,
    downsample_16x16: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load binary MNIST subset filtered to two specified digits.

    Parameters
    ----------
    digits : tuple[int, int], default=(1, 2)
        The two digits to extract. The first digit is remapped to 0, second to 1.
    n_samples : int, default=2200
        Total balanced samples to draw (n_samples // 2 per digit).
    seed : int, default=42
        Random seed for stratified selection.
    downsample_16x16 : bool, default=False
        If True, downsamples 28x28 images to 16x16 via bilinear interpolation.

    Returns
    -------
    X : np.ndarray of shape (n_samples, 784 or 256), dtype=float64 in [0, 1]
    y : np.ndarray of shape (n_samples,), dtype=int in {0, 1}
    """
    X_full, y_full = _get_raw_mnist()
    d0, d1 = digits

    idx0 = np.flatnonzero(y_full == d0)
    idx1 = np.flatnonzero(y_full == d1)

    n_per_class = n_samples // 2
    if len(idx0) < n_per_class or len(idx1) < n_per_class:
        raise ValueError(
            f"Requested {n_per_class} per class, but available: {len(idx0)} for {d0}, {len(idx1)} for {d1}"
        )

    rng = np.random.default_rng(seed)
    chosen0 = rng.choice(idx0, size=n_per_class, replace=False)
    chosen1 = rng.choice(idx1, size=n_per_class, replace=False)

    X0, X1 = X_full[chosen0], X_full[chosen1]
    y0 = np.zeros(n_per_class, dtype=int)
    y1 = np.ones(n_per_class, dtype=int)

    X = np.vstack([X0, X1])
    y = np.concatenate([y0, y1])

    # Shuffle to interleave classes randomly but deterministically
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]

    if downsample_16x16:
        images = X.reshape(-1, 28, 28)
        from scipy.ndimage import zoom
        scale = 16.0 / 28.0
        downsampled = zoom(images, (1.0, scale, scale), order=1)
        X = downsampled.reshape(len(X), -1)

    return X.astype(np.float64), y.astype(int)


def load_mnist_multiclass(
    n_samples: int = 4000,
    class_counts: Sequence[int] | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load 10-class MNIST (digits 0..9) from the shared raw MNIST source.

    Parameters
    ----------
    n_samples : int, default=4000
        Total samples across all 10 classes (used when class_counts is None).
    class_counts : sequence of 10 ints or None
        Exact number of samples per digit 0..9. If None, balanced stratified
        sampling of n_samples // 10 images per digit.
    seed : int, default=42
        Random seed for deterministic sampling and permutation.

    Returns
    -------
    X : np.ndarray of shape (N, 784), dtype=float64 in [0.0, 1.0]
    y : np.ndarray of shape (N,), dtype=int in {0, ..., 9}
    """
    X_full, y_full = _get_raw_mnist()
    rng = np.random.default_rng(seed)

    if class_counts is None:
        per_class = n_samples // 10
        counts = [per_class] * 10
    else:
        counts = [int(c) for c in class_counts]
        if len(counts) != 10:
            raise ValueError(f"class_counts must have length 10, got {len(counts)}")

    indices = []
    for c in range(10):
        c_idx = np.flatnonzero(y_full == c)
        if counts[c] < 0 or counts[c] > len(c_idx):
            raise ValueError(
                f"Requested {counts[c]} samples for digit {c}, available {len(c_idx)}"
            )
        chosen = rng.choice(c_idx, size=counts[c], replace=False)
        indices.append(chosen)

    all_idx = np.concatenate(indices)
    perm = rng.permutation(len(all_idx))
    all_idx = all_idx[perm]

    return X_full[all_idx].astype(np.float64), y_full[all_idx].astype(int)


def compute_median_distance(
    X: np.ndarray,
    max_samples: int = 2000,
    seed: int = 42,
) -> float:
    """
    Compute median Euclidean distance d_med among distinct pairs (i < j).

    Subsamples up to max_samples rows for computational efficiency when n is large.
    """
    n = X.shape[0]
    if n > max_samples:
        rng = np.random.default_rng(seed)
        sub_idx = rng.choice(n, size=max_samples, replace=False)
        X_sub = X[sub_idx]
    else:
        X_sub = X

    dists = pdist(X_sub, metric="euclidean")
    # Exclude exact zeros (identical points) if any
    nonzero_dists = dists[dists > 1e-12]
    if len(nonzero_dists) == 0:
        return 1.0
    return float(np.median(nonzero_dists))


def sample_stratified_split(
    y: np.ndarray,
    l: int,
    u: int | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Select l balanced labeled indices (guaranteeing >= 1 sample per class)
    and u disjoint unlabeled indices.

    If u is None, all remaining points are included in U.
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    n_classes = len(classes)

    if l < n_classes:
        raise ValueError(f"l ({l}) must be >= number of classes ({n_classes})")

    # Allocate labeled counts per class as evenly as possible
    base_count = l // n_classes
    rem = l % n_classes

    l_indices_list = []
    available_u_pool = []

    for c_idx, c in enumerate(classes):
        c_all = np.flatnonzero(y == c)
        perm = rng.permutation(c_all)
        count_c = base_count + (1 if c_idx < rem else 0)
        l_indices_list.append(perm[:count_c])
        available_u_pool.append(perm[count_c:])

    L_idx = np.concatenate(l_indices_list)
    U_candidates = np.concatenate(available_u_pool)

    if u is None:
        U_idx = U_candidates
    else:
        if u > len(U_candidates):
            raise ValueError(f"Requested u={u}, but only {len(U_candidates)} remaining samples available.")
        u_perm = rng.permutation(U_candidates)
        U_idx = u_perm[:u]

    # Deterministic sort for index stability
    return np.sort(L_idx), np.sort(U_idx)


def sample_multiclass_split(
    y: np.ndarray,
    l: int,
    mode: Literal["balanced", "proportional"] = "proportional",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Select l labeled indices and u = n - l unlabeled indices for multiclass SSL.

    Always guarantees at least 1 labeled seed per class in L (matching the paper's
    protocol of discarding splits with empty classes in L without rejection loops).
    For the remaining l - C labeled nodes:
    - mode == "balanced": distributes evenly across all C classes.
    - mode == "proportional": samples uniformly without replacement from the
      remaining dataset so class frequencies in L reflect true dataset priors.
    """
    classes = np.unique(y)
    n_classes = len(classes)
    n_total = len(y)

    if l < n_classes:
        raise ValueError(f"l ({l}) must be >= number of classes ({n_classes}).")
    if l >= n_total:
        raise ValueError(f"l ({l}) must be < total dataset size ({n_total}).")

    if mode == "balanced":
        return sample_stratified_split(y, l=l, u=None, seed=seed)

    if mode != "proportional":
        raise ValueError(f"Unknown mode='{mode}'. Choose 'balanced' or 'proportional'.")

    rng = np.random.default_rng(seed)

    # Guarantee 1 seed per class
    seed_l = np.array(
        [rng.choice(np.flatnonzero(y == c), size=1, replace=False)[0] for c in classes],
        dtype=int,
    )

    n_extra = l - n_classes
    if n_extra > 0:
        all_idx = np.arange(n_total, dtype=int)
        rem_mask = np.ones(n_total, dtype=bool)
        rem_mask[seed_l] = False
        rem_pool = all_idx[rem_mask]
        extra_l = rng.choice(rem_pool, size=n_extra, replace=False)
        L_idx = np.sort(np.concatenate([seed_l, extra_l]))
    else:
        L_idx = np.sort(seed_l)

    u_mask = np.ones(n_total, dtype=bool)
    u_mask[L_idx] = False
    U_idx = np.flatnonzero(u_mask)

    return L_idx, U_idx


def generate_nested_splits(
    y: np.ndarray,
    l_grid: list[int],
    u_grid: list[int],
    n_trials: int = 10,
    seed: int = 42,
) -> list[dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]]:
    """
    Generate nested stratified splits for each trial.

    For every trial t = 0, ..., n_trials - 1, constructs a partitioned ordering of
    samples such that for any (l1, u1) and (l2, u2) with l1 < l2 and u1 < u2:
        L_{l1} subset L_{l2}
        U_{u1} subset U_{u2}
        L_max cap U_max = emptyset

    Returns
    -------
    trials_splits : list of dict
        Length n_trials. Each dict maps (l, u) -> (L_idx, U_idx).
    """
    l_max = max(l_grid)
    u_max = max(u_grid)
    n_total = len(y)
    if l_max + u_max > n_total:
        raise ValueError(f"l_max ({l_max}) + u_max ({u_max}) = {l_max + u_max} exceeds n_total ({n_total})")

    classes = np.unique(y)
    n_classes = len(classes)
    rng_master = np.random.default_rng(seed)

    trials_splits: list[dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]] = []

    for trial in range(n_trials):
        trial_seed = int(rng_master.integers(0, 10_000_000))
        rng = np.random.default_rng(trial_seed)

        l_seq_per_class: list[np.ndarray] = []
        u_seq_per_class: list[np.ndarray] = []

        l_req_per_class = int(np.ceil(l_max / n_classes))
        u_req_per_class = int(np.ceil(u_max / n_classes))

        for c in classes:
            c_indices = rng.permutation(np.flatnonzero(y == c))
            l_seq_per_class.append(c_indices[:l_req_per_class])
            u_seq_per_class.append(c_indices[l_req_per_class : l_req_per_class + u_req_per_class])

        l_interleaved: list[int] = []
        for step in range(l_req_per_class):
            for c_idx in range(n_classes):
                if step < len(l_seq_per_class[c_idx]):
                    l_interleaved.append(l_seq_per_class[c_idx][step])

        u_interleaved: list[int] = []
        for step in range(u_req_per_class):
            for c_idx in range(n_classes):
                if step < len(u_seq_per_class[c_idx]):
                    u_interleaved.append(u_seq_per_class[c_idx][step])

        l_master_arr = np.array(l_interleaved)
        u_master_arr = np.array(u_interleaved)

        split_dict: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        for l in l_grid:
            for u in u_grid:
                L_sub = np.sort(l_master_arr[:l])
                U_sub = np.sort(u_master_arr[:u])
                split_dict[(l, u)] = (L_sub, U_sub)

        trials_splits.append(split_dict)

    return trials_splits


def load_dataset(
    name: str,
    n_samples: int | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Central dispatcher returning (X, y, d_med) for any of the 4 benchmark datasets.

    Parameters
    ----------
    name : {'spirals', 'moons', 'circles', 'mnist'}
    n_samples : int or None
        Samples to generate/load.
    seed : int, default=42

    Returns
    -------
    X : np.ndarray
    y : np.ndarray
    d_med : float
    """
    name_clean = name.lower().strip()
    if name_clean in ("spirals", "two_spirals", "two spirals"):
        n = n_samples if n_samples is not None else 400
        X, y = make_two_spirals(n_samples=n, noise=0.35, seed=seed)
    elif name_clean in ("moons", "two_moons", "two moons"):
        n = n_samples if n_samples is not None else 400
        X, y = make_two_moons(n_samples=n, noise=0.08, seed=seed)
    elif name_clean in ("circles", "concentric_circles", "concentric circles"):
        n = n_samples if n_samples is not None else 400
        X, y = make_concentric_circles(n_samples=n, factor=0.45, noise=0.06, seed=seed)
    elif name_clean in ("mnist", "mnist_bin", "mnist binary"):
        n = n_samples if n_samples is not None else 2200
        X, y = load_mnist_binary(digits=(1, 2), n_samples=n, seed=seed)
    else:
        raise ValueError(f"Unknown dataset name: '{name}'. Choose from 'spirals', 'moons', 'circles', 'mnist'.")

    d_med = compute_median_distance(X, seed=seed)
    return X, y, d_med


def _sample_class_preserving_trajectories(
    idx_pool: np.ndarray,
    traj_pool: np.ndarray,
    target_count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Sample `target_count` indices from `idx_pool` while keeping trajectories
    as intact as possible (selecting whole trajectories in shuffled order).
    """
    if target_count <= 0:
        return np.empty(0, dtype=np.int64)
    if target_count > len(idx_pool):
        raise ValueError(f"Requested {target_count} samples, but only {len(idx_pool)} available.")
    if target_count == len(idx_pool):
        return idx_pool.copy()

    order = np.argsort(traj_pool, kind="mergesort")
    sorted_trajs = traj_pool[order]
    _, starts, counts = np.unique(sorted_trajs, return_index=True, return_counts=True)
    traj_groups = [np.sort(idx_pool[order[s : s + c]]) for s, c in zip(starts, counts)]

    perm_g = rng.permutation(len(traj_groups))
    chosen: list[np.ndarray] = []
    collected = 0
    for g_pos in perm_g:
        grp = traj_groups[int(g_pos)]
        rem = target_count - collected
        if rem <= 0:
            break
        if len(grp) <= rem:
            chosen.append(grp)
            collected += len(grp)
        else:
            sel = np.linspace(0, len(grp) - 1, rem, dtype=int)
            chosen.append(grp[sel])
            collected += rem
            break

    return np.concatenate(chosen).astype(np.int64)


def load_geolife(
    task: Literal["binary", "multiclass"] = "binary",
    scenario: Literal["balanced", "natural_imbalanced"] = "balanced",
    n_samples: int | None = None,
    standardize: bool = True,
    seed: int = 42,
    path: str | Path = "data/geolife_processed.npz",
) -> dict:
    """
    Load prepared Geolife GPS Trajectories dataset (Appendix Case Study).

    Parameters
    ----------
    task : {'binary', 'multiclass'}, default='binary'
        - 'binary' ('Geolife_bin'): class 0 = walk, class 1 = car/bus (stratified bus+car).
        - 'multiclass' ('Geolife_4'): 4 classes {0: walk, 1: bike, 2: bus, 3: car}.
    scenario : {'balanced', 'natural_imbalanced'}, default='balanced'
        Used when task == 'multiclass'.
    n_samples : int or None
        Default 2200 for binary, 4000 for multiclass.
    standardize : bool, default=True
        If True, 'X' in returned dict is z-score standardized X_std; else X_raw.
    seed : int, default=42
        Deterministic sampling and permutation seed.
    path : str or Path, default='data/geolife_processed.npz'
        Path to NPZ generated by experiments/appendix0_geolife_prep.py.
    """
    npz_path = Path(path)
    if not npz_path.is_absolute():
        proj_root = Path(__file__).resolve().parent.parent
        if (proj_root / npz_path).exists():
            npz_path = proj_root / npz_path
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Prepared Geolife file not found at '{npz_path}'. "
            "Run 'python experiments/appendix0_geolife_prep.py' first."
        )

    data = np.load(npz_path, allow_pickle=False)
    X_raw_all = data["X_raw"].astype(np.float64)
    y4_all = data["y_4class"].astype(np.int64)
    traj_all = data["traj_id"].astype(np.int64)
    user_all = data["user_id"].astype(np.int64)
    ds_all = data["ds_m"].astype(np.float64)
    dt_all = data["dt_s"].astype(np.float64) if "dt_s" in data else np.ones(len(y4_all), dtype=np.float64)
    feature_names = [str(f) for f in data["feature_names"]]
    nat_props = data["natural_class_props"].astype(np.float64)

    rng = np.random.default_rng(seed)
    task_clean = task.lower().strip()

    if task_clean == "binary":
        n_target = 2200 if n_samples is None else int(n_samples)
        n0 = n_target // 2
        n1 = n_target - n0
        n1_bus = n1 // 2
        n1_car = n1 - n1_bus

        idx_walk = np.flatnonzero(y4_all == 0)
        idx_bus = np.flatnonzero(y4_all == 2)
        idx_car = np.flatnonzero(y4_all == 3)

        sel_walk = _sample_class_preserving_trajectories(idx_walk, traj_all[idx_walk], n0, rng)
        sel_bus = _sample_class_preserving_trajectories(idx_bus, traj_all[idx_bus], n1_bus, rng)
        sel_car = _sample_class_preserving_trajectories(idx_car, traj_all[idx_car], n1_car, rng)

        sel_idx = np.concatenate([sel_walk, sel_bus, sel_car])
        y_sel = (y4_all[sel_idx] != 0).astype(np.int64)
        class_names = ["walk", "car_bus"]
    elif task_clean == "multiclass":
        n_target = 4000 if n_samples is None else int(n_samples)
        scen_clean = scenario.lower().strip()
        avail_counts = np.array([int(np.sum(y4_all == c)) for c in range(4)], dtype=int)

        if scen_clean == "balanced":
            base = n_target // 4
            rem = n_target % 4
            counts = np.array([base + (1 if c < rem else 0) for c in range(4)], dtype=int)
        elif scen_clean == "natural_imbalanced":
            props = nat_props / np.sum(nat_props)
            raw_c = props * n_target
            counts = np.floor(raw_c).astype(int)
            counts = np.maximum(counts, 50)
            # Adjust sum to exact n_target without exceeding available pool
            while int(np.sum(counts)) < n_target:
                gaps = (props * n_target) - counts
                gaps[counts >= avail_counts] = -np.inf
                c_add = int(np.argmax(gaps))
                counts[c_add] += 1
            while int(np.sum(counts)) > n_target:
                excess = counts - (props * n_target)
                excess[counts <= 50] = -np.inf
                c_sub = int(np.argmax(excess))
                counts[c_sub] -= 1
        else:
            raise ValueError(f"Unknown scenario '{scenario}'. Choose 'balanced' or 'natural_imbalanced'.")

        sel_parts = []
        for c in range(4):
            idx_c = np.flatnonzero(y4_all == c)
            sel_c = _sample_class_preserving_trajectories(idx_c, traj_all[idx_c], int(counts[c]), rng)
            sel_parts.append(sel_c)
        sel_idx = np.concatenate(sel_parts)
        y_sel = y4_all[sel_idx].astype(np.int64)
        class_names = ["walk", "bike", "bus", "car"]
    else:
        raise ValueError(f"Unknown task '{task}'. Choose 'binary' or 'multiclass'.")

    perm = rng.permutation(len(sel_idx))
    sel_idx = sel_idx[perm]
    y_out = y_sel[perm]

    X_raw_out = X_raw_all[sel_idx].astype(np.float64)
    scaler_mean = np.mean(X_raw_out, axis=0)
    scaler_std = np.std(X_raw_out, axis=0)
    scaler_std = np.where(scaler_std > 1e-12, scaler_std, 1.0)
    X_std_out = (X_raw_out - scaler_mean) / scaler_std

    return {
        "X": X_std_out if standardize else X_raw_out,
        "X_raw": X_raw_out,
        "X_std": X_std_out,
        "y": y_out,
        "traj_id": traj_all[sel_idx].astype(np.int64),
        "user_id": user_all[sel_idx].astype(np.int64),
        "ds_m": ds_all[sel_idx].astype(np.float64),
        "dt_s": dt_all[sel_idx].astype(np.float64),
        "feature_names": feature_names,
        "class_names": class_names,
        "scaler_mean": scaler_mean,
        "scaler_std": scaler_std,
        "natural_class_props": nat_props,
    }


def sample_trajectory_split(
    y: np.ndarray,
    traj_id: np.ndarray,
    n_trajs_per_class: int = 2,
    max_points_per_traj: int | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample a trajectory-disjoint semi-supervised split (L, U).

    Selects `n_trajs_per_class` complete trajectories (each having >= 5 points)
    per class to form the labeled set L, and assigns ALL points of all remaining
    trajectories to the unlabeled set U.
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    l_parts: list[np.ndarray] = []
    chosen_tids: set[int] = set()

    for c in classes:
        c_mask = (y == c)
        c_idx = np.flatnonzero(c_mask)
        c_trajs = traj_id[c_idx]
        u_tids, counts = np.unique(c_trajs, return_counts=True)
        eligible_tids = [int(tid) for tid, cnt in zip(u_tids, counts) if cnt >= 5]
        if len(eligible_tids) < n_trajs_per_class:
            raise ValueError(
                f"Class {c} only has {len(eligible_tids)} trajectories with >= 5 points "
                f"(requested {n_trajs_per_class})."
            )
        chosen = rng.choice(eligible_tids, size=n_trajs_per_class, replace=False)
        for tid in chosen:
            tid_int = int(tid)
            chosen_tids.add(tid_int)
            pts = np.flatnonzero((traj_id == tid_int) & c_mask)
            if max_points_per_traj is not None and len(pts) > max_points_per_traj:
                sel = np.linspace(0, len(pts) - 1, max_points_per_traj, dtype=int)
                pts = pts[sel]
            l_parts.append(pts)

    L_idx = np.sort(np.concatenate(l_parts)).astype(np.int64)
    # U gets ALL points from all trajectories NOT in chosen_tids
    is_chosen_traj = np.isin(traj_id, list(chosen_tids))
    U_idx = np.flatnonzero(~is_chosen_traj).astype(np.int64)

    assert len(set(traj_id[L_idx].tolist()) & set(traj_id[U_idx].tolist())) == 0, (
        "Trajectory leakage detected between L and U!"
    )
    return L_idx, U_idx
