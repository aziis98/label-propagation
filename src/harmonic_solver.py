"""
Harmonic Energy Minimization for Semi-Supervised Learning.

Reference:
    Xiaojin Zhu, Zoubin Ghahramani, and John Lafferty (2003).
    "Semi-Supervised Learning Using Gaussian Fields and Harmonic Functions."
    Proceedings of the 20th International Conference on Machine Learning (ICML 2003).
"""

from __future__ import annotations

import time
from typing import Any, Literal
import numpy as np
import scipy.linalg
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.neighbors import NearestNeighbors


_UNSET = object()


class HarmonicSolver:
    """
    Harmonic function solver for graph-based semi-supervised learning.

    Finds a harmonic function F on the graph minimizing the Dirichlet energy:
        E(F) = (1/2) * sum_{i,j} w_ij ||F(i) - F(j)||_2^2 = Tr(F^T Delta F)
    subject to the boundary condition:
        F(x_i, :) = one_hot(y_i) for all labeled points x_i in L.
    """

    def __init__(
        self,
        sigma: float | np.ndarray = 1.0,
        k_neighbors: int | None = None,
        knn_symmetrization: Literal["average", "union"] = "average",
        epsilon_reg: float = 1e-10,
    ) -> None:
        if knn_symmetrization not in ("average", "union"):
            raise ValueError(
                f"Invalid knn_symmetrization='{knn_symmetrization}'. Choose 'average' or 'union'."
            )
        if k_neighbors is not None and k_neighbors < 1:
            raise ValueError(f"k_neighbors must be >= 1 or None, got {k_neighbors}.")

        self.sigma = sigma
        self.k_neighbors = k_neighbors
        self.knn_symmetrization = knn_symmetrization
        self.epsilon_reg = epsilon_reg

        # Learned / diagnostic attributes
        self.classes_: np.ndarray | None = None
        self.W_: np.ndarray | None = None
        self.L_idx_: np.ndarray | None = None
        self.U_idx_: np.ndarray | None = None
        self.F_: np.ndarray | None = None
        self.F_U_: np.ndarray | None = None
        self.F_L_: np.ndarray | None = None
        self.cond_number_: float | None = None
        self.n_components_: int | None = None
        self.n_seedless_components_: int | None = None
        self.n_isolated_unlabeled_: int | None = None
        self.connectivity_info_: dict[str, Any] | None = None
        self.is_singular_: bool = False

    def build_weight_matrix(
        self,
        X: np.ndarray,
        sigma: float | np.ndarray | None = None,
        k_neighbors: int | None | object = _UNSET,
        knn_symmetrization: Literal["average", "union"] | None = None,
    ) -> np.ndarray:
        """
        Construct symmetric non-negative graph affinity matrix W (w_ii = 0).

        Supports:
        - Dense RBF graph (k_neighbors=None), isotropic or anisotropic sigma:
            w_ij = exp(- sum_{d=1}^m (x_id - x_jd)^2 / sigma_d^2)
        - Sparse symmetrized k-NN graph (k_neighbors=k >= 1):
            Computes k nearest neighbors per node (excluding self) by Euclidean
            distance, assigns Gaussian weights w_ij on edges in the neighborhood,
            and symmetrizes via:
            - 'average': W = 0.5 * (W_dir + W_dir^T)
            - 'union':   W_ij = W_ji = w_ij if i in N_k(j) or j in N_k(i)
        """
        n, m = X.shape
        sig = self.sigma if sigma is None else sigma
        k_eff = self.k_neighbors if k_neighbors is _UNSET else k_neighbors
        sym_mode = self.knn_symmetrization if knn_symmetrization is None else knn_symmetrization

        if sym_mode not in ("average", "union"):
            raise ValueError(f"Invalid knn_symmetrization='{sym_mode}'. Choose 'average' or 'union'.")

        if np.isscalar(sig):
            sig_vec = np.full(m, float(sig), dtype=np.float64)
        else:
            sig_vec = np.asarray(sig, dtype=np.float64)
            if sig_vec.ndim == 0:
                sig_vec = np.full(m, float(sig_vec), dtype=np.float64)
            elif sig_vec.ndim == 1 and len(sig_vec) == 1:
                sig_vec = np.full(m, sig_vec[0], dtype=np.float64)
            elif sig_vec.ndim == 1 and len(sig_vec) == m:
                pass
            else:
                raise ValueError(
                    f"sigma shape {sig_vec.shape} does not match scalar or 1D feature dimension {m}"
                )

        if np.any(sig_vec <= 0):
            raise ValueError("All components of sigma must be strictly positive.")

        X_scaled = X / sig_vec

        if k_eff is None:
            x_sq = np.sum(X_scaled ** 2, axis=1)
            sq_dists = x_sq[:, None] + x_sq[None, :]
            sq_dists -= 2.0 * (X_scaled @ X_scaled.T)
            np.maximum(sq_dists, 0.0, out=sq_dists)
            sq_dists *= -1.0
            np.exp(sq_dists, out=sq_dists)
            W = sq_dists
            np.fill_diagonal(W, 0.0)
            W += W.T
            W *= 0.5
            return W

        k_int = int(k_eff)
        if k_int < 1:
            raise ValueError(f"k_neighbors must be >= 1, got {k_int}")
        k_actual = min(k_int, n - 1)
        if k_actual == 0:
            return np.zeros((n, n), dtype=np.float64)

        # Query k + 1 neighbors and explicitly exclude self (handles duplicate points safely)
        n_query = min(k_actual + 1, n)
        nn = NearestNeighbors(n_neighbors=n_query, metric="euclidean")
        nn.fit(X_scaled)
        distances, indices = nn.kneighbors(X_scaled)

        W_dir = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            nbr_mask = indices[i] != i
            nbr_idx = indices[i][nbr_mask][:k_actual]
            nbr_dists = distances[i][nbr_mask][:k_actual]
            W_dir[i, nbr_idx] = np.exp(-(nbr_dists ** 2))

        if sym_mode == "average":
            W = 0.5 * (W_dir + W_dir.T)
        else:  # "union"
            # For symmetric Gaussian weights, max(W_dir, W_dir.T) preserves exact w_ij on union edges
            W = np.maximum(W_dir, W_dir.T)

        np.fill_diagonal(W, 0.0)
        W = 0.5 * (W + W.T)
        return W

    build_graph = build_weight_matrix

    def analyze_connectivity(
        self,
        W: np.ndarray,
        L_idx: np.ndarray,
        U_idx: np.ndarray,
    ) -> dict[str, Any]:
        """
        Analyze connected components of G = (V, W > 0) with respect to seed set L.

        Returns
        -------
        dict with keys:
            - n_components: total number of connected components in G
            - n_seedless_components: number of components containing U nodes and 0 seeds in L
            - n_isolated_unlabeled: number of U nodes in seedless components
            - isolated_unlabeled_mask: boolean array of length len(U_idx)
            - is_connected: True iff n_components == 1
        """
        n = W.shape[0]
        u = len(U_idx)

        # Zero-allocation O(n^2) fast path for strictly positive complete graphs
        if n > 1 and np.count_nonzero(np.diag(W)) == 0 and np.count_nonzero(W) == n * (n - 1):
            has_seeds = len(L_idx) > 0
            return {
                "n_components": 1,
                "n_seedless_components": 0 if has_seeds else (1 if u > 0 else 0),
                "n_isolated_unlabeled": 0 if has_seeds else u,
                "isolated_unlabeled_mask": np.zeros(u, dtype=bool) if has_seeds else np.ones(u, dtype=bool),
                "is_connected": True,
            }

        n_comp, comp_labels = connected_components(W > 0, directed=False)

        if u == 0:
            return {
                "n_components": int(n_comp),
                "n_seedless_components": 0,
                "n_isolated_unlabeled": 0,
                "isolated_unlabeled_mask": np.zeros(0, dtype=bool),
                "is_connected": bool(n_comp == 1),
            }

        seed_comps = np.unique(comp_labels[L_idx]) if len(L_idx) > 0 else np.empty(0, dtype=comp_labels.dtype)
        u_comps = comp_labels[U_idx]
        isolated_mask = ~np.isin(u_comps, seed_comps)
        n_isolated = int(np.sum(isolated_mask))
        seedless_u_comps = np.unique(u_comps[isolated_mask]) if n_isolated > 0 else np.empty(0, dtype=comp_labels.dtype)

        return {
            "n_components": int(n_comp),
            "n_seedless_components": int(len(seedless_u_comps)),
            "n_isolated_unlabeled": n_isolated,
            "isolated_unlabeled_mask": isolated_mask,
            "is_connected": bool(n_comp == 1),
        }

    def solve_harmonic(
        self,
        W: np.ndarray,
        L_idx: np.ndarray,
        U_idx: np.ndarray,
        F_L: np.ndarray,
        compute_cond: bool = False,
    ) -> np.ndarray:
        """
        Solve the harmonic system Delta_UU @ F_U = W_UL @ F_L on unlabeled points U.

        Follows the standard Zhu, Ghahramani, Lafferty (2003) assumption that
        every connected component contains at least one labeled node in L so
        Delta_UU is strictly positive definite, solving directly via a single
        Cholesky factorization. Raises scipy.linalg.LinAlgError if Delta_UU is
        not positive definite (e.g. disconnected/seedless components).
        """
        u = len(U_idx)
        n_classes = F_L.shape[1]
        if u == 0:
            self.is_singular_ = False
            self.cond_number_ = None
            return np.empty((0, n_classes), dtype=np.float64)

        if len(L_idx) == 0:
            raise ValueError("L_idx must contain at least one labeled seed node.")

        d = np.sum(W, axis=1)
        Delta_UU = -W[np.ix_(U_idx, U_idx)]
        Delta_UU.flat[:: u + 1] += d[U_idx]
        W_UL = W[np.ix_(U_idx, L_idx)]
        RHS = W_UL @ F_L

        if compute_cond:
            try:
                self.cond_number_ = float(np.linalg.cond(Delta_UU))
            except Exception:
                self.cond_number_ = np.nan
        else:
            self.cond_number_ = None

        try:
            c, lower = scipy.linalg.cho_factor(Delta_UU, lower=True, check_finite=False)
            F_U = scipy.linalg.cho_solve((c, lower), RHS, check_finite=False)
            self.is_singular_ = False
        except (scipy.linalg.LinAlgError, ValueError) as exc:
            self.is_singular_ = True
            raise scipy.linalg.LinAlgError(
                "Delta_UU is not positive definite (disconnected/seedless components "
                "or isolated zero-degree nodes violate the ZGL connectivity assumption)."
            ) from exc

        F_U = np.clip(F_U, 0.0, 1.0)
        return F_U

    # =========================================================================
    # PROBABILITY VERIFICATION AND DECISION RULES (THRESH vs CMN)
    # =========================================================================

    @staticmethod
    def verify_harmonic_probabilities(F_U: np.ndarray) -> dict[str, Any]:
        """
        Verify harmonic probability conservation per row (Sec. 2, Zhu et al. 2003):
            sum_{c=1}^C F_U(i, c) = 1  and  0 <= F_U(i, c) <= 1 for all i in U.
        """
        if len(F_U) == 0:
            return {
                "max_row_sum_error": 0.0,
                "min_entry": 0.0,
                "max_entry": 1.0,
                "is_valid": True,
            }
        max_row_sum_error = float(np.max(np.abs(F_U.sum(axis=1) - 1.0)))
        min_entry = float(np.min(F_U))
        max_entry = float(np.max(F_U))
        is_valid = (
            (max_row_sum_error < 1e-9)
            and (min_entry >= -1e-9)
            and (max_entry <= 1.0 + 1e-9)
        )
        return {
            "max_row_sum_error": max_row_sum_error,
            "min_entry": min_entry,
            "max_entry": max_entry,
            "is_valid": bool(is_valid),
        }

    def predict_thresh(self, F_U: np.ndarray, classes: np.ndarray | None = None) -> np.ndarray:
        """Standard threshold ('fifty-fifty' / argmax) decision rule: argmax_c F_U(i, c)."""
        cls = self.classes_ if classes is None else np.asarray(classes)
        if cls is None:
            cls = np.arange(F_U.shape[1])
        if len(F_U) == 0:
            return np.empty((0,), dtype=cls.dtype)
        best_col = np.argmax(F_U, axis=1)
        return cls[best_col]

    @staticmethod
    def estimate_priors(
        y_L: np.ndarray,
        n_classes: int,
        classes: np.ndarray | None = None,
    ) -> np.ndarray:
        """Estimate class priors q_c with Laplace smoothing: (l_c + 1) / (l + C)."""
        l_total = len(y_L)
        if classes is not None:
            cls = np.asarray(classes)
        elif np.issubdtype(y_L.dtype, np.integer):
            cls = np.arange(n_classes)
        else:
            cls = np.unique(y_L)

        priors = np.zeros(n_classes, dtype=np.float64)
        for c_idx, c_val in enumerate(cls):
            l_c = np.sum(y_L == c_val)
            priors[c_idx] = (l_c + 1.0) / (l_total + n_classes)
        return priors

    def predict_cmn(
        self,
        F_U: np.ndarray,
        y_L: np.ndarray,
        classes: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Class Mass Normalization (CMN) decision rule:
            argmax_c [ q_c * F_U(i, c) / sum_{j in U} F_U(j, c) ]
        with Laplace-smoothed priors q_c = (l_c + 1) / (l + C).
        """
        cls = self.classes_ if classes is None else np.asarray(classes)
        if cls is None:
            cls = np.unique(y_L)
        if len(F_U) == 0:
            return np.empty((0,), dtype=cls.dtype)

        n_classes = len(cls)
        priors = self.estimate_priors(y_L, n_classes, classes=cls)
        class_masses = np.sum(F_U, axis=0)
        safe_masses = np.maximum(class_masses, 1e-12)
        scaled_F_U = F_U * (priors / safe_masses)

        best_col = np.argmax(scaled_F_U, axis=1)
        return cls[best_col]

    @staticmethod
    def cmn_probabilities_binary(f_u: np.ndarray, q: float) -> np.ndarray:
        """
        Compute binary CMN calibrated probabilities (Eq. 15 of Zhu et al. 2003):
            S = sum_{j in U} f_u(j), A = q(u - S), B = (1 - q)S
            f_tilde_i = (A * f_u(i)) / (A * f_u(i) + B * (1 - f_u(i)))
        """
        f_u_arr = np.asarray(f_u, dtype=np.float64)
        u = len(f_u_arr)
        S = float(np.sum(f_u_arr))
        S_clamped = np.clip(S, 1e-10, u - 1e-10)
        A = q * (u - S_clamped)
        B = (1.0 - q) * S_clamped

        denom = A * f_u_arr + B * (1.0 - f_u_arr)
        denom_safe = np.where(np.abs(denom) > 1e-12, denom, 1e-12)
        f_tilde = (A * f_u_arr) / denom_safe
        return np.clip(f_tilde, 0.0, 1.0)

    @staticmethod
    def cmn_effective_threshold(f_u: np.ndarray, q: float) -> float:
        """
        Compute effective decision threshold tau_CMN for binary CMN:
            tau_CMN = ((1 - q) * f_bar) / (q * (1 - f_bar) + (1 - q) * f_bar)
        where f_bar = (1/u) * sum_{j in U} f_u(j).
        """
        f_bar = float(np.mean(f_u))
        f_bar = np.clip(f_bar, 1e-10, 1.0 - 1e-10)
        num = (1.0 - q) * f_bar
        den = q * (1.0 - f_bar) + (1.0 - q) * f_bar
        if np.abs(den) < 1e-12:
            return 0.5
        return float(num / den)

    # =========================================================================
    # PHASE 3: PAGERANK REGULARIZATION, ENTROPY & SIGMA GRADIENT OPTIMIZATION
    # =========================================================================

    def solve_pagerank_harmonic(
        self,
        W: np.ndarray,
        L_idx: np.ndarray,
        U_idx: np.ndarray,
        f_l: np.ndarray,
        eps: float = 0.01,
    ) -> tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Solve the PageRank-regularized binary harmonic system:
            P = D^{-1} W  (zero-degree rows replaced by 1/n to keep P row-stochastic)
            P_tilde = eps * U_mat + (1 - eps) * P,   U_mat_ij = 1/n
            (I - P_tilde_UU) f_u = P_tilde_UL f_l

        For eps == 0 and deg_min > 0, uses Cholesky on Delta_UU (with safe harmonic
        fallback if disconnected); for eps > 0 (or deg_min == 0), solves via LU
        factorization (scipy.linalg.lu_factor / lu_solve) and returns lu_piv so
        it can be reused by direct/adjoint gradient computations.

        Returns
        -------
        (f_u, lu_piv, W, d, P, deg_min)
        """
        if eps < 0.0 or eps >= 1.0:
            raise ValueError(f"eps must be in [0, 1), got {eps}.")

        n = W.shape[0]
        u = len(U_idx)
        f_l_in = np.asarray(f_l, dtype=np.float64)
        is_1d = f_l_in.ndim == 1
        f_l_arr = f_l_in if is_1d else f_l_in

        d = np.sum(W, axis=1)
        deg_min = float(np.min(d))

        P = np.empty((n, n), dtype=np.float64)
        zero_deg = d <= 0.0
        if np.any(zero_deg):
            pos_deg = ~zero_deg
            P[pos_deg] = W[pos_deg] / d[pos_deg, None]
            P[zero_deg] = 1.0 / float(n)
        else:
            np.divide(W, d[:, None], out=P)

        if u == 0:
            empty_shape = (0,) if is_1d else (0, f_l_arr.shape[1])
            return np.empty(empty_shape, dtype=np.float64), None, W, d, P, deg_min

        lu_piv: Any = None

        if eps == 0.0:
            solved = False
            if deg_min > 0.0:
                Delta_UU = -W[np.ix_(U_idx, U_idx)]
                Delta_UU.flat[:: u + 1] += d[U_idx]
                RHS = W[np.ix_(U_idx, L_idx)] @ f_l_arr
                try:
                    c, lower = scipy.linalg.cho_factor(Delta_UU, lower=True, check_finite=False)
                    f_u = scipy.linalg.cho_solve((c, lower), RHS, check_finite=False)
                    solved = True
                except (scipy.linalg.LinAlgError, ValueError):
                    solved = False
            if not solved:
                A = -P[np.ix_(U_idx, U_idx)]
                A.flat[:: u + 1] += 1.0
                b = P[np.ix_(U_idx, L_idx)] @ f_l_arr
                try:
                    lu_piv = scipy.linalg.lu_factor(A, check_finite=False)
                    f_u = scipy.linalg.lu_solve(lu_piv, b, check_finite=False)
                except (scipy.linalg.LinAlgError, ValueError):
                    lu_piv = None
                    try:
                        f_u = np.linalg.pinv(A) @ b
                    except Exception:
                        if is_1d:
                            f_u = np.full(u, 0.5, dtype=np.float64)
                        else:
                            n_c = f_l_arr.shape[1]
                            f_u = np.full((u, n_c), 1.0 / n_c, dtype=np.float64)
        else:
            one_minus_eps = 1.0 - float(eps)
            eps_over_n = float(eps) / float(n)
            A = P[np.ix_(U_idx, U_idx)]
            A *= -one_minus_eps
            A -= eps_over_n
            A.flat[:: u + 1] += 1.0

            col_sum = float(np.sum(f_l_arr)) if is_1d else np.sum(f_l_arr, axis=0, keepdims=True)
            b = one_minus_eps * (P[np.ix_(U_idx, L_idx)] @ f_l_arr) + eps_over_n * col_sum
            lu_piv = scipy.linalg.lu_factor(A, check_finite=False)
            f_u = scipy.linalg.lu_solve(lu_piv, b, check_finite=False)

        f_u = np.clip(f_u, 0.0, 1.0)
        return f_u, lu_piv, W, d, P, deg_min

    @staticmethod
    def compute_binary_entropy(p: np.ndarray) -> float:
        """
        Compute average binary entropy with natural logarithm ln (ZGL 2003):
            H(p) = -(1 / u) * sum_{i=1}^u [ p_i ln(p_i) + (1 - p_i) ln(1 - p_i) ]
        using safe probability clipping [1e-15, 1 - 1e-15].
        """
        p_arr = np.asarray(p, dtype=np.float64)
        if p_arr.size == 0:
            return 0.0
        p_clip = np.clip(p_arr, 1e-15, 1.0 - 1e-15)
        ent = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))
        return float(np.mean(ent))

    @staticmethod
    def grad_entropy_wrt_fu_cmn(f_u: np.ndarray, q: float) -> np.ndarray:
        """
        Compute exact gradient g = nabla_{f_u} H(f_tilde) in R^u via full chain rule
        with natural logarithm ln (ZGL 2003), accounting for both the direct
        dependence on f_u(k) and the global class mass S = sum_{j in U} f_u(j):
            c_i = (1 / u) * ln((1 - f_tilde_i) / f_tilde_i) * f_tilde_i * (1 - f_tilde_i)
            g_k = c_k / (f_u(k) * (1 - f_u(k))) - (u / (S * (u - S))) * sum_i c_i.
        """
        f_u_arr = np.asarray(f_u, dtype=np.float64)
        u = len(f_u_arr)
        if u == 0:
            return np.empty((0,), dtype=np.float64)

        S = float(np.sum(f_u_arr))
        S_clamped = float(np.clip(S, 1e-10, float(u) - 1e-10))
        A = q * (float(u) - S_clamped)
        B = (1.0 - q) * S_clamped

        denom = A * f_u_arr + B * (1.0 - f_u_arr)
        denom_safe = np.where(np.abs(denom) > 1e-12, denom, 1e-12)
        f_tilde = np.clip((A * f_u_arr) / denom_safe, 0.0, 1.0)
        f_tilde_clip = np.clip(f_tilde, 1e-15, 1.0 - 1e-15)

        log_ratio = np.log((1.0 - f_tilde_clip) / f_tilde_clip)
        inv_u = 1.0 / float(u)

        # Exact algebraic cancellation of f_u*(1 - f_u):
        # f_tilde * (1 - f_tilde) / (f_u * (1 - f_u)) = A * B / denom^2
        c = inv_u * log_ratio * f_tilde * (1.0 - f_tilde)
        term1 = inv_u * log_ratio * (A * B) / (denom_safe ** 2)
        term2 = (float(u) / (S_clamped * (float(u) - S_clamped))) * float(np.sum(c))
        return term1 - term2

    @staticmethod
    def cmn_probabilities(F_U: np.ndarray, priors: np.ndarray) -> np.ndarray:
        """Compute C-class CMN calibrated probabilities F_tilde of shape (u, C)."""
        F_arr = np.asarray(F_U, dtype=np.float64)
        q = np.asarray(priors, dtype=np.float64)
        S = np.maximum(np.sum(F_arr, axis=0), 1e-12)
        Z = F_arr * (q / S)[None, :]
        row_sum = np.maximum(np.sum(Z, axis=1, keepdims=True), 1e-12)
        return np.clip(Z / row_sum, 0.0, 1.0)

    @staticmethod
    def compute_shannon_entropy(P_prob: np.ndarray) -> float:
        """Compute average C-class Shannon entropy (natural log, ZGL 2003)."""
        P_arr = np.asarray(P_prob, dtype=np.float64)
        if P_arr.size == 0:
            return 0.0
        P_clip = np.clip(P_arr, 1e-15, 1.0)
        ent = -np.sum(P_clip * np.log(P_clip), axis=1)
        return float(np.mean(ent))

    @staticmethod
    def grad_entropy_wrt_fu_cmn_multiclass(F_U: np.ndarray, priors: np.ndarray) -> np.ndarray:
        """Exact gradient G = dH(F_tilde)/dF_U in R^{u x C} for multiclass CMN entropy."""
        F_arr = np.asarray(F_U, dtype=np.float64)
        u, _ = F_arr.shape
        if u == 0:
            return np.empty_like(F_arr)
        q = np.asarray(priors, dtype=np.float64)
        S = np.maximum(np.sum(F_arr, axis=0), 1e-12)
        alpha = q / S
        Z = F_arr * alpha[None, :]
        D = np.maximum(np.sum(Z, axis=1, keepdims=True), 1e-12)
        F_tilde = np.clip(Z / D, 1e-15, 1.0)

        dH_dFt = -(np.log(F_tilde) + 1.0) / float(u)
        dot_row = np.sum(F_tilde * dH_dFt, axis=1, keepdims=True)
        dH_dZ = (dH_dFt - dot_row) / D
        dH_dF_direct = dH_dZ * alpha[None, :]
        dH_dF_mass = -(np.sum(Z * dH_dZ, axis=0) / S)[None, :]
        return dH_dF_direct + dH_dF_mass

    @staticmethod
    def _parse_labeled(
        y_labeled: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Parse labeled/unlabeled indices, one-hot F_L (l, C), Laplace priors (C,), and classes."""
        y_arr = np.asarray(y_labeled)
        if np.issubdtype(y_arr.dtype, np.floating):
            is_unlabeled = np.isnan(y_arr) | (y_arr == -1)
        else:
            is_unlabeled = (y_arr == -1)
        L_idx = np.flatnonzero(~is_unlabeled)
        U_idx = np.flatnonzero(is_unlabeled)
        if len(L_idx) == 0:
            raise ValueError("y_labeled must contain at least one labeled point.")
        if len(U_idx) == 0:
            raise ValueError("y_labeled must contain at least one unlabeled point.")
        y_L = y_arr[L_idx]
        classes = np.unique(y_L)
        n_classes = len(classes)
        if n_classes < 2:
            raise ValueError(f"Expected at least 2 labeled classes, got {n_classes}: {classes}.")
        F_L = np.zeros((len(L_idx), n_classes), dtype=np.float64)
        for c_idx, c_val in enumerate(classes):
            F_L[y_L == c_val, c_idx] = 1.0
        priors = (np.sum(F_L, axis=0) + 1.0) / (float(len(L_idx)) + float(n_classes))
        return L_idx, U_idx, F_L, priors, classes

    @staticmethod
    def _parse_binary_labeled(
        y_labeled: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        y_arr = np.asarray(y_labeled)
        if np.issubdtype(y_arr.dtype, np.floating):
            is_unlabeled = np.isnan(y_arr) | (y_arr == -1)
        else:
            is_unlabeled = (y_arr == -1)
        L_idx = np.flatnonzero(~is_unlabeled)
        U_idx = np.flatnonzero(is_unlabeled)
        if len(L_idx) == 0:
            raise ValueError("y_labeled must contain at least one labeled point.")
        if len(U_idx) == 0:
            raise ValueError("y_labeled must contain at least one unlabeled point.")
        y_L = y_arr[L_idx]
        classes = np.unique(y_L)
        if len(classes) != 2:
            raise ValueError(f"Expected exactly 2 labeled classes, got {len(classes)}: {classes}.")
        f_l = (y_L == classes[1]).astype(np.float64)
        q = (float(np.sum(f_l)) + 1.0) / (float(len(L_idx)) + 2.0)
        return L_idx, U_idx, f_l, q, classes

    @staticmethod
    def _parse_sigma_vec(sigma: float | np.ndarray, m: int, anisotropic: bool) -> np.ndarray:
        if anisotropic:
            sigma_arr = np.asarray(sigma, dtype=np.float64).ravel()
            if len(sigma_arr) == 1:
                sigma_arr = np.full(m, float(sigma_arr[0]), dtype=np.float64)
            elif len(sigma_arr) != m:
                raise ValueError(f"Expected sigma of length {m}, got {len(sigma_arr)}.")
        else:
            sigma_scalar = float(sigma) if np.isscalar(sigma) else float(np.mean(np.asarray(sigma, dtype=np.float64)))
            sigma_arr = np.full(m, sigma_scalar, dtype=np.float64)
        if np.any(~np.isfinite(sigma_arr)) or np.any(sigma_arr <= 0.0):
            raise ValueError("All components of sigma must be finite and strictly positive.")
        return sigma_arr

    def entropy_and_gradient_direct(
        self,
        X: np.ndarray,
        y_labeled: np.ndarray,
        sigma: float | np.ndarray,
        eps: float = 0.01,
        anisotropic: bool = False,
        dim_indices: np.ndarray | list[int] | None = None,
        reuse_lu: bool = True,
        return_info: bool = False,
    ) -> tuple[float, float | np.ndarray] | tuple[float, float | np.ndarray, dict[str, Any]]:
        """
        Method 3: Direct (Forward) gradient of H_eps(f_tilde) wrt length-scales sigma_d > 0
        (Eq. 12-14 of Zhu, Ghahramani, Lafferty 2003, with dw_ij/dsigma_d = (2/sigma_d^3)*w_ij*(x_id-x_jd)^2).

        Solves (I - P_tilde_UU) (df_u / dsigma_d) = r_d for each requested dimension
        and evaluates dH / dsigma_d = g^T (df_u / dsigma_d).
        Never allocates 3D (u, n, m) tensors.
        """
        n, m = X.shape
        L_idx, U_idx, f_l, q, classes = self._parse_binary_labeled(y_labeled)
        u = len(U_idx)

        sigma_vec = self._parse_sigma_vec(sigma, m=m, anisotropic=anisotropic)
        W = self.build_weight_matrix(X, sigma=sigma_vec, k_neighbors=None)
        f_u, lu_piv, W, d, P, deg_min = self.solve_pagerank_harmonic(
            W, L_idx, U_idx, f_l, eps=eps
        )

        f_tilde = self.cmn_probabilities_binary(f_u, q)
        entropy_val = self.compute_binary_entropy(f_tilde)
        g = self.grad_entropy_wrt_fu_cmn(f_u, q)

        # Full harmonic vector f in R^n and P_U,: @ f
        f_full = np.empty(n, dtype=np.float64)
        f_full[L_idx] = f_l
        f_full[U_idx] = f_u
        f_bar_U = P[U_idx] @ f_full

        d_U = d[U_idx]
        inv_d_U = np.where(d_U > 0.0, 1.0 / np.maximum(d_U, 1e-300), 0.0)
        # A[i, j] = (1 - eps) / d_i * W_U,:[i, j] * (f_j - f_bar_U[i]), shape (u, n)
        A_diff = W[U_idx]
        A_diff *= (f_full[None, :] - f_bar_U[:, None])
        A_diff *= ((1.0 - float(eps)) * inv_d_U)[:, None]

        if not reuse_lu or lu_piv is None:
            A_sys = P[np.ix_(U_idx, U_idx)]
            A_sys *= -(1.0 - float(eps))
            A_sys -= float(eps) / float(n)
            A_sys.flat[:: u + 1] += 1.0
        else:
            A_sys = None

        X_U = X[U_idx]

        if not anisotropic:
            sigma_scalar = float(sigma_vec[0])
            row_sum = np.sum(A_diff, axis=1)
            x_all_sq = np.sum(X ** 2, axis=1)
            x_u_sq = x_all_sq[U_idx]
            r_iso = (2.0 / (sigma_scalar ** 3)) * (
                row_sum * x_u_sq - 2.0 * np.sum(X_U * (A_diff @ X), axis=1) + (A_diff @ x_all_sq)
            )
            if reuse_lu and lu_piv is not None:
                df_dsigma = scipy.linalg.lu_solve(lu_piv, r_iso, check_finite=False)
            else:
                df_dsigma = scipy.linalg.solve(A_sys, r_iso, check_finite=False)
            grad_out: float | np.ndarray = float(np.dot(g, df_dsigma))
        else:
            if dim_indices is None:
                dims = np.arange(m, dtype=int)
            else:
                dims = np.asarray(dim_indices, dtype=int)

            row_sum = np.sum(A_diff, axis=1)
            grad_vec = np.empty(len(dims), dtype=np.float64)
            for idx_out, d_col in enumerate(dims):
                x_all_d = X[:, d_col]
                x_u_d = X_U[:, d_col]
                r_d = (2.0 / (sigma_vec[d_col] ** 3)) * (
                    row_sum * (x_u_d ** 2)
                    - 2.0 * x_u_d * (A_diff @ x_all_d)
                    + (A_diff @ (x_all_d ** 2))
                )
                if reuse_lu and lu_piv is not None:
                    df_dsigma_d = scipy.linalg.lu_solve(lu_piv, r_d, check_finite=False)
                else:
                    df_dsigma_d = scipy.linalg.solve(A_sys, r_d, check_finite=False)
                grad_vec[idx_out] = float(np.dot(g, df_dsigma_d))
            grad_out = grad_vec

        if return_info:
            info = {
                "f_u": f_u,
                "f_tilde": f_tilde,
                "deg_min": deg_min,
                "sigma_vec": sigma_vec,
                "L_idx": L_idx,
                "U_idx": U_idx,
                "classes": classes,
            }
            return entropy_val, grad_out, info
        return entropy_val, grad_out

    def entropy_and_gradient_adjoint(
        self,
        X: np.ndarray,
        y_labeled: np.ndarray,
        sigma: float | np.ndarray,
        eps: float = 0.01,
        anisotropic: bool = True,
        return_info: bool = False,
    ) -> tuple[float, float | np.ndarray] | tuple[float, float | np.ndarray, dict[str, Any]]:
        """
        Method 4: Adjoint gradient of H_eps(f_tilde) wrt length-scales sigma_d > 0
        (adjoint extension to Eq. 12-14 of Zhu, Ghahramani, Lafferty 2003).

        Solves a SINGLE transposed linear system (I - P_tilde_UU)^T lambda = g
        reusing the LU factorization of (I - P_tilde_UU), then computes all m
        partial derivatives simultaneously via vectorized matrix contractions.
        """
        n, m = X.shape
        L_idx, U_idx, F_L, priors, classes = self._parse_labeled(y_labeled)
        u = len(U_idx)
        is_binary = len(classes) == 2

        sigma_vec = self._parse_sigma_vec(sigma, m=m, anisotropic=anisotropic)
        W = self.build_weight_matrix(X, sigma=sigma_vec, k_neighbors=None)

        if is_binary:
            f_l = F_L[:, 1]
            q = float(priors[1])
            f_u, lu_piv, W, d, P, deg_min = self.solve_pagerank_harmonic(
                W, L_idx, U_idx, f_l, eps=eps
            )
            f_tilde = self.cmn_probabilities_binary(f_u, q)
            entropy_val = self.compute_binary_entropy(f_tilde)
            g = self.grad_entropy_wrt_fu_cmn(f_u, q)
        else:
            f_u, lu_piv, W, d, P, deg_min = self.solve_pagerank_harmonic(
                W, L_idx, U_idx, F_L, eps=eps
            )
            f_tilde = self.cmn_probabilities(f_u, priors)
            entropy_val = self.compute_shannon_entropy(f_tilde)
            g = self.grad_entropy_wrt_fu_cmn_multiclass(f_u, priors)

        if lu_piv is None:
            A_sys = P[np.ix_(U_idx, U_idx)]
            A_sys *= -(1.0 - float(eps))
            A_sys -= float(eps) / float(n)
            A_sys.flat[:: u + 1] += 1.0
            lu_piv = scipy.linalg.lu_factor(A_sys, check_finite=False)

        lam = scipy.linalg.lu_solve(lu_piv, g, trans=1, check_finite=False)

        d_U = d[U_idx]
        inv_d_U = np.where(d_U > 0.0, 1.0 / np.maximum(d_U, 1e-300), 0.0)
        if is_binary:
            f_full = np.empty(n, dtype=np.float64)
            f_full[L_idx] = F_L[:, 1]
            f_full[U_idx] = f_u
            f_bar_U = P[U_idx] @ f_full
            M = W[U_idx].copy()
            M *= (f_full[None, :] - f_bar_U[:, None])
            M *= ((1.0 - float(eps)) * lam * inv_d_U)[:, None]
        else:
            F_full = np.empty((n, len(classes)), dtype=np.float64)
            F_full[L_idx] = F_L
            F_full[U_idx] = f_u
            F_bar_U = P[U_idx] @ F_full
            M = W[U_idx].copy()
            M *= (lam @ F_full.T - np.sum(lam * F_bar_U, axis=1)[:, None])
            M *= ((1.0 - float(eps)) * inv_d_U)[:, None]

        X_U = X[U_idx]
        row_sum = M.sum(axis=1)
        col_sum = M.sum(axis=0)
        grad_sigma_vec = (2.0 / (sigma_vec ** 3)) * (
            row_sum @ (X_U ** 2)
            - 2.0 * np.sum(X_U * (M @ X), axis=0)
            + col_sum @ (X ** 2)
        )

        grad_out: float | np.ndarray = grad_sigma_vec if anisotropic else float(np.sum(grad_sigma_vec))

        if return_info:
            info = {
                "f_u": f_u,
                "f_tilde": f_tilde,
                "deg_min": deg_min,
                "sigma_vec": sigma_vec,
                "L_idx": L_idx,
                "U_idx": U_idx,
                "classes": classes,
            }
            return entropy_val, grad_out, info
        return entropy_val, grad_out

    def verify_gradients(
        self,
        X: np.ndarray,
        y_labeled: np.ndarray,
        sigma: float | np.ndarray,
        eps: float = 0.01,
        delta: float = 1e-6,
        fd_dim_indices: np.ndarray | list[int] | None = None,
    ) -> dict[str, Any]:
        """
        Verify analytical Direct (Eq. 12-14) and Adjoint gradients wrt sigma_d > 0
        against central finite differences (delta=1e-6) and against each other.
        """
        _, m = X.shape
        L_idx, U_idx, f_l, q, _ = self._parse_binary_labeled(y_labeled)

        def _eval_entropy(sig_vec_eval: np.ndarray) -> float:
            W_tmp = self.build_weight_matrix(X, sigma=sig_vec_eval, k_neighbors=None)
            fu_tmp, _, _, _, _, _ = self.solve_pagerank_harmonic(W_tmp, L_idx, U_idx, f_l, eps=eps)
            ft_tmp = self.cmn_probabilities_binary(fu_tmp, q)
            return self.compute_binary_entropy(ft_tmp)

        # 1) Isotropic 1D check
        sig_iso = float(sigma) if np.isscalar(sigma) else float(np.mean(np.asarray(sigma, dtype=np.float64)))
        if sig_iso <= delta:
            raise ValueError(f"sigma ({sig_iso}) must exceed finite-difference step delta ({delta}).")
        _, g_dir_iso = self.entropy_and_gradient_direct(
            X, y_labeled, sig_iso, eps=eps, anisotropic=False, reuse_lu=True
        )
        _, g_adj_iso = self.entropy_and_gradient_adjoint(
            X, y_labeled, sig_iso, eps=eps, anisotropic=False
        )
        h_plus_iso = _eval_entropy(np.full(m, sig_iso + delta, dtype=np.float64))
        h_minus_iso = _eval_entropy(np.full(m, sig_iso - delta, dtype=np.float64))
        g_fd_iso = (h_plus_iso - h_minus_iso) / (2.0 * delta)

        iso_dir_fd_rel = abs(float(g_dir_iso) - g_fd_iso) / max(abs(g_fd_iso), 1e-12)
        iso_adj_fd_rel = abs(float(g_adj_iso) - g_fd_iso) / max(abs(g_fd_iso), 1e-12)
        iso_dir_adj_abs = abs(float(g_dir_iso) - float(g_adj_iso))
        iso_dir_adj_rel = iso_dir_adj_abs / max(abs(float(g_adj_iso)), 1e-12)

        # 2) Anisotropic m-D check
        sig_vec = self._parse_sigma_vec(sigma, m=m, anisotropic=True).copy()
        if np.any(sig_vec <= delta):
            raise ValueError(f"All sigma components must exceed finite-difference step delta ({delta}).")

        if fd_dim_indices is None:
            fd_dims = np.arange(m, dtype=int)
        else:
            fd_dims = np.asarray(fd_dim_indices, dtype=int)

        _, g_dir_all = self.entropy_and_gradient_direct(
            X, y_labeled, sig_vec, eps=eps, anisotropic=True, dim_indices=None, reuse_lu=True
        )
        _, g_adj_all = self.entropy_and_gradient_adjoint(
            X, y_labeled, sig_vec, eps=eps, anisotropic=True
        )

        g_fd_sub = np.empty(len(fd_dims), dtype=np.float64)
        for i, d_col in enumerate(fd_dims):
            sig_p = sig_vec.copy()
            sig_m = sig_vec.copy()
            sig_p[d_col] += delta
            sig_m[d_col] -= delta
            g_fd_sub[i] = (_eval_entropy(sig_p) - _eval_entropy(sig_m)) / (2.0 * delta)

        g_dir_sub = np.asarray(g_dir_all)[fd_dims]
        g_adj_sub = np.asarray(g_adj_all)[fd_dims]

        aniso_dir_fd_rel = float(
            np.linalg.norm(g_dir_sub - g_fd_sub) / max(float(np.linalg.norm(g_fd_sub)), 1e-12)
        )
        aniso_adj_fd_rel = float(
            np.linalg.norm(g_adj_sub - g_fd_sub) / max(float(np.linalg.norm(g_fd_sub)), 1e-12)
        )
        aniso_dir_adj_max_abs = float(np.max(np.abs(np.asarray(g_dir_all) - np.asarray(g_adj_all))))
        aniso_dir_adj_rel = float(
            np.linalg.norm(np.asarray(g_dir_all) - np.asarray(g_adj_all))
            / max(float(np.linalg.norm(g_adj_all)), 1e-12)
        )

        passed = (
            iso_dir_fd_rel < 1e-5
            and iso_adj_fd_rel < 1e-5
            and iso_dir_adj_abs < 1e-10
            and iso_dir_adj_rel < 1e-10
            and aniso_dir_fd_rel < 1e-5
            and aniso_adj_fd_rel < 1e-5
            and aniso_dir_adj_max_abs < 1e-10
            and aniso_dir_adj_rel < 1e-10
        )

        return {
            "iso_dir_grad": float(g_dir_iso),
            "iso_adj_grad": float(g_adj_iso),
            "iso_fd_grad": float(g_fd_iso),
            "iso_dir_fd_rel_err": float(iso_dir_fd_rel),
            "iso_adj_fd_rel_err": float(iso_adj_fd_rel),
            "iso_dir_adj_abs_err": float(iso_dir_adj_abs),
            "iso_dir_adj_rel_err": float(iso_dir_adj_rel),
            "aniso_n_fd_dims": int(len(fd_dims)),
            "aniso_n_total_dims": int(m),
            "aniso_dir_fd_rel_err": aniso_dir_fd_rel,
            "aniso_adj_fd_rel_err": aniso_adj_fd_rel,
            "aniso_dir_adj_max_abs_err": aniso_dir_adj_max_abs,
            "aniso_dir_adj_rel_err": aniso_dir_adj_rel,
            "passed": bool(passed),
        }

    def optimize_sigma_entropy(
        self,
        X: np.ndarray,
        y_labeled: np.ndarray,
        sigma_init: float | np.ndarray,
        eps: float = 0.01,
        method: Literal["direct", "adjoint"] = "adjoint",
        anisotropic: bool = True,
        lr: float | None = None,
        max_iter: int = 50,
        ftol: float = 1e-9,
        gtol: float = 1e-6,
        sigma_bounds: tuple[float, float] | None = None,
        y_true: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """
        Minimize PageRank-smoothed CMN binary entropy H_eps(f_tilde) over
        length-scales sigma_d > 0 using plain Gradient Descent (ZGL 2003, Sec. 6):
            sigma^(t+1) = clip(sigma^(t) - lr * grad_sigma H_eps, sigma_min, sigma_max).

        Supports:
        - method='direct', anisotropic=False  (Method 3: 1D isotropic GD)
        - method='adjoint', anisotropic=True  (Method 4: m-D anisotropic GD)

        If `lr` is None, defaults to `med_sig0` when `anisotropic=False` and
        `med_sig0 * min(sqrt(m), 10.0)` when `anisotropic=True`.
        Note: y_true, if provided, is used exclusively for diagnostic logging
        along optimization iterations and never enters the objective or gradient.
        """
        if method not in ("direct", "adjoint"):
            raise ValueError(f"Unknown method='{method}'. Choose 'direct' or 'adjoint'.")

        _, m = X.shape
        L_idx, U_idx, _, _, classes = self._parse_labeled(y_labeled)
        is_binary = len(classes) == 2
        y_U_true = y_true[U_idx] if y_true is not None else None
        y_U_bin = (y_U_true == classes[1]).astype(int) if (y_U_true is not None and is_binary) else None

        if anisotropic:
            if np.isscalar(sigma_init):
                sigma_0 = np.full(m, float(sigma_init), dtype=np.float64)
            else:
                sigma_0 = np.asarray(sigma_init, dtype=np.float64).ravel().copy()
                if len(sigma_0) != m:
                    raise ValueError(f"sigma_init length {len(sigma_0)} != feature dim {m}.")
        else:
            sig0_scalar = float(sigma_init) if np.isscalar(sigma_init) else float(np.mean(np.asarray(sigma_init, dtype=np.float64)))
            sigma_0 = np.array([sig0_scalar], dtype=np.float64)

        if np.any(~np.isfinite(sigma_0)) or np.any(sigma_0 <= 0.0):
            raise ValueError("All entries of sigma_init must be finite and strictly positive.")

        if sigma_bounds is None:
            med_sig0 = float(np.median(sigma_0))
            s_lo, s_hi = 0.1 * med_sig0, 100.0 * med_sig0
        else:
            s_lo, s_hi = float(sigma_bounds[0]), float(sigma_bounds[1])
            if s_lo <= 0.0 or s_hi <= s_lo:
                raise ValueError(f"Invalid sigma_bounds={sigma_bounds}.")
            med_sig0 = float(np.median(sigma_0))

        if lr is None:
            lr_eff = med_sig0 * (min(float(np.sqrt(m)), 10.0) if anisotropic else 1.0)
        else:
            lr_eff = float(lr)
        if not np.isfinite(lr_eff) or lr_eff <= 0.0:
            raise ValueError(f"Learning rate lr must be finite and > 0, got {lr_eff}.")

        sigma_cur = np.clip(sigma_0, s_lo, s_hi)
        n_fev = 0

        def _evaluate(sig_arr: np.ndarray) -> tuple[float, np.ndarray, dict[str, Any]]:
            nonlocal n_fev
            n_fev += 1
            sig_arg: float | np.ndarray = sig_arr if anisotropic else float(sig_arr[0])
            if method == "direct":
                ent, grad, info = self.entropy_and_gradient_direct(
                    X, y_labeled, sig_arg, eps=eps, anisotropic=anisotropic,
                    reuse_lu=True, return_info=True
                )
            else:
                ent, grad, info = self.entropy_and_gradient_adjoint(
                    X, y_labeled, sig_arg, eps=eps, anisotropic=anisotropic,
                    return_info=True
                )
            grad_arr = np.atleast_1d(np.asarray(grad, dtype=np.float64)).copy()
            return float(ent), grad_arr, info

        def _build_log_entry(iter_idx: int, ent: float, grad_arr: np.ndarray, info: dict[str, Any], elapsed: float) -> dict[str, Any]:
            sig_cur = info["sigma_vec"]
            entry: dict[str, Any] = {
                "iter": int(iter_idx),
                "entropy": float(ent),
                "grad_norm": float(np.linalg.norm(grad_arr)),
                "sigma_min": float(np.min(sig_cur)),
                "sigma_median": float(np.median(sig_cur)),
                "sigma_max": float(np.max(sig_cur)),
                "deg_min": float(info["deg_min"]),
                "elapsed_sec": float(elapsed),
            }
            if y_U_true is not None:
                f_tilde = info["f_tilde"]
                if is_binary:
                    assert y_U_bin is not None
                    y_pred_bin = (f_tilde >= 0.5).astype(int)
                    f_tilde_clip = np.clip(f_tilde, 1e-15, 1.0 - 1e-15)
                    entry["acc_cmn"] = float(accuracy_score(y_U_bin, y_pred_bin))
                    entry["macro_f1"] = float(f1_score(y_U_bin, y_pred_bin, average="macro", zero_division=0))
                    entry["roc_auc"] = float(roc_auc_score(y_U_bin, f_tilde))
                    entry["log_loss"] = float(log_loss(y_U_bin, f_tilde_clip, labels=[0, 1]))
                    entry["brier_score"] = float(brier_score_loss(y_U_bin, f_tilde))
                else:
                    y_pred_mc = classes[np.argmax(f_tilde, axis=1)]
                    f_tilde_clip = np.clip(f_tilde, 1e-15, 1.0)
                    entry["acc_cmn"] = float(accuracy_score(y_U_true, y_pred_mc))
                    entry["macro_f1"] = float(f1_score(y_U_true, y_pred_mc, average="macro", zero_division=0))
                    entry["log_loss"] = float(log_loss(y_U_true, f_tilde_clip, labels=classes))
            return entry

        t_start = time.perf_counter()
        trajectory: list[dict[str, Any]] = []

        # Log iteration t = 0
        ent0, grad0, info0 = _evaluate(sigma_cur)
        if not (np.isfinite(ent0) and np.all(np.isfinite(grad0))):
            raise ValueError("Non-finite initial entropy or gradient encountered in optimize_sigma_entropy.")
        trajectory.append(_build_log_entry(0, ent0, grad0, info0, time.perf_counter() - t_start))

        ent_cur, grad_cur, info_cur = ent0, grad0, info0
        n_iter_done = 0
        converged = False
        message = f"Reached max_iter={int(max_iter)}"

        for it in range(1, int(max_iter) + 1):
            if float(np.linalg.norm(grad_cur)) <= float(gtol):
                converged = True
                message = "Converged: ||grad|| <= gtol"
                break

            sigma_next = np.clip(sigma_cur - lr_eff * grad_cur, s_lo, s_hi)
            if not np.all(np.isfinite(sigma_next)):
                message = f"Stopped at iter {it}: non-finite sigma update"
                break

            ent_next, grad_next, info_next = _evaluate(sigma_next)
            if not (np.isfinite(ent_next) and np.all(np.isfinite(grad_next))):
                message = f"Stopped at iter {it}: non-finite entropy or gradient"
                break

            d_ent = abs(ent_cur - ent_next)
            sigma_cur, ent_cur, grad_cur, info_cur = sigma_next, ent_next, grad_next, info_next
            n_iter_done = it
            trajectory.append(
                _build_log_entry(it, ent_cur, grad_cur, info_cur, time.perf_counter() - t_start)
            )

            if d_ent <= float(ftol):
                converged = True
                message = "Converged: |dH| <= ftol"
                break
            if float(np.linalg.norm(grad_cur)) <= float(gtol):
                converged = True
                message = "Converged: ||grad|| <= gtol"
                break

        total_time = time.perf_counter() - t_start
        sigma_opt: float | np.ndarray = sigma_cur.copy() if anisotropic else float(sigma_cur[0])

        return {
            "sigma_opt": sigma_opt,
            "entropy_init": float(ent0),
            "entropy_final": float(ent_cur),
            "acc_init": trajectory[0].get("acc_cmn"),
            "grad_norm_final": float(np.linalg.norm(grad_cur)),
            "lr": float(lr_eff),
            "f_u": info_cur["f_u"],
            "f_tilde": info_cur["f_tilde"],
            "deg_min": float(info_cur["deg_min"]),
            "L_idx": L_idx,
            "U_idx": U_idx,
            "classes": classes,
            "n_iter": int(n_iter_done),
            "n_fev": int(n_fev),
            "success": bool(converged or np.isfinite(ent_cur)),
            "message": str(message),
            "time_sec": float(total_time),
            "trajectory": trajectory,
        }

    # =========================================================================
    # FIT PREDICT
    # =========================================================================

    def fit_predict(
        self,
        X: np.ndarray,
        y_labeled: np.ndarray,
        decision_rule: Literal["thresh", "cmn"] = "cmn",
        sigma: float | np.ndarray | None = None,
        compute_cond: bool = False,
    ) -> np.ndarray:
        """
        Fit harmonic solver on (X, y_labeled) and predict labels for all samples.
        Unlabeled entries in y_labeled are marked with -1 or NaN.
        """
        n = X.shape[0]
        y_arr = np.asarray(y_labeled)

        if np.issubdtype(y_arr.dtype, np.floating):
            is_unlabeled = np.isnan(y_arr) | (y_arr == -1)
        else:
            is_unlabeled = (y_arr == -1)

        self.L_idx_ = np.flatnonzero(~is_unlabeled)
        self.U_idx_ = np.flatnonzero(is_unlabeled)

        if len(self.L_idx_) == 0:
            raise ValueError("y_labeled must contain at least one labeled point.")

        y_L = y_arr[self.L_idx_]
        self.classes_ = np.unique(y_L)
        n_classes = len(self.classes_)

        F_L = np.zeros((len(self.L_idx_), n_classes), dtype=np.float64)
        for c_idx, c_val in enumerate(self.classes_):
            F_L[y_L == c_val, c_idx] = 1.0
        self.F_L_ = F_L

        self.W_ = self.build_weight_matrix(X, sigma=sigma)

        self.F_U_ = self.solve_harmonic(
            self.W_,
            self.L_idx_,
            self.U_idx_,
            self.F_L_,
            compute_cond=compute_cond,
        )

        self.F_ = np.zeros((n, n_classes), dtype=np.float64)
        self.F_[self.L_idx_] = self.F_L_
        if len(self.U_idx_) > 0:
            self.F_[self.U_idx_] = self.F_U_

        if decision_rule == "thresh":
            y_pred_U = self.predict_thresh(self.F_U_)
        elif decision_rule == "cmn":
            y_pred_U = self.predict_cmn(self.F_U_, y_L)
        else:
            raise ValueError(f"Unknown decision_rule '{decision_rule}'. Choose 'thresh' or 'cmn'.")

        y_pred = np.empty(n, dtype=self.classes_.dtype)
        y_pred[self.L_idx_] = y_L
        if len(self.U_idx_) > 0:
            y_pred[self.U_idx_] = y_pred_U

        return y_pred
