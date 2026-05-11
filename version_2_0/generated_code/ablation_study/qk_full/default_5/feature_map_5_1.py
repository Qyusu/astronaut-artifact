import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Dict, List, Tuple, Optional

try:
    import pennylane as qml
except Exception as _:
    qml = None  # type: ignore

try:
    import scipy.linalg as la  # for QR with column pivoting
except Exception:
    la = None  # fallback handled below


class GAXISCEsv2FeatureMap(BaseFeatureMap):
    """G-AXIS-CEs v2.0 — χ-robust, QRCP-conditioned, Cached/Nyström-ready Feature Map (runtime circuit core).

    Notes
    - Deterministic SRHT mixing, QRCP pivot ordering, and per-row rescaling are implemented.
    - The classical artifact publishing mentioned in the design is not performed here; instead, all
      deterministically generated artifacts are stored in-memory on the instance for reproducibility.
    - The circuit is qubit-count agnostic; defaults target strong performance on n_qubits=10.
    - No measurements are included in the feature_map method.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 4,
        theta_safe_z: float = 0.9,
        theta_safe_y: float = 0.7,
        theta_safe_par: float = 0.35,
        use_cz: bool = True,
        seed_srht: int = 314159,
        L_max: int = 6,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits.
            L (int, optional): circuit depth (number of layers). Defaults to 4.
            theta_safe_z (float, optional): base safety coefficient for Z-channel uploads. Defaults to 0.9.
            theta_safe_y (float, optional): base safety coefficient for Y-channel uploads. Defaults to 0.7.
            theta_safe_par (float, optional): safety coefficient for parity-induced Z rotations. Defaults to 0.35.
            use_cz (bool, optional): include CZ shells per layer. Defaults to True.
            seed_srht (int, optional): SRHT seed. Defaults to 314159.
            L_max (int, optional): planned maximum layers for angle safety calculations. Defaults to 6.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L: int = int(L)
        self.theta_safe_z: float = float(theta_safe_z)
        self.theta_safe_y: float = float(theta_safe_y)
        self.theta_safe_par: float = float(theta_safe_par)
        self.use_cz: bool = bool(use_cz)
        self.seed_srht: int = int(seed_srht)
        self.L_max: int = int(L_max)

        # canonical constants from the design
        self._candidate_chi: Tuple[int, ...] = (3, 7, 11, 17, 23, 29)
        self._phi: Tuple[int, ...] = (7, 11, 13)
        self._kappa: Tuple[int, ...] = (0, 17, 37)
        self._theta_limit: float = 2.2  # radians
        self._m_max: float = 1.0 + 0.2 * float(self.L_max)

        # per-dimension precomputations stored lazily on first call
        self._precomp: Dict[int, Dict[str, object]] = {}

    # -------------------------------
    # utilities: SRHT and linear algebra
    # -------------------------------
    @staticmethod
    def _next_pow2(n: int) -> int:
        k = 1
        while k < n:
            k <<= 1
        return k

    @staticmethod
    def _fht_inplace(a: np.ndarray) -> None:
        """In-place fast Walsh-Hadamard transform (FWHT) for real vectors. Length must be power of 2."""
        n = a.shape[0]
        h = 1
        while h < n:
            step = h << 1
            for i in range(0, n, step):
                i_end = i + h
                j = i
                while j < i_end:
                    x = a[j]
                    y = a[j + h]
                    a[j] = x + y
                    a[j + h] = x - y
                    j += 1
            h = step

    def _srht_prepare(self, d: int) -> Dict[str, object]:
        h = self._next_pow2(d)
        rng = np.random.RandomState(self.seed_srht)
        signs = rng.choice(np.array([1.0, -1.0], dtype=np.float64), size=h)
        perm = rng.permutation(h)
        r_sub = int(min(4 * d, h))
        P_idx = perm[:r_sub]
        scale = 1.0 / np.sqrt(float(r_sub))
        return {"h": h, "signs": signs, "P_idx": P_idx, "r_sub": r_sub, "scale": scale}

    def _srht_apply_to_vec(self, x: np.ndarray, params: Dict[str, object]) -> np.ndarray:
        h = int(params["h"])  # type: ignore
        signs = params["signs"]  # type: ignore
        P_idx = params["P_idx"]  # type: ignore
        scale = float(params["scale"])  # type: ignore
        # zero-pad to length h
        z = np.zeros(h, dtype=np.float64)
        d = x.shape[0]
        z[:d] = x
        # D (sign flip)
        z *= signs
        # H (FWHT)
        self._fht_inplace(z)
        # P (subsample) and scale
        return z[P_idx] * scale

    def _build_W_matrix(self, d: int, params: Dict[str, object]) -> np.ndarray:
        # W[:, k] = SRHT(e_k) for k in [0..d-1]
        r_sub = int(params["r_sub"])  # type: ignore
        W = np.zeros((r_sub, d), dtype=np.float64)
        for k in range(d):
            e = np.zeros(d, dtype=np.float64)
            e[k] = 1.0
            W[:, k] = self._srht_apply_to_vec(e, params)
        return W

    @staticmethod
    def _mutual_coherence(cols: np.ndarray) -> float:
        # cols shape: (m, R)
        if cols.shape[1] <= 1:
            return 0.0
        C = cols / (np.linalg.norm(cols, axis=0, keepdims=True) + 1e-18)
        G = np.dot(C.T, C)
        np.fill_diagonal(G, 0.0)
        return float(np.max(np.abs(G)))

    @staticmethod
    def _svd_sigma_min_max(A: np.ndarray) -> Tuple[float, float, float]:
        # returns (sigma_min, sigma_max, cond)
        if A.size == 0:
            return 0.0, 0.0, np.inf
        try:
            s = la.svd(A, compute_uv=False)  # type: ignore
        except Exception:
            s = np.linalg.svd(A, compute_uv=False)
        smax = float(np.max(s)) if s.size else 0.0
        smin = float(np.min(s)) if s.size else 0.0
        cond = (smax / smin) if smin > 0.0 else np.inf
        return smin, smax, float(cond)

    # -------------------------------
    # bank construction per dimension
    # -------------------------------
    def _prepare_bank(self, d: int) -> None:
        # SRHT parameters and column bank W
        params = self._srht_prepare(d)
        W = self._build_W_matrix(d, params)

        # candidate chi selection using coherence and conditioning on the SRHT-mixed columns
        eps = 1e-6
        kappa_max = 1e6

        best_choice: Optional[Tuple[int, float, float, float]] = None  # (chi, mu, smin, cond)
        best_indices: Optional[List[int]] = None

        def build_indices(chi: int) -> List[int]:
            # r_{l,q,s,τ} = (phi_s * l + chi * q + kappa_tau) mod d
            idxs: List[int] = []
            seen = set()
            for l in range(1, self.L + 1):
                for q in range(self.n_qubits):
                    for s in self._phi:
                        for kt in self._kappa:
                            idx = int((s * l + chi * q + kt) % d)
                            if idx not in seen:
                                seen.add(idx)
                                idxs.append(idx)
            return idxs

        for chi in self._candidate_chi:
            if np.gcd(chi, d) != 1:
                continue
            idxs = build_indices(chi)
            if len(idxs) == 0:
                continue
            A = W[:, idxs]  # r_sub x R
            mu = self._mutual_coherence(A)
            smin, smax, cond = self._svd_sigma_min_max(A)
            eligible = (smin >= eps) and (cond <= kappa_max)
            score = mu
            if best_choice is None:
                if eligible:
                    best_choice = (chi, score, smin, cond)
                    best_indices = idxs
            else:
                chi_prev, mu_prev, _, _ = best_choice
                if eligible and (score < mu_prev or (np.isclose(score, mu_prev) and chi < chi_prev)):
                    best_choice = (chi, score, smin, cond)
                    best_indices = idxs

        # fallback if nothing eligible by thresholds
        if best_indices is None:
            # pick chi giving smallest coherence irrespective of thresholds
            fallback_mu = np.inf
            fallback_chi = None
            fallback_idx: List[int] = []
            for chi in self._candidate_chi:
                if np.gcd(chi, d) != 1:
                    continue
                idxs = build_indices(chi)
                if len(idxs) == 0:
                    continue
                A = W[:, idxs]
                mu = self._mutual_coherence(A)
                if mu < fallback_mu or (np.isclose(mu, fallback_mu) and (fallback_chi is None or chi < fallback_chi)):
                    fallback_mu = mu
                    fallback_chi = chi
                    fallback_idx = idxs
            best_indices = fallback_idx

        # Selected column set and QRCP-based ordering
        A = W[:, best_indices]  # r_sub x R
        R_count = A.shape[1]
        if R_count == 0:
            # Ensure at least one column
            A = W[:, [0]]
            R_count = 1

        try:
            Q, R, piv = la.qr(A, mode="economic", pivoting=True)  # type: ignore
            pivot_order = list(piv)
            R_diag = np.diag(R).copy()
        except Exception:
            # Fallback: no pivoting
            Q, R = np.linalg.qr(A, mode="reduced")
            pivot_order = list(range(R_count))
            R_diag = np.diag(R).copy()

        # Arrange column vectors by pivot order
        ordered_cols = [A[:, j].copy() for j in pivot_order]

        # Per-column rescaling to enforce angle bound across all layers (use base safety per channel)
        # Channel assignment: even index -> Y channel; odd index -> Z channel
        scales: List[float] = []
        L1_norms = [float(np.sum(np.abs(v))) for v in ordered_cols]
        for j, v in enumerate(ordered_cols):
            base = self.theta_safe_y if (j % 2 == 0) else self.theta_safe_z
            pre_max = self._m_max * base * (L1_norms[j])
            alpha = 1.0 if pre_max <= self._theta_limit else (self._theta_limit / pre_max if pre_max > 0 else 1.0)
            scales.append(base * alpha)

        # store precomputations
        self._precomp[d] = {
            "srht_params": params,
            "W_columns": ordered_cols,  # list of length R_count (each length r_sub)
            "scales": np.array(scales, dtype=np.float64),
            "pivot_order": pivot_order,
            "R_diag": R_diag,
            "best_indices": best_indices,
        }

    # -------------------------------
    # circuit construction
    # -------------------------------
    def _angle_from_bank(self, z: np.ndarray, d: int, j: int, layer_mult: float) -> float:
        pc = self._precomp[d]
        v = pc["W_columns"][j]  # type: ignore
        s = float(pc["scales"][j])  # type: ignore
        return float(layer_mult * s * float(np.dot(v, z)))

    def _parity_block_cnot(self, q: int) -> Tuple[int, int]:
        # return (control, target) for a deterministic 2-qubit parity around RZ on target
        n = self.n_qubits
        control = q
        target = (q + 1) % n
        return control, target

    def _cz_ring(self) -> None:
        for i in range(self.n_qubits):
            j = (i + 1) % self.n_qubits
            qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # lazy precomputation per dimension
        x = np.asarray(x, dtype=np.float64)
        d = int(x.shape[0])
        if d <= 0:
            return
        if d not in self._precomp:
            self._prepare_bank(d)

        # compute SRHT-mixed vector z deterministically
        params = self._precomp[d]["srht_params"]  # type: ignore
        z = self._srht_apply_to_vec(x, params)  # length r_sub

        # layer construction
        # initial lightweight twirl on all qubits (deterministic): alternating H
        for q in range(self.n_qubits):
            if (q % 2) == 0:
                qml.Hadamard(wires=q)

        # bank size for angle assignment
        bank_size = len(self._precomp[d]["W_columns"])  # type: ignore

        # iterate layers
        for l in range(1, self.L + 1):
            m_l = 1.0 + 0.2 * float(l)

            # E1: alternating CNOT ring orientation by layer parity
            if (l % 2) == 1:
                for i in range(0, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[i, i + 1])
            else:
                for i in range(1, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[i, i + 1])

            # Single-qubit Y uploads and basis twirls
            for q in range(self.n_qubits):
                # deterministic twirl
                if ((l + q) % 3) == 0:
                    qml.Hadamard(wires=q)
                elif ((l + q) % 3) == 1:
                    qml.S(wires=q)

                # angle index mapping (wrap through bank)
                base_idx = (l - 1) * (2 * self.n_qubits) + (2 * q)
                jY = base_idx % bank_size  # Y-channel
                theta_y = self._angle_from_bank(z, d, j=jY, layer_mult=m_l)
                qml.RY(phi=theta_y, wires=q)

            # Parity-conjugated Z uploads (2-qubit parity around RZ)
            for q in range(self.n_qubits):
                base_idx = (l - 1) * (2 * self.n_qubits) + (2 * q + 1)
                jZ = base_idx % bank_size  # Z-channel
                theta_z = self._angle_from_bank(z, d, j=jZ, layer_mult=m_l)

                ctrl, tgt = self._parity_block_cnot(q)
                qml.CNOT(wires=[ctrl, tgt])
                qml.RZ(phi=theta_z * self.theta_safe_par, wires=tgt)
                qml.CNOT(wires=[ctrl, tgt])

            # E2: CZ shell (optional)
            if self.use_cz:
                self._cz_ring()
