import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional, Dict


class TriBasisOMFAEv3(BaseFeatureMap):
    """TriBasis-OMFAE v3 (Canonical Implementation & Defaults)

    - Tri-axial, non-trainable feature map with deterministic compaction and ZZ-mix weights.
    - Works with any number of qubits; defaults calibrated for a 10-qubit simulator.

    Args:
        n_qubits (int): number of qubits.
        F (int, optional): number of frequency components. Default is 1 (compact depth).
        duty_cycle (float, optional): fraction of sublayers to boost. Default 0.10.
        theta_boost_single (float, optional): single-qubit boost amplitude. Default pi/6.
        theta_boost_zz (float, optional): ZZ boost amplitude. Default pi/6.
        theta_single (float, optional): baseline single-qubit amplitude. Default pi/8.
        theta_zz (float, optional): baseline ZZ amplitude. Default pi/8.
        min_frac (float, optional): minimum fraction per selected bases in ZZ mix. Default 0.20.
        seed (int, optional): random seed for deterministic precomputations. Default 13.
    """

    # Fixed constants for numerical stability
    _L_FEATURES: int = 80
    _EPS: float = 1e-8
    _LAMBDA_MIN: float = 0.0

    def __init__(
        self,
        n_qubits: int,
        F: int = 1,
        duty_cycle: float = 0.10,
        theta_boost_single: float = np.pi / 6,
        theta_boost_zz: float = np.pi / 6,
        theta_single: float = np.pi / 8,
        theta_zz: float = np.pi / 8,
        min_frac: float = 0.20,
        seed: int = 13,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.F: int = max(1, int(F))
        self.duty_cycle: float = float(duty_cycle)
        self.theta_boost_single: float = float(theta_boost_single)
        self.theta_boost_zz: float = float(theta_boost_zz)
        self.theta_single: float = float(theta_single)
        self.theta_zz: float = float(theta_zz)
        self.min_frac: float = float(min_frac)
        self.seed: int = int(seed)

        # basis label order is fixed for deterministic tie-breaking: Y > Z > X
        self._bases: List[str] = ["Y", "Z", "X"]
        self._basis_to_axis = {"Y": "RY", "Z": "RZ", "X": "RX"}
        self._basis_lex_order = {"Y": 0, "Z": 1, "X": 2}

        # Deterministic orthonormal transforms C, U, V (80x80) for y, z, w
        self.C = self._orthonormal_matrix(self.seed + 0, self._L_FEATURES)
        self.U = self._orthonormal_matrix(self.seed + 1, self._L_FEATURES)
        self.V = self._orthonormal_matrix(self.seed + 2, self._L_FEATURES)

        # Frequencies (positive integers)
        self.F_list: np.ndarray = np.arange(1, self.F + 1, dtype=int)

        # Calibration tables gamma_B(f, k), shape (F, 80) per basis; deterministic, non-x-dependent
        self.gamma_Y = self._build_gamma_table(self.seed + 10, phase=0.11)
        self.gamma_Z = self._build_gamma_table(self.seed + 11, phase=0.37)
        self.gamma_X = self._build_gamma_table(self.seed + 12, phase=0.71)

        # p99 per basis per index (avoid zeros)
        self.p99_Y = self._p99(self.gamma_Y)
        self.p99_Z = self._p99(self.gamma_Z)
        self.p99_X = self._p99(self.gamma_X)

        # S_ref per basis (deterministic dataset-level reference)
        self.S_ref = np.array([
            self._s_ref(self.gamma_Y),
            self._s_ref(self.gamma_Z),
            self._s_ref(self.gamma_X),
        ])
        self._affine_bias = self.min_frac / 10.0  # o0
        self._eps_S0 = max(self._EPS, self._EPS * float(np.mean(self.S_ref)))

        # Compacted depth: each sublayer consumes Q slots per basis concurrently
        self.T_compact: int = int(np.ceil((self.F * self._L_FEATURES) / self.n_qubits))

        # Build canonical compact schedule: per sublayer, per qubit, per basis -> (f_index, k_index)
        self._schedule: Dict[str, np.ndarray] = self._build_schedule()

        # Precompute boost placement (evenly spread)
        self._boost_sublayers = self._compute_boost_sublayers(self.T_compact, self.duty_cycle)

    # -------------------------------
    # Public API: feature map circuit
    # -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data compressed to 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Safety on input
        x = np.asarray(x, dtype=float).reshape(self._L_FEATURES)

        # Linear projections (orthonormal): y, z, w
        y = self.C @ x
        z = self.U @ x
        w = self.V @ x

        # Apply compacted sublayers
        for t in range(self.T_compact):
            boosted = (t in self._boost_sublayers)

            # Single-qubit rotations per qubit (tri-axial in fixed order)
            for q in range(self.n_qubits):
                # Gather indices for this qubit and sublayer per basis
                fY, kY = self._schedule["Y"][t, q]
                fZ, kZ = self._schedule["Z"][t, q]
                fX, kX = self._schedule["X"][t, q]

                # Single-qubit amplitudes (lambda) per basis with boost if scheduled
                th_single = self.theta_boost_single if boosted else self.theta_single
                # Clip against p99 and sqrt(f)
                lamY = self._lambda(th_single, self.p99_Y, fY, kY)
                lamZ = self._lambda(th_single, self.p99_Z, fZ, kZ)
                lamX = self._lambda(th_single, self.p99_X, fX, kX)

                # Angles, linear in x via projected coordinates; if slot is residual, k is -1 and angle is 0
                phiY = (fY + 1) * lamY * (y[kY] if kY >= 0 else 0.0)
                phiX = (fX + 1) * lamX * (z[kX] if kX >= 0 else 0.0)
                phiZ = (fZ + 1) * lamZ * (w[kZ] if kZ >= 0 else 0.0)

                # Deterministic order: RY, RX, RZ
                qml.RY(phi=phiY, wires=q)
                qml.RX(phi=phiX, wires=q)
                qml.RZ(phi=phiZ, wires=q)

            # Pairwise ZZ entanglers (perfect matchings via round-robin)
            th_zz = self.theta_boost_zz if boosted else self.theta_zz
            for (qa, qb) in self._pairing_round_robin(t):
                # Indices used for ZZ mixing (cross-basis indices as in the spec)
                fY_qa, kY_qa = self._schedule["Y"][t, qa]
                fZ_qa, kZ_qa = self._schedule["Z"][t, qa]
                fX_qb, kX_qb = self._schedule["X"][t, qb]
                fY_qb, kY_qb = self._schedule["Y"][t, qb]

                # Scalars for mix weights g (absolute, basis-order Y, Z, X)
                g_y = abs(self._gamma_lookup(self.gamma_Y, fZ_qa, kZ_qa))  # uses Z-index of qa
                g_z = abs(self._gamma_lookup(self.gamma_Z, fX_qb, kX_qb))  # uses X-index of qb
                g_x = abs(self._gamma_lookup(self.gamma_X, fY_qb, kY_qb))  # uses Y-index of qb

                # Alpha weights with affine map + simplex projection + min_frac enforcement
                alpha = self._alpha_weights(np.array([g_y, g_z, g_x], dtype=float))
                aY, aZ, aX = alpha  # order corresponds to [Y, Z, X]

                # Feature components entering ZZ angle (signed)
                compY = (y[kZ_qa] if kZ_qa >= 0 else 0.0)
                compZ = (z[kX_qb] if kX_qb >= 0 else 0.0)
                compX = (w[kY_qb] if kY_qb >= 0 else 0.0)

                # Corresponding gamma values (signed)
                gamY = self._gamma_lookup(self.gamma_Y, fZ_qa, kZ_qa)
                gamZ = self._gamma_lookup(self.gamma_Z, fX_qb, kX_qb)
                gamX = self._gamma_lookup(self.gamma_X, fY_qb, kY_qb)

                # ZZ angle (linear in x, scaled by th_zz)
                zz_core = aY * gamY * compY + aZ * gamZ * compZ + aX * gamX * compX
                phiZZ = th_zz * zz_core
                qml.IsingZZ(phi=phiZZ, wires=[qa, qb])

    # -------------------------------
    # Internal helpers (deterministic)
    # -------------------------------
    def _orthonormal_matrix(self, seed: int, dim: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((dim, dim))
        Q, R = np.linalg.qr(A)
        # Fix sign to make deterministic across platforms
        d = np.sign(np.diag(R))
        d[d == 0.0] = 1.0
        Q = Q * d
        return Q.astype(float)

    def _build_gamma_table(self, seed: int, phase: float) -> np.ndarray:
        # gamma_B(f, k) deterministic with mild variability in f and k
        rng = np.random.default_rng(seed)
        scales = rng.uniform(0.85, 1.15, size=(self._L_FEATURES,))
        table = np.zeros((self.F, self._L_FEATURES), dtype=float)
        for fi, f in enumerate(self.F_list):
            # smooth sinusoidal modulation; sign preserved
            k = np.arange(1, self._L_FEATURES + 1, dtype=float)
            base = 1.0 + 0.25 * np.sin(2.0 * np.pi * (k * f) / 83.0 + phase)
            table[fi, :] = scales * base
        return table

    def _p99(self, gamma_tbl: np.ndarray) -> np.ndarray:
        p = np.percentile(np.abs(gamma_tbl), 99, axis=0)
        p[p <= 0.0] = 1.0
        return p.astype(float)

    def _s_ref(self, gamma_tbl: np.ndarray) -> float:
        med = np.median(np.abs(gamma_tbl), axis=0)
        return float(np.mean(med)) if np.isfinite(med).all() else 1.0

    def _build_schedule(self) -> Dict[str, np.ndarray]:
        # For each basis, flatten slots: length L = F * 80; group by Q per sublayer
        # Schedule shape: (T, Q, 2) where entry is (f_index, k_index), residuals as (-1, -1)
        T, Q, L = self.T_compact, self.n_qubits, self.F * self._L_FEATURES

        schedule: Dict[str, np.ndarray] = {}
        for B in self._bases:
            sched_B = np.full((T, Q, 2), -1, dtype=int)
            for t in range(T):
                for q in range(Q):
                    pos = t * Q + q
                    if pos < L:
                        f_idx = pos // self._L_FEATURES  # 0..F-1
                        k_idx = pos % self._L_FEATURES   # 0..79
                        sched_B[t, q, 0] = f_idx
                        sched_B[t, q, 1] = k_idx
            schedule[B] = sched_B
        return schedule

    def _compute_boost_sublayers(self, T: int, duty: float) -> List[int]:
        # Deterministic even spread
        n_boost = max(1, int(np.round(float(duty) * max(1, T))))
        period = max(1, int(np.floor(T / n_boost)))
        idxs = list(range(0, T, period))[:n_boost]
        return sorted(set(idxs))

    def _lambda(self, theta_star: float, p99_tbl: np.ndarray, f_idx: int, k_idx: int) -> float:
        if k_idx < 0 or f_idx < 0:
            return 0.0
        denom = float(p99_tbl[k_idx]) * np.sqrt(float(f_idx + 1))
        denom = max(denom, 1.0)
        lam = theta_star / denom
        return float(np.clip(lam, self._LAMBDA_MIN, theta_star))

    def _gamma_lookup(self, gamma_tbl: np.ndarray, f_idx: int, k_idx: int) -> float:
        if k_idx < 0 or f_idx < 0:
            return 0.0
        return float(gamma_tbl[f_idx, k_idx])

    def _alpha_weights(self, g_vec: np.ndarray) -> np.ndarray:
        # g_vec order: [Y, Z, X]
        S0 = float(np.sum(g_vec))
        if S0 < self._eps_S0:
            return np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=float)

        # Affine map: M = diag(1/S_ref), o = o0 * 1
        alpha_raw = g_vec / self.S_ref + self._affine_bias
        # Project to simplex deterministically
        alpha = self._project_simplex(alpha_raw)

        # Enforce min_frac: at least two components >= min_frac
        if np.sum(alpha >= self.min_frac) < 2:
            # choose two largest by alpha_raw with Y > Z > X tie-break (stable sort)
            order = np.array([0, 1, 2])  # Y,Z,X
            # stable mergesort on negative values to get descending with tie-breaking by initial order
            idx_sorted = np.argsort(-alpha_raw, kind="mergesort")
            i1, i2, i3 = idx_sorted[0], idx_sorted[1], idx_sorted[2]
            a = alpha.copy()
            # compute deficit to raise top-2 to min_frac
            raise1 = max(0.0, self.min_frac - a[i1])
            a[i1] += raise1
            raise2 = max(0.0, self.min_frac - a[i2])
            a[i2] += raise2
            deficit = raise1 + raise2
            # subtract from remaining largest component (i3)
            a[i3] = max(0.0, a[i3] - deficit)
            # renormalize to sum to 1
            s = float(np.sum(a))
            if s > 0:
                alpha = a / s
            else:
                alpha = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=float)
        return alpha.astype(float)

    def _project_simplex(self, v: np.ndarray) -> np.ndarray:
        # Euclidean projection onto probability simplex
        v = np.asarray(v, dtype=float)
        n = v.size
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u)
        rho = np.nonzero(u * np.arange(1, n + 1) > (cssv - 1.0))[0]
        rho = int(rho[-1]) if rho.size > 0 else 0
        theta = (cssv[rho] - 1.0) / float(rho + 1)
        w = v - theta
        w[w < 0.0] = 0.0
        s = float(np.sum(w))
        if s <= 0.0:
            return np.ones_like(v) / float(n)
        return w / s

    def _pairing_round_robin(self, t: int) -> List[Tuple[int, int]]:
        # Round-robin perfect matching for even Q; for odd Q leaves one idle per layer deterministically
        Q = self.n_qubits
        pairs: List[Tuple[int, int]] = []
        if Q < 2:
            return pairs
        for j in range(Q // 2):
            a = (j + t) % Q
            b = (Q - 1 - j + t) % Q
            if a != b:
                pairs.append((min(a, b), max(a, b)))
        # Remove duplicates if any (unlikely for even Q); keep deterministic order
        seen = set()
        uniq_pairs = []
        for p in pairs:
            if p not in seen:
                seen.add(p)
                uniq_pairs.append(p)
        return uniq_pairs
