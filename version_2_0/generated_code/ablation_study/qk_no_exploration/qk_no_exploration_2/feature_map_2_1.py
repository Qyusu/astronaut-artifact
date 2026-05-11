import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Sequence, Tuple, List
import math


class DBPOMFAEv2FeatureMap(BaseFeatureMap):
    """DBP-OMFAE v2: Dual-Basis Prime-Scaled OMFAE with analytic caps and expander pairings.

    Design summary:
    - Two orthonormal bases on R^D (D=80 by default): C (DCT-II) and U (fold-chosen orthonormal; here deterministic QR with seed search).
    - Prime-scaled frequency set F = {1,3,5,7} applied across sublayers.
    - Analytic global caps via per-fold percentile heuristic s_max computed from p99 statistics (defaults are conservative if stats are not provided).
    - Expander/Cayley ZZ pairings with generators coprime to number of qubits, alternating across macro-layers.
    - Angles are linear in x to preserve kernel linearity in features.

    Notes for usage:
    - This map is independent of the number of qubits. Performance target is typically n_qubits=10.
    - If training-fold statistics are available, call `set_statistics(...)` before using the feature map to inject p99 arrays and recompute scales.

    Args:
        n_qubits (int): number of qubits (wires)
        repeats (int, optional): additional macro-layer repetitions to increase depth. Default 1.
        frequencies (Sequence[int], optional): frequency multipliers. Default (1,3,5,7).
        theta_target_single (float, optional): target single-qubit angle cap. Default pi/4.
        theta_target_zz (float, optional): target ZZ angle cap. Default pi/4.
        percentile_alpha (float, optional): percentile for global cap s_max. Default 0.95.
        s_min (float, optional): lower floor for scalings. Default 1e-3.
        u_seed (int, optional): base seed for U selection. Default 23.
        candidate_U_count (int, optional): number of U candidates to evaluate against C for coherence. Default 3.
    """

    def __init__(
        self,
        n_qubits: int,
        repeats: int = 1,
        frequencies: Optional[Sequence[int]] = None,
        theta_target_single: float = np.pi / 4.0,
        theta_target_zz: float = np.pi / 4.0,
        percentile_alpha: float = 0.95,
        s_min: float = 1e-3,
        u_seed: int = 23,
        candidate_U_count: int = 3,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.D: int = 80  # PCA-compressed feature dimension
        self.repeats: int = int(max(1, repeats))
        self.frequencies: Tuple[int, ...] = tuple(frequencies) if frequencies is not None else (1, 3, 5, 7)
        self.theta_target_single: float = float(theta_target_single)
        self.theta_target_zz: float = float(theta_target_zz)
        self.percentile_alpha: float = float(percentile_alpha)
        self.s_min: float = float(s_min)
        self.u_seed: int = int(u_seed)
        self.candidate_U_count: int = int(max(1, candidate_U_count))

        # Build orthonormal bases C and U (deterministic)
        self.C: np.ndarray = self._orthonormal_dct(self.D)
        self.U: np.ndarray = self._choose_low_coherence_U(
            dim=self.D, base_seed=self.u_seed, n_candidates=self.candidate_U_count
        )

        # Default training-fold statistics (conservative). Users can override via set_statistics.
        self.p99_y: np.ndarray = np.ones(self.D, dtype=float)
        self.p99_z: np.ndarray = np.ones(self.D, dtype=float)

        # Precompute analytic caps and per-index scales
        self._compute_scales()

        # Precompute layer scheduling helpers
        self._prep_layer_scheduling()

    # ----------------------------- public API -----------------------------
    def set_statistics(
        self,
        p99_y: Optional[np.ndarray] = None,
        p99_z: Optional[np.ndarray] = None,
    ) -> None:
        """Optionally set training-fold statistics (99th percentiles) then recompute scales.

        Args:
            p99_y (np.ndarray, optional): shape (D,), 99th percentile for |(C x)_k|.
            p99_z (np.ndarray, optional): shape (D,), 99th percentile for |(U x)_k|.
        """
        if p99_y is not None:
            self.p99_y = np.asarray(p99_y, dtype=float).reshape(self.D)
        if p99_z is not None:
            self.p99_z = np.asarray(p99_z, dtype=float).reshape(self.D)
        self._compute_scales()

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the DBP-OMFAE v2 feature map.
        The input data is a sample of MNIST-like image data compressed to 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Linear projections in the two orthonormal bases
        x = np.asarray(x, dtype=float).reshape(self.D)
        y = self.C @ x  # Cx (DCT domain)
        z = self.U @ x  # Ux (low-coherence domain)

        wires: List[int] = list(range(self.n_qubits))
        Q = self.n_qubits
        D = self.D

        # Layered circuit: macro-layers to cover D, then sublayers per frequency
        for L in range(self.depth_macro):
            # Alternate Cayley generator per macro-layer
            g = self.generators[L % len(self.generators)]
            step_mult = (L % Q) + 1  # varies per macro-layer to ensure mixing
            pair_step = (step_mult * g) % Q
            if pair_step == 0:
                pair_step = g  # fallback (should not happen with coprime selection)

            for f in self.frequencies:
                # Single-qubit embeddings
                for q in wires:
                    i = (L * Q + q) % D
                    j = (L * Q + (q + self.index_shift_j)) % D

                    theta_x = f * self.sX[i] * y[i]
                    theta_z = f * self.sZ[j] * z[j]

                    # Apply RZ then RX as per unitary definition
                    qml.RZ(phi=theta_z, wires=q)
                    qml.RX(phi=theta_x, wires=q)

                # ZZ expander pairings
                used = set()
                for q in wires:
                    r = (q + pair_step) % Q
                    a, b = (q, r) if q < r else (r, q)
                    if a == b or (a, b) in used:
                        continue
                    used.add((a, b))

                    # Angles for ZZ composed linearly from y and z components
                    i_a = (L * Q + a) % D
                    j_b = (L * Q + (b + self.index_shift_j)) % D
                    sigma = 1.0 if ((a + b + L) % 2 == 0) else -1.0
                    theta_zz = f * (sigma * self.sZZ_y[i_a] * y[i_a] + self.sZZ_z[j_b] * z[j_b])

                    qml.IsingZZ(phi=theta_zz, wires=[a, b])

    # ----------------------------- internal helpers -----------------------------
    def _prep_layer_scheduling(self) -> None:
        """Prepare depth, pairing generators, and index shift for z-basis indices."""
        Q, D = self.n_qubits, self.D
        # Number of macro-layers to cover all D features at least once
        self.depth_macro: int = int(math.ceil(D / max(1, Q)) * self.repeats)

        # Choose two Cayley generators coprime to Q
        candidate_g = [3, 5, 7, 11, 13, 17, 19, 23]
        gens = []
        for g in candidate_g:
            if math.gcd(g, Q) == 1:
                gens.append(g)
            if len(gens) >= 2:
                break
        if not gens:
            gens = [1]
        elif len(gens) == 1:
            gens.append((gens[0] * 2 + 1) if math.gcd(gens[0] * 2 + 1, Q) == 1 else gens[0])
        self.generators: Tuple[int, ...] = tuple(gens[:2])

        # Deterministic index shift between y and z channel to avoid alignment
        self.index_shift_j: int = self._coprime_shift(D)

    def _coprime_shift(self, D: int) -> int:
        """Smallest odd shift coprime to D, >= 3 (fallback 1)."""
        for s in [3, 5, 7, 11, 13, 17, 19, 23, 29]:
            if s < D and math.gcd(s, D) == 1:
                return s
        return 1

    def _compute_scales(self) -> None:
        """Compute analytic caps and per-index scales from statistics and hyperparameters."""
        F = np.array(self.frequencies, dtype=float)
        # Percentile-based s_max for single and ZZ channels
        A_y = np.outer(F, self.p99_y).ravel()
        A_z = np.outer(F, self.p99_z).ravel()
        # Combine both bases for a conservative global cap for singles
        A_all = np.concatenate([A_y, A_z])
        q_all = np.percentile(A_all, 100.0 * self.percentile_alpha) if A_all.size > 0 else 1.0
        q_all = max(q_all, 1e-12)
        s_max_single = self.theta_target_single / q_all
        s_max_single = float(max(self.s_min, s_max_single))

        # ZZ caps (mirror singles; can be set differently via theta_target_zz)
        q_zz = q_all
        s_max_zz = self.theta_target_zz / q_zz
        s_max_zz = float(max(self.s_min, s_max_zz))

        # Per-index base scales (clipped)
        self.sX: np.ndarray = np.clip(self.theta_target_single / np.maximum(self.p99_y, 1e-12), self.s_min, s_max_single)
        self.sZ: np.ndarray = np.clip(self.theta_target_single / np.maximum(self.p99_z, 1e-12), self.s_min, s_max_single)
        self.sZZ_y: np.ndarray = np.clip(self.theta_target_zz / np.maximum(self.p99_y, 1e-12), self.s_min, s_max_zz)
        self.sZZ_z: np.ndarray = np.clip(self.theta_target_zz / np.maximum(self.p99_z, 1e-12), self.s_min, s_max_zz)

    def _orthonormal_dct(self, N: int) -> np.ndarray:
        """Construct an orthonormal DCT-II matrix of size N x N."""
        C = np.zeros((N, N), dtype=float)
        factor = np.pi / float(N)
        scale0 = np.sqrt(1.0 / N)
        scale = np.sqrt(2.0 / N)
        for k in range(N):
            s = scale0 if k == 0 else scale
            for n in range(N):
                C[k, n] = s * np.cos((n + 0.5) * k * factor)
        return C

    def _haar_orthonormal(self, dim: int, seed: int) -> np.ndarray:
        """Generate a Haar-like random orthonormal matrix via QR with deterministic seed."""
        rng = np.random.default_rng(seed)
        A = rng.normal(size=(dim, dim))
        Q, R = np.linalg.qr(A)
        # Fix signs to ensure deterministic orientation
        d = np.sign(np.diag(R))
        d[d == 0.0] = 1.0
        Q = Q * d
        return Q

    def _choose_low_coherence_U(self, dim: int, base_seed: int, n_candidates: int) -> np.ndarray:
        """Pick an orthonormal U with low coherence to C using simple candidate search (no data).

        Coherence metric: mu = max |<c_i, u_j>| = ||C^T U||_inf.
        """
        C = self._orthonormal_dct(dim)
        best_U = None
        best_mu = np.inf
        seeds = [base_seed + i for i in range(n_candidates)]
        for s in seeds:
            U = self._haar_orthonormal(dim, s)
            mu = np.max(np.abs(C.T @ U))
            if mu < best_mu:
                best_mu = mu
                best_U = U
        return best_U if best_U is not None else self._haar_orthonormal(dim, base_seed)
