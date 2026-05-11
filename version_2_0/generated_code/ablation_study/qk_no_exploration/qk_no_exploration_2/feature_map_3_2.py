import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Dict, Optional


class EPEOMFAEv3c(BaseFeatureMap):
    """EPE-OMFAE v3c: Linear-Global-Norm Echoed Palindromic Entanglement with Tunable Expressivity & Q-robust Motif.

    - Linear-only encoding (no per-sample clipping), global frequency normalization for single-qubit terms.
    - Partial-echo ZZ with shifted matchings to control entangler visibility.
    - Q-agnostic motif scheduling; deterministic with seed.

    Args:
        n_qubits (int): number of qubits.
        mode (str, optional): 'expressive' or 'stability'. Defaults to 'expressive'.
        alpha (Optional[float], optional): partial echo factor in [0,1). If None, set by mode.
        theta_single (Optional[float], optional): baseline single-qubit angle scale. If None, set by mode.
        theta_zz (Optional[float], optional): baseline ZZ angle scale. If None, set by mode.
        motif_M (int, optional): motif period (sites). Default 128.
        delta (int, optional): sublayer offset Δ for site→qubit mapping. Default 3.
        matching_shift (int, optional): base shift for first matching P_t. Default 1.
        matching_shift_echo (int, optional): base shift for echo matching P'_t. Default 2.
        seed (int, optional): RNG seed for deterministic precomputations. Default 23.
    """

    # fixed
    _L: int = 80

    def __init__(
        self,
        n_qubits: int,
        mode: str = "expressive",
        alpha: Optional[float] = None,
        theta_single: Optional[float] = None,
        theta_zz: Optional[float] = None,
        motif_M: int = 128,
        delta: int = 3,
        matching_shift: int = 1,
        matching_shift_echo: int = 2,
        seed: int = 23,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.mode: str = str(mode).lower()
        self.motif_M: int = int(motif_M)
        self.delta: int = int(delta)
        self.matching_shift: int = int(matching_shift)
        self.matching_shift_echo: int = int(matching_shift_echo)
        self.seed: int = int(seed)

        # Defaults per mode
        if self.mode not in {"expressive", "stability"}:
            self.mode = "expressive"
        if alpha is None:
            self.alpha: float = 0.15 if self.mode == "expressive" else 0.50
        else:
            self.alpha: float = float(alpha)
        if theta_single is None:
            self.theta_single: float = float(np.pi / 4)
        else:
            self.theta_single: float = float(theta_single)
        if theta_zz is None:
            self.theta_zz: float = float(np.pi / 4 if self.mode == "expressive" else np.pi / 6)
        else:
            self.theta_zz: float = float(theta_zz)

        # Frequencies and normalization
        self.freqs: np.ndarray = np.array([1.0, 3.0, np.sqrt(2.0), (1.0 + np.sqrt(5.0)) / 2.0], dtype=float)
        self.f_ref: float = float(np.max(np.abs(self.freqs)))  # 3.0
        self.F: int = int(self.freqs.size)

        # Orthonormal transforms (fixed)
        self.C = self._orthonormal_matrix(self.seed + 0, self._L)
        self.U = self._orthonormal_matrix(self.seed + 1, self._L)

        # Fixed p99 calibrations (deterministic surrogates)
        self.p99_y = self._make_p99(self.seed + 10, base=2.0 if self.mode == "expressive" else 5.0)
        self.p99_z = self._make_p99(self.seed + 11, base=2.0 if self.mode == "expressive" else 5.0)

        # Depth: per-frequency a sweep over motif in chunks of Q
        self.D_per_freq: int = int(np.ceil(self.motif_M / self.n_qubits))
        self.T: int = int(self.F * self.D_per_freq)

        # Indices for A and B blocks per sublayer and qubit
        self.block_shift: int = int(max(1, self.motif_M // 3))
        (
            self.idxA_y,
            self.idxA_z,
            self.idxB_y,
            self.idxB_z,
            self.r_t,
        ) = self._build_indices()

    # -----------------
    # Circuit structure
    # -----------------
    def feature_map(self, x: np.ndarray) -> None:
        # Input safety
        x = np.asarray(x, dtype=float).reshape(self._L)
        # Linear projections (orthonormal)
        y = self.C @ x
        z = self.U @ x

        for t in range(self.T):
            r = self.r_t[t]

            # --- Block A: single-qubit (RZ from y, RX from z) ---
            for q in range(self.n_qubits):
                ky = self.idxA_y[t, q]
                kz = self.idxA_z[t, q]
                phi_z = r * self.theta_single * (y[ky] / self.p99_y[ky])
                phi_x = r * self.theta_single * (z[kz] / self.p99_z[kz])
                qml.RZ(phi=phi_z, wires=q)
                qml.RX(phi=phi_x, wires=q)

            # --- ZZ on matching P_t (using A indices) ---
            pairs_A = self._matching_pairs(t, shift=self.matching_shift)
            for qa, qb in pairs_A:
                ky_a = self.idxA_y[t, qa]
                kz_b = self.idxA_z[t, qb]
                phiZZ = (
                    self.theta_zz * (y[ky_a] / self.p99_y[ky_a])
                    + self.theta_zz * (z[kz_b] / self.p99_z[kz_b])
                )
                qml.IsingZZ(phi=phiZZ, wires=[qa, qb])

            # --- Block B: single-qubit (RZ from y, RX from z) ---
            for q in range(self.n_qubits):
                ky = self.idxB_y[t, q]
                kz = self.idxB_z[t, q]
                phi_z = r * self.theta_single * (y[ky] / self.p99_y[ky])
                phi_x = r * self.theta_single * (z[kz] / self.p99_z[kz])
                qml.RZ(phi=phi_z, wires=q)
                qml.RX(phi=phi_x, wires=q)

            # --- Echoed ZZ on shifted matching P'_t with partial echo factor alpha ---
            pairs_B = self._matching_pairs(t, shift=self.matching_shift_echo)
            for qa, qb in pairs_B:
                ky_a = self.idxB_y[t, qa]
                kz_b = self.idxB_z[t, qb]
                phiZZ_echo = -self.alpha * (
                    self.theta_zz * (y[ky_a] / self.p99_y[ky_a])
                    + self.theta_zz * (z[kz_b] / self.p99_z[kz_b])
                )
                qml.IsingZZ(phi=phiZZ_echo, wires=[qa, qb])

    # -----------------
    # Deterministic helpers
    # -----------------
    def _orthonormal_matrix(self, seed: int, dim: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((dim, dim))
        Q, R = np.linalg.qr(A)
        d = np.sign(np.diag(R))
        d[d == 0.0] = 1.0
        Q = Q * d
        return Q.astype(float)

    def _make_p99(self, seed: int, base: float) -> np.ndarray:
        rng = np.random.default_rng(seed)
        # deterministic spread around base, strictly positive
        vals = base * (0.85 + 0.30 * rng.random(self._L))
        vals = np.clip(vals, 0.5, None)
        return vals.astype(float)

    def _build_indices(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Build per-sublayer indices for A/B blocks and r_t factors
        idxA_y = np.zeros((self.T, self.n_qubits), dtype=int)
        idxA_z = np.zeros((self.T, self.n_qubits), dtype=int)
        idxB_y = np.zeros((self.T, self.n_qubits), dtype=int)
        idxB_z = np.zeros((self.T, self.n_qubits), dtype=int)
        r_t = np.zeros((self.T,), dtype=float)

        # for each frequency cycle
        for c in range(self.F):
            f = float(self.freqs[c])
            r = f / self.f_ref
            for d in range(self.D_per_freq):
                t = c * self.D_per_freq + d
                r_t[t] = r
                for q in range(self.n_qubits):
                    # invert mapping q = (p + d*Δ) mod Q -> p = (q - d*Δ) mod Q
                    p = (q - d * self.delta) % self.n_qubits
                    sA = (d * self.n_qubits + p) % self.motif_M
                    sB = (sA + self.block_shift) % self.motif_M
                    # map motif site to feature index [0..79]
                    kA = sA % self._L
                    kB = sB % self._L
                    idxA_y[t, q] = kA
                    idxA_z[t, q] = kA
                    idxB_y[t, q] = kB
                    idxB_z[t, q] = kB
        return idxA_y, idxA_z, idxB_y, idxB_z, r_t

    def _matching_pairs(self, t: int, shift: int) -> List[Tuple[int, int]]:
        # Perfect matching using a fixed cyclic shift; deterministic and Q-agnostic
        Q = self.n_qubits
        if Q < 2:
            return []
        used = np.zeros(Q, dtype=bool)
        pairs: List[Tuple[int, int]] = []
        s = int(shift % Q)
        if s == 0:
            s = 1
        # rotate with t to vary overlap across sublayers
        rot = (t * self.delta) % Q
        for q in range(Q):
            a = (q + rot) % Q
            if used[a]:
                continue
            b = (a + s) % Q
            if used[b] or a == b:
                continue
            used[a] = True
            used[b] = True
            pairs.append((min(a, b), max(a, b)))
        # ensure unique pairs and stable order
        seen = set()
        uniq: List[Tuple[int, int]] = []
        for p in pairs:
            if p not in seen:
                seen.add(p)
                uniq.append(p)
        return uniq
