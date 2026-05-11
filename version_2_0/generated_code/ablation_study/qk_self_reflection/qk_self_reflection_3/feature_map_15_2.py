import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class OGPSxP235CZB80SWAPOutStrictPairPLFSRDNormFeatureMap(BaseFeatureMap):
    """OGP‑Sx‑P235‑CZ‑B80‑SWAPOut‑StrictPair‑PLFSR‑DNorm feature map.

    Device-independent indexing (mod 80) with fixed linear scalings, DCT-II/III transforms,
    strict pair-contiguous parity supports anchored on the CZ partner, CZ scrambler sandwich,
    and post-block SWAPOut. Angles are linear in the input and non-trainable.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # logical feature ring size and blocks
        self.F: int = 80  # fixed scheduling modulus / blocks

        # indexing constants (coprime with F)
        self._r: int = 13
        self._Delta: int = 29
        self._t: int = 7
        self._delta: int = 17
        self._offset: int = 23

        # rotation scales (fixed)
        self.alpha_y: float = np.pi / 4.0
        self.alpha_z: float = np.pi / (2.0 * np.sqrt(2.0))
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        self.alpha_p_even: float = np.pi / float(phi)
        self.alpha_p_odd: float = np.pi / np.sqrt(7.0)

        # normalization: map x in [0,1] to x_norm in [-1,1]
        self.R_bound: float = 0.5
        # diagonal scalings D and D_p (kept identity as robust default)
        self.D_diag: np.ndarray = np.ones(self.F, dtype=float)
        self.Dp_diag: np.ndarray = np.ones(self.F, dtype=float)

        # tiny, x-independent stability phase
        self.eps_phase: float = 1.0e-5

        # Precompute orthonormal DCT-II and DCT-III matrices (size F x F)
        self._DCT2: np.ndarray = self._build_dct2_ortho(self.F)
        self._DCT3: np.ndarray = self._DCT2.T  # orthonormal inverse

        # Build a small fixed projection bank P_k as diagonal linear maps (size F)
        # Use selected DCT-II columns as deterministic masks (linear, non-trainable)
        self._proj_bank: List[np.ndarray] = [
            self._normalize_vector(self._DCT2[:, 1].copy()),
            self._normalize_vector(self._DCT2[:, 3].copy()),
            self._normalize_vector(self._DCT2[:, 5].copy()),
            self._normalize_vector(self._DCT2[:, 7].copy()),
        ]

        # LFSR ±1 masks with large, pairwise-coprime periods
        # m=13 => 8191, m=17 => 131071, m=19 => 524287
        self._seq_y: np.ndarray = self._generate_lfsr(m=13, taps=[12, 10, 7, 0])
        self._seq_z: np.ndarray = self._generate_lfsr(m=17, taps=[16, 2])
        self._seq_p: np.ndarray = self._generate_lfsr(m=19, taps=[18, 4, 1, 0])
        self._Ly: int = int(self._seq_y.size)
        self._Lz: int = int(self._seq_z.size)
        self._Lp: int = int(self._seq_p.size)

    # -------------------------
    # Classical helpers
    # -------------------------
    def _build_dct2_ortho(self, N: int) -> np.ndarray:
        M = np.zeros((N, N), dtype=float)
        s0 = np.sqrt(1.0 / N)
        s = np.sqrt(2.0 / N)
        for i in range(N):
            M[i, 0] = s0
            for j in range(1, N):
                M[i, j] = s * np.cos(np.pi * (i + 0.5) * j / N)
        return M

    def _normalize_vector(self, v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return v if n == 0.0 else (v / n)

    def _generate_lfsr(self, m: int, taps: List[int]) -> np.ndarray:
        # Zero-based taps; length 2^m - 1; output mapped to ±1
        length = (1 << m) - 1
        reg = [1] * m  # non-zero seed
        out = np.empty(length, dtype=int)
        for t in range(length):
            out[t] = reg[-1]
            fb = 0
            for idx in taps:
                fb ^= reg[idx]
            # shift right, insert feedback at left
            reg[1:] = reg[:-1]
            reg[0] = fb
        out = np.where(out == 1, 1, -1)
        return out.astype(int)

    def _s_mask(self, channel: str, b: int, q: int) -> int:
        # tile by (b * Q + q)
        idx_base = (b * self.n_qubits + (q % self.n_qubits))
        if channel == 'y':
            return int(self._seq_y[idx_base % self._Ly])
        if channel == 'z':
            return int(self._seq_z[idx_base % self._Lz])
        return int(self._seq_p[idx_base % self._Lp])

    def _I(self, i: int) -> int:
        # index map into input coordinates (mod F)
        return i % self.F

    def _sigma_index(self, b: int, q: int) -> int:
        q_mod = q % self.F
        return (self._r * q_mod + self._t + b * self._Delta) % self.F

    def _tau_index(self, b: int, q: int) -> int:
        # neighbor-aligned Z index progression
        q_mod = q % self.F
        return (self._sigma_index(b, (q_mod + self._delta) % self.F) + (b * self._offset)) % self.F

    def _tauS_index(self, b: int, q: int) -> int:
        # parity-tail index progression
        return (self._tau_index(b, q) + (3 * b + 1)) % self.F

    def _alpha_p(self, b: int) -> float:
        return self.alpha_p_even if (b % 2) == 0 else self.alpha_p_odd

    def _pairs_for_block(self, b: int) -> List[Tuple[int, int]]:
        # CZ pairing pattern for block b
        pairs: List[Tuple[int, int]] = []
        if (b % 2) == 0:
            # even pairs: (0,1),(2,3),...
            for p in range(0, self.n_qubits - 1, 2):
                pairs.append((p, p + 1))
        else:
            # odd pairs: (1,2),(3,4),...
            for p in range(1, self.n_qubits - 1, 2):
                pairs.append((p, p + 1))
        return pairs

    def _tail_for_pair(self, b: int, pair: Tuple[int, int]) -> int:
        # anchor tail on CZ partner (right on even b, left on odd b)
        a, c = pair
        return (c if (b % 2) == 0 else a)

    def _w_size(self, b: int) -> int:
        # support sizes cycle 2,3,5
        return [2, 3, 5][b % 3]

    # -------------------------
    # Parity compute helpers (nearest-neighbor trees on a ring)
    # -------------------------
    def _idx_left(self, q: int, k: int = 1) -> int:
        return (q - k) % self.n_qubits

    def _idx_right(self, q: int, k: int = 1) -> int:
        return (q + k) % self.n_qubits

    def _parity_compute_tree(self, tail: int, w: int) -> List[Tuple[int, int]]:
        # returns the list of CNOT(control->target) to compute parity onto tail
        # w in {2,3,5}; supports are contiguous around the tail, anchored on its CZ partner
        ops: List[Tuple[int, int]] = []
        if w == 2:
            # control is CZ partner (adjacent)
            # partner is immediate neighbor toward the pair
            # Determine partner by which adjacent belongs to the pair
            left = self._idx_left(tail)
            right = self._idx_right(tail)
            # choose the neighbor that forms a pair with tail in either even/odd pairing
            # If tail is even index -> pair with left (even pairs), else with right (odd pairs)
            # Robust rule: pick the adjacent with smaller index for determinism
            partner = left if min(left, tail) % 2 == 0 else right
            ops.append((partner, tail))
        elif w == 3:
            ops.append((self._idx_left(tail, 1), tail))
            ops.append((self._idx_right(tail, 1), tail))
        else:  # w == 5
            # Balanced NN reduction from distance-2 via distance-1 into tail
            l2, l1 = self._idx_left(tail, 2), self._idx_left(tail, 1)
            r1, r2 = self._idx_right(tail, 1), self._idx_right(tail, 2)
            # compute phase
            ops.append((l2, l1))
            ops.append((r2, r1))
            ops.append((l1, tail))
            ops.append((r1, tail))
        return ops

    def _parity_uncompute_tree(self, tail: int, w: int) -> List[Tuple[int, int]]:
        ops: List[Tuple[int, int]] = []
        if w == 2:
            left = self._idx_left(tail)
            right = self._idx_right(tail)
            partner = left if min(left, tail) % 2 == 0 else right
            ops.append((partner, tail))
        elif w == 3:
            ops.append((self._idx_right(tail, 1), tail))
            ops.append((self._idx_left(tail, 1), tail))
        else:  # w == 5
            l2, l1 = self._idx_left(tail, 2), self._idx_left(tail, 1)
            r1, r2 = self._idx_right(tail, 1), self._idx_right(tail, 2)
            ops.append((r1, tail))
            ops.append((l1, tail))
            ops.append((r2, r1))
            ops.append((l2, l1))
        return ops

    # -------------------------
    # Block transform selector
    # -------------------------
    def _block_transform(self, b: int, x_norm: np.ndarray) -> np.ndarray:
        # produce y_b of length F according to schedule: DCT-II, DCT-III, then P_k masks
        mode = b % (2 + len(self._proj_bank))
        if mode == 0:
            y = self._DCT2 @ x_norm
        elif mode == 1:
            y = self._DCT3 @ x_norm
        else:
            v = self._proj_bank[mode - 2]
            y = v * x_norm  # diagonal projection mask (linear)
        return self.Dp_diag * y

    # -------------------------
    # Quantum circuit
    # -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.size == self.F, "Input x must have shape (80,)"

        # linear normalization and diagonal scaling
        x_center = x - 0.5
        x_norm = x_center / self.R_bound  # in approx [-1,1]
        Dx = self.D_diag * x_norm

        for b in range(self.F):
            # per-qubit local embeddings with LFSR signs and modular tiling
            for q in range(self.n_qubits):
                idx_y = self._I(self._sigma_index(b, q))
                idx_z = self._I(self._tau_index(b, q))
                sy = float(self._s_mask('y', b, q))
                sz = float(self._s_mask('z', b, q))
                theta_y = float(self.alpha_y * sy * Dx[idx_y])
                theta_z = float(self.alpha_z * sz * Dx[idx_z])
                qml.RY(phi=theta_y, wires=q)
                qml.RZ(phi=theta_z, wires=q)

            # parity inputs from block transform
            yb = self._block_transform(b, x_norm)
            alpha_p = self._alpha_p(b)

            # strict pair-contiguous parity per CZ pair, tail anchored on partner
            w_size = self._w_size(b)
            for pair in self._pairs_for_block(b):
                tail = self._tail_for_pair(b, pair)
                # compute tree
                for ctrl, tgt in self._parity_compute_tree(tail, w_size):
                    qml.CNOT(wires=[ctrl, tgt])
                sp = float(self._s_mask('p', b, tail))
                idx_p = self._I(self._tauS_index(b, tail))
                theta_p = float(alpha_p * sp * yb[idx_p])
                qml.RZ(phi=theta_p, wires=tail)
                # uncompute
                for ctrl, tgt in self._parity_uncompute_tree(tail, w_size):
                    qml.CNOT(wires=[ctrl, tgt])

            # scrambler sandwich: C_b E_b^{CZ} C_b^†
            # C_b: alternate H on even wires for odd b
            if (b % 2) == 1:
                for q in range(self.n_qubits):
                    if (q % 2) == 0:
                        qml.Hadamard(wires=q)

            # E_b^{CZ}: two sublayers, order depends on b parity
            if (b % 2) == 0:
                for p in range(0, self.n_qubits - 1, 2):
                    qml.CZ(wires=[p, p + 1])
                for p in range(1, self.n_qubits - 1, 2):
                    qml.CZ(wires=[p, p + 1])
            else:
                for p in range(1, self.n_qubits - 1, 2):
                    qml.CZ(wires=[p, p + 1])
                for p in range(0, self.n_qubits - 1, 2):
                    qml.CZ(wires=[p, p + 1])

            if (b % 2) == 1:
                for q in range(self.n_qubits):
                    if (q % 2) == 0:
                        qml.Hadamard(wires=q)

            # Post-block SWAPOut permutation W_b (diversify adjacency)
            if (b % 2) == 0:
                for p in range(0, self.n_qubits - 1, 2):
                    qml.SWAP(wires=[p, p + 1])
            else:
                for p in range(1, self.n_qubits - 1, 2):
                    qml.SWAP(wires=[p, p + 1])

            # tiny, x-independent RZ to break exact symmetries
            if self.n_qubits > 0:
                qml.RZ(phi=self.eps_phase, wires=(b % self.n_qubits))
