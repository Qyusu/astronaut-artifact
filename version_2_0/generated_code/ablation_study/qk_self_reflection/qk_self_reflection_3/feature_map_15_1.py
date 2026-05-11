import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import sqrt, pi
from typing import List


class OGPSxP235CZB80PreSWAPPLFSRDNormFeatureMap(BaseFeatureMap):
    """OGP-Sx-P235-CZ-B80-PreSWAP-PLFSR-DNorm feature map.

    A device-independent, block-structured feature map implementing linear embeddings with
    LFSR sign masking, parity-compute tails, pre-CZ alignment swaps, and CZ scrambler sandwich.

    This implementation is independent of n_qubits and works for any qubit count.
    Defaults target a 10-qubit noiseless simulator.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core attributes
        self.n_qubits: int = n_qubits

        # logical feature ring size
        self.F: int = 80

        # indexing constants (coprime with F)
        self._r: int = 13
        self._Delta: int = 29
        self._t: int = 7
        self._delta: int = 17
        self._delta_p: int = 23
        self._r_s: int = 11

        # rotation scales (fixed, non-trainable)
        self.alpha_y: float = np.pi / 2.0
        self.alpha_z: float = np.pi / (2.0 * np.sqrt(2.0))
        phi: float = (1.0 + np.sqrt(5.0)) / 2.0
        self.alpha_p_even: float = np.pi / phi
        self.alpha_p_odd: float = np.pi / np.sqrt(7.0)

        # small x-independent phase for numerical stability (negligible magnitude)
        self.eps_phase: float = 1.0e-5

        # default linear normalization (robust fallback): center around 0.5
        # Users can pre-normalize externally; here we keep D and D_p as identity
        self.D_diag: np.ndarray = np.ones(self.F, dtype=float)
        self.Dp_diag: np.ndarray = np.ones(self.F, dtype=float)

        # precompute classical transforms S_b
        self._S_even: np.ndarray = self._build_dct2_ortho(self.F)
        self._S_odd: np.ndarray = self._build_block_hadamard(self.F)

        # LFSR sequences with pairwise coprime periods
        # L_y = 2^13 - 1 = 8191, L_z = 2^11 - 1 = 2047, L_p = 2^12 - 1 = 4095
        self._seq_y: np.ndarray = self._generate_lfsr(m=13, taps=[12, 11, 10, 7])  # zero-based taps
        self._seq_z: np.ndarray = self._generate_lfsr(m=11, taps=[10, 8])
        self._seq_p: np.ndarray = self._generate_lfsr(m=12, taps=[11, 5, 3, 0])
        self._Ly: int = self._seq_y.size
        self._Lz: int = self._seq_z.size
        self._Lp: int = self._seq_p.size

    # -------------------------
    # Helpers: classical pieces
    # -------------------------
    def _build_dct2_ortho(self, N: int) -> np.ndarray:
        """Build DCT-II orthonormal matrix of size N x N (no SciPy dependency)."""
        M = np.zeros((N, N), dtype=float)
        scale0 = np.sqrt(1.0 / N)
        scale = np.sqrt(2.0 / N)
        for i in range(N):
            M[i, 0] = scale0
            for j in range(1, N):
                M[i, j] = scale * np.cos(np.pi * (i + 0.5) * j / N)
        return M

    def _hadamard(self, n: int) -> np.ndarray:
        """Sylvester-Hadamard for power-of-two n, normalized to be orthonormal."""
        assert n > 0 and ((n & (n - 1)) == 0), "n must be a power of two"
        H = np.array([[1.0]], dtype=float)
        base = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=float)
        k = 1
        while k < n:
            H = np.kron(H, base)
            k *= 2
        return H / np.sqrt(n)

    def _build_block_hadamard(self, N: int) -> np.ndarray:
        """Block-diagonal orthonormal Walsh-Hadamard covering N=64+16 dimensions."""
        assert N == 80, "This design expects F=80"
        H64 = self._hadamard(64)
        H16 = self._hadamard(16)
        M = np.zeros((N, N), dtype=float)
        M[:64, :64] = H64
        M[64:, 64:] = H16
        return M

    def _generate_lfsr(self, m: int, taps: List[int]) -> np.ndarray:
        """Generate maximal-length LFSR sequence of length 2^m-1 with given taps (zero-based)."""
        length = (1 << m) - 1
        reg = [1] * m  # nonzero seed
        out = np.empty(length, dtype=int)
        for t in range(length):
            out[t] = reg[-1]
            fb = 0
            for idx in taps:
                fb ^= reg[idx]
            # shift right, insert feedback bit at left
            reg[1:] = reg[:-1]
            reg[0] = fb
        # map {0,1} -> {-1,+1}
        out = np.where(out == 1, 1, -1)
        return out.astype(int)

    def _s_mask(self, channel: str, b: int, q: int) -> int:
        q_mod = q % self.F
        if channel == 'y':
            idx = (b * self.F + q_mod) % self._Ly
            return int(self._seq_y[idx])
        if channel == 'z':
            idx = (b * self.F + q_mod) % self._Lz
            return int(self._seq_z[idx])
        # 'p'
        idx = (b * self.F + q_mod) % self._Lp
        return int(self._seq_p[idx])

    def _sigma_index(self, b: int, q: int) -> int:
        q_mod = q % self.F
        return (self._r * q_mod + self._t + b * self._Delta) % self.F

    def _tau_index(self, b: int, q: int) -> int:
        q_mod = q % self.F
        if (b % 2) == 0:
            qn = (q_mod + 1) % self.F
            d_b = (b * self._delta) % self.F
            return (self._sigma_index(b, qn) + d_b) % self.F
        else:
            qn = (q_mod - 1) % self.F
            d_b = (b * self._delta_p) % self.F
            return (self._sigma_index(b, qn) + d_b) % self.F

    def _tauS_index(self, b: int, q: int) -> int:
        # support-aware parity index (deterministic modulo-F map)
        if (b % 2) == 0:
            return (self._sigma_index(b, q) + (3 * b + 1)) % self.F
        else:
            return (self._tau_index(b, q) + (5 * b + 2)) % self.F

    def _parity_support_size(self, b: int) -> int:
        return [2, 3, 5][b % 3]

    def _tail_indices(self, b: int) -> List[int]:
        # Even b: tails on odd wires; Odd b: tails on even wires
        if (b % 2) == 0:
            return [w for w in range(self.n_qubits) if (w % 2) == 1]
        else:
            return [w for w in range(self.n_qubits) if (w % 2) == 0]

    def _parity_controls(self, tail: int, w: int) -> List[int]:
        # symmetric nearest-neighbour controls around tail on a ring of Q wires
        Q = self.n_qubits
        if Q <= 1:
            return []
        if w == 2:
            cand = [(tail + 1) % Q]
        elif w == 3:
            cand = [(tail - 1) % Q, (tail + 1) % Q]
        else:  # w == 5
            cand = [
                (tail - 2) % Q,
                (tail - 1) % Q,
                (tail + 1) % Q,
                (tail + 2) % Q,
            ]
        # de-duplicate and ensure not equal to tail
        seen = set()
        controls = []
        for c in cand:
            if c != tail and c not in seen:
                seen.add(c)
                controls.append(c)
        return controls

    # -------------------------
    # Quantum circuit
    # -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # robust centering; D and D_p considered identity by default
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.size == self.F, "Input x must have shape (80,)"
        x_center = x - 0.5
        Dx = self.D_diag * x_center

        # iterate logical blocks b = 0..F-1
        for b in range(self.F):
            # per-qubit linear embeddings with LFSR signs
            for q in range(self.n_qubits):
                sy = self._s_mask('y', b, q)
                sz = self._s_mask('z', b, q)
                idx_y = self._sigma_index(b, q)
                idx_z = self._tau_index(b, q)
                theta_y = float(self.alpha_y * sy * Dx[idx_y])
                theta_z = float(self.alpha_z * sz * Dx[idx_z])
                qml.RY(phi=theta_y, wires=q)
                qml.RZ(phi=theta_z, wires=q)

            # parity inputs y_b via classical transform
            if (b % 2) == 0:
                Sx = self._S_even
            else:
                Sx = self._S_odd
            yb = (self.Dp_diag * (Sx @ x_center))  # length-80 vector

            # parity compute -> RZ on tail -> uncompute
            w_size = self._parity_support_size(b)
            tails = self._tail_indices(b)
            alpha_p = self.alpha_p_even if (b % 2) == 0 else self.alpha_p_odd

            for t in tails:
                ctrls = self._parity_controls(tail=t, w=w_size)
                # compute XOR on tail
                for c in ctrls:
                    qml.CNOT(wires=[c, t])
                sp = self._s_mask('p', b, t)
                idx_p = self._tauS_index(b, t)
                theta_p = float(alpha_p * sp * yb[idx_p])
                qml.RZ(phi=theta_p, wires=t)
                # uncompute
                for c in reversed(ctrls):
                    qml.CNOT(wires=[c, t])

            # Pre-CZ SWAP alignment (logical permutation applied on physical wires)
            if (b % 2) == 0:
                # pairs: (0,1), (2,3), ...
                for p in range(0, self.n_qubits - 1, 2):
                    qml.SWAP(wires=[p, p + 1])
            else:
                # shifted pairs: (1,2), (3,4), ...
                for p in range(1, self.n_qubits - 1, 2):
                    qml.SWAP(wires=[p, p + 1])

            # CZ scrambler sandwich C_b E_b^{CZ} C_b^
            # C_b: Hadamard on alternate wires for odd b; identity for even b
            if (b % 2) == 1:
                for q in range(self.n_qubits):
                    if (q % 2) == 0:
                        qml.Hadamard(wires=q)

            # E_b^{CZ}: two sublayers (even then odd pairs)
            for p in range(0, self.n_qubits - 1, 2):
                qml.CZ(wires=[p, p + 1])
            for p in range(1, self.n_qubits - 1, 2):
                qml.CZ(wires=[p, p + 1])

            # C_b^dagger (H is self-inverse)
            if (b % 2) == 1:
                for q in range(self.n_qubits):
                    if (q % 2) == 0:
                        qml.Hadamard(wires=q)

            # tiny constant offset on a negligible set of phase gates (x-independent)
            if self.n_qubits > 0:
                qml.RZ(phi=self.eps_phase, wires=(b % self.n_qubits))
