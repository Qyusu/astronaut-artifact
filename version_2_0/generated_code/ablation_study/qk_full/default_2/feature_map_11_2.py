import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class TwoH_OPS_HLC_Latin_PB3_ZXZ(BaseFeatureMap):
    """2H-OPS-HLC-Latin-PB3-ZXZ Feature Map.

    Deterministic two-head OPS with ZXZ micro-blocks per slot, separable V-tensor
    (c * b * w_basis) with canonical f=5 sparse support, layer-wise rotated slot
    assignment, and a fixed entangler schedule cycling ring, distance-2, stride-3.

    Works for any number of qubits; defaults tuned for n_qubits=10 noiseless sim.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of layers (depth). Defaults to 10.
        f (int, optional): support size per slot (sparsity). Defaults to 5.
        entangle (bool, optional): whether to apply entanglers. Defaults to True.
        permute (bool, optional): apply logical rotation (implicit, no SWAPs). Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 10,
        f: int = 5,
        entangle: bool = True,
        permute: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.f: int = int(max(1, f))
        self.entangle: bool = bool(entangle)
        self.permute: bool = bool(permute)

        # dataset feature dimension (fixed by PCA compress)
        self.N: int = 80

        # canonical ZXZ micro-weights
        self.c_vec: np.ndarray = np.array([0.50, 1.00, 0.75], dtype=float)  # for [Z, X, Z]
        w_basis_raw = np.array([1.0, 0.0, -1.0, 1.0, 0.0], dtype=float)
        if self.f != 5:
            # extend deterministically for general f using repeating sparse pattern [1,0,-1,1,0]
            pat = np.array([1.0, 0.0, -1.0, 1.0, 0.0], dtype=float)
            w = np.tile(pat, int(np.ceil(self.f / 5)))[: self.f]
            w_basis_raw = w
        self.w_basis: np.ndarray = w_basis_raw.copy()
        nz = np.count_nonzero(self.w_basis)
        if nz > 0:
            self.w_basis = self.w_basis / np.sqrt(np.sum(self.w_basis**2))
        else:
            self.w_basis = self.w_basis  # all zeros (degenerate); angles become zero

        # per-layer ZXZ scaling sequence (deterministic): cycle [pi, pi/sqrt(2), pi/sqrt(2)]
        self.gamma_seq: np.ndarray = np.array([
            (np.pi if (l % 3 == 0) else (np.pi / np.sqrt(2.0))) for l in range(self.layers)
        ], dtype=float)

        # build deterministic banks from DCT-II and Paley-like seeds via QR (positive diag)
        A_dct: np.ndarray = self._dct2_matrix(self.N)
        A_paley: np.ndarray = self._paley_like_matrix(self.N)
        self.Qz: np.ndarray = self._qr_positive(A_dct)
        self.Qx: np.ndarray = self._qr_positive(A_paley)

        # precompute slot supports and V tensors per head for fast runtime evaluation
        self.supports: List[List[np.ndarray]]
        self.supports, self.Vz, self.Vx = self._precompute_slot_data()

    # ---------------------------- helpers ----------------------------
    def _dct2_matrix(self, N: int) -> np.ndarray:
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        M = np.cos(np.pi * (n + 0.5) * k / N)
        alpha = np.sqrt(2.0 / N) * np.ones((N, 1))
        alpha[0, 0] = 1.0 / np.sqrt(N)
        return alpha * M

    def _paley_like_matrix(self, N: int) -> np.ndarray:
        # Walsh/Paley-inspired ±1 with deterministic harmonic tilt
        mat = np.empty((N, N), dtype=float)
        for r in range(N):
            for c in range(N):
                parity = bin((r + 1) & (c + 1)).count("1") % 2
                mat[r, c] = -1.0 if parity == 1 else 1.0
        # small tilt to diversify columns
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        tilt = 0.20 * np.cos(2.0 * np.pi * (k + 1) * (n + 1) / (N + 1))
        return mat + tilt

    def _qr_positive(self, A: np.ndarray) -> np.ndarray:
        Q, R = np.linalg.qr(A)
        d = np.sign(np.diag(R))
        d[d == 0] = 1.0
        return Q * d[np.newaxis, :]

    def _precompute_slot_data(self) -> Tuple[List[List[np.ndarray]], np.ndarray, np.ndarray]:
        L = self.layers
        Qw = self.n_qubits
        f = self.f
        inv_sqrt_f = 1.0 / np.sqrt(float(f))

        supports: List[List[np.ndarray]] = [[None for _ in range(Qw)] for _ in range(L)]
        # V tensors: shape (L, Q, 3, f)
        Vz = np.zeros((L, Qw, 3, f), dtype=float)
        Vx = np.zeros((L, Qw, 3, f), dtype=float)

        for l in range(L):
            for q in range(Qw):
                # central index and f-support spaced by Qw (wrap mod N)
                j0 = (l * Qw + q) % self.N
                supp = (j0 + np.arange(f) * Qw) % self.N
                supports[l][q] = supp.astype(int)

                # select bank rows deterministically
                r_idx = (l * Qw + q) % self.N
                # coefficients b_s are entries of the bank row at support indices
                b_z = self.Qz[r_idx, supp]
                b_x = self.Qx[r_idx, supp]

                # separable V: c_i * b_s * w_basis_s / sqrt(f)
                for i in range(3):
                    Vz[l, q, i, :] = self.c_vec[i] * b_z * self.w_basis * inv_sqrt_f
                    Vx[l, q, i, :] = self.c_vec[i] * b_x * self.w_basis * inv_sqrt_f

        return supports, Vz, Vx

    def _entangler_edges(self, Qw: int, pat: int, offset: int) -> List[Tuple[int, int]]:
        if Qw < 2:
            return []
        # logical rotation by offset without explicit swaps
        order = [((i + offset) % Qw) for i in range(Qw)]
        edges: List[Tuple[int, int]] = []
        if pat == 0:  # ring (distance 1)
            for i in range(Qw):
                a = order[i]
                b = order[(i + 1) % Qw]
                edges.append((a, b))
        elif pat == 1:  # distance 2
            for i in range(Qw):
                a = order[i]
                b = order[(i + 2) % Qw]
                edges.append((a, b))
        else:  # stride 3 ("coprime-3" style)
            stride = 3 % Qw
            if stride == 0:
                stride = 1
            for i in range(Qw):
                a = order[i]
                b = order[(i + stride) % Qw]
                edges.append((a, b))
        # deduplicate symmetrical pairs
        uniq = []
        seen = set()
        for a, b in edges:
            key = (min(a, b), max(a, b))
            if key not in seen and a != b:
                seen.add(key)
                uniq.append((a, b))
        return uniq

    # ---------------------------- circuit ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # input prep
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.N:
            raise ValueError(f"Expected x shape ({self.N},), got {x.shape}")
        xt = x - 0.5

        Qw = self.n_qubits
        L = self.layers

        # optional input Hadamards for balanced superposition
        for w in range(Qw):
            qml.Hadamard(wires=w)

        # layered application
        for l in range(L):
            gamma = float(self.gamma_seq[l])
            offset = (l % Qw) if self.permute else 0
            head_z = (l % 2 == 0)  # alternate heads by layer

            for q in range(Qw):
                wire = (q + offset) % Qw
                supp = self.supports[l][q]
                xs = xt[supp]

                if head_z:
                    V = self.Vz[l, q]
                else:
                    V = self.Vx[l, q]

                th1 = gamma * float(np.dot(xs, V[0]))
                th2 = gamma * float(np.dot(xs, V[1]))
                th3 = gamma * float(np.dot(xs, V[2]))

                # ZXZ micro-block
                qml.RZ(phi=th1, wires=wire)
                qml.RX(phi=th2, wires=wire)
                qml.RZ(phi=th3, wires=wire)

            # entangler pattern per layer
            if self.entangle:
                pat = l % 3  # 0: ring, 1: dist-2, 2: stride-3
                for a, b in self._entangler_edges(Qw, pat, offset):
                    qml.CZ(wires=[a, b])
