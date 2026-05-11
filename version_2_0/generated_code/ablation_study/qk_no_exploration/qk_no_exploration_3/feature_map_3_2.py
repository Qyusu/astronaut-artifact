import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List, Tuple
import math


class TriScatBPCAXYV3FeatureMap(BaseFeatureMap):
    """TriScat-BPC-AXY-v3: Coverage-aware Adaptive Triadic Scattering.

    Implements layered feature encoding with:
      - U_Z single-qubit linear encoders using orthonormal bases (DCT-II and seeded Haar Q)
      - Pairwise AXY entanglers (cycle XX/YY/ZZ) with linear angles
      - Disjoint triadic ZZZ scattering via MultiRZ, scheduled from a deterministic triad bank
      - Mixing CZ ring and per-layer wire permutation

    Design goals:
      - Deterministic, non-trainable, scalable to any n_qubits and feature dimension N
      - Coverage-aware triad bank sized by a target coverage fraction
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 10,
        beta: float = 0.2,
        basis: str = "mix",  # {'mix','dct','haar'}
        seed: int = 1337,
        bank_coverage_p: float = 0.6,
        triad_period: int = 1,
        enable_pairs: bool = True,
        add_mixing: bool = True,
    ) -> None:
        """Initialize the TriScat-BPC-AXY-v3 feature map class.

        Args:
            n_qubits (int): number of qubits
            n_layers (int, optional): number of layers (depth). Defaults to 10.
            beta (float, optional): direct coordinate injection strength for U_Z. Defaults to 0.2.
            basis (str, optional): basis rule for encoders ('mix' alternates DCT/Haar). Defaults to 'mix'.
            seed (int, optional): deterministic seed. Defaults to 1337.
            bank_coverage_p (float, optional): target coverage fraction for triad bank. Defaults to 0.6.
            triad_period (int, optional): apply triad layer every 'triad_period' layers. Defaults to 1.
            enable_pairs (bool, optional): include pairwise AXY entanglers. Defaults to True.
            add_mixing (bool, optional): include a CZ ring mixer per layer. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(n_layers)
        self.beta: float = float(beta)
        self.basis: str = str(basis).lower()
        self.seed: int = int(seed)
        self.bank_coverage_p: float = float(bank_coverage_p)
        self.triad_period: int = max(1, int(triad_period))
        self.enable_pairs: bool = bool(enable_pairs)
        self.add_mixing: bool = bool(add_mixing)

        # Fixed constants (not exposed as init args)
        self._tau_shift: int = 17  # index shift for beta term
        self._offset_a: int = 3    # coprime offsets for row scheduling
        self._offset_b_step: int = 7
        self._pair_axis_cycle: Tuple[str, str, str] = ("xx", "yy", "zz")
        self._MAX_BANK_SIZE: int = 512

        # Lazily initialized per feature dimension N
        self._N: Optional[int] = None
        self._DCT: Optional[np.ndarray] = None
        self._HAAR: Optional[np.ndarray] = None
        self._phi_rows: Optional[np.ndarray] = None  # (L, n)
        self._s_phi: Optional[float] = None
        self._s_gamma: Optional[float] = None
        self._s3: Optional[float] = None
        self._bank: Optional[List[List[Tuple[int, int, int]]]] = None  # triad bank layers
        self._row_strides: Optional[np.ndarray] = None  # (L,)
        self._row_offsets: Optional[np.ndarray] = None  # (L,)
        self._R0: Optional[np.ndarray] = None  # (n,)

    # ------------------------- Utilities -------------------------
    @staticmethod
    def _dct2_orthonormal(N: int) -> np.ndarray:
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        M = np.cos(np.pi * (n + 0.5) * k / N)
        M[0, :] *= 1.0 / np.sqrt(N)
        if N > 1:
            M[1:, :] *= np.sqrt(2.0 / N)
        return M

    def _haar_orthonormal(self, N: int) -> np.ndarray:
        rng_seed = int(((self.seed ^ 0x5DEECE66D) & 0xFFFFFFFF))
        rng = np.random.RandomState(rng_seed)
        G = rng.normal(loc=0.0, scale=1.0, size=(N, N))
        Q, R = np.linalg.qr(G)
        # make Q deterministic (positive diag in R)
        sign = np.sign(np.diag(R))
        sign[sign == 0.0] = 1.0
        Q = Q * sign
        return Q

    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    @classmethod
    def _coprime(cls, a: int, b: int) -> bool:
        return cls._gcd(a, b) == 1

    # ------------------------- Triad bank -------------------------
    def _comb(self, n: int, k: int) -> int:
        return math.comb(n, k)

    def _make_triad_bank(self) -> List[List[Tuple[int, int, int]]]:
        n = self.n_qubits
        per_layer = n // 3
        if per_layer <= 0:
            return []
        total_triples = self._comb(n, 3)
        target_layers = int(math.ceil(self.bank_coverage_p * total_triples / per_layer))
        target_layers = min(max(1, target_layers), self._MAX_BANK_SIZE)
        bank: List[List[Tuple[int, int, int]]] = []
        used = set()
        # deterministic generation with greedy preference for unseen triples
        for Lidx in range(target_layers):
            layer_triples: List[Tuple[int, int, int]] = []
            stride = (2 * Lidx + 1) % n
            if stride == 0 or not self._coprime(stride, n):
                stride = 1
            start = (3 * Lidx + 1) % n
            order = [(start + m * stride) % n for m in range(n)]
            # form disjoint triples by consecutive groups
            for t in range(0, n - 2, 3):
                a, b, c = order[t], order[(t + 1) % n], order[(t + 2) % n]
                tri = tuple(sorted((a, b, c)))
                if tri in used and len(layer_triples) < per_layer:
                    # try a rotated candidate to escape duplicates
                    a2 = order[(t + 1) % n]
                    b2 = order[(t + 3) % n]
                    c2 = order[(t + 5) % n]
                    tri2 = tuple(sorted((a2, b2, c2)))
                    if tri2 not in used:
                        tri = tri2
                if tri not in used:
                    used.add(tri)
                    layer_triples.append(tri)
                if len(layer_triples) >= per_layer:
                    break
            # if not enough unique triples, fill remaining deterministically (allow reuse)
            t2 = 0
            while len(layer_triples) < per_layer and t2 + 2 < n:
                tri = tuple(sorted((order[t2], order[(t2 + 1) % n], order[(t2 + 2) % n])))
                layer_triples.append(tri)
                t2 += 3
            bank.append(layer_triples)
        return bank

    # ------------------------- Row scheduling -------------------------
    def _build_row_schedules(self, N: int) -> None:
        L = self.n_layers
        n = self.n_qubits
        rng_seed = int(((self.seed ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFF))
        rng = np.random.RandomState(rng_seed)
        # strides per layer, coprime with N; offsets per layer
        strides = np.zeros(L, dtype=int)
        offsets = np.zeros(L, dtype=int)
        for l in range(L):
            # draw a stride coprime with N
            s = int(rng.randint(1, max(2, N)))
            while not self._coprime(s, N):
                s = int(rng.randint(1, max(2, N)))
            strides[l] = s % N
            offsets[l] = (self._offset_a * l + self._offset_b_step * (1 + (l % 5))) % N
        # initial row anchors per qubit
        R0 = np.array([int(np.floor(q * N / max(1, n))) for q in range(n)], dtype=int)
        R0 = (R0 + int(self.seed % max(1, N))) % N
        # build phi_rows
        phi_rows = np.zeros((L, n), dtype=int)
        for l in range(L):
            for q in range(n):
                phi_rows[l, q] = (R0[q] + l * strides[l] + offsets[l]) % N
        self._row_strides = strides
        self._row_offsets = offsets
        self._R0 = R0
        self._phi_rows = phi_rows

    # ------------------------- Precompute -------------------------
    def _ensure_precomputed(self, x: np.ndarray) -> None:
        N = int(x.shape[0])
        if self._N == N and self._phi_rows is not None:
            return
        # bases
        DCT = self._dct2_orthonormal(N)
        HAAR = self._haar_orthonormal(N)
        self._DCT = DCT
        self._HAAR = HAAR
        # schedules
        self._build_row_schedules(N)
        assert self._phi_rows is not None
        # scaling s_phi: bound max |phi| <= ~pi/3 with headroom
        L, n = self.n_layers, self.n_qubits
        max_l1 = 0.0
        for l in range(L):
            base = self._select_base(l)
            for q in range(n):
                r = int(self._phi_rows[l, q])
                max_l1 = max(max_l1, float(np.sum(np.abs(base[r]))))
        self._s_phi = (np.pi / 3.0) / max(1e-12, max_l1) * 0.9
        # pair scale s_gamma and triad scale s3
        self._s_gamma = (np.pi / (6.0 * np.sqrt(float(self.n_qubits)))) * 0.9
        self._s3 = (np.pi / (8.0 * np.sqrt(float(self.n_qubits))))
        # triad bank
        self._bank = self._make_triad_bank()
        self._N = N

    # ------------------------- Basis selection -------------------------
    def _select_base(self, l: int) -> np.ndarray:
        assert self._DCT is not None and self._HAAR is not None
        if self.basis == "dct":
            return self._DCT
        if self.basis == "haar":
            return self._HAAR
        # mix: alternate
        return self._DCT if (l % 2 == 0) else self._HAAR

    def _select_pair_base(self, l: int) -> np.ndarray:
        # use opposite base for pairs to diversify
        assert self._DCT is not None and self._HAAR is not None
        if self.basis == "dct":
            return self._DCT
        if self.basis == "haar":
            return self._HAAR
        return self._HAAR if (l % 2 == 0) else self._DCT

    def _perm_wire(self, l: int, q: int) -> int:
        # deterministic layer-wise permutation
        return (q + l) % self.n_qubits

    # ------------------------- Quantum circuit -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # sanitize inputs to avoid invalid/overflow in dot products
        x = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

        self._ensure_precomputed(x)
        assert self._phi_rows is not None and self._s_phi is not None
        assert self._s_gamma is not None and self._s3 is not None
        N = int(self._N)
        L = self.n_layers
        n = self.n_qubits

        # Initial Hadamards
        for w in range(n):
            qml.Hadamard(wires=w)

        # Layers
        for l in range(L):
            base_enc = self._select_base(l)
            base_pair = self._select_pair_base(l)

            # U_Z encoders
            for q in range(n):
                w_phys = self._perm_wire(l=l, q=q)
                r = int(self._phi_rows[l, q])
                a_dot = float(np.dot(base_enc[r], x))
                inj = float(x[(r + self._tau_shift) % N])
                phi = float(self._s_phi * a_dot + self.beta * inj)
                qml.RZ(phi=phi, wires=w_phys)

            # Mixing layer (CZ ring)
            if self.add_mixing:
                for q in range(n):
                    wi = self._perm_wire(l=l, q=q)
                    wj = self._perm_wire(l=l, q=(q + 1) % n)
                    if wi != wj:
                        qml.CZ(wires=[wi, wj])

            # Pairwise AXY entanglers
            if self.enable_pairs:
                axis = self._pair_axis_cycle[l % len(self._pair_axis_cycle)]
                for q in range(n):
                    qi = q
                    qj = (q + 1) % n
                    wi = self._perm_wire(l=l, q=qi)
                    wj = self._perm_wire(l=l, q=qj)
                    ri = int(self._phi_rows[l, qi])
                    rj = int(self._phi_rows[l, qj])
                    pi = float(np.dot(base_pair[ri], x))
                    pj = float(np.dot(base_pair[rj], x))
                    parity = 1.0 if ((l + q) % 2 == 1) else -1.0  # +/- pattern
                    gamma = float(self._s_gamma * (pi - parity * pj) / np.sqrt(2.0))
                    angle = 2.0 * gamma
                    if axis == "xx":
                        qml.IsingXX(phi=angle, wires=[wi, wj])
                    elif axis == "yy":
                        qml.IsingYY(phi=angle, wires=[wi, wj])
                    else:
                        qml.IsingZZ(phi=angle, wires=[wi, wj])

            # Triadic ZZZ scattering via bank schedule
            if self._bank and (l % self.triad_period == 0):
                bank_idx = (l // self.triad_period) % len(self._bank)
                triads = self._bank[bank_idx]
                for (a, b, c) in triads:
                    wa = self._perm_wire(l=l, q=a)
                    wb = self._perm_wire(l=l, q=b)
                    wc = self._perm_wire(l=l, q=c)
                    ra = int(self._phi_rows[l, a])
                    rb = int(self._phi_rows[l, b])
                    rc = int(self._phi_rows[l, c])
                    da = float(np.dot(base_enc[ra], x))
                    db = float(np.dot(base_enc[rb], x))
                    dc = float(np.dot(base_enc[rc], x))
                    eta = float(self._s3 * (da + db + dc) / np.sqrt(3.0))
                    qml.MultiRZ(theta=2.0 * eta, wires=[wa, wb, wc])

        # No measurements here; this is a pure state-preparation feature map.
