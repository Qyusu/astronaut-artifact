import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional
import math


class CDSAXY6v3FeatureMap(BaseFeatureMap):
    """CDS-AXY6 v3 feature map with deterministic distinctization, six-Pauli pair palette,
    and sparse triads. Linear, non-trainable encodings; scalable to any number of qubits.

    Core design:
      - Dense orthonormal row encoders via DCT-II (size equals input dimensionality F).
      - Distinctization when n_qubits > F: cyclic column shifts + deterministic sign masks.
      - Axis: single-qubit Z-rotations per layer; pairs use six-Pauli palette via PauliRot; triads use ZZZ.
      - Pair angles combine distinctized per-qubit projections with parity sign; triads sum three projections.

    Args:
        n_qubits (int): number of qubits.
        layers (int, optional): number of macrocycles (recommended 6). Defaults to 6.
        seed (int, optional): RNG seed for deterministic schedules and permutations. Defaults to 2027.
        triads_per_layer (int, optional): number of disjoint triads per layer (sparse). Defaults to 1.
        gamma_scale (float, optional): global multiplier for pairwise scale s_gamma (for light auto-tuning). Defaults to 1.25.
        use_triads (bool, optional): whether to include triadic ZZZ encoders. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 6,
        seed: int = 2027,
        triads_per_layer: int = 1,
        gamma_scale: float = 1.25,
        use_triads: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.layers: int = int(layers)
        self.seed: int = int(seed)
        self.triads_per_layer: int = int(triads_per_layer)
        self.gamma_scale: float = float(gamma_scale)
        self.use_triads: bool = bool(use_triads)

        # Internal state built on first call (depends on input dim F)
        self._built: bool = False
        self._F: Optional[int] = None

        # Distinctization constants
        self._alpha_shift: int = 13  # coprime to 80; works well in practice for general F too
        self._o_step: int = 7        # layer offset step

        # Encoders (filled lazily): matrices of shape (L, n_qubits, F)
        self._A_rows: Optional[np.ndarray] = None
        self._B_rows: Optional[np.ndarray] = None
        self._C_rows: Optional[np.ndarray] = None

        # Pair/triad schedules per layer
        self._pairs: List[List[Tuple[int, int]]] = []
        self._pair_paulis: List[List[str]] = []
        self._pair_parity: List[List[int]] = []
        self._triads: List[List[Tuple[int, int, int]]] = []

        # Angle scales (set after seeing F)
        self._s_phi: float = 0.0
        self._s_gamma: float = 0.0
        self._s_3: float = 0.0
        self._beta: float = 0.0  # small additive linear Z bias per layer/qubit

    # ------------------------ helpers: math & encoders ------------------------
    @staticmethod
    def _dct2_basis(N: int) -> np.ndarray:
        """Return orthonormal DCT-II basis matrix of size (N, N).
        Row k is frequency k; orthonormal under standard inner product.
        """
        n = np.arange(N)
        k = np.arange(N)[:, None]
        mat = np.cos(np.pi * (n + 0.5) * k / N)
        mat[0, :] = mat[0, :] * (1.0 / math.sqrt(N))
        mat[1:, :] = mat[1:, :] * math.sqrt(2.0 / N)
        return mat

    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    @classmethod
    def _coprime_stride(cls, F: int, start: int) -> int:
        s = max(1, start)
        while cls._gcd(s, F) != 1:
            s += 1
        return s

    def _distinctize(self, base_row: np.ndarray, l: int, q: int, r_idx: int, F: int) -> np.ndarray:
        """Apply cyclic column shift and deterministic ±1 sign mask for layer l, qubit q."""
        copy_idx = q // F
        p_offset = (r_idx + self._alpha_shift * copy_idx + (l * self._o_step)) % F
        shifted = np.roll(base_row, shift=int(p_offset))
        # sign mask: (-1)^{(j + l + q) mod 2}
        j = np.arange(F)
        sign = ((j + l + q) & 1) * 2 - 1  # values in {-1, +1}
        return shifted * sign

    def _build_rows(self, F: int) -> None:
        """Construct A/B/C distinctized row banks with deterministic row indexing per layer/qubit."""
        # Base orthonormal bank (DCT-II)
        D = self._dct2_basis(F)  # shape (F, F)
        n = self.n_qubits
        L = self.layers

        A_rows = np.zeros((L, n, F), dtype=float)
        B_rows = np.zeros((L, n, F), dtype=float)
        C_rows = np.zeros((L, n, F), dtype=float)

        for l in range(L):
            s_l = self._coprime_stride(F, start=2 * l + 1)
            o_l = (l * self._o_step) % F
            # Use three row indexings to diversify A/B/C
            for q in range(n):
                rA = int((o_l + s_l * q) % F)
                rB = int((o_l + (s_l + 2) * q + l) % F)
                rC = int((o_l + (s_l + 4) * q + 2 * l) % F)
                A_rows[l, q] = self._distinctize(D[rA], l=l, q=q, r_idx=rA, F=F)
                B_rows[l, q] = self._distinctize(D[rB], l=l, q=q, r_idx=rB, F=F)
                C_rows[l, q] = self._distinctize(D[rC], l=l, q=q, r_idx=rC, F=F)

        self._A_rows = A_rows
        self._B_rows = B_rows
        self._C_rows = C_rows

    def _build_schedules(self) -> None:
        """Build disjoint pairings and sparse triads per layer. Deterministic via seed."""
        n = self.n_qubits
        L = self.layers
        rng = np.random.RandomState(self.seed)

        palette = ["ZZ", "XX", "YY", "ZX", "XY", "YZ"]
        self._pairs = []
        self._pair_paulis = []
        self._pair_parity = []
        self._triads = []

        for l in range(L):
            # Layer-specific cyclic permutation
            order = np.arange(n)
            rng.shuffle(order)

            # Disjoint neighbor pairing under this permutation
            pairs_l: List[Tuple[int, int]] = []
            paulis_l: List[str] = []
            parity_l: List[int] = []
            for k in range(0, n - 1, 2):
                i = int(order[k])
                j = int(order[k + 1])
                if i == j:
                    continue
                pairs_l.append((i, j))
                paulis_l.append(palette[(l + k // 2) % len(palette)])
                parity_l.append((i + j + l) & 1)

            # Build a sparse set of disjoint triads from leftover wires first
            used = set([u for p in pairs_l for u in p])
            avail = [w for w in order if w not in used]
            triads_l: List[Tuple[int, int, int]] = []
            # Use available wires; if not enough, recycle from full order deterministically
            src = avail + [w for w in order if w in used]
            tcap = max(0, min(self.triads_per_layer, n // 3))
            idx = 0
            while len(triads_l) < tcap and idx + 2 < len(src):
                a, b, c = int(src[idx]), int(src[idx + 1]), int(src[idx + 2])
                if len({a, b, c}) == 3:
                    triads_l.append((a, b, c))
                idx += 3

            self._pairs.append(pairs_l)
            self._pair_paulis.append(paulis_l)
            self._pair_parity.append(parity_l)
            self._triads.append(triads_l)

    def _lazy_build(self, x_dim: int) -> None:
        if self._built and self._F == x_dim:
            return
        F = int(x_dim)
        self._F = F

        # Angle scales per formula (generalized to F):
        # s_phi = pi / (4 * sqrt(F)); s_gamma = pi / (8 * sqrt(2F)); s_3 = pi / (8 * sqrt(3F))
        self._s_phi = np.pi / (4.0 * math.sqrt(F))
        self._s_gamma = (np.pi / (8.0 * math.sqrt(2.0 * F))) * float(self.gamma_scale)
        self._s_3 = np.pi / (8.0 * math.sqrt(3.0 * F))
        # small additional linear bias term in Z rotations
        self._beta = 0.05 * self._s_phi

        # Build encoder rows and schedules
        self._build_rows(F)
        self._build_schedules()
        self._built = True

    # ------------------------------- circuit ---------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the CDS-AXY6 v3 feature map.
        The input data is a PCA80 sample (shape (80,)), but the map adapts to any F=len(x).

        Args:
            x (np.ndarray): input data shape (F,).
        """
        x = np.asarray(x, dtype=float).ravel()
        F = int(x.size)
        self._lazy_build(x_dim=F)
        assert self._A_rows is not None and self._B_rows is not None and self._C_rows is not None

        # Initial H^{\otimes n}
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # Macrocycles
        for l in range(self.layers):
            # Single-qubit Z rotations with distinctized linear functionals
            s_l = self._coprime_stride(F, start=2 * l + 1)
            o_l = (l * self._o_step) % F
            g_l = -1.0 if (l & 1) else 1.0
            for q in range(self.n_qubits):
                # phi = s_phi * <a_{l,q}, x> + g_l * beta * x_{tau}
                dot_a = float(np.dot(self._A_rows[l, q], x))
                tau = int((o_l + s_l * q) % F)
                phi = float(self._s_phi * dot_a + g_l * self._beta * x[tau])
                qml.RZ(phi=phi, wires=q)

            # Pairwise entanglers via PauliRot with six-Pauli palette
            pairs = self._pairs[l]
            paulis = self._pair_paulis[l]
            parity = self._pair_parity[l]
            for idx, (i, j) in enumerate(pairs):
                gi = float(np.dot(self._B_rows[l, i], x))
                gj = float(np.dot(self._B_rows[l, j], x))
                sign = -1.0 if (parity[idx] & 1) else 1.0
                gamma = float(self._s_gamma * (gi + sign * gj))
                pw = paulis[idx]
                qml.PauliRot(theta=2.0 * gamma, pauli_word=pw, wires=[i, j])

            # Sparse triads (ZZZ)
            if self.use_triads and self.triads_per_layer > 0 and self.n_qubits >= 3:
                for (i, j, k) in self._triads[l]:
                    ci = float(np.dot(self._C_rows[l, i], x))
                    cj = float(np.dot(self._C_rows[l, j], x))
                    ck = float(np.dot(self._C_rows[l, k], x))
                    eta = float(self._s_3 * (ci + cj + ck))
                    qml.PauliRot(theta=2.0 * eta, pauli_word="ZZZ", wires=[i, j, k])
