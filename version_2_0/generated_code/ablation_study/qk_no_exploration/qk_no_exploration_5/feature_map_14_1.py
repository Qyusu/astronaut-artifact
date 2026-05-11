import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional


class TriCycleLinSDACoptZXtile(BaseFeatureMap):
    """TriCycle-Lin-SD-ACopt+ZXtile feature map.

    Device-agnostic formal map with M=160 slots and deterministic prefix rotation.
    - Linear one-hot slot projection A with duplication and modular step 19.
    - Low-discrepancy multiplicative dithers (Sobol/Halton base-2 + golden-ratio scramble).
    - Single-qubit X/Z encodings followed by tiled two-qubit Pauli rotations (ZZ, XX, YY, XY, ZX).
    - Deterministic prefix rotation to mitigate exposure bias across calls.

    Args:
        n_qubits (int): number of qubits
        r_prefix (Optional[int], default=None): prefix rotation stride; if None, set to 37 (coprime with 160)
        prefix_rotation (bool, default=True): enable rotating prefix across calls
        ent_offsets (Optional[List[int]], default=None): list of coupling offsets; defaults to [1, 3, 5]
        alpha_X (float, default=0.20): single-qubit X encoding strength
        alpha_Z (float, default=0.18): single-qubit Z encoding strength
        alpha_xx (float, default=0.16): two-qubit XX encoding strength
        alpha_yy (float, default=0.14): two-qubit YY encoding strength
        alpha_zz (float, default=0.20): two-qubit ZZ encoding strength
        alpha_xy (float, default=0.10): two-qubit XY encoding strength
        alpha_zx (float, default=0.03): two-qubit ZX encoding strength
    """

    # Formal slot count and duplication step
    _M_SLOTS: int = 160
    _STEP_MOD_80: int = 19  # coprime with 80
    _DITHER_DELTA: float = 0.03
    _GOLDEN_RATIO: float = (1.0 + np.sqrt(5.0)) / 2.0

    def __init__(
        self,
        n_qubits: int,
        r_prefix: Optional[int] = None,
        prefix_rotation: bool = True,
        ent_offsets: Optional[List[int]] = None,
        alpha_X: float = 0.20,
        alpha_Z: float = 0.18,
        alpha_xx: float = 0.16,
        alpha_yy: float = 0.14,
        alpha_zz: float = 0.20,
        alpha_xy: float = 0.10,
        alpha_zx: float = 0.03,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.prefix_rotation: bool = bool(prefix_rotation)
        self.r_prefix: int = int(37 if r_prefix is None else r_prefix)
        # entangling offsets (will be filtered per device n)
        self.ent_offsets: List[int] = list([1, 3, 5] if ent_offsets is None else ent_offsets)
        # clip alphas to safety (alpha <= 0.25)
        self.alpha_X: float = float(min(alpha_X, 0.25))
        self.alpha_Z: float = float(min(alpha_Z, 0.25))
        self.alpha_xx: float = float(min(alpha_xx, 0.25))
        self.alpha_yy: float = float(min(alpha_yy, 0.25))
        self.alpha_zz: float = float(min(alpha_zz, 0.25))
        self.alpha_xy: float = float(min(alpha_xy, 0.25))
        self.alpha_zx: float = float(min(alpha_zx, 0.25))
        # internal deterministic call counter for prefix rotation
        self._call_count: int = 0

    # ------------------ helper generators ------------------
    @staticmethod
    def _van_der_corput_base2(k: int) -> float:
        """1D Sobol/Halton-like low-discrepancy in base-2 (van der Corput).
        k >= 1 -> (0,1).
        """
        v = 0.0
        denom = 1.0
        n = k
        while n > 0:
            denom *= 2.0
            v += (n & 1) / denom
            n >>= 1
        return v

    def _sobol_1d(self, k: int) -> float:
        # Deterministic low-discrepancy scalar; k>=1
        return self._van_der_corput_base2(k)

    def _slot_indices(self) -> np.ndarray:
        """Return the index map from slot k to original feature index in [0,80)."""
        idx = np.empty(self._M_SLOTS, dtype=int)
        # block 1: identity
        idx[:80] = np.arange(80, dtype=int)
        # block 2: modular step (1-based description -> adapt to 0-based)
        idx[80:] = (np.arange(80, dtype=int) * self._STEP_MOD_80) % 80
        return idx

    def _slot_values_with_dither(self, x: np.ndarray) -> np.ndarray:
        """Compute y_k = dithered slot value for all M slots.
        Dither: delta_k = 1 + Δ*(2*frac(phi*s_k)-1), s_k in Sobol-1D.
        """
        idx = self._slot_indices()
        base = x[idx]
        # dithers
        s = np.array([self._sobol_1d(k + 1) for k in range(self._M_SLOTS)], dtype=float)
        frac = np.mod(self._GOLDEN_RATIO * s, 1.0)
        delta = 1.0 + self._DITHER_DELTA * (2.0 * frac - 1.0)
        y = base * delta
        # clamp to [0, 1+Δ]
        y = np.clip(y, 0.0, 1.0 + self._DITHER_DELTA)
        return y

    def _prefix_start(self) -> int:
        if not self.prefix_rotation:
            return 0
        # ensure positive modulo M
        return int((self._call_count * (self.r_prefix % self._M_SLOTS)) % self._M_SLOTS)

    def _select_slots_for_device(self) -> List[int]:
        """Return the list of 2*n_qubits slot indices selected for this call."""
        width = 2 * self.n_qubits
        start = self._prefix_start()
        return [((start + t) % self._M_SLOTS) for t in range(width)]

    def _per_qubit_tiles(self, y_slots: np.ndarray, selected_slots: List[int]):
        """Map selected slots to qubits with two tiles per qubit.
        Returns:
            tile_vals: shape (n_qubits, 2) with zeros if missing
            tile_slots: shape (n_qubits, 2) integer slot ids (or -1 if missing)
        """
        nq = self.n_qubits
        tile_vals = np.zeros((nq, 2), dtype=float)
        tile_slots = -np.ones((nq, 2), dtype=int)
        for t, k in enumerate(selected_slots):
            q = t % nq
            tile = t // nq  # 0 or 1
            val = float(y_slots[k])
            tile_vals[q, tile] = val
            tile_slots[q, tile] = k
        return tile_vals, tile_slots

    def _filtered_offsets(self) -> List[int]:
        """Filter user offsets to valid unique offsets for current n_qubits."""
        n = self.n_qubits
        if n <= 1:
            return []
        offs = []
        seen = set()
        for d in self.ent_offsets:
            d_mod = int(abs(d)) % n
            if d_mod == 0:
                continue
            # reduce to minimal representative (handle symmetry of ring)
            if d_mod in seen:
                continue
            seen.add(d_mod)
            offs.append(d_mod)
        return offs

    def _ring_matching_pairs(self, n: int, d: int, parity: int) -> List[tuple]:
        """Disjoint pairs on an n-ring with step d using a parity seed.
        Greedy packing avoiding wire reuse within this layer.
        """
        used = [False] * n
        pairs = []
        for i in range(parity, n + parity, 1):
            a = i % n
            if used[a]:
                continue
            b = (a + d) % n
            if a == b or used[b]:
                continue
            pairs.append((a, b))
            used[a] = True
            used[b] = True
        return pairs

    # ------------------ feature map ------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Preprocess input
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.size == 80, "Input x must have shape (80,)"

        # Build dithered slot values (length M)
        y_slots = self._slot_values_with_dither(x)

        # Determine selected device prefix slots and map to qubits (two tiles per qubit)
        selected = self._select_slots_for_device()
        tile_vals, _ = self._per_qubit_tiles(y_slots, selected)

        # Single-qubit encoders: apply per tile on each qubit
        # angles: theta = 2*pi*alpha*value, with value in [0, 1+Δ] then clipped to 1 to satisfy safety
        v0 = np.minimum(1.0, tile_vals[:, 0])
        v1 = np.minimum(1.0, tile_vals[:, 1])
        for q in range(self.n_qubits):
            if v0[q] != 0.0:
                qml.RX(phi=2 * np.pi * self.alpha_X * float(v0[q]), wires=q)
                qml.RZ(phi=2 * np.pi * self.alpha_Z * float(v0[q]), wires=q)
        for q in range(self.n_qubits):
            if v1[q] != 0.0:
                qml.RX(phi=2 * np.pi * self.alpha_X * float(v1[q]), wires=q)
                qml.RZ(phi=2 * np.pi * self.alpha_Z * float(v1[q]), wires=q)

        # Two-qubit tiled entanglers with deterministic offsets and matchings
        offs = self._filtered_offsets()
        n = self.n_qubits
        if n >= 2 and len(offs) > 0:
            # Scalars for edges from tiles; average and clip to [0,1]
            # Use tile 0 for (ZZ, ZX), tile 1 for (XX, YY, XY)
            def s0(i: int, j: int) -> float:
                return float(np.minimum(1.0, 0.5 * (v0[i] + v0[j])))

            def s1(i: int, j: int) -> float:
                return float(np.minimum(1.0, 0.5 * (v1[i] + v1[j])))

            for d in offs:
                # Color into two disjoint matchings via parity
                for parity in (0, 1):
                    pairs = self._ring_matching_pairs(n=n, d=d, parity=parity)
                    if not pairs:
                        continue
                    # Apply entanglers in a fixed axis cycle: ZZ -> XX -> YY -> XY -> ZX
                    for (i, j) in pairs:
                        val0 = s0(i, j)
                        val1 = s1(i, j)
                        # ZZ
                        if val0 != 0.0 and self.alpha_zz > 0.0:
                            qml.IsingZZ(phi=2 * np.pi * self.alpha_zz * val0, wires=[i, j])
                        # XX
                        if val1 != 0.0 and self.alpha_xx > 0.0:
                            qml.IsingXX(phi=2 * np.pi * self.alpha_xx * val1, wires=[i, j])
                        # YY
                        if val1 != 0.0 and self.alpha_yy > 0.0:
                            qml.IsingYY(phi=2 * np.pi * self.alpha_yy * val1, wires=[i, j])
                        # XY
                        if val1 != 0.0 and self.alpha_xy > 0.0:
                            qml.PauliRot(theta=2 * np.pi * self.alpha_xy * val1, pauli_word="XY", wires=[i, j])
                        # ZX (use tile-0 scalar again for safety bound)
                        if val0 != 0.0 and self.alpha_zx > 0.0:
                            qml.PauliRot(theta=2 * np.pi * self.alpha_zx * val0, pauli_word="ZX", wires=[i, j])

        # Update call counter for deterministic prefix rotation schedule
        self._call_count += 1
