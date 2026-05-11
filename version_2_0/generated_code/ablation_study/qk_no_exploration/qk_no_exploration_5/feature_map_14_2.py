import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional


class ALTXXYYZXSafeCovV3(BaseFeatureMap):
    """ALT-XX|YY+ZX-SafeCov-v3 feature map.

    - Fixed formal slot map M=160 built from duplicated one-hot of 80 PCA features with modular shuffle.
    - Deterministic pass capping with CRT+low-discrepancy window starts over slots (device independent).
    - Two micro-steps per call: single-qubit encodings then (i) local RZZ (NN, checkerboard) and (ii) one long-range
      checkerboard entangler with axis alternating XX/YY and periodic ZX injections.
    - All rotation angles are linear in x with multiplicative low-discrepancy dithers. Works for any n_qubits.
    """

    _M_SLOTS: int = 160
    _STEP_MOD_80: int = 17  # coprime with 80
    _GOLDEN_RATIO: float = (1.0 + np.sqrt(5.0)) / 2.0

    def __init__(
        self,
        n_qubits: int,
        P_max: int = 32,
        ent_offsets: Optional[List[int]] = None,
        zx_every: int = 3,
        alpha_X: float = 0.20,
        alpha_Z: float = 0.18,
        alpha_zz: float = 0.20,
        alpha_xx: float = 0.16,
        alpha_yy: float = 0.14,
        alpha_zx: float = 0.04,
        prefix_rotation: bool = True,
        dither_delta: float = 0.03,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # schedule / pass control
        self.P_max: int = int(max(1, P_max))
        self.prefix_rotation: bool = bool(prefix_rotation)
        self._call_count: int = 0
        # coupling offsets (long-range). Filtered per device at runtime
        self.ent_offsets: List[int] = list([3, 7] if ent_offsets is None else ent_offsets)
        # ZX injection cadence (every k-th pass)
        self.zx_every: int = int(max(1, zx_every))
        # encoding strengths (safe-capped at 0.25)
        self.alpha_X: float = float(min(alpha_X, 0.25))
        self.alpha_Z: float = float(min(alpha_Z, 0.25))
        self.alpha_zz: float = float(min(alpha_zz, 0.25))
        self.alpha_xx: float = float(min(alpha_xx, 0.25))
        self.alpha_yy: float = float(min(alpha_yy, 0.25))
        self.alpha_zx: float = float(min(alpha_zx, 0.25))
        # dither amplitude
        self.dither_delta: float = float(max(0.0, dither_delta))
        # precompute deterministic starts for window prefixes (CRT + low discrepancy over 80 residues)
        self._starts80: List[int] = self._build_starts80(P_cap=self.P_max)

    # ---------------- scheduling helpers ----------------
    @staticmethod
    def _van_der_corput_base2(k: int) -> float:
        v = 0.0
        denom = 1.0
        n = k
        while n > 0:
            denom *= 2.0
            v += (n & 1) / denom
            n >>= 1
        return v

    def _sobol_1d(self, k: int) -> float:
        return self._van_der_corput_base2(k)

    def _build_crt_starts80(self) -> List[int]:
        # CRT seeds for 80=16*5: residues mod 16 and multiples of 16 mod 80
        starts = list(range(16))
        starts += [0, 16, 32, 48, 64]
        return starts

    def _build_lds_starts80(self, need: int, seed: int = 0) -> List[int]:
        # Low-discrepancy additive recurrence using steps coprime with 80
        Q = [1, 3, 7, 11, 13]
        s = seed % 80
        out = []
        for t in range(need * 5 + 5):  # overshoot then dedup outside
            q = Q[t % len(Q)]
            s = (s + q) % 80
            out.append(s)
        return out

    def _build_starts80(self, P_cap: int) -> List[int]:
        crt = self._build_crt_starts80()
        if P_cap <= len(crt):
            return crt[:P_cap]
        lds = self._build_lds_starts80(need=P_cap - len(crt), seed=0)
        seen = set(crt)
        seq = list(crt)
        for s in lds:
            if s not in seen:
                seq.append(s)
                seen.add(s)
            if len(seq) >= P_cap:
                break
        # if still short, repeat with different seed progression deterministically
        if len(seq) < P_cap:
            extra_needed = P_cap - len(seq)
            lds2 = self._build_lds_starts80(need=extra_needed, seed=37)
            for s in lds2:
                if s not in seen:
                    seq.append(s)
                    seen.add(s)
                if len(seq) >= P_cap:
                    break
        return seq

    def _slot_indices(self) -> np.ndarray:
        idx = np.empty(self._M_SLOTS, dtype=int)
        idx[:80] = np.arange(80, dtype=int)
        idx[80:] = (np.arange(80, dtype=int) * self._STEP_MOD_80) % 80
        return idx

    def _slot_values_with_dither(self, x: np.ndarray) -> np.ndarray:
        idx = self._slot_indices()
        base = x[idx]
        s = np.array([self._sobol_1d(k + 1) for k in range(self._M_SLOTS)], dtype=float)
        frac = np.mod(self._GOLDEN_RATIO * s, 1.0)
        delta = 1.0 + self.dither_delta * (2.0 * frac - 1.0)
        y = base * delta
        # clamp to [0, 1+delta]
        y = np.clip(y, 0.0, 1.0 + self.dither_delta)
        return y

    def _current_startM(self) -> int:
        if not self.prefix_rotation:
            return 0
        # map 80-residue start to slot start in [0,160) using doubling to align duplication
        p = self._call_count % self.P_max
        start80 = self._starts80[p]
        return (2 * start80) % self._M_SLOTS

    def _select_slots_for_device(self) -> List[int]:
        width = 2 * self.n_qubits
        startM = self._current_startM()
        return [((startM + t) % self._M_SLOTS) for t in range(width)]

    def _per_qubit_tiles(self, y_slots: np.ndarray, selected_slots: List[int]):
        nq = self.n_qubits
        tile_vals = np.zeros((nq, 2), dtype=float)
        for t, k in enumerate(selected_slots):
            q = t % nq
            tile = t // nq  # 0 or 1
            tile_vals[q, tile] = float(y_slots[k])
        return tile_vals

    def _filtered_offsets(self) -> List[int]:
        n = self.n_qubits
        if n <= 1:
            return []
        outs: List[int] = []
        seen = set()
        for d in self.ent_offsets:
            d_mod = int(abs(d)) % n
            if d_mod == 0:
                continue
            if d_mod in seen:
                continue
            seen.add(d_mod)
            outs.append(d_mod)
        return outs

    def _checkerboard_pairs(self, n: int, d: int, parity: int) -> List[tuple]:
        used = [False] * n
        pairs = []
        for t in range(n):
            i = (parity + t) % n
            if used[i]:
                continue
            j = (i + d) % n
            if i == j or used[j]:
                continue
            pairs.append((i, j))
            used[i] = True
            used[j] = True
        return pairs

    # ---------------- feature map ----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.size == 80, "Input x must have shape (80,)"

        # Build dithered slot values and select current window
        y_slots = self._slot_values_with_dither(x)
        selected = self._select_slots_for_device()
        tiles = self._per_qubit_tiles(y_slots, selected)  # shape (nq,2)

        # Single-qubit encoders (two micro-steps; strict linear angles)
        v0 = np.minimum(1.0, tiles[:, 0])
        v1 = np.minimum(1.0, tiles[:, 1])
        for q in range(self.n_qubits):
            if v0[q] != 0.0:
                qml.RX(phi=2 * np.pi * self.alpha_X * float(v0[q]), wires=q)
                qml.RZ(phi=2 * np.pi * self.alpha_Z * float(v0[q]), wires=q)
        for q in range(self.n_qubits):
            if v1[q] != 0.0:
                qml.RX(phi=2 * np.pi * self.alpha_X * float(v1[q]), wires=q)
                qml.RZ(phi=2 * np.pi * self.alpha_Z * float(v1[q]), wires=q)

        # Local entanglers: RZZ on nearest neighbors in two checkerboards
        n = self.n_qubits
        if n >= 2 and self.alpha_zz > 0.0:
            for parity in (0, 1):
                for i in range(parity, parity + n - 1, 2):
                    a = i % n
                    b = (a + 1) % n
                    s0 = float(np.minimum(1.0, 0.5 * (v0[a] + v0[b])))
                    if s0 != 0.0:
                        qml.IsingZZ(phi=2 * np.pi * self.alpha_zz * s0, wires=[a, b])

        # Long-range checkerboard: axis alternates XX/YY; ZX periodically
        offs = self._filtered_offsets()
        if n >= 2 and len(offs) > 0:
            pass_idx = self._call_count % self.P_max
            d = offs[pass_idx % len(offs)]
            parity = pass_idx % 2
            pairs = self._checkerboard_pairs(n=n, d=d, parity=parity)
            use_xx = (pass_idx % 2 == 0)
            # primary axis layer
            for (i, j) in pairs:
                s1 = float(np.minimum(1.0, 0.5 * (v1[i] + v1[j])))
                if s1 == 0.0:
                    continue
                if use_xx and self.alpha_xx > 0.0:
                    qml.IsingXX(phi=2 * np.pi * self.alpha_xx * s1, wires=[i, j])
                if (not use_xx) and self.alpha_yy > 0.0:
                    qml.IsingYY(phi=2 * np.pi * self.alpha_yy * s1, wires=[i, j])
            # ZX substitution/injection layer (periodic)
            if self.alpha_zx > 0.0 and (pass_idx % self.zx_every == 0):
                for (i, j) in pairs:
                    s0 = float(np.minimum(1.0, 0.5 * (v0[i] + v0[j])))
                    if s0 == 0.0:
                        continue
                    qml.PauliRot(theta=2 * np.pi * self.alpha_zx * s0, pauli_word="ZX", wires=[i, j])

        # advance deterministic schedule (capped by P_max)
        self._call_count = (self._call_count + 1) % max(1, self.P_max)
