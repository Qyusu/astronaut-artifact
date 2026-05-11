import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Dict


class EDGEPLEXFeatureMap(BaseFeatureMap):
    """EDGE‑PLEX: Edge‑Parity Echo Multi‑Scale Map.

    Core ideas implemented:
    - Amplitude upload via RY using L1-normalized linear rows (local contrasts + low/mid-frequency cosines).
    - Parity‑lift echoes: CNOT fan-in to a root, single RZ with linear angle, then uncompute.
    - Multi‑scale contrasts using D_s, L_s, G_s for s in {1, 2, 4}.
    - Deterministic tiling over features and wires; device-size agnostic.

    Args:
        n_qubits (int): number of qubits.
        n_layers (int, optional): number of layers L. Default is 4.
        alpha0 (float, optional): base amplitude for RY uploads. Default 0.9 * pi.
        beta0 (float, optional): base amplitude for parity-echo RZ. Default 0.65 * pi.
        gamma0 (float, optional): base amplitude for single-qubit RZ. Default 0.28 * pi.
        block_size (int, optional): max block size for parity echoes. Default 5.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 4,
        alpha0: float = None,
        beta0: float = None,
        gamma0: float = None,
        block_size: int = 5,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = max(1, int(n_layers))
        self.alpha0: float = float(0.9 * np.pi) if alpha0 is None else float(alpha0)
        self.beta0: float = float(0.65 * np.pi) if beta0 is None else float(beta0)
        self.gamma0: float = float(0.28 * np.pi) if gamma0 is None else float(gamma0)
        self.block_size: int = max(2, int(block_size))
        # multi-scale set
        self._scales: List[int] = [1, 2, 4]
        # cosine frequency set for amplitude tiling (low to mid frequencies)
        self._K: List[int] = [0, 1, 2, 4, 8]
        # cache for cosine rows (L1 norms)
        self._cos_cache_l1: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    # --------------------
    # Scheduling utilities
    # --------------------
    def _layer_wire_order(self, l: int, n: int) -> List[int]:
        """Deterministic virtual permutation: rotate by stride r_l and reverse on odd layers."""
        if n <= 1:
            return list(range(n))
        r_l = 1 + (l % (n - 1))
        base = list(range(n))
        order = base[r_l:] + base[:r_l]
        if (l % 2) == 1:
            order = list(reversed(order))
        return order

    @staticmethod
    def _tile_index(l: int, slot: int, d: int, n: int) -> int:
        """Map layer and wire slot to a feature index in [0, d) via cyclic tiling with layer offset."""
        if d <= 0:
            return 0
        chunk = int(np.ceil(d / max(1, n)))
        s_l = l % max(1, chunk)
        offset_l = (l * chunk) % d
        return int((offset_l + slot * chunk + s_l) % d)

    # --------------------
    # Linear functionals (L1-normalized rows) returning values in approximately [-0.5, 0.5]
    # --------------------
    @staticmethod
    def _D_s_val_l1(x: np.ndarray, p: int, s: int) -> float:
        # Row: +1 at p, -1 at p-s. L1 norm = 2.
        return float((x[p] - x[(p - s) % x.shape[0]]) / 2.0)

    @staticmethod
    def _L_s_val_l1(x: np.ndarray, p: int, s: int) -> float:
        # Row: +1 at p+s, -2 at p, +1 at p-s. L1 norm = 4.
        d = x.shape[0]
        return float((x[(p + s) % d] - 2.0 * x[p] + x[(p - s) % d]) / 4.0)

    @staticmethod
    def _G_s_val_l1(x: np.ndarray, p: int, s: int) -> float:
        # Smoothed gradient: [1/4, 1/2, 1/4] * D_s; L1 norm of full row = 2.
        d = x.shape[0]
        v = 0.25 * (x[(p - 1) % d] - x[(p - 1 - s) % d])
        v += 0.50 * (x[p] - x[(p - s) % d])
        v += 0.25 * (x[(p + 1) % d] - x[(p + 1 - s) % d])
        return float(v / 2.0)

    # --------------------
    # Cosine rows with L1 normalization
    # --------------------
    def _ensure_cos_l1_cache(self, d: int) -> None:
        if d in self._cos_cache_l1:
            return
        # cos_table[k_idx, i] = cos(2*pi*k*i/d)
        cos_table = np.zeros((len(self._K), d), dtype=float)
        l1 = np.zeros((len(self._K),), dtype=float)
        two_pi_over_d = 2.0 * np.pi / float(d)
        for idx, k in enumerate(self._K):
            row = np.cos(two_pi_over_d * k * np.arange(d))
            cos_table[idx] = row
            l1[idx] = np.sum(np.abs(row)) + 1e-12
        self._cos_cache_l1[d] = (cos_table, l1)

    def _cos_l1_vals(self, x: np.ndarray) -> np.ndarray:
        d = int(x.shape[0])
        self._ensure_cos_l1_cache(d)
        cos_table, l1 = self._cos_cache_l1[d]
        dots = cos_table @ x
        return dots / l1

    # --------------------
    # Angle schedules (mild per-layer growth)
    # --------------------
    def _alpha_l(self, l: int) -> float:
        return float(self.alpha0 * (1.05 ** float(l)))

    def _beta_l(self, l: int) -> float:
        return float(self.beta0 * (1.03 ** float(l)))

    def _gamma_l(self, l: int) -> float:
        return float(self.gamma0 * (1.03 ** float(l)))

    # --------------------
    # Entangler helpers
    # --------------------
    @staticmethod
    def _apply_cnot_pairs(pairs: List[Tuple[int, int]]) -> None:
        for c, t in pairs:
            qml.CNOT(wires=[c, t])

    def _local_cnot_ladders(self, order: List[int], width: int, stride: int) -> None:
        n = len(order)
        if n < 2:
            return
        width = max(2, min(width, n))
        stride = max(1, stride)
        for start in range(0, n, stride):
            # chain within window [start, start+width)
            for j in range(width - 1):
                a = order[(start + j) % n]
                b = order[(start + j + 1) % n]
                if a != b:
                    qml.CNOT(wires=[a, b])

    def _expander_pairs(self, order: List[int], step: int) -> List[Tuple[int, int]]:
        n = len(order)
        if n < 2:
            return []
        step = step % n
        if step == 0:
            step = 1
        pairs_set = set()
        for i in range(n):
            j = (i + step) % n
            c = order[i]
            t = order[j]
            if c == t:
                continue
            key = (min(c, t), max(c, t))
            pairs_set.add(key)
        # orient control->target by physical index ordering for determinism
        pairs = [(a, b) for (a, b) in sorted(pairs_set)]
        return pairs

    # --------------------
    # Parity-echo block scheduling
    # --------------------
    def _blocks(self, order: List[int], b: int) -> List[List[int]]:
        n = len(order)
        b = max(2, min(b, n))
        blocks: List[List[int]] = []
        for i in range(0, n, b):
            blocks.append(order[i : min(i + b, n)])
        return blocks

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the EDGE‑PLEX feature map.
        Args:
            x (np.ndarray): input data, shape (d,), values in [0,1].
        """
        x = np.asarray(x, dtype=float)
        d = int(x.shape[0])
        n = int(self.n_qubits)
        if n <= 0:
            return

        # Precompute cosine projections (L1-normalized)
        cos_vals = self._cos_l1_vals(x)  # shape (len(K),)

        for l in range(self.n_layers):
            order = self._layer_wire_order(l=l, n=n)

            # 1) Amplitude upload via RY with L1-normalized rows (cos + local contrast)
            alpha_l = self._alpha_l(l)
            for slot, wire in enumerate(order):
                # frequency component
                k_idx = (l + slot) % len(self._K)
                v_freq = float(cos_vals[k_idx])
                # local contrast component
                s = self._scales[(l + 2 * slot) % len(self._scales)]
                p = self._tile_index(l=l, slot=slot, d=d, n=n)
                tsel = (l + slot) % 3
                if tsel == 0:
                    v_loc = self._D_s_val_l1(x, p, s)
                elif tsel == 1:
                    v_loc = self._L_s_val_l1(x, p, s)
                else:
                    v_loc = self._G_s_val_l1(x, p, s)
                v_amp = 0.5 * v_freq + 0.5 * v_loc  # linear combination (still linear in x)
                qml.RY(phi=alpha_l * v_amp, wires=wire)

            # 2) Parity‑lift echoes: CNOT fan-in -> optional tiny hybrid twirl -> RZ -> uncompute
            beta_l = self._beta_l(l)
            blocks = self._blocks(order=order, b=self.block_size)
            roots_set = set()
            for b_idx, block in enumerate(blocks):
                root = block[0]
                roots_set.add(root)
                # choose linear form a_B · x using multi-scale schedule
                s = self._scales[(l + b_idx) % len(self._scales)]
                p = self._tile_index(l=l, slot=b_idx, d=d, n=n)
                tsel = (l + b_idx) % 3
                if tsel == 0:
                    v_blk = self._D_s_val_l1(x, p, s)
                elif tsel == 1:
                    v_blk = self._L_s_val_l1(x, p, s)
                else:
                    v_blk = self._G_s_val_l1(x, p, s)

                # fan-in parity to root (linear fan-in)
                for q in block[1:]:
                    qml.CNOT(wires=[q, root])

                # tiny hybrid twirl on first block of odd layers (confined scope)
                do_twirl = ((l % 2) == 1) and (b_idx == 0)
                if do_twirl:
                    qml.Hadamard(wires=root)

                qml.RZ(phi=beta_l * v_blk, wires=root)

                if do_twirl:
                    qml.Hadamard(wires=root)

                # uncompute parity
                for q in reversed(block[1:]):
                    qml.CNOT(wires=[q, root])

            # 3) Per-wire single-qubit RZ on non-roots using smoothed gradients
            gamma_l = self._gamma_l(l)
            for slot, wire in enumerate(order):
                if wire in roots_set:
                    continue
                s = self._scales[(l + 1 + slot) % len(self._scales)]
                p = self._tile_index(l=l, slot=slot, d=d, n=n)
                v_sm = self._G_s_val_l1(x, p, s)
                qml.RZ(phi=gamma_l * v_sm, wires=wire)

            # 4) Entanglers: local CNOT ladders + sparse long-range expander chords
            # Local ladders (window ~4, stride 2)
            self._local_cnot_ladders(order=order, width=min(4, n), stride=2 if n >= 3 else 1)

            # Expander chords with alternating steps
            steps = [int(np.ceil(n / 2.0)), int(np.ceil(n / 3.0))]
            step = steps[l % len(steps)] if len(steps) > 0 else 1
            pairs = self._expander_pairs(order=order, step=step)
            self._apply_cnot_pairs(pairs)

        # end feature map (no measurements)
