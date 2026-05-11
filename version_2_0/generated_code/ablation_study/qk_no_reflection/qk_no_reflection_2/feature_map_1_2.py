import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple
import pennylane as qml


class EdgePlexFeatureMap(BaseFeatureMap):
    """EDGE‑PLEX: Edge‑Parity Echo Multi‑Scale Map feature embedding.

    Args:
        BaseFeatureMap (_type_): base feature map class

    Example:
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        alpha_y: float = float(np.pi),
        beta_echo: float = float(0.7 * np.pi),
        gamma_sm: float = float(0.3 * np.pi),
    ) -> None:
        """Initialize the EDGE‑PLEX feature map class.

        Args:
            n_qubits (int): number of qubits
            depth (int, optional): number of layers. Defaults to 3.
            alpha_y (float, optional): amplitude upload scale for RY. Defaults to pi.
            beta_echo (float, optional): parity‑lifted Z‑string rotation scale. Defaults to 0.7*pi.
            gamma_sm (float, optional): per‑qubit smoothed‑gradient phase scale. Defaults to 0.3*pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.alpha_y: float = float(alpha_y)
        self.beta_echo: float = float(beta_echo)
        self.gamma_sm: float = float(gamma_sm)

        # fixed design constants
        self.d: int = 80  # PCA feature dimension
        self.scales: Tuple[int, int, int] = (1, 2, 4)
        self.cos_freqs: Tuple[int, int, int, int, int] = (0, 1, 2, 4, 8)
        self.block_sizes: Tuple[int, int, int] = (3, 4, 5)

        # entanglement structure
        self.local_window: int = 5
        self.local_stride: int = 2
        self.dilated_steps: Tuple[int, int] = (
            max(1, math.ceil(self.n_qubits / 2)),
            max(1, math.ceil(self.n_qubits / 3)),
        )

    # ------------------------ helpers: math and rows ------------------------
    def _mod(self, a: int, m: int) -> int:
        return int(a % m)

    def _l1_normalize(self, w: np.ndarray) -> np.ndarray:
        s = float(np.sum(np.abs(w)))
        return w if s == 0.0 else w / s

    def _triad_row(self, center: int) -> np.ndarray:
        # weights [0.5, 0.3, 0.2] on [center, center+1, center-1]
        w = np.zeros(self.d, dtype=float)
        c = self._mod(center, self.d)
        w[c] += 0.5
        w[self._mod(c + 1, self.d)] += 0.3
        w[self._mod(c - 1, self.d)] += 0.2
        return self._l1_normalize(w)

    def _cosine_row(self, k: int) -> np.ndarray:
        j = np.arange(self.d, dtype=float)
        w = np.cos(2.0 * np.pi * float(k) * j / float(self.d))
        return self._l1_normalize(w)

    def _row_D(self, s: int, idx: int) -> np.ndarray:
        w = np.zeros(self.d, dtype=float)
        i = self._mod(idx, self.d)
        w[self._mod(i + s, self.d)] += 1.0
        w[i] += -1.0
        return self._l1_normalize(w)

    def _row_L(self, s: int, idx: int) -> np.ndarray:
        w = np.zeros(self.d, dtype=float)
        i = self._mod(idx, self.d)
        w[self._mod(i - s, self.d)] += 1.0
        w[i] += -2.0
        w[self._mod(i + s, self.d)] += 1.0
        return self._l1_normalize(w)

    def _row_G(self, s: int, idx: int) -> np.ndarray:
        # Smoothed gradient: S D_s with S kernel [1/4, 1/2, 1/4]
        i = self._mod(idx, self.d)
        r_im1 = self._row_D(s=s, idx=self._mod(i - 1, self.d))
        r_i = self._row_D(s=s, idx=i)
        r_ip1 = self._row_D(s=s, idx=self._mod(i + 1, self.d))
        w = 0.25 * r_im1 + 0.5 * r_i + 0.25 * r_ip1
        return self._l1_normalize(w)

    # ------------------------ helpers: scheduling ------------------------
    def _index_schedule(self, l: int, q: int) -> int:
        # r_{l,q}=(offset_l + q*ceil(d/n)) mod d; offset_l = 5l mod d
        dstep = int(math.ceil(self.d / max(1, self.n_qubits)))
        offset_l = self._mod(5 * l, self.d)
        return self._mod(offset_l + q * dstep, self.d)

    def _smoothed_scale_for(self, l: int, q: int) -> int:
        return self.scales[(l + q) % len(self.scales)]

    # ------------------------ helpers: basis twirl ------------------------
    def _apply_twirl(self, twirl: str, wire: int) -> None:
        if twirl == "H":
            qml.Hadamard(wires=wire)
        elif twirl == "HS":
            qml.Hadamard(wires=wire)
            qml.S(wires=wire)
        # "I": do nothing

    def _apply_twirl_dagger(self, twirl: str, wire: int) -> None:
        if twirl == "H":
            qml.Hadamard(wires=wire)
        elif twirl == "HS":
            qml.adjoint(qml.S)(wires=wire)
            qml.Hadamard(wires=wire)
        # "I": do nothing

    # ------------------------ helpers: entanglers ------------------------
    def _entangle_local(self, wires_order: List[int]) -> None:
        n = self.n_qubits
        if n < 2:
            return
        for start in range(0, n, self.local_stride):
            window = [wires_order[self._mod(start + k, n)] for k in range(min(self.local_window, n))]
            for k in range(len(window) - 1):
                qml.CZ(wires=[window[k], window[k + 1]])

    def _entangle_dilated(self, wires_order: List[int], step: int) -> None:
        n = self.n_qubits
        if n < 2:
            return
        seen = set()
        for i in range(n):
            j = self._mod(i + step, n)
            a, b = (i, j) if i < j else (j, i)
            if a == b or (a, b) in seen:
                continue
            seen.add((a, b))
            qml.CZ(wires=[wires_order[a], wires_order[b]])

    # ------------------------ helpers: blocks and echoes ------------------------
    def _blocks_for_layer(self, wires_order: List[int], l: int) -> List[List[int]]:
        n = self.n_qubits
        if n == 0:
            return []
        size = min(self.block_sizes[l % len(self.block_sizes)], n)
        stride = max(1, math.ceil(size / 2))
        start = self._mod(l * stride, n)
        blocks: List[List[int]] = []
        i = start
        # create about ceil(n/stride) overlapping blocks around the ring
        for _ in range(max(1, math.ceil(n / stride))):
            block = [wires_order[self._mod(i + t, n)] for t in range(size)]
            blocks.append(block)
            i = self._mod(i + stride, n)
        return blocks

    def _block_twirl(self, l: int, b_idx: int) -> str:
        # cycle among I, H, HS to diversify axes
        t = (l + b_idx) % 3
        return "I" if t == 0 else ("H" if t == 1 else "HS")

    def _block_row(self, l: int, b_idx: int) -> np.ndarray:
        # choose among {D_s, L_s} with s cycling over {1,2,4}
        scheme: List[Tuple[str, int]] = [("D", 1), ("L", 1), ("D", 2), ("L", 2), ("D", 4), ("L", 4)]
        tau, s = scheme[(l + b_idx) % len(scheme)]
        idx = self._mod(3 * l + 7 * b_idx, self.d)
        if tau == "D":
            return self._row_D(s=s, idx=idx)
        else:
            return self._row_L(s=s, idx=idx)

    def _apply_block_echo(self, x: np.ndarray, block: List[int], twirl: str, angle: float) -> int:
        # choose root as the first wire in block; returns the root wire
        if len(block) == 0:
            return -1
        root = block[0]
        others = block[1:]
        # C_B: CNOT(q -> root) for all others
        for ctrl in others:
            qml.CNOT(wires=[ctrl, root])
        # basis twirl on root
        self._apply_twirl(twirl=twirl, wire=root)
        # RZ on root with lifted angle
        qml.RZ(phi=angle, wires=root)
        # undo twirl and CNOT ladder
        self._apply_twirl_dagger(twirl=twirl, wire=root)
        for ctrl in reversed(others):
            qml.CNOT(wires=[ctrl, root])
        return root

    # ------------------------ layer blocks ------------------------
    def _amplitude_upload(self, x: np.ndarray, l: int, wires_order: List[int], scale: float) -> None:
        for q in range(self.n_qubits):
            use_triad = ((q + l) % 2 == 0)
            if use_triad:
                center = self._index_schedule(l=l, q=q)
                w_row = self._triad_row(center=center)
            else:
                k = self.cos_freqs[(q + 2 * l) % len(self.cos_freqs)]
                w_row = self._cosine_row(k=k)
            angle = float(self.alpha_y * scale * np.dot(w_row, x))
            qml.RY(phi=angle, wires=wires_order[q])

    def _parity_lift_echoes(self, x: np.ndarray, l: int, wires_order: List[int], scale: float) -> List[int]:
        blocks = self._blocks_for_layer(wires_order=wires_order, l=l)
        roots: List[int] = []
        for b_idx, block in enumerate(blocks):
            w_row = self._block_row(l=l, b_idx=b_idx)
            twirl = self._block_twirl(l=l, b_idx=b_idx)
            angle = float(self.beta_echo * scale * np.dot(w_row, x))
            root = self._apply_block_echo(x=x, block=block, twirl=twirl, angle=angle)
            if root >= 0:
                roots.append(root)
        return roots

    def _smoothed_single_qubit_phases(self, x: np.ndarray, l: int, wires_order: List[int], roots: List[int], scale: float) -> None:
        roots_set = set(roots)
        for q in range(self.n_qubits):
            wire = wires_order[q]
            if wire in roots_set:
                continue
            s = self._smoothed_scale_for(l=l, q=q)
            idx = self._index_schedule(l=l, q=q)
            w_row = self._row_G(s=s, idx=idx)
            angle = float(self.gamma_sm * scale * np.dot(w_row, x))
            qml.RZ(phi=angle, wires=wire)

    # ------------------------ main feature map ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure 1D float array of length d (tile or truncate deterministically)
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.d:
            if x.shape[0] < self.d:
                reps = int(math.ceil(self.d / max(1, x.shape[0])))
                x = np.tile(x, reps=reps)[: self.d]
            else:
                x = x[: self.d]

        # logical wire order for scheduling (no physical swaps inserted)
        wires_order: List[int] = list(range(self.n_qubits))

        for l in range(self.depth):
            scale = 1.0 + 0.25 * float(l)

            # 1) amplitude upload
            self._amplitude_upload(x=x, l=l, wires_order=wires_order, scale=scale)

            # 2) parity‑lift echoes over overlapping blocks
            roots = self._parity_lift_echoes(x=x, l=l, wires_order=wires_order, scale=scale)

            # 3) additional per‑qubit smoothed phases on non‑roots
            self._smoothed_single_qubit_phases(x=x, l=l, wires_order=wires_order, roots=roots, scale=scale)

            # 4) entanglers: local CZ windows + dilated chords
            self._entangle_local(wires_order=wires_order)
            step = self.dilated_steps[l % len(self.dilated_steps)]
            self._entangle_dilated(wires_order=wires_order, step=step)

            # 5) permutation schedule (rotate and occasionally reverse)
            if self.n_qubits > 1:
                rot = (3 * l + 1) % self.n_qubits
                new_order = [wires_order[self._mod(i + rot, self.n_qubits)] for i in range(self.n_qubits)]
                if (l % 2) == 1:
                    new_order = list(reversed(new_order))
                wires_order = new_order
        # no measurements here
