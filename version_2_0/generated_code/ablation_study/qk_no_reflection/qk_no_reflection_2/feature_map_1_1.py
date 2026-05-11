import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class MuSCATCEFeatureMap(BaseFeatureMap):
    """MuSCAT-CE: Multi-Scale Contrast Axis-Twirl with Commutator Echo feature map.

    Args:
        BaseFeatureMap (_type_): base feature map class

    Example:
    """

    def __init__(self, n_qubits: int, depth: int = 3, alpha_y: float = float(np.pi), gamma: float = float(0.3 * np.pi)) -> None:
        """Initialize the MuSCAT-CE feature map class.

        Args:
            n_qubits (int): number of qubits
            depth (int, optional): number of layers (circuit depth). Defaults to 3.
            alpha_y (float, optional): amplitude upload scale for RY. Defaults to pi.
            gamma (float, optional): commutator-echo rotation scale. Defaults to 0.3*pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.alpha_y: float = float(alpha_y)
        self.gamma: float = float(gamma)

        # fixed design constants
        self.d: int = 80  # PCA feature dimension
        self.scales: Tuple[int, int, int] = (1, 2, 4)
        self.taus: Tuple[str, str, str] = ("D", "L", "G")
        # phase coefficients per (s, tau): stronger for larger s
        self.beta: dict = {}
        for s in self.scales:
            self.beta[(s, "D")] = float((0.5 + 0.1 * (s == 2) + 0.2 * (s == 4)) * np.pi)
            self.beta[(s, "L")] = float((0.6 + 0.1 * (s == 2) + 0.2 * (s == 4)) * np.pi)
            self.beta[(s, "G")] = float((0.4 + 0.1 * (s == 2) + 0.2 * (s == 4)) * np.pi)

        # entanglement structure
        self.local_window: int = 5
        self.local_stride: int = 2
        self.dilated_steps: Tuple[int, int] = (math.ceil(self.n_qubits / 2), max(1, math.ceil(self.n_qubits / 3)))

        # cosine dictionary frequencies (deterministic tiling)
        self.cos_freqs: Tuple[int, int, int, int, int] = (0, 1, 2, 4, 8)

    # ------------------------ helpers: linear row builders ------------------------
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

    def _row_by_tau(self, tau: str, s: int, idx: int) -> np.ndarray:
        if tau == "D":
            return self._row_D(s=s, idx=idx)
        if tau == "L":
            return self._row_L(s=s, idx=idx)
        # tau == "G"
        return self._row_G(s=s, idx=idx)

    # ------------------------ helpers: axis twirl B_s ------------------------
    def _apply_B(self, s: int, wire: int, parity: int) -> None:
        # B_s in {H, H followed by S}; for s=4 alternate by wire parity
        if s == 1:
            qml.Hadamard(wires=wire)
        elif s == 2:
            qml.Hadamard(wires=wire)
            qml.S(wires=wire)
        else:
            if parity % 2 == 0:
                qml.Hadamard(wires=wire)
                qml.S(wires=wire)
            else:
                qml.Hadamard(wires=wire)

    def _apply_B_dagger(self, s: int, wire: int, parity: int) -> None:
        if s == 1:
            qml.Hadamard(wires=wire)
        elif s == 2:
            qml.adjoint(qml.S)(wires=wire)
            qml.Hadamard(wires=wire)
        else:
            if parity % 2 == 0:
                qml.adjoint(qml.S)(wires=wire)
                qml.Hadamard(wires=wire)
            else:
                qml.Hadamard(wires=wire)

    # ------------------------ helpers: entanglers ------------------------
    def _entangle_local(self, wires_order: List[int]) -> None:
        n = self.n_qubits
        if n < 2:
            return
        # Overlapping windows of size self.local_window, stride self.local_stride
        for start in range(0, n, self.local_stride):
            # collect window wires on the ring
            window = [wires_order[self._mod(start + k, n)] for k in range(self.local_window)]
            # CZ along linear chain inside window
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
            if a == b:
                continue
            if (a, b) in seen:
                continue
            seen.add((a, b))
            qml.CZ(wires=[wires_order[a], wires_order[b]])

    # ------------------------ helpers: scheduling ------------------------
    def _index_schedule(self, l: int, q: int) -> int:
        # r_{l,q}=(offset_l + q*ceil(d/n)) mod d; offset_l = 5l mod d
        dstep = int(math.ceil(self.d / max(1, self.n_qubits)))
        offset_l = self._mod(5 * l, self.d)
        return self._mod(offset_l + q * dstep, self.d)

    def _tau_offset(self, tau: str, s: int) -> int:
        # small, deterministic offsets per operator and scale
        if tau == "D":
            return 0
        if tau == "L":
            return s
        return 2 * s  # tau == "G"

    # ------------------------ layer blocks ------------------------
    def _amplitude_upload(self, x: np.ndarray, l: int, wires_order: List[int], scale: float) -> None:
        # deterministic tiling of triads and cosine rows across qubits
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

    def _axis_twirled_phases(self, x: np.ndarray, l: int, wires_order: List[int], scale: float) -> None:
        for s in self.scales:
            for tau in self.taus:
                # prepare per-qubit phase angles
                thetas = []
                for q in range(self.n_qubits):
                    base_idx = self._index_schedule(l=l, q=q)
                    idx = self._mod(base_idx + self._tau_offset(tau=tau, s=s), self.d)
                    w_row = self._row_by_tau(tau=tau, s=s, idx=idx)
                    theta_q = float(self.beta[(s, tau)] * scale * np.dot(w_row, x))
                    thetas.append(theta_q)
                # apply B, RZ, B† per qubit
                for q in range(self.n_qubits):
                    self._apply_B(s=s, wire=wires_order[q], parity=q)
                for q in range(self.n_qubits):
                    qml.RZ(phi=thetas[q], wires=wires_order[q])
                for q in range(self.n_qubits):
                    self._apply_B_dagger(s=s, wire=wires_order[q], parity=q)

    def _commutator_echo(self, x: np.ndarray, l: int, wires_order: List[int], scale: float) -> None:
        # echo: E_local · R_x/y(γ W_e x) · E_local
        self._entangle_local(wires_order=wires_order)
        use_rx = (l % 2 == 0)
        for q in range(self.n_qubits):
            base_idx = self._index_schedule(l=l, q=q)
            # use D_2 for half, L_2 for the other half
            if ((q + l) % 2 == 0):
                w_row = self._row_D(s=2, idx=self._mod(base_idx + l, self.d))
            else:
                w_row = self._row_L(s=2, idx=self._mod(base_idx + 2 * l, self.d))
            angle = float(self.gamma * scale * np.dot(w_row, x))
            if use_rx:
                qml.RX(phi=angle, wires=wires_order[q])
            else:
                qml.RY(phi=angle, wires=wires_order[q])
        self._entangle_local(wires_order=wires_order)

    # ------------------------ main feature map ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure 1D and copy to float64
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.d:
            # if unexpected dimension, tile or truncate deterministically to length d
            if x.shape[0] < self.d:
                reps = int(math.ceil(self.d / max(1, x.shape[0])))
                x = np.tile(x, reps=reps)[: self.d]
            else:
                x = x[: self.d]

        # initial logical wire order (no physical swaps; just scheduling)
        wires_order: List[int] = list(range(self.n_qubits))

        # layered schedule
        for l in range(self.depth):
            scale = 1.0 + 0.25 * float(l)

            # 1) amplitude upload
            self._amplitude_upload(x=x, l=l, wires_order=wires_order, scale=scale)

            # 2) axis‑twirled multi‑scale phases
            self._axis_twirled_phases(x=x, l=l, wires_order=wires_order, scale=scale)

            # 3) commutator‑echo micro‑layer
            self._commutator_echo(x=x, l=l, wires_order=wires_order, scale=scale)

            # 4) dilated chords
            step = self.dilated_steps[l % len(self.dilated_steps)]
            self._entangle_dilated(wires_order=wires_order, step=step)

            # 5) layer-dependent permutation (logical scheduling)
            if self.n_qubits > 1:
                rot = (5 * l + 1) % self.n_qubits
                new_order = [wires_order[self._mod(i + rot, self.n_qubits)] for i in range(self.n_qubits)]
                if (l % 2) == 1:
                    new_order = list(reversed(new_order))
                wires_order = new_order
        # no measurements here
