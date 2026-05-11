import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Dict, Optional


class HOSfix1XXHCWEncZZFeatureMap(BaseFeatureMap):
    """HOSfix-1XX-HCW-EncZZ feature map.

    Deterministic, non-trainable, device-agnostic feature map with in-encoder ZZ, low-coherence
    sparse linear projections, conservative scaling, and a shallow X-basis tap mixer.

    Assumes x in [0,1]^80 (PCA-compressed MNIST). Works for any number of qubits; defaults are
    tuned for n_qubits=10 noiseless simulation.
    """

    # fixed data dimension from the prompt
    D_FEATURES: int = 80

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        n_heads: int = 8,
        ancilla_qubits: Optional[int] = None,
        bank_size: int = 128,
        coverage_mult: int = 3,
        hw_preserving: bool = False,
        seed: int = 1337,
        # encoder scales (per-layer)
        alpha_x: Optional[List[float]] = None,
        alpha_z: Optional[List[float]] = None,
        alpha_y: Optional[List[float]] = None,
        beta_0: float = np.pi / 28.0,
        # mixer scales (conservative windows)
        delta_c: float = np.pi / 9.0,
        delta_cw: float = np.pi / 18.0,
        delta_x: float = np.pi / 64.0,
        delta_aa: float = np.pi / 20.0,
        delta_tap: float = np.pi / 10.0,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): total number of qubits on the device
            depth (int, optional): encoder depth (L). Defaults to 3.
            n_heads (int, optional): number of HOS heads (used as masks/time-multiplex indices). Defaults to 8.
            ancilla_qubits (Optional[int], optional): number of ancilla qubits for the mixer. If None, set to max(1, n_qubits//5). Defaults to None.
            bank_size (int, optional): size B of each projection bank. Defaults to 128.
            coverage_mult (int, optional): target coverage multiplicity (soft goal). Defaults to 3.
            hw_preserving (bool, optional): optional hardware-preserving mixer variant toggle (kept False by default). Defaults to False.
            seed (int, optional): deterministic seed for bank construction. Defaults to 1337.
            alpha_x (Optional[List[float]], optional): per-layer RX scale multipliers. If None, a conservative decreasing schedule is used.
            alpha_z (Optional[List[float]], optional): per-layer RZ scale multipliers. If None, a conservative decreasing schedule is used.
            alpha_y (Optional[List[float]], optional): per-layer RY scale multipliers. If None, a conservative decreasing schedule is used.
            beta_0 (float, optional): base in-encoder ZZ scale. Defaults to pi/28.
            delta_c (float, optional): coin RZ scale. Defaults to pi/9.
            delta_cw (float, optional): ancilla–work ZZ coin-coupling scale. Defaults to pi/18.
            delta_x (float, optional): single X-basis tap scale. Defaults to pi/64.
            delta_aa (float, optional): ancilla-ancilla ring ZZ scale. Defaults to pi/20.
            delta_tap (float, optional): weak ancilla tap scale. Defaults to pi/10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.n_heads: int = int(max(1, n_heads))
        self.bank_size: int = int(max(32, bank_size))
        self.coverage_mult: int = int(max(1, coverage_mult))
        self.hw_preserving: bool = bool(hw_preserving)
        self.seed: int = int(seed)
        self._lcg_state: int = (self.seed & 0xFFFFFFFF) or 1

        # ancilla/work partition (device-independent; mixer uses ancillas)
        if ancilla_qubits is None:
            ancilla_qubits = max(1, n_qubits // 5)
        self.m_anc: int = int(max(0, min(ancilla_qubits, n_qubits - 1)))
        self.work_qubits: int = self.n_qubits - self.m_anc

        # scales: conservative, decreasing by layer for Lipschitz control
        if alpha_x is None:
            alpha_x = [np.pi / 7.5, np.pi / 8.5, np.pi / 10.0][: self.depth]
        if alpha_z is None:
            alpha_z = [np.pi / 6.5, np.pi / 7.5, np.pi / 9.0][: self.depth]
        if alpha_y is None:
            alpha_y = [np.pi / 7.0, np.pi / 8.0, np.pi / 9.5][: self.depth]
        self.alpha_x: List[float] = list(alpha_x) + [alpha_x[-1]] * (self.depth - len(alpha_x))
        self.alpha_z: List[float] = list(alpha_z) + [alpha_z[-1]] * (self.depth - len(alpha_z))
        self.alpha_y: List[float] = list(alpha_y) + [alpha_y[-1]] * (self.depth - len(alpha_y))
        self.beta_0: float = float(beta_0)
        self.delta_c: float = float(delta_c)
        self.delta_cw: float = float(delta_cw)
        self.delta_x: float = float(delta_x)
        self.delta_aa: float = float(delta_aa)
        self.delta_tap: float = float(delta_tap)

        # per-layer in-encoder ZZ scales (slightly increasing across layers)
        self.beta_layers: List[float] = [self.beta_0 * (1.0 + 0.15 * l) for l in range(self.depth)]

        # build deterministic low-coherence sparse banks
        self._banks: Dict[str, np.ndarray] = self._build_banks()

        # head Walsh/Hadamard masks (Gray-indexed)
        self._head_masks: List[np.ndarray] = [self._walsh_mask(self.D_FEATURES, k) for k in range(self.n_heads)]

    # ============== deterministic utilities ==============
    def _lcg_next(self) -> int:
        # 32-bit LCG params (Numerical Recipes)
        self._lcg_state = (1664525 * self._lcg_state + 1013904223) & 0xFFFFFFFF
        return self._lcg_state

    def _rand_uniform(self) -> float:
        return (self._lcg_next() / 0x100000000)

    def _rand_int(self, low: int, high: int) -> int:
        # [low, high)
        if high <= low:
            return low
        r = self._lcg_next()
        return low + (r % (high - low))

    def _gen_sparse_row(self, D: int, fanins: Tuple[int, ...]) -> np.ndarray:
        # choose fan-in from provided set
        fan_in = fanins[self._rand_int(0, len(fanins))]
        fan_in = max(3, min(D, fan_in))
        idxs = set()
        while len(idxs) < fan_in:
            idxs.add(self._rand_int(0, D))
        row = np.zeros(D, dtype=float)
        for j in idxs:
            s = 1.0 if (self._rand_int(0, 2) == 1) else -1.0
            row[j] = s
        s_norm = np.sum(np.abs(row))
        if s_norm == 0:
            row[0] = 1.0
            s_norm = 1.0
        row = row / s_norm  # l1 normalization
        return row

    def _build_bank(self, B: int, D: int, fanins: Tuple[int, ...]) -> np.ndarray:
        rows = []
        # simple coherence-aware fill: reject if inner product too high with last few rows
        recent_check = 16
        while len(rows) < B:
            r = self._gen_sparse_row(D, fanins)
            if rows:
                ok = True
                for u in rows[-min(recent_check, len(rows)) :]:
                    coh = float(np.sum(r * u))  # normalized overlap proxy (since both l1=1, not l2)
                    if abs(coh) > 0.35:  # coherence control
                        ok = False
                        break
                if not ok:
                    continue
            rows.append(r)
        return np.stack(rows, axis=0)

    def _build_banks(self) -> Dict[str, np.ndarray]:
        D = self.D_FEATURES
        B = self.bank_size
        # multi fan-ins to ensure patch multiplicity and sparsity diversity
        fanins_small = (3, 4, 5, 6)
        fanins_med = (7, 8, 9, 12)
        banks = {
            "t": self._build_bank(B=B, D=D, fanins=fanins_med),   # RX
            "s": self._build_bank(B=B, D=D, fanins=fanins_small), # RZ
            "u": self._build_bank(B=B, D=D, fanins=fanins_med),   # RY
            "enczz": self._build_bank(B=B, D=D, fanins=fanins_small),
            "mixer": self._build_bank(B=B, D=D, fanins=fanins_small),
        }
        return banks

    def _walsh_mask(self, D: int, k: int) -> np.ndarray:
        # Gray-code indexed Walsh row: w[k,i] = (-1)^{<gray(k), i>}
        def popcount(x: int) -> int:
            c = 0
            while x:
                x &= x - 1
                c += 1
            return c

        mask = np.empty(D, dtype=float)
        g = k ^ (k >> 1)
        # bits needed to cover indices up to D-1
        for i in range(D):
            val = popcount(g & (i + 1)) & 1
            mask[i] = -1.0 if val == 1 else 1.0
        # l1 renormalization is not needed (|mask|=1), but keep as float array
        return mask

    def _masked_row(self, base_row: np.ndarray, head_idx: int) -> np.ndarray:
        m = self._head_masks[head_idx % self.n_heads]
        r = base_row * m
        s = np.sum(np.abs(r))
        if s == 0:
            return base_row
        return r / s

    def _project(self, row: np.ndarray, x: np.ndarray) -> float:
        return float(np.dot(row, x))

    # ============== circuit building blocks ==============
    def _encoder_layer(self, x: np.ndarray, layer: int, work_wires: List[int], head_shift: int) -> None:
        Q = len(work_wires)
        if Q == 0:
            return
        B = self.bank_size

        # per-qubit single-qubit rotations with masked banks
        for qi, w in enumerate(work_wires):
            head_idx = (qi + head_shift) % self.n_heads
            # deterministic cyclic assignment per layer/qubit into bank rows
            row_idx = (qi + 11 * layer + 7 * head_idx) % B
            row_idx2 = (qi + 23 * layer + 5 * head_idx) % B
            row_idx3 = (qi + 41 * layer + 3 * head_idx) % B

            rx_row = self._masked_row(self._banks["t"][row_idx], head_idx)
            rz_row = self._masked_row(self._banks["s"][row_idx2], head_idx)
            ry_row = self._masked_row(self._banks["u"][row_idx3], head_idx)

            theta_x = self.alpha_x[layer] * self._project(rx_row, x)
            theta_z = self.alpha_z[layer] * self._project(rz_row, x)
            theta_y = self.alpha_y[layer] * self._project(ry_row, x)

            qml.RX(phi=theta_x, wires=w)
            qml.RZ(phi=theta_z, wires=w)

        # in-encoder sparse RZZ (degree <= 2 per qubit), using expander-like edges
        if Q >= 2:
            edges: List[Tuple[int, int]] = []
            # degree-1: even indices ring-1
            for qi in range(0, Q, 2):
                a = work_wires[qi]
                b = work_wires[(qi + 1) % Q]
                edges.append((a, b))
            # degree-1 more: odd indices step-2
            if Q > 3:
                for qi in range(1, Q, 2):
                    a = work_wires[qi]
                    b = work_wires[(qi + 2) % Q]
                    edges.append((a, b))
            # angles from masked enczz-bank
            for ei, (a, b) in enumerate(edges):
                head_idx = (ei + head_shift) % self.n_heads
                row_idx_e = (ei + 13 * layer + 19 * head_idx) % B
                r_e = self._masked_row(self._banks["enczz"][row_idx_e], head_idx)
                zeta = self.beta_layers[layer] * self._project(r_e, x)
                qml.IsingZZ(phi=zeta, wires=[a, b])

        # trailing Y rotations
        for qi, w in enumerate(work_wires):
            head_idx = (qi + head_shift) % self.n_heads
            row_idx3 = (qi + 41 * layer + 3 * head_idx) % B
            ry_row = self._masked_row(self._banks["u"][row_idx3], head_idx)
            theta_y = self.alpha_y[layer] * self._project(ry_row, x)
            qml.RY(phi=theta_y, wires=w)

    def _cz_entangler_and_permute(self, work_wires: List[int], stride: int) -> List[int]:
        Q = len(work_wires)
        if Q < 2:
            return work_wires
        # CZ ring
        for i in range(Q):
            qml.CZ(wires=[work_wires[i], work_wires[(i + 1) % Q]])
        # distance-2 CZ if possible
        if Q > 3:
            for i in range(Q):
                qml.CZ(wires=[work_wires[i], work_wires[(i + 2) % Q]])
        # deterministic permutation with coprime-like stride (use odd stride)
        s = max(1, stride)
        if s % 2 == 0:
            s += 1
        permuted = [work_wires[(i * s) % Q] for i in range(Q)]
        # apply as a Permute on the subset
        qml.Permute(permutation=permuted, wires=work_wires)
        # return the new order for subsequent layers
        return permuted

    def _mixer(self, x: np.ndarray, anc_wires: List[int], work_wires: List[int]) -> None:
        m = len(anc_wires)
        Q = len(work_wires)
        if m == 0:
            return
        B = self.bank_size
        # M_Z: H (S2 C2 S1 C1) H
        for a in anc_wires:
            qml.Hadamard(wires=a)
        for step in range(2):
            # coins on ancillas
            for ai, a in enumerate(anc_wires):
                row_idx = (7 * ai + 17 * step) % B
                r = self._banks["mixer"][row_idx]
                theta = self.delta_c * self._project(r, x)
                qml.RZ(phi=theta, wires=a)
            # ancilla–work ZZ coins (sparse fan-out per ancilla)
            if Q > 0:
                for ai, a in enumerate(anc_wires):
                    # select a few deterministically spaced work wires
                    step_w = max(1, Q // max(1, min(Q, 2 + ai)))
                    for t in range(0, Q, step_w):
                        q = work_wires[(t + ai) % Q]
                        row_idx = (29 * ai + 31 * t + 37 * step) % B
                        r = self._banks["mixer"][row_idx]
                        phi = self.delta_cw * self._project(r, x)
                        qml.IsingZZ(phi=phi, wires=[a, q])
            # shift S_j approximated as a work CZ ring per step
            if Q > 1:
                for i in range(Q):
                    qml.CZ(wires=[work_wires[i], work_wires[(i + 1) % Q]])
        for a in anc_wires:
            qml.Hadamard(wires=a)

        # M_X: shallow H–ZZ–H tap on a disjoint ancilla–work edge set
        if Q > 0:
            # work tap subset: every other qubit
            Wtap = [work_wires[i] for i in range(0, Q, 2)]
            for w in Wtap:
                qml.Hadamard(wires=w)
            for ai, a in enumerate(anc_wires):
                if not Wtap:
                    break
                # connect each ancilla to one tap wire deterministically
                w = Wtap[ai % len(Wtap)]
                row_idx = (61 * ai + 43) % B
                r = self._banks["mixer"][row_idx]
                phi = self.delta_x * self._project(r, x)
                qml.IsingZZ(phi=phi, wires=[a, w])
            for w in Wtap:
                qml.Hadamard(wires=w)

        # M_aa: ancilla ring
        if m > 1:
            for ai in range(m):
                a = anc_wires[ai]
                b = anc_wires[(ai + 1) % m]
                row_idx = (73 * ai + 5) % B
                r = self._banks["mixer"][row_idx]
                phi = self.delta_aa * self._project(r, x)
                qml.IsingZZ(phi=phi, wires=[a, b])

        # M_tap: weak single-qubit tap on ancillas in X-basis
        for a in anc_wires:
            qml.Hadamard(wires=a)
        for ai, a in enumerate(anc_wires):
            row_idx = (97 * ai + 11) % B
            r = self._banks["mixer"][row_idx]
            theta = self.delta_tap * self._project(r, x)
            qml.RZ(phi=theta, wires=a)
        for a in anc_wires:
            qml.Hadamard(wires=a)

    # ============== main feature map ==============
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the HOSfix-1XX-HCW-EncZZ feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # input handling and clipping to [0,1]
        if x.ndim != 1 or x.shape[0] != self.D_FEATURES:
            raise ValueError(f"Expected x of shape ({self.D_FEATURES},), got {x.shape}")
        x = np.clip(x.astype(float, copy=False), 0.0, 1.0)

        # partition wires
        anc_wires: List[int] = list(range(self.m_anc))
        work_wires: List[int] = list(range(self.m_anc, self.n_qubits))

        # First encoder stack (U side)
        head_shift = 0
        for l in range(self.depth):
            self._encoder_layer(x=x, layer=l, work_wires=work_wires, head_shift=head_shift)
            # entangler + permutation per layer
            work_wires = self._cz_entangler_and_permute(work_wires=work_wires, stride=(2 * l + 1))
            head_shift += 1

        # Mixer M = M_tap · M_aa · M_X · M_Z
        self._mixer(x=x, anc_wires=anc_wires, work_wires=work_wires)

        # Second encoder stack (U side again)
        for l in range(self.depth):
            self._encoder_layer(x=x, layer=l, work_wires=work_wires, head_shift=head_shift)
            work_wires = self._cz_entangler_and_permute(work_wires=work_wires, stride=(2 * l + 3))
            head_shift += 1
