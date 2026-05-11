import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, pi, sqrt
from typing import List, Tuple


class HDBLatinMixPB3RxRzRxFeatureMap(BaseFeatureMap):
    """HDB-Latin-MixPB3-RxRzRx feature map.

    Implements a faithful builder with two head passes, Latin-style slotting of features,
    Rx-Rz-Rx microblocks, layerwise entanglers, and optional ancilla mixing.

    Notes:
        - Independent of qubit count (dynamic in n_qubits).
        - No measurements applied here (feature map only).
        - If ancilla_qubits > 0, heads are applied as controlled single-qubit rotations
          using the first ancilla qubit; ancilla mixers are inserted between head passes.
        - If ancilla_qubits == 0, heads are applied sequentially without control.

    Args:
        n_qubits (int): total available qubits on the device (work + ancilla).
        L (int, optional): number of layers in each head pass. Default: 10.
        ancilla_qubits (int, optional): number of ancilla qubits inside n_qubits. Default: 0.
        stride_RZ (int, optional): Latin mapping stride for Z-slots. Default: 31.
        stride_RX (int, optional): Latin mapping stride for X-slots. Default: 37.
        delta (float, optional): ancilla mixer scale. Default: 0.05.
        decorrelate_on_reuse (bool, optional): apply deterministic sign flips on pass 2. Default: True.
        entangler_mode (str, optional): one of {"mix3","ring"}. Default: "mix3".
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 10,
        ancilla_qubits: int = 0,
        stride_RZ: int = 31,
        stride_RX: int = 37,
        delta: float = 0.05,
        decorrelate_on_reuse: bool = True,
        entangler_mode: str = "mix3",
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L: int = int(L)
        self.stride_RZ: int = int(stride_RZ)
        self.stride_RX: int = int(stride_RX)
        self.delta: float = float(delta)
        self.decorrelate_on_reuse: bool = bool(decorrelate_on_reuse)
        self.entangler_mode: str = entangler_mode

        # Ancilla allocation inside available wires; ensure at least one work qubit
        max_anc = max(0, self.n_qubits - 1)
        self.ancilla_qubits: int = int(max(0, min(ancilla_qubits, max_anc)))
        self.work_qubits: int = self.n_qubits - self.ancilla_qubits

        # Precompute DCT-II columns used by ancilla mixer (deterministic indices)
        self._N_feat: int = 80
        self._w_cols: List[np.ndarray] = self._prepare_dct_bank(self._N_feat, self.L)

    # =======================
    # Core circuit builder
    # =======================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.work_qubits
        m = self.ancilla_qubits
        if Q <= 0:
            return  # nothing to do (safety)

        # Wire layout: work first, ancilla last
        work_wires = list(range(Q))
        anc_wires = list(range(Q, Q + m))

        # Initialize superpositions
        for w in work_wires:
            qml.Hadamard(wires=w)
        for a in anc_wires:
            qml.Hadamard(wires=a)

        # Center features and precompute per-slot base sums
        x = np.asarray(x).reshape(-1)
        if x.size != self._N_feat:
            # pad or truncate deterministically to 80 dims
            if x.size < self._N_feat:
                x = np.pad(x, (0, self._N_feat - x.size))
            else:
                x = x[: self._N_feat]
        xt = x - 0.5

        # Unscaled, normalized base angles per slot
        base_x1, base_x2, base_z = self._compute_slot_bases(xt, Q, self.L)

        # Define the Rx-Rz-Rx microblock
        def microblock(w: int, ax1: float, az: float, ax2: float) -> None:
            qml.RX(phi=ax1, wires=w)
            qml.RZ(phi=az, wires=w)
            qml.RX(phi=ax2, wires=w)

        # Controlled variants if ancilla present (use the first ancilla as control)
        ctrl0 = None
        ctrl1 = None
        if m > 0:
            ctrl0 = qml.ctrl(microblock, control=anc_wires[0], control_values=False)
            ctrl1 = qml.ctrl(microblock, control=anc_wires[0], control_values=True)

        # First head pass
        self._apply_head_pass(
            work_wires=work_wires,
            base_x1=base_x1,
            base_x2=base_x2,
            base_z=base_z,
            pass_index=0,
            ctrl0=ctrl0,
            ctrl1=ctrl1,
            microblock=microblock,
        )

        # Ancilla mixer stack
        if m > 0:
            self._apply_ancilla_mixer(xt, anc_wires)

        # Second head pass (with optional deterministic decorrelation)
        self._apply_head_pass(
            work_wires=work_wires,
            base_x1=base_x1,
            base_x2=base_x2,
            base_z=base_z,
            pass_index=1,
            ctrl0=ctrl0,
            ctrl1=ctrl1,
            microblock=microblock,
        )

    # =======================
    # Helpers: angles, hashing, entanglers, mixer
    # =======================
    def _gamma_eta(self, ell: int) -> Tuple[float, float]:
        # locked scales: gamma in {pi, pi/sqrt(2)}; eta in {pi/2, 3pi/5}
        gamma = pi if (ell % 2 == 0) else (pi / sqrt(2))
        eta = (pi / 2.0) if (ell % 2 == 0) else (3.0 * pi / 5.0)
        return gamma, eta

    def _apply_head_pass(
        self,
        work_wires: List[int],
        base_x1: np.ndarray,
        base_x2: np.ndarray,
        base_z: np.ndarray,
        pass_index: int,
        ctrl0,
        ctrl1,
        microblock,
    ) -> None:
        Q = len(work_wires)
        for ell in range(self.L):
            # entangler pattern per layer
            self._entangler_layer(ell, work_wires)

            gamma, eta = self._gamma_eta(ell)

            # apply microblocks for both heads h=0,1 on all qubits
            for q in range(Q):
                # angles per head, layer, qubit
                ax1_h0 = eta * base_x1[0, ell, q]
                az_h0 = gamma * base_z[0, ell, q]
                ax2_h0 = eta * base_x2[0, ell, q]
                ax1_h1 = eta * base_x1[1, ell, q]
                az_h1 = gamma * base_z[1, ell, q]
                ax2_h1 = eta * base_x2[1, ell, q]

                # optional deterministic decorrelation on second pass
                if self.decorrelate_on_reuse and pass_index == 1:
                    flip0 = self._slot_pass_flip(h=0, ell=ell, q=q, Q=Q)
                    flip1 = self._slot_pass_flip(h=1, ell=ell, q=q, Q=Q)
                    ax1_h0 *= flip0
                    az_h0 *= flip0
                    ax2_h0 *= flip0
                    ax1_h1 *= flip1
                    az_h1 *= flip1
                    ax2_h1 *= flip1

                if ctrl0 is not None and ctrl1 is not None:
                    # controlled on ancilla |0> for head 0, |1> for head 1
                    ctrl0(work_wires[q], ax1_h0, az_h0, ax2_h0)
                    ctrl1(work_wires[q], ax1_h1, az_h1, ax2_h1)
                else:
                    # no ancilla: apply head 0 then head 1 sequentially
                    microblock(work_wires[q], ax1_h0, az_h0, ax2_h0)
                    microblock(work_wires[q], ax1_h1, az_h1, ax2_h1)

    def _entangler_layer(self, ell: int, work_wires: List[int]) -> None:
        Q = len(work_wires)
        if Q <= 1:
            return
        mode = self.entangler_mode
        if mode == "ring":
            # CZ ring
            for i in range(Q - 1):
                qml.CZ(wires=[work_wires[i], work_wires[i + 1]])
            qml.CZ(wires=[work_wires[Q - 1], work_wires[0]])
            return

        # mix3: alternate ring, distance-2, and coprime-step patterns
        pat = ell % 3
        if pat == 0:
            # ring
            for i in range(Q - 1):
                qml.CZ(wires=[work_wires[i], work_wires[i + 1]])
            qml.CZ(wires=[work_wires[Q - 1], work_wires[0]])
        elif pat == 1:
            # distance-2
            used = set()
            for i in range(Q):
                j = (i + 2) % Q
                a, b = sorted((i, j))
                if (a, b) not in used and a != b:
                    qml.CZ(wires=[work_wires[a], work_wires[b]])
                    used.add((a, b))
        else:
            # coprime step (3, then 5, then 7 fallback)
            step = 3 if gcd(Q, 3) == 1 else (5 if gcd(Q, 5) == 1 else (7 if gcd(Q, 7) == 1 else 2))
            used = set()
            for i in range(Q):
                j = (i + step) % Q
                a, b = sorted((i, j))
                if (a, b) not in used and a != b:
                    qml.CZ(wires=[work_wires[a], work_wires[b]])
                    used.add((a, b))

    def _apply_ancilla_mixer(self, xt: np.ndarray, anc_wires: List[int]) -> None:
        # Deterministic L-layer mixer: per layer apply H-RZ-H on each ancilla
        for ell in range(self.L):
            # w_ell is normalized
            w_ell = self._w_cols[ell]
            val = float(np.dot(w_ell, xt))
            phi = self.delta * val
            for a in anc_wires:
                qml.Hadamard(wires=a)
                qml.RZ(phi=phi, wires=a)
                qml.Hadamard(wires=a)

    # =======================
    # Slot mapping and base sums
    # =======================
    def _compute_slot_bases(
        self, xt: np.ndarray, Q: int, L: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # shapes: (2 heads, L layers, Q qubits)
        base_x1 = np.zeros((2, L, Q), dtype=float)
        base_x2 = np.zeros((2, L, Q), dtype=float)
        base_z = np.zeros((2, L, Q), dtype=float)
        cnt_x1 = np.zeros((2, L, Q), dtype=float)
        cnt_x2 = np.zeros((2, L, Q), dtype=float)
        cnt_z = np.zeros((2, L, Q), dtype=float)

        S = 2 * Q * L  # total slots per head pass
        if S <= 0:
            return base_x1, base_x2, base_z

        for j in range(self._N_feat):
            val = float(xt[j])
            # X slots (x1)
            s_rx = (j * self.stride_RX) % S
            ell = s_rx // (2 * Q)
            rem = s_rx % (2 * Q)
            h = rem // Q
            q = rem % Q
            sign_x1 = self._sign_from_hash(j, s_rx, salt=0x1111)
            base_x1[h, ell, q] += sign_x1 * val
            cnt_x1[h, ell, q] += 1.0

            # X slots (x2) — decorrelate with an offset salt (same slotting, different sign pattern)
            sign_x2 = self._sign_from_hash(j, s_rx, salt=0x2222)
            base_x2[h, ell, q] += sign_x2 * val
            cnt_x2[h, ell, q] += 1.0

            # Z slots
            s_rz = (j * self.stride_RZ) % S
            ellz = s_rz // (2 * Q)
            remz = s_rz % (2 * Q)
            hz = remz // Q
            qz = remz % Q
            sign_z = self._sign_from_hash(j, s_rz, salt=0x3333)
            base_z[hz, ellz, qz] += sign_z * val
            cnt_z[hz, ellz, qz] += 1.0

        # normalize by sqrt(count) to maintain layerwise scale
        eps = 1e-12
        base_x1 = np.where(cnt_x1 > 0, base_x1 / np.sqrt(cnt_x1 + eps), base_x1)
        base_x2 = np.where(cnt_x2 > 0, base_x2 / np.sqrt(cnt_x2 + eps), base_x2)
        base_z = np.where(cnt_z > 0, base_z / np.sqrt(cnt_z + eps), base_z)
        return base_x1, base_x2, base_z

    # =======================
    # Deterministic hashing utilities
    # =======================
    @staticmethod
    def _bitmix(a: int, b: int, c: int) -> int:
        x = (a & 0xFFFFFFFF) * 0x9E3779B1
        x ^= ((b & 0xFFFFFFFF) * 0x85EBCA77) & 0xFFFFFFFF
        x ^= c & 0xFFFFFFFF
        x ^= (x >> 13)
        x = (x * 0xC2B2AE35) & 0xFFFFFFFF
        x ^= (x >> 16)
        return x & 0xFFFFFFFF

    def _sign_from_hash(self, feat_idx: int, slot_id: int, salt: int) -> float:
        h = self._bitmix(feat_idx, slot_id, salt)
        return -1.0 if (h & 1) else 1.0

    def _slot_pass_flip(self, h: int, ell: int, q: int, Q: int) -> float:
        # Pass-2 decorrelation: deterministic sign per slot
        s = ell * (2 * Q) + h * Q + q
        hcode = self._bitmix(s, 0xA5A5A5A5, 0x5A5A5A5A)
        return -1.0 if (hcode & 1) else 1.0

    # =======================
    # Ancilla DCT bank
    # =======================
    def _prepare_dct_bank(self, N: int, L: int) -> List[np.ndarray]:
        # Deterministic spread of DCT-II column indices across low-mid sequency
        cols = []
        start = 2  # skip k=0,1
        step = 7
        used = set()
        k = start
        for _ in range(L):
            while k in used or k >= N:
                k = ((k + step) % (N - 1)) + 1
            used.add(k)
            cols.append(self._dct_col(N, k))
            k = ((k + step) % (N - 1)) + 1
        return cols

    @staticmethod
    def _dct_col(N: int, k: int) -> np.ndarray:
        # DCT-II normalized column for index k (0..N-1)
        n = np.arange(N, dtype=float)
        if k == 0:
            c = sqrt(1.0 / N)
        else:
            c = sqrt(2.0 / N)
        v = c * np.cos(np.pi / N * (n + 0.5) * k)
        # ensure L2 normalization (numerical safety)
        nrm = np.linalg.norm(v) + 1e-12
        return v / nrm
