import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class CDMAHC1XFeatureMap(BaseFeatureMap):
    """CDMA‑HC‑1X: Code‑Division Head‑Conditioned Encoders with Single‑Tap Dual‑Basis Walk.

    Non-trainable, linear-in-x head-conditioned feature map. Two-sided encoders U_k(x),
    sparse in-encoder ZZ (degree ≤ 2), fixed CZ entanglers, and a global mixer with
    Z split-step walk, single X-basis tap, and light ancilla ring.

    Args:
        n_qubits (int): total number of device qubits.
        layers (int, optional): number of encoder layers L. Defaults to 2.
        ancilla_qubits (Optional[int], optional): number of head ancillas m (0..n_qubits-2). If None, set adaptively.
            Defaults to None.
        beta0 (float, optional): base scale for in-encoder ZZ (β_0). Defaults to float(np.pi/40).
        delta_x (float, optional): scale for the single X-basis mixer tap. Defaults to float(np.pi/64).
        delta_aa (float, optional): scale for ancilla ring ZZ. Defaults to float(np.pi/16).

    Notes:
        - All angles are fixed linear forms α·⟨g, x⟩ with pre-normalized sparse ±1 projection vectors.
        - Works for any number of qubits; defaults target a 10-qubit simulator.
    """

    # fixed constants
    _INPUT_DIM: int = 80
    _H_ORDER: int = 128  # Walsh-Hadamard size (power-of-two ≥ 80)
    _CYCLE = (1.0, np.sqrt(2) / 2.0, np.sqrt(3) / 2.0, np.sqrt(5) / 3.0)

    # fan-ins per projection kind (sparsity)
    _SIZES = {
        "X": 9,     # RX
        "Z": 12,    # RZ
        "Y": 9,     # RY
        "RZZ": 4,   # in-encoder ZZ
        "MZ": 4,    # Z-walk ancilla-work ZZ
        "MX": 3,    # X-tap ZZ
        "AA": 3,    # ancilla ring ZZ
        "C1": 4,    # coin phase step 1
        "C2": 4,    # coin phase step 2
    }

    # mixer fixed scales (kept modest)
    _DELTA_ZWALK: float = float(np.pi / 60.0)
    _DELTA_COIN1: float = float(np.pi / 32.0)
    _DELTA_COIN2: float = float(np.pi / 28.0)

    def __init__(
        self,
        n_qubits: int,
        layers: int = 2,
        ancilla_qubits: Optional[int] = None,
        beta0: float = float(np.pi / 40.0),
        delta_x: float = float(np.pi / 64.0),
        delta_aa: float = float(np.pi / 16.0),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.layers: int = int(layers)
        self.beta0: float = float(beta0)
        self.delta_x: float = float(delta_x)
        self.delta_aa: float = float(delta_aa)

        # determine head ancilla count (m) and work qubits (Q)
        if ancilla_qubits is None:
            # default heuristic: up to 3 heads, ~1/3 of device
            m_default = min(3, max(0, self.n_qubits // 3))
        else:
            m_default = max(0, int(ancilla_qubits))
        # ensure at least 2 work qubits if possible
        max_m = max(0, self.n_qubits - 2)
        if self.n_qubits <= 2:
            max_m = max(0, self.n_qubits - 1)
        self.m_anc: int = int(min(m_default, max_m))
        self.Q_work: int = int(self.n_qubits - self.m_anc)

        # precompute Walsh-Hadamard rows (±1), truncated to 80 dims
        self._H128: np.ndarray = self._build_hadamard(self._H_ORDER)[:, : self._INPUT_DIM]

    # ------------------------ helpers ------------------------
    def _c(self, ell: int) -> float:
        return self._CYCLE[(ell - 1) % 4]

    @staticmethod
    def _gray(k: int) -> int:
        return k ^ (k >> 1)

    def _had_row(self, idx: int) -> np.ndarray:
        return self._H128[idx % self._H_ORDER]

    @staticmethod
    def _mix_seed(*vals: int) -> int:
        seed = 0x9E3779B9
        for v in vals:
            seed = (seed ^ ((seed << 6) + (seed >> 2) + int(v))) & 0xFFFFFFFF
        return seed

    def _select_positions(self, s: int, seed: int) -> np.ndarray:
        s_eff = min(s, self._INPUT_DIM)
        rng = np.random.default_rng(seed)
        return rng.choice(self._INPUT_DIM, size=s_eff, replace=False)

    def _head_mask(self, k: int) -> np.ndarray:
        return self._had_row(self._gray(k))

    def _proj_vec(
        self,
        kind: str,
        k_head: int,
        ell: int,
        idx1: int,
        idx2: int = 0,
    ) -> np.ndarray:
        # deterministic sparse ±1 vector masked by head Walsh row, ℓ1-normalized
        kind_id = {
            "X": 11,
            "Z": 13,
            "Y": 17,
            "RZZ": 19,
            "MZ": 23,
            "MX": 29,
            "AA": 31,
            "C1": 37,
            "C2": 41,
        }[kind]
        base_row_idx = (7 * kind_id + 31 * k_head + 73 * ell + 97 * idx1 + 101 * idx2) % self._H_ORDER
        base_row = self._had_row(base_row_idx)
        mask = self._head_mask(k_head)
        signs = base_row * mask  # ±1
        s = self._SIZES[kind]
        pos = self._select_positions(s=s, seed=self._mix_seed(kind_id, k_head, ell, idx1, idx2))
        vec = np.zeros(self._INPUT_DIM, dtype=float)
        vec[pos] = signs[pos]
        denom = float(np.sum(np.abs(vec))) if np.any(vec) else 1.0
        return vec / denom

    @staticmethod
    def _lin(vec: np.ndarray, x: np.ndarray) -> float:
        return float(np.dot(vec, x))

    def _encoder_edges(self, Q: int, ell: int, k_head: int) -> List[Tuple[int, int]]:
        # degree ≤ 2 per layer using alternating perfect matchings
        edges: List[Tuple[int, int]] = []
        shift = (ell + k_head) % 2
        start = 0 if shift == 0 else 1
        for i in range(start, Q - 1, 2):
            edges.append((i, i + 1))
        return edges

    def _cz_ring(self, work_wires: List[int], controls: List[int], cvals: List[int]) -> None:
        if len(work_wires) < 2:
            return
        for i in range(len(work_wires)):
            a = work_wires[i]
            b = work_wires[(i + 1) % len(work_wires)]
            self._apply_controlled_pair_noparam(qml.CZ, wires_pair=(a, b), controls=controls, cvals=cvals)

    def _cz_dist2(self, work_wires: List[int], controls: List[int], cvals: List[int]) -> None:
        if len(work_wires) < 3:
            return
        for i in range(len(work_wires)):
            a = work_wires[i]
            b = work_wires[(i + 2) % len(work_wires)]
            if a < b:  # avoid duplicates
                self._apply_controlled_pair_noparam(qml.CZ, wires_pair=(a, b), controls=controls, cvals=cvals)

    def _ancilla_work_edges(self, offset: int) -> List[Tuple[int, int]]:
        if self.m_anc == 0 or self.Q_work == 0:
            return []
        edges: List[Tuple[int, int]] = []
        for a in range(self.m_anc):
            w_local = (a + offset) % self.Q_work
            edges.append((a, self.m_anc + w_local))
        return list(dict.fromkeys(edges))

    def _apply_controlled_single(self, op, phi: float, wire: int, controls: List[int], cvals: List[int]) -> None:
        if len(controls) == 0:
            op(phi=phi, wires=wire)
        else:
            qml.ctrl(op=op, control=controls, control_values=cvals)(phi=phi, wires=wire)

    def _apply_controlled_pair(self, op, phi: float, wires_pair: Tuple[int, int], controls: List[int], cvals: List[int]) -> None:
        if len(controls) == 0:
            op(phi=phi, wires=wires_pair)
        else:
            qml.ctrl(op=op, control=controls, control_values=cvals)(phi=phi, wires=wires_pair)

    def _apply_controlled_pair_noparam(self, op, wires_pair: Tuple[int, int], controls: List[int], cvals: List[int]) -> None:
        if len(controls) == 0:
            op(wires=wires_pair)
        else:
            qml.ctrl(op=op, control=controls, control_values=cvals)(wires=wires_pair)

    # ------------------------ circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create CDMA‑HC‑1X quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0,1].
        """
        # ensure 80-dim vector (pad/truncate deterministically)
        if x.shape[0] < self._INPUT_DIM:
            x_use = np.pad(x, (0, self._INPUT_DIM - x.shape[0]))
        else:
            x_use = x[: self._INPUT_DIM]

        m = self.m_anc
        Q = self.Q_work
        anc_wires = list(range(m))
        work_wires = list(range(m, m + Q))

        # prepare head superposition |+>^m
        if m > 0:
            for a in anc_wires:
                qml.Hadamard(wires=a)

        # per-head encoder U_k(x)
        def apply_Uk(k_head: int) -> None:
            controls = anc_wires
            if m > 0:
                cvals = [((k_head >> i) & 1) for i in range(m)]
            else:
                cvals = []

            for ell in range(1, self.layers + 1):
                # layer scales
                cX = (np.pi / 2.0) * self._c(ell)
                cZ = np.pi * self._c(ell + 1)
                cY = (np.pi / np.sqrt(2.0)) * self._c(ell + 2)
                beta_l = (self.beta0) * self._c(ell + 3)

                # fixed CZ entanglers (ring + distance-2)
                self._cz_ring(work_wires=work_wires, controls=controls, cvals=cvals)
                self._cz_dist2(work_wires=work_wires, controls=controls, cvals=cvals)

                # per-qubit single-qubit encoders: RZ then RX, later RY
                for q_local, w in enumerate(work_wires):
                    vZ = self._proj_vec("Z", k_head=k_head, ell=ell, idx1=q_local)
                    vX = self._proj_vec("X", k_head=k_head, ell=ell, idx1=q_local)
                    thZ = cZ * self._lin(vZ, x_use)
                    thX = cX * self._lin(vX, x_use)
                    self._apply_controlled_single(qml.RZ, phi=thZ, wire=w, controls=controls, cvals=cvals)
                    self._apply_controlled_single(qml.RX, phi=thX, wire=w, controls=controls, cvals=cvals)

                # in-encoder sparse ZZ edges (degree ≤ 2)
                enc_edges = self._encoder_edges(Q=Q, ell=ell, k_head=k_head)
                for (i_local, j_local) in enc_edges:
                    wi, wj = work_wires[i_local], work_wires[j_local]
                    vr = self._proj_vec("RZZ", k_head=k_head, ell=ell, idx1=i_local, idx2=j_local)
                    phi = beta_l * self._lin(vr, x_use)
                    self._apply_controlled_pair(qml.IsingZZ, phi=phi, wires_pair=(wi, wj), controls=controls, cvals=cvals)

                # finish with RY on all work qubits
                for q_local, w in enumerate(work_wires):
                    vY = self._proj_vec("Y", k_head=k_head, ell=ell, idx1=q_local)
                    thY = cY * self._lin(vY, x_use)
                    self._apply_controlled_single(qml.RY, phi=thY, wire=w, controls=controls, cvals=cvals)

        # head-conditioned U(x) before mixer
        if m == 0:
            apply_Uk(0)
        else:
            for k in range(2 ** m):
                apply_Uk(k)

        # Mixer M = M_Z · M_X · M_aa (global, device-independent)
        # Z split-step walk with ancilla coins
        if m > 0 and Q > 0:
            # H on ancillas
            for a in anc_wires:
                qml.Hadamard(wires=a)
            # Step 1: ancilla coins (RZ) and ancilla-work ZZ with offset 1
            for a in range(m):
                vw = self._proj_vec("C1", k_head=0, ell=1, idx1=a)
                phi = self._DELTA_COIN1 * self._lin(vw, x_use)
                qml.RZ(phi=phi, wires=a)
            EZ1 = self._ancilla_work_edges(offset=1)
            for (aw, ww) in EZ1:
                vp = self._proj_vec("MZ", k_head=0, ell=1, idx1=aw, idx2=ww)
                phi = self._DELTA_ZWALK * self._lin(vp, x_use)
                qml.IsingZZ(phi=phi, wires=(aw, ww))
            # Step 2: new coins and offset 2 edges
            for a in range(m):
                vw = self._proj_vec("C2", k_head=0, ell=2, idx1=a)
                phi = self._DELTA_COIN2 * self._lin(vw, x_use)
                qml.RZ(phi=phi, wires=a)
            EZ2 = self._ancilla_work_edges(offset=2 % max(1, Q))
            # ensure disjoint from EZ1
            EZ2 = [e for e in EZ2 if e not in EZ1]
            for (aw, ww) in EZ2:
                vp = self._proj_vec("MZ", k_head=0, ell=2, idx1=aw, idx2=ww)
                phi = self._DELTA_ZWALK * self._lin(vp, x_use)
                qml.IsingZZ(phi=phi, wires=(aw, ww))
            # close H on ancillas
            for a in anc_wires:
                qml.Hadamard(wires=a)

        # Single X-basis tap on disjoint ancilla-work edges (offset 0)
        EX = self._ancilla_work_edges(offset=0)
        WX = sorted({w for (_, w) in EX})
        for w in WX:
            qml.Hadamard(wires=w)
        for (aw, ww) in EX:
            vp = self._proj_vec("MX", k_head=0, ell=1, idx1=aw, idx2=ww)
            phi = self.delta_x * self._lin(vp, x_use)
            qml.IsingZZ(phi=phi, wires=(aw, ww))
        for w in WX:
            qml.Hadamard(wires=w)

        # Light ancilla ring
        if m >= 2:
            for a in range(m):
                a1 = a
                a2 = (a + 1) % m
                vv = self._proj_vec("AA", k_head=0, ell=1, idx1=a1, idx2=a2)
                phi = self.delta_aa * self._lin(vv, x_use)
                qml.IsingZZ(phi=phi, wires=(a1, a2))

        # head-conditioned U(x) after mixer
        if m == 0:
            apply_Uk(0)
        else:
            for k in range(2 ** m):
                apply_Uk(k)

    # ------------------------ static utils ------------------------
    @classmethod
    def _build_hadamard(cls, order: int) -> np.ndarray:
        # Sylvester construction (order must be power of 2)
        assert (order & (order - 1)) == 0 and order > 0, "order must be power of 2"
        H = np.array([[1]], dtype=int)
        while H.shape[0] < order:
            H = np.block([[H, H], [H, -H]])
        return H
