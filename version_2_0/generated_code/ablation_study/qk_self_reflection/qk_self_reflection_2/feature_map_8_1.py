import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class HCEncZZ1XHOSFeatureMap(BaseFeatureMap):
    """HC‑EncZZ‑1X‑HOS: Head‑Conditioned Encoders with In‑Encoder ZZ and a Single X‑Tap Dual‑Basis Walk.

    Non-trainable, head-conditioned feature map with two-sided encoders, sparse linear projections,
    in-encoder ZZ couplings (degree ≤ 2 per layer), and a single X-basis tap in the mixer.

    Args:
        n_qubits (int): total number of device qubits.
        layers (int, optional): number of encoder layers L. Defaults to 2.
        ancilla_qubits (Optional[int], optional): number of head ancillas m; if None, set adaptively.
            Defaults to None.
        gamma (float, optional): global Lipschitz-aware scale γ ∈ (0,1]. Defaults to 0.9.
        beta0 (float, optional): base scale for in-encoder ZZ (before γ and c_ℓ cycle). Defaults to np.pi/48.
        delta_x (float, optional): scale for single X-basis mixer tap. Defaults to np.pi/96.
        delta_aa (float, optional): scale for ancilla ring mixer. Defaults to np.pi/24.

    Notes:
        - The map uses only fixed, linear functions of x for all gate parameters.
        - Angles are constructed from sparse ±1 Walsh projections with ℓ1 normalization.
        - Works for any number of qubits; recommended performance target n_qubits=10.
    """

    # fixed class-level constants (non-essential aux settings)
    _INPUT_DIM: int = 80
    _H_ORDER: int = 128  # Walsh-Hadamard order (>= 80)
    _CYCLE: Tuple[float, float, float, float] = (1.0, np.sqrt(2) / 2.0, np.sqrt(3) / 2.0, np.sqrt(5) / 3.0)
    _SIZES = {
        "X": 9,    # fan-in for RX projections
        "Z": 12,   # fan-in for RZ projections
        "Y": 9,    # fan-in for RY projections
        "RZZ": 4,  # fan-in for in-encoder ZZ projections
        "MX": 3,   # fan-in for mixer X-tap ancilla-work ZZ projections
        "MZ": 4,   # fan-in for mixer Z-walk ancilla-work ZZ projections
        "AA": 3,   # fan-in for ancilla ring ZZ projections
    }
    _DELTA_Z: float = np.pi / 80.0  # fixed Z-walk scale (kept modest)

    def __init__(
        self,
        n_qubits: int,
        layers: int = 2,
        ancilla_qubits: Optional[int] = None,
        gamma: float = 0.9,
        beta0: float = float(np.pi / 48.0),
        delta_x: float = float(np.pi / 96.0),
        delta_aa: float = float(np.pi / 24.0),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers)
        self.gamma: float = float(gamma)
        self.beta0: float = float(beta0)
        self.delta_x: float = float(delta_x)
        self.delta_aa: float = float(delta_aa)

        # determine ancilla/work split
        if ancilla_qubits is None:
            # default: up to 3 ancillas, scaled by device size
            m_default = min(3, max(1, n_qubits // 4)) if n_qubits >= 4 else (1 if n_qubits >= 3 else 0)
        else:
            m_default = max(0, int(ancilla_qubits))
        # ensure at least 1 work qubit; prefer 2 for disjoint edges
        max_m = max(0, n_qubits - 2)
        if n_qubits <= 2:
            max_m = max(0, n_qubits - 1)
        self.m_anc: int = int(min(m_default, max_m))
        self.Q_work: int = int(self.n_qubits - self.m_anc)

        # precompute Walsh-Hadamard rows (±1), truncated to input dim
        self._H128: np.ndarray = self._build_hadamard(self._H_ORDER)[:, : self._INPUT_DIM]

    # -------------------------- helper utilities --------------------------
    def _c(self, ell: int) -> float:
        return self._CYCLE[(ell - 1) % 4]

    @staticmethod
    def _gray_code(k: int) -> int:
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
        # Gray-indexed Walsh mask per head
        idx = self._gray_code(k) % self._H_ORDER
        return self._had_row(idx)

    def _proj_vec(
        self,
        kind: str,
        k_head: int,
        ell: int,
        local_idx_1: int,
        local_idx_2: int = 0,
    ) -> np.ndarray:
        # deterministic sparse ±1 vector with ℓ1=1, masked by head Walsh row
        # choose a base row index via mixed hashing across identifiers
        kind_id = {
            "X": 1,
            "Z": 2,
            "Y": 3,
            "RZZ": 4,
            "MX": 5,
            "MZ": 6,
            "AA": 7,
        }[kind]
        base_row_idx = (17 * kind_id + 31 * k_head + 73 * ell + 97 * local_idx_1 + 101 * local_idx_2) % self._H_ORDER
        base_row = self._had_row(base_row_idx)
        head_mask = self._head_mask(k_head)
        signs = base_row * head_mask  # elementwise ±1
        s = self._SIZES[kind]
        seed = self._mix_seed(kind_id, k_head, ell, local_idx_1, local_idx_2)
        pos = self._select_positions(s=s, seed=seed)
        vec = np.zeros(self._INPUT_DIM, dtype=float)
        vec[pos] = signs[pos]
        denom = float(np.sum(np.abs(vec))) if np.any(vec) else 1.0
        vec = vec / denom
        return vec

    def _lin(self, vec: np.ndarray, x: np.ndarray) -> float:
        return float(np.dot(vec, x))

    def _encoder_edges(self, Q: int, ell: int, k_head: int) -> List[Tuple[int, int]]:
        # two perfect matchings alternating with (ell + k_head) parity; degree ≤ 2 across two layers
        edges: List[Tuple[int, int]] = []
        shift = (ell + k_head) % 2
        start = 0 if shift == 0 else 1
        for i in range(start, Q - 1, 2):
            edges.append((i, i + 1))
        # if odd Q and shift==1, optionally wrap last with first to keep degree small (skip to ensure degree ≤ 2)
        return edges

    def _ancilla_work_edges(self, offset: int) -> List[Tuple[int, int]]:
        # deterministic ancilla->work pairing with offset to ensure disjoint sets
        if self.m_anc == 0 or self.Q_work == 0:
            return []
        edges: List[Tuple[int, int]] = []
        for a in range(self.m_anc):
            w_local = (a + offset) % self.Q_work
            a_wire = a
            w_wire = self.m_anc + w_local
            edges.append((a_wire, w_wire))
        # de-duplicate in case Q_work < m_anc
        edges = list(dict.fromkeys(edges))
        return edges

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

    # -------------------------- circuit construction --------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the HC‑EncZZ‑1X‑HOS feature map.
        The input data is a sample (80,)-vector in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure input length
        if x.shape[0] < self._INPUT_DIM:
            # pad with zeros if needed
            x_use = np.pad(x, (0, self._INPUT_DIM - x.shape[0]))
        else:
            x_use = x[: self._INPUT_DIM]

        m = self.m_anc
        Q = self.Q_work
        anc_wires = list(range(m))
        work_wires = list(range(m, m + Q))

        # prepare head superposition
        if m > 0:
            for a in anc_wires:
                qml.Hadamard(wires=a)

        # helper: apply one full encoder stack conditioned on head k
        def apply_Uk(k_head: int) -> None:
            controls = anc_wires
            if m > 0:
                # little-endian bit order over ancilla wires [0..m-1]
                cvals = [((k_head >> i) & 1) for i in range(m)]
            else:
                cvals = []

            for ell in range(1, self.layers + 1):
                cX = (np.pi / 2.0) * self.gamma * self._c(ell)
                cZ = np.pi * self.gamma * self._c(ell + 1)
                cY = (np.pi / np.sqrt(2.0)) * self.gamma * self._c(ell + 2)
                beta_l = (self.beta0 * self.gamma) * self._c(ell + 3)

                # per-qubit RX/RZ then ZZ then RY (non-commuting placements)
                for q_local, w in enumerate(work_wires):
                    # X, Z, Y projections (sparse) with head mask
                    vx = self._proj_vec("X", k_head=k_head, ell=ell, local_idx_1=q_local)
                    vz = self._proj_vec("Z", k_head=k_head, ell=ell, local_idx_1=q_local)
                    vy = self._proj_vec("Y", k_head=k_head, ell=ell, local_idx_1=q_local)

                    thx = cX * self._lin(vx, x_use)
                    thz = cZ * self._lin(vz, x_use)
                    thy = cY * self._lin(vy, x_use)

                    # order: RZ then RX
                    self._apply_controlled_single(qml.RZ, phi=thz, wire=w, controls=controls, cvals=cvals)
                    self._apply_controlled_single(qml.RX, phi=thx, wire=w, controls=controls, cvals=cvals)

                # in-encoder sparse ZZ edges (degree ≤ 2 per layer)
                enc_edges = self._encoder_edges(Q=Q, ell=ell, k_head=k_head)
                for e_idx, (i_local, j_local) in enumerate(enc_edges):
                    wi, wj = work_wires[i_local], work_wires[j_local]
                    vr = self._proj_vec("RZZ", k_head=k_head, ell=ell, local_idx_1=i_local, local_idx_2=j_local)
                    phi = beta_l * self._lin(vr, x_use)
                    self._apply_controlled_pair(qml.IsingZZ, phi=phi, wires_pair=(wi, wj), controls=controls, cvals=cvals)

                # finish with RY on all work qubits
                for q_local, w in enumerate(work_wires):
                    vy = self._proj_vec("Y", k_head=k_head, ell=ell, local_idx_1=q_local)
                    thy = cY * self._lin(vy, x_use)
                    self._apply_controlled_single(qml.RY, phi=thy, wire=w, controls=controls, cvals=cvals)

        # head-conditioned U(x) before mixer
        if m == 0:
            apply_Uk(0)
        else:
            for k in range(2 ** m):
                apply_Uk(k)

        # Mixer M = M_aa M_X M_Z
        # 1) Single X-basis tap with disjoint ancilla-work edges E^(X)
        EX = self._ancilla_work_edges(offset=0)
        WX = sorted({w for ((_, w)) in EX})
        for w in WX:
            qml.Hadamard(wires=w)
        for idx, (a_wire, w_wire) in enumerate(EX):
            v = self._proj_vec("MX", k_head=0, ell=1, local_idx_1=a_wire, local_idx_2=w_wire)
            phi = (self.delta_x * self.gamma) * self._lin(v, x_use)
            qml.IsingZZ(phi=phi, wires=(a_wire, w_wire))
        for w in WX:
            qml.Hadamard(wires=w)

        # 2) Light ancilla ring on Z
        if m >= 2:
            for a in range(m):
                a1 = a
                a2 = (a + 1) % m
                v = self._proj_vec("AA", k_head=0, ell=1, local_idx_1=a1, local_idx_2=a2)
                phi = (self.delta_aa * self.gamma) * self._lin(v, x_use)
                qml.IsingZZ(phi=phi, wires=(a1, a2))

        # 3) Z split-step ancilla-work walk with offset 1, disjoint from EX
        EZ_all = self._ancilla_work_edges(offset=1)
        EX_set = set(EX)
        EZ = [e for e in EZ_all if e not in EX_set]
        for idx, (a_wire, w_wire) in enumerate(EZ):
            v = self._proj_vec("MZ", k_head=0, ell=1, local_idx_1=a_wire, local_idx_2=w_wire)
            phi = (self._DELTA_Z * self.gamma) * self._lin(v, x_use)
            qml.IsingZZ(phi=phi, wires=(a_wire, w_wire))

        # head-conditioned U(x) after mixer
        if m == 0:
            apply_Uk(0)
        else:
            for k in range(2 ** m):
                apply_Uk(k)

    # -------------------------- static builders --------------------------
    @classmethod
    def _build_hadamard(cls, order: int) -> np.ndarray:
        # Sylvester construction of Hadamard matrix (order is power of 2)
        assert (order & (order - 1)) == 0 and order > 0, "order must be power of 2"
        H = np.array([[1]], dtype=int)
        while H.shape[0] < order:
            H = np.block([[H, H], [H, -H]])
        return H
