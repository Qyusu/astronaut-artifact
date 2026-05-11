import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional


class AMXCMRPQFMFeatureMap(BaseFeatureMap):
    """AMX-CMRP-QFM: Ancilla‑Mixed Coherent Multi‑Head Random‑Projection Feature Map.

    This feature map implements a coherent multi-head random projection encoder with
    ancilla-driven amplitude mixing. It is fully data-linear, non-trainable, and
    scales to any number of qubits.

    Args:
        n_qubits (int): total number of qubits (ancilla + work)
        ancilla_qubits (Optional[int], optional): number of ancilla qubits m used to create
            2^m heads. If None, set adaptively for given n_qubits. Defaults to None.
        fan_in (int, optional): number of nonzero entries in each sparse projection row.
            Must be even; will be clipped to [2, input_dim]. Defaults to 6.
        reupload_layers (Optional[int], optional): number of data re-uploading layers L per head block.
            If None, computed as ceil(80/(2*Q)). Defaults to None.
        gamma (float, optional): RZ encoding scale. Defaults to np.pi.
        eta (float, optional): RX encoding scale. Defaults to np.pi/2.
        delta (float, optional): ancilla mixer RZ scale. Defaults to np.pi/3.
    """

    # fixed constants
    _INPUT_DIM: int = 80
    _HADAMARD_SIZE: int = 128  # Sylvester size >= 80

    def __init__(
        self,
        n_qubits: int,
        ancilla_qubits: Optional[int] = None,
        fan_in: int = 6,
        reupload_layers: Optional[int] = None,
        gamma: float = np.pi,
        eta: float = np.pi / 2,
        delta: float = np.pi / 3,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        # choose a small number of ancillas by default: ~20% of total, at least 1, at most 3
        if ancilla_qubits is None:
            m_guess = max(1, n_qubits // 5)
            ancilla_qubits = int(np.clip(m_guess, 1, 3))
        ancilla_qubits = int(np.clip(ancilla_qubits, 1, max(1, n_qubits - 1)))

        self.n_qubits: int = n_qubits
        self.m: int = ancilla_qubits  # ancillas
        self.Q: int = self.n_qubits - self.m  # work qubits

        # ensure at least one work qubit
        if self.Q < 1:
            # fallback: reserve 1 work qubit
            self.m = self.n_qubits - 1
            self.Q = 1

        # fan-in must be even and within [2, INPUT_DIM]
        fi = int(max(2, min(self._INPUT_DIM, fan_in)))
        if fi % 2 == 1:
            fi += 1
        self.fan_in: int = fi

        # data re-uploading layers
        if reupload_layers is None:
            # two-axis upload per layer per work qubit; cover 80 features at least once
            reupload_layers = int(np.ceil(self._INPUT_DIM / (2 * max(1, self.Q))))
        self.L: int = max(1, int(reupload_layers))

        # angle scales
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        self.delta: float = float(delta)

        # cached wires
        self.ancilla_wires: List[int] = list(range(self.m))
        self.work_wires: List[int] = list(range(self.m, self.n_qubits))

        # precompute Sylvester-Hadamard bank (deterministic ±1)
        self._H_bank: np.ndarray = self._sylvester_hadamard(self._HADAMARD_SIZE)[:, : self._INPUT_DIM]

    # ---------------------- helpers: structure ----------------------
    def _prepare_input(self, x: np.ndarray) -> np.ndarray:
        v = np.asarray(x, dtype=float).reshape(-1)
        if v.size < self._INPUT_DIM:
            pad = np.zeros(self._INPUT_DIM - v.size, dtype=float)
            v = np.concatenate([v, pad])
        elif v.size > self._INPUT_DIM:
            v = v[: self._INPUT_DIM]
        return v

    def _sylvester_hadamard(self, n: int) -> np.ndarray:
        H = np.array([[1]], dtype=int)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _row_from_bank(self, r: int) -> np.ndarray:
        return self._H_bank[r % self._H_bank.shape[0]]

    def _balanced_sparse_indices(self, row: np.ndarray, count: int, offset: int) -> np.ndarray:
        # select count/2 +1s and count/2 -1s deterministically with wrap-around
        half = count // 2
        pos_idx = np.flatnonzero(row > 0)
        neg_idx = np.flatnonzero(row < 0)
        # ensure availability (Hadamard rows are balanced)
        if pos_idx.size == 0 or neg_idx.size == 0:
            # fallback to first indices
            all_idx = np.arange(row.size)
            sel = (offset + np.arange(count)) % row.size
            return all_idx[sel]
        pos_sel = pos_idx[(offset + np.arange(half)) % pos_idx.size]
        neg_sel = neg_idx[(offset + np.arange(half)) % neg_idx.size]
        return np.concatenate([pos_sel, neg_sel])

    def _slot_id(self, k: int, layer: int, qpos: int, axis: str) -> int:
        # unique integer per (k, layer, qpos, axis)
        axis_code = 0 if axis == "z" else 1
        return (((k * self.L) + layer) * max(1, self.Q) + qpos) * 2 + axis_code

    def _proj_angle(self, x: np.ndarray, k: int, layer: int, qpos: int, axis: str) -> float:
        # deterministic mapping to hadamard row and offset
        sid = self._slot_id(k=k, layer=layer, qpos=qpos, axis=axis)
        row_idx = (37 * sid + 11) % self._HADAMARD_SIZE
        offset = (19 * sid + 7) % self._INPUT_DIM
        row = self._row_from_bank(row_idx)
        idx = self._balanced_sparse_indices(row=row, count=self.fan_in, offset=offset)
        coeff = row[idx].astype(float)
        val = float(np.dot(coeff, x[idx])) / float(self.fan_in)  # L1 normalization
        return (self.gamma if axis == "z" else self.eta) * val

    def _ancilla_mixer_angle(self, x: np.ndarray, a: int) -> float:
        # ancilla-specific sparse balanced vector
        row_idx = (53 * (a + 1) + 3) % self._HADAMARD_SIZE
        offset = (29 * (a + 1) + 5) % self._INPUT_DIM
        row = self._row_from_bank(row_idx)
        idx = self._balanced_sparse_indices(row=row, count=self.fan_in, offset=offset)
        coeff = row[idx].astype(float)
        val = float(np.dot(coeff, x[idx])) / float(self.fan_in)
        return self.delta * val

    def _apply_entangler(self, wires_order: List[int], pattern: int) -> None:
        Q = len(wires_order)
        if Q < 2:
            return
        if pattern == 0:
            # CZ ring nearest neighbors
            for i in range(Q):
                qml.CZ(wires=[wires_order[i], wires_order[(i + 1) % Q]])
        elif pattern == 1:
            # CZ distance-2 (skip one)
            if Q >= 3:
                for i in range(Q):
                    j = (i + 2) % Q
                    if i < j or (i + 2) < Q:  # avoid duplicating pairs on modulo wrap
                        qml.CZ(wires=[wires_order[i], wires_order[j]])
        else:
            # sparse expander: jump by 3 (works for Q>=4)
            if Q >= 4:
                seen = set()
                for i in range(Q):
                    j = (i + 3) % Q
                    a, b = sorted([i, j])
                    if (a, b) in seen:
                        continue
                    seen.add((a, b))
                    qml.CZ(wires=[wires_order[i], wires_order[j]])

    def _permute_work_order(self, wires_order: List[int]) -> List[int]:
        # perfect-shuffle inspired permutation to decorrelate neighborhoods
        Q = len(wires_order)
        if Q <= 2:
            return wires_order[:]
        new_order = [None] * Q
        for i in range(Q - 1):
            new_order[(2 * i) % (Q - 1)] = wires_order[i]
        new_order[Q - 1] = wires_order[Q - 1]
        return new_order  # type: ignore

    # ---------------------- feature map circuit ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the AMX-CMRP-QFM quantum feature map circuit.

        The input data is a sample compressed to 80 features in [0, 1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # sanitize input
        x = self._prepare_input(x)

        # prepare initial states
        for a in self.ancilla_wires:
            qml.Hadamard(wires=a)
        for w in self.work_wires:
            qml.Hadamard(wires=w)

        # convenience controlled single-qubit rotations with ancilla controls (all-ones condition)
        ctrl_RZ = qml.ctrl(qml.RZ, control=self.ancilla_wires)
        ctrl_RX = qml.ctrl(qml.RX, control=self.ancilla_wires)

        M = 1 << self.m  # number of heads

        # 1) First controlled encoder block (data re-uploading + entanglers)
        wires_order = self.work_wires[:]
        for layer in range(self.L):
            # apply head-wise controlled single-qubit encoders for this layer
            for k in range(M):
                # flip ancillas so that target head |k> maps to |11..1>
                bits = [(k >> a) & 1 for a in range(self.m)]
                for a, b in enumerate(bits):
                    if b == 0:
                        qml.PauliX(wires=self.ancilla_wires[a])
                # controlled rotations on each work qubit position in current order
                for qpos, w in enumerate(wires_order):
                    phi_z = self._proj_angle(x=x, k=k, layer=layer, qpos=qpos, axis="z")
                    phi_x = self._proj_angle(x=x, k=k, layer=layer, qpos=qpos, axis="x")
                    ctrl_RZ(phi=phi_z, wires=w)
                    ctrl_RX(phi=phi_x, wires=w)
                # undo flips
                for a, b in enumerate(bits):
                    if b == 0:
                        qml.PauliX(wires=self.ancilla_wires[a])
            # data-independent entangler (uncontrolled; same across heads)
            pattern = layer % 3
            self._apply_entangler(wires_order=wires_order, pattern=pattern)
            # fixed wire permutation between layers
            wires_order = self._permute_work_order(wires_order)

        # 2) Ancilla mixer: H^m -> RZ phases from x -> H^m
        for a in self.ancilla_wires:
            qml.Hadamard(wires=a)
        for i, a in enumerate(self.ancilla_wires):
            phi_a = self._ancilla_mixer_angle(x=x, a=i)
            qml.RZ(phi=phi_a, wires=a)
        for a in self.ancilla_wires:
            qml.Hadamard(wires=a)

        # 3) Second controlled encoder block (identical structure)
        wires_order = self.work_wires[:]
        for layer in range(self.L):
            for k in range(M):
                bits = [(k >> a) & 1 for a in range(self.m)]
                for a, b in enumerate(bits):
                    if b == 0:
                        qml.PauliX(wires=self.ancilla_wires[a])
                for qpos, w in enumerate(wires_order):
                    phi_z = self._proj_angle(x=x, k=k, layer=layer, qpos=qpos, axis="z")
                    phi_x = self._proj_angle(x=x, k=k, layer=layer, qpos=qpos, axis="x")
                    ctrl_RZ(phi=phi_z, wires=w)
                    ctrl_RX(phi=phi_x, wires=w)
                for a, b in enumerate(bits):
                    if b == 0:
                        qml.PauliX(wires=self.ancilla_wires[a])
            pattern = layer % 3
            self._apply_entangler(wires_order=wires_order, pattern=pattern)
            wires_order = self._permute_work_order(wires_order)
