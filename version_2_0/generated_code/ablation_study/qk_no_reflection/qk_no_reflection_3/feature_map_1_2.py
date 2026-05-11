import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional


class PHLSQFMFeatureMap(BaseFeatureMap):
    """PHLS-QFM: Paley–Hadamard Low‑Coherence Superposed Feature Map with Wire Permutations.

    Deterministic multi-head coherent encoding using a Paley-modulated Sylvester-Hadamard frame.
    Angles are linear in x with L1 normalization; entanglers and fixed wire permutations
    decorrelate interactions across layers. Works with any number of qubits.

    Args:
        n_qubits (int): total number of qubits (ancilla + work)
        ancilla_qubits (Optional[int], optional): number of ancilla qubits m (2^m heads).
            Default chooses ~20% of qubits, clipped to [1, 3]. Defaults to None.
        fan_in (int, optional): number of nonzero features per projection (even).
            Effective range [2, 80]. Defaults to 6.
        reupload_layers (Optional[int], optional): number of data re-uploading layers L.
            If None, computed as ceil(80/(2*Q)). Defaults to None.
        gamma (float, optional): scale for RZ angles. Defaults to np.pi.
        eta (float, optional): scale for RX angles. Defaults to np.pi/2.
    """

    # fixed design constants
    _INPUT_DIM: int = 80
    _HADAMARD_SIZE: int = 128  # use Sylvester H_128 and prune to 80 columns

    def __init__(
        self,
        n_qubits: int,
        ancilla_qubits: Optional[int] = None,
        fan_in: int = 6,
        reupload_layers: Optional[int] = None,
        gamma: float = np.pi,
        eta: float = np.pi / 2,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)

        # choose ancilla count adaptively; cap at 3 to keep cost moderate
        if ancilla_qubits is None:
            m_guess = max(1, n_qubits // 5)
            ancilla_qubits = int(np.clip(m_guess, 1, 3))
        self.m: int = int(np.clip(int(ancilla_qubits), 1, max(1, n_qubits - 1)))

        self.n_qubits: int = n_qubits
        self.Q: int = max(1, self.n_qubits - self.m)  # work qubits (ensure >=1)

        # fan-in: even and within [2, 80]
        fi = int(max(2, min(self._INPUT_DIM, fan_in)))
        if fi % 2 == 1:
            fi += 1
        self.fan_in: int = fi

        # layers to cover all features at least once per axis
        if reupload_layers is None:
            reupload_layers = int(np.ceil(self._INPUT_DIM / (2 * max(1, self.Q))))
        self.L: int = max(1, int(reupload_layers))

        # angle scales
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)

        # wires
        self.ancilla_wires: List[int] = list(range(self.m))
        self.work_wires: List[int] = list(range(self.m, self.n_qubits))

        # Precompute Paley–Hadamard frame bank F = D * H_128, prune to 80 columns.
        # Legendre sequence modulo prime p=127 (p ≡ 3 mod 4 is fine for fixed phase pattern).
        self._H_bank: np.ndarray = self._paley_hadamard_bank(self._HADAMARD_SIZE, self._INPUT_DIM)

    # ---------------------- utilities ----------------------
    def _prepare_input(self, x: np.ndarray) -> np.ndarray:
        v = np.asarray(x, dtype=float).reshape(-1)
        if v.size < self._INPUT_DIM:
            v = np.pad(v, (0, self._INPUT_DIM - v.size))
        elif v.size > self._INPUT_DIM:
            v = v[: self._INPUT_DIM]
        return v

    def _sylvester_hadamard(self, n: int) -> np.ndarray:
        H = np.array([[1]], dtype=int)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _paley_diagonal(self, n: int) -> np.ndarray:
        # Construct chi of length n using Legendre symbol mod p=127; set chi[0]=1, repeat if needed.
        p = 127
        chi = np.ones(n, dtype=int)
        for i in range(1, min(n, p)):
            # Legendre symbol (i|p): pow(i, (p-1)//2, p) -> 1 for quadratic residue, p-1 for non-residue
            ls = pow(i, (p - 1) // 2, p)
            chi[i] = 1 if ls == 1 else -1
        # if n > p, wrap values (not needed for 128)
        if n > p:
            for i in range(p, n):
                chi[i] = chi[i - p]
        return chi

    def _paley_hadamard_bank(self, n: int, cols: int) -> np.ndarray:
        H = self._sylvester_hadamard(n).astype(int)
        chi = self._paley_diagonal(n).reshape(-1, 1)
        F = (chi * H)[:, :cols]  # shape (n, cols), entries in {+1, -1}
        return F

    def _row_from_bank(self, r: int) -> np.ndarray:
        return self._H_bank[r % self._H_bank.shape[0]]

    def _slot_id(self, k: int, layer: int, qpos: int, axis: str) -> int:
        axis_code = 0 if axis == "z" else 1
        return (((k * self.L) + layer) * max(1, self.Q) + qpos) * 2 + axis_code

    def _balanced_sparse_indices(self, row: np.ndarray, count: int, sid: int) -> np.ndarray:
        # Choose count/2 indices from positives and negatives each, with deterministic strides.
        half = count // 2
        pos_idx = np.flatnonzero(row > 0)
        neg_idx = np.flatnonzero(row < 0)
        # deterministic strides co-prime with sizes for coverage
        sp = 17
        sn = 19
        p0 = (31 * sid + 7) % max(1, pos_idx.size)
        n0 = (37 * sid + 11) % max(1, neg_idx.size)
        if pos_idx.size == 0 or neg_idx.size == 0:
            # fallback: uniform over all indices
            all_idx = np.arange(row.size)
            start = (23 * sid + 5) % row.size
            step = 29
            sel = [(start + i * step) % row.size for i in range(count)]
            return all_idx[sel]
        pos_sel = pos_idx[(p0 + np.arange(half) * sp) % pos_idx.size]
        neg_sel = neg_idx[(n0 + np.arange(half) * sn) % neg_idx.size]
        return np.concatenate([pos_sel, neg_sel])

    def _proj_angle(self, x: np.ndarray, k: int, layer: int, qpos: int, axis: str) -> float:
        sid = self._slot_id(k=k, layer=layer, qpos=qpos, axis=axis)
        # low-coherence row mapping via step co-prime to 128
        row_idx = (73 * sid + 41) % self._HADAMARD_SIZE
        row = self._row_from_bank(row_idx)
        idx = self._balanced_sparse_indices(row=row, count=self.fan_in, sid=sid)
        coeff = row[idx].astype(float)
        val = float(np.dot(coeff, x[idx])) / float(self.fan_in)  # L1 normalization
        scale = self.gamma if axis == "z" else self.eta
        return scale * val

    def _apply_entangler(self, wires_order: List[int], pattern: int) -> None:
        Q = len(wires_order)
        if Q < 2:
            return
        if pattern == 0:
            # CZ ring
            for i in range(Q):
                qml.CZ(wires=[wires_order[i], wires_order[(i + 1) % Q]])
        elif pattern == 1:
            # CZ distance-2
            if Q >= 3:
                seen = set()
                for i in range(Q):
                    j = (i + 2) % Q
                    a, b = sorted((wires_order[i], wires_order[j]))
                    if (a, b) in seen:
                        continue
                    seen.add((a, b))
                    qml.CZ(wires=[a, b])
        else:
            # sparse expander: jump by 3
            if Q >= 4:
                seen = set()
                for i in range(Q):
                    j = (i + 3) % Q
                    a, b = sorted((wires_order[i], wires_order[j]))
                    if (a, b) in seen:
                        continue
                    seen.add((a, b))
                    qml.CZ(wires=[a, b])

    def _permute_work_order(self, wires_order: List[int]) -> List[int]:
        # perfect-shuffle style permutation (logical reindexing)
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
        """Create PHLS-QFM quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = self._prepare_input(x)

        # Initialize ancilla and work in superposition
        for a in self.ancilla_wires:
            qml.Hadamard(wires=a)
        for w in self.work_wires:
            qml.Hadamard(wires=w)

        # Multi-controlled single-qubit rotations (active when all ancillas are |1>)
        ctrl_RZ = qml.ctrl(qml.RZ, control=self.ancilla_wires)
        ctrl_RX = qml.ctrl(qml.RX, control=self.ancilla_wires)

        M = 1 << self.m  # number of heads

        # Apply controlled head encoders across layers
        wires_order = self.work_wires[:]
        for layer in range(self.L):
            # Per-head conditional rotations (select head by flipping ancillas with X)
            for k in range(M):
                bits = [(k >> a) & 1 for a in range(self.m)]
                # map target head |k> to |11..1> by flipping zeros
                for a, b in enumerate(bits):
                    if b == 0:
                        qml.PauliX(wires=self.ancilla_wires[a])
                # per-qubit two-axis upload
                for qpos, w in enumerate(wires_order):
                    phi_z = self._proj_angle(x=x, k=k, layer=layer, qpos=qpos, axis="z")
                    phi_x = self._proj_angle(x=x, k=k, layer=layer, qpos=qpos, axis="x")
                    ctrl_RZ(phi=phi_z, wires=w)
                    ctrl_RX(phi=phi_x, wires=w)
                # undo flips
                for a, b in enumerate(bits):
                    if b == 0:
                        qml.PauliX(wires=self.ancilla_wires[a])
            # Fixed, data-independent entangler pattern and permutation
            pattern = layer % 3
            self._apply_entangler(wires_order=wires_order, pattern=pattern)
            wires_order = self._permute_work_order(wires_order)
