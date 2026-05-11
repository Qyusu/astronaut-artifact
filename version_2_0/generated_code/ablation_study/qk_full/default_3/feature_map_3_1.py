import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional
import pennylane as qml
from math import ceil, pi


class ExPaMsYXXCZOAFeatureMap(BaseFeatureMap):
    """ExPaM-sY-XXCZ-OA (practically-amortized) feature map.

    Deterministic, qubit-agnostic feature map implementing:
      - Per-feature linear scaling with clamped kappa values
      - Local Z uploads, grouped Z-parity phases, and sparse Y-parity phase
      - Interleaved Clifford diffuser blocks: H, CZ brickwork, IsingXX layer, CZ, H
      - Orthogonal-array-like deterministic index schedules per block

    All angles are linear in x and non-trainable.
    """

    def __init__(
        self,
        n_qubits: int,
        C: float = 1.0,
        p_hybrid_clifford: float = 0.5,
        theta0: float = np.pi / 8,  # expressive XX angle
        theta0_clifford: float = np.pi / 2,  # Clifford XX angle
        kappa_base: float = np.pi / 8,
        kappa_min: float = np.pi / 64,
        kappa_max: float = np.pi / 2,
        sigma: Optional[np.ndarray] = None,
        overlap_fraction: float = 0.1,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits: number of qubits
            C: controls the number of upload/entangling blocks B = ceil(C*80/(3*Q))
            p_hybrid_clifford: fraction (~) of blocks using Clifford XX layer
            theta0: non-Clifford IsingXX angle
            theta0_clifford: Clifford IsingXX angle
            kappa_base: base scale for per-feature angle scaling
            kappa_min: lower clamp for per-feature scales
            kappa_max: upper clamp for per-feature scales
            sigma: per-feature std vector (length 80). If None, set to ones (deterministic default)
            overlap_fraction: fraction of overlap shift between groups across blocks
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.data_dim: int = 80
        self.C: float = float(C)
        self.p_hybrid_clifford: float = float(np.clip(p_hybrid_clifford, 0.0, 1.0))
        self.theta0: float = float(theta0)
        self.theta0_clifford: float = float(theta0_clifford)
        self.kappa_base: float = float(kappa_base)
        self.kappa_min: float = float(kappa_min)
        self.kappa_max: float = float(kappa_max)
        self.overlap_fraction: float = float(np.clip(overlap_fraction, 0.0, 0.5))

        # deterministic per-feature scales kappa_j
        if sigma is None:
            sigma = np.ones(self.data_dim, dtype=float)
        sigma = np.asarray(sigma, dtype=float).reshape(-1)
        if sigma.size != self.data_dim:
            # deterministic fallback if wrong size
            sigma = np.ones(self.data_dim, dtype=float)
        kappa = self.kappa_base / np.maximum(sigma, 1e-12)
        kappa = np.clip(kappa, self.kappa_min, self.kappa_max)
        self.kappa_vec: np.ndarray = kappa

    # --------------------- deterministic schedules ---------------------
    def _L_b(self, b: int, q: int, D: int) -> int:
        # Orthogonal-array style: L_b(q) = (o_b + 7*q) mod D, o_b=(11*b) mod D
        return int((11 * b + 7 * q) % D)

    def _dzp(self, b: int, D: int) -> int:
        # shift for group Z-phase indices
        return int((13 * b) % D)

    def _dyp(self, b: int, D: int) -> int:
        # shift for sparse Y-phase indices
        return int((17 * b) % D)

    def _is_clifford_block(self, b: int, B: int) -> bool:
        p = self.p_hybrid_clifford
        if p <= 0.0:
            return False
        if p >= 1.0:
            return True
        period = max(1, int(round(1.0 / p)))
        return (b % period) == 0

    # --------------------- small circuit utilities ---------------------
    def _hadamards_all(self, wires: List[int]) -> None:
        for w in wires:
            qml.Hadamard(wires=w)

    def _cz_brick(self, wires: List[int], offset: int = 0) -> None:
        # CZ brickwork with offset 0 or 1; optional ring wrap for odd Q & offset==1
        Q = len(wires)
        start = offset % 2
        for i in range(start, Q - 1, 2):
            qml.CZ(wires=[wires[i], wires[i + 1]])
        if (Q % 2 == 1) and (offset == 1):
            qml.CZ(wires=[wires[-1], wires[0]])

    def _xx_ring(self, wires: List[int], theta: float) -> None:
        # Ring of IsingXX gates
        Q = len(wires)
        if Q < 2:
            return
        for i in range(Q - 1):
            qml.IsingXX(theta, wires=[wires[i], wires[i + 1]])
        # close the ring
        qml.IsingXX(theta, wires=[wires[-1], wires[0]])

    def _parity_compute(self, subset: List[int], leader: int) -> None:
        # Star CNOT tree: compute XOR of subset onto leader
        for w in subset:
            if w == leader:
                continue
            qml.CNOT(wires=[w, leader])

    def _parity_uncompute(self, subset: List[int], leader: int) -> None:
        # reverse order
        for w in reversed(subset):
            if w == leader:
                continue
            qml.CNOT(wires=[w, leader])

    def _basis_to_y(self, wires: List[int]) -> None:
        # Map Z-basis parity computation to Y-basis: apply H then S^\dagger
        for w in wires:
            qml.Hadamard(wires=w)
            qml.adjoint(qml.S)(wires=w)

    def _basis_from_y(self, wires: List[int]) -> None:
        # Inverse of _basis_to_y
        for w in reversed(wires):
            qml.S(wires=w)
            qml.Hadamard(wires=w)

    # --------------------- grouped structures ---------------------
    def _build_groups(self, Q: int, k_Z: int, b: int) -> List[List[int]]:
        # Deterministic partition with small overlap shift across blocks
        wires = list(range(Q))
        base_groups = [[] for _ in range(k_Z)]
        for idx, w in enumerate(wires):
            base_groups[idx % k_Z].append(w)
        # Overlap: rotate group assignment by a small deterministic amount per block
        shift = int(ceil(self.overlap_fraction * max(1, k_Z))) * (b % k_Z)
        if shift % Q == 0:
            return base_groups
        # Apply cyclic shift of wires, then rebuild groups
        wires_shifted = wires[shift:] + wires[:shift]
        groups = [[] for _ in range(k_Z)]
        for idx, w in enumerate(wires_shifted):
            groups[idx % k_Z].append(w)
        return groups

    # --------------------- main feature map ---------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        wires = list(range(Q))
        if Q == 0:
            return
        # data prep
        x = np.asarray(x, dtype=float).reshape(-1)
        # prevent NaN/Inf angles that can cause simulator matmul warnings
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        D = self.data_dim
        if x.size != D:
            D = min(D, x.size)
            x = x[:D]
            kappa_vec = self.kappa_vec[:D]
        else:
            kappa_vec = self.kappa_vec

        # number of blocks
        B = int(ceil(self.C * D / max(1, 3 * Q)))
        if B < 1:
            B = 1

        k_Z = int(ceil(Q / 4)) if Q >= 2 else 1
        s = k_Z

        # iterate blocks
        for b in range(B):
            # 1) Local Z uploads: q -> feature j_sigma
            for q in range(Q):
                j_sigma = self._L_b(b, q, D)
                theta = float(kappa_vec[j_sigma] * x[j_sigma])
                qml.RZ(phi=theta, wires=wires[q])

            # 2) Grouped Z-parity phases via compute / phase / uncompute
            groups = self._build_groups(Q, k_Z, b)
            dzp = self._dzp(b, D)
            for g, grp in enumerate(groups):
                if len(grp) == 0:
                    continue
                leader = grp[b % len(grp)]  # rotating leader per block deterministically
                # angle is sum_j (kappa_j * x_j) over mapped indices for qubits in group
                angle = 0.0
                for q in grp:
                    j = (self._L_b(b, q, D) + dzp) % D
                    angle += float(kappa_vec[j] * x[j])
                # compute, phase, uncompute
                self._parity_compute(grp, leader)
                qml.RZ(phi=angle, wires=leader)
                self._parity_uncompute(grp, leader)

            # 3) Sparse Y-parity phase on subset S_b of size s
            if Q >= 2 and s >= 1:
                # deterministic subset of size s, rotating with b
                S_b = [(b + t) % Q for t in range(s)]
                leader_y = S_b[0]
                dyp = self._dyp(b, D)
                # angle is sum over OA-mapped indices using subset index position
                angle_y = 0.0
                for j_loc in range(len(S_b)):
                    j_idx = (self._L_b(b, j_loc, D) + dyp) % D
                    angle_y += float(kappa_vec[j_idx] * x[j_idx])
                # change basis to Y, compute parity, phase, uncompute, change back
                self._basis_to_y(S_b)
                self._parity_compute(S_b, leader_y)
                qml.RZ(phi=angle_y, wires=leader_y)
                self._parity_uncompute(S_b, leader_y)
                self._basis_from_y(S_b)

            # 4) Diffuser: H, CZ brick, IsingXX layer, CZ brick, H
            self._hadamards_all(wires)
            self._cz_brick(wires, offset=0)
            use_cliff = self._is_clifford_block(b, B)
            theta_xx = self.theta0_clifford if use_cliff else self.theta0
            self._xx_ring(wires, theta=float(theta_xx))
            self._cz_brick(wires, offset=1)
            self._hadamards_all(wires)

        # no measurements here
