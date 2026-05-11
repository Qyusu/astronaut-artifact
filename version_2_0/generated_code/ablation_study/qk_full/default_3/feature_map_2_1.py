import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import List, Tuple, Optional


class DPaMYZRXxOAFeatureMap(BaseFeatureMap):
    """DPaM‑YZ‑RXX‑OA feature map.

    Implements explicit Y-parity uploads (serial or balanced tree) with a non-commuting
    RXX diffuser arranged in an orthogonal-array-like stride schedule. All data angles are
    linear in x and non-trainable.

    Defaults target a 10-qubit noiseless simulator but the construction is fully dynamic
    in the number of qubits.

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of repeated encoding blocks. Defaults to 2.
        parity_size (Optional[int], optional): size m of each Y-parity set S. If None,
            it is set to min(3, n_qubits) with a lower bound of 2. Defaults to None.
        y_topology (str, optional): 'serial' (fan-in to accumulator) or 'balanced'
            (butterfly tree) implementation for Y parity. Defaults to 'serial'.
        rxx_pairing (str, optional): deterministic pairing topology for the diffuser.
            Currently supports 'brickwork_ring'. Defaults to 'brickwork_ring'.
        theta0 (float, optional): fixed RXX diffuser angle per pair. Defaults to np.pi/8.
        alpha (float, optional): coefficient for RY encodings. Defaults to np.pi.
        beta (float, optional): coefficient for RZ encodings (both single and Z-parity). Defaults to np.pi.
        gamma (float, optional): coefficient for Y-parity RZ injection. Defaults to np.pi.
    """

    # fixed affine normalization x' = s * x + t
    _AFFINE_S: float = 2.0
    _AFFINE_T: float = -1.0

    # deterministic seeds for index mapping per-kind
    _SEEDS = {
        "ry": 3,
        "rz1": 17,
        "rz2": 37,
        "y": 59,
    }
    _STEPS = {
        "ry": 11,
        "rz1": 13,
        "rz2": 7,
        "y": 19,
    }

    def __init__(
        self,
        n_qubits: int,
        n_blocks: int = 2,
        parity_size: Optional[int] = None,
        y_topology: str = "serial",
        rxx_pairing: str = "brickwork_ring",
        theta0: float = np.pi / 8,
        alpha: float = np.pi,
        beta: float = np.pi,
        gamma: float = np.pi,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)
        self.parity_size: int = int(parity_size) if parity_size is not None else max(2, min(3, n_qubits))
        self.y_topology: str = str(y_topology)
        self.rxx_pairing: str = str(rxx_pairing)
        self.theta0: float = float(theta0)
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.gamma: float = float(gamma)

        if self.y_topology not in {"serial", "balanced"}:
            raise ValueError("y_topology must be 'serial' or 'balanced'.")
        if self.rxx_pairing not in {"brickwork_ring"}:
            raise ValueError("rxx_pairing must be 'brickwork_ring'.")
        if self.parity_size < 2:
            self.parity_size = 2
        if self.parity_size > self.n_qubits:
            self.parity_size = self.n_qubits

        # OA-like stride schedule (co-prime to Q) per block
        self._strides: List[int] = self._make_oa_strides(self.n_blocks, self.n_qubits)

    def _make_oa_strides(self, n_blocks: int, Q: int) -> List[int]:
        """Build a list of strides co-prime to Q, cycling if needed."""
        coprimes = [s for s in range(1, Q) if gcd(s, Q) == 1]
        if not coprimes:
            coprimes = [1]
        strides = [coprimes[i % len(coprimes)] for i in range(n_blocks)]
        return strides

    def _feature_index(self, kind: str, b: int, q: int, d: int, s_b: int) -> int:
        """Deterministic OA-style mapping from (kind, block, qubit) to feature index in [0, d)."""
        base = self._SEEDS[kind]
        step = self._STEPS[kind]
        # Mix block, qubit and stride to spread coverage deterministically
        idx = (base + b * step + q * s_b + (b + 1) * (q + 1)) % d
        return int(idx)

    def _brickwork_ring_pairs(self, shift: int) -> List[Tuple[int, int]]:
        """Nearest-neighbor brickwork pairs on a ring with a cyclic shift.
        Returns an ordered list of disjoint pairs: even layer then odd layer.
        """
        Q = self.n_qubits
        pairs: List[Tuple[int, int]] = []
        # even layer
        for i in range(0, Q, 2):
            u = (i + shift) % Q
            v = (i + 1 + shift) % Q
            pairs.append((u, v))
        # odd layer
        for i in range(1, Q, 2):
            u = (i + shift) % Q
            v = (i + 1 + shift) % Q
            pairs.append((u, v))
        return pairs

    def _apply_y_parity_serial(self, S: List[int], theta: float) -> None:
        """Serial fan-in Y-parity on set S with data angle theta (accumulator = min(S))."""
        if len(S) < 2:
            # still apply basis rotations + local RZ for consistency
            j = S[0]
            qml.RX(phi=-np.pi / 2, wires=j)
            qml.RZ(phi=theta, wires=j)
            qml.RX(phi=+np.pi / 2, wires=j)
            return
        S_sorted = sorted(S)
        a = S_sorted[0]  # deterministic accumulator
        # Pre basis rotations
        for j in S_sorted:
            qml.RX(phi=-np.pi / 2, wires=j)
        # Compute parity into a
        for j in S_sorted[1:]:
            qml.CNOT(wires=[j, a])
        # Data rotation on accumulator
        qml.RZ(phi=theta, wires=a)
        # Uncompute
        for j in reversed(S_sorted[1:]):
            qml.CNOT(wires=[j, a])
        # Post basis rotations
        for j in S_sorted:
            qml.RX(phi=+np.pi / 2, wires=j)

    def _apply_y_parity_balanced(self, S: List[int], theta: float) -> None:
        """Balanced butterfly Y-parity tree on set S with data angle theta.
        Accumulation proceeds by pairwise merges; uncompute reverses the edges.
        """
        if len(S) < 2:
            j = S[0]
            qml.RX(phi=-np.pi / 2, wires=j)
            qml.RZ(phi=theta, wires=j)
            qml.RX(phi=+np.pi / 2, wires=j)
            return
        active = list(S)
        layers: List[List[Tuple[int, int]]] = []
        # Pre basis rotations
        for j in active:
            qml.RX(phi=-np.pi / 2, wires=j)
        # Build tree
        while len(active) > 1:
            layer: List[Tuple[int, int]] = []
            next_active: List[int] = []
            i = 0
            while i + 1 < len(active):
                ctrl, tgt = active[i], active[i + 1]
                layer.append((ctrl, tgt))
                next_active.append(tgt)
                i += 2
            if i < len(active):  # odd leftover propagates
                next_active.append(active[-1])
            layers.append(layer)
            active = next_active
        accumulator = active[0]
        # Compute: apply layers in order
        for layer in layers:
            for ctrl, tgt in layer:
                qml.CNOT(wires=[ctrl, tgt])
        # Data rotation
        qml.RZ(phi=theta, wires=accumulator)
        # Uncompute: reverse layers and edges
        for layer in reversed(layers):
            for ctrl, tgt in reversed(layer):
                qml.CNOT(wires=[ctrl, tgt])
        # Post basis rotations
        for j in S:
            qml.RX(phi=+np.pi / 2, wires=j)

    def _apply_y_parity(self, S: List[int], theta: float, topology: str) -> None:
        if topology == "serial":
            self._apply_y_parity_serial(S, theta)
        else:
            self._apply_y_parity_balanced(S, theta)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the DPaM‑YZ‑RXX‑OA feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        d = int(x.shape[0])
        # deterministic affine normalization to [-1, 1]
        xprime = self._AFFINE_S * x + self._AFFINE_T
        xprime = np.clip(xprime, -1.0, 1.0)

        for b in range(self.n_blocks):
            s_b = self._strides[b % len(self._strides)]

            # Local encodings: RY(alpha * x'[...]) then RZ(beta * x'[...])
            for q in range(Q):
                idx_ry = self._feature_index(kind="ry", b=b, q=q, d=d, s_b=s_b)
                qml.RY(phi=self.alpha * float(xprime[idx_ry]), wires=q)
                idx_rz1 = self._feature_index(kind="rz1", b=b, q=q, d=d, s_b=s_b)
                qml.RZ(phi=self.beta * float(xprime[idx_rz1]), wires=q)

            # Z-parity injection U_M^†: parity with neighbor at stride s_b
            for q in range(Q):
                partner = (q + s_b) % Q
                qml.CNOT(wires=[partner, q])
                idx_rz2 = self._feature_index(kind="rz2", b=b, q=q, d=d, s_b=s_b)
                qml.RZ(phi=self.beta * float(xprime[idx_rz2]), wires=q)
                qml.CNOT(wires=[partner, q])

            # Y-parity injection U_N^†: explicit Y-parities per qubit using stride s_b
            m = self.parity_size
            for q in range(Q):
                S = [((q + k * s_b) % Q) for k in range(m)]
                theta = self.gamma * float(xprime[self._feature_index(kind="y", b=b, q=q, d=d, s_b=s_b)])
                self._apply_y_parity(S=S, theta=theta, topology=self.y_topology)

            # Non-commuting diffuser: H layer -> RXX brickwork (ring) -> H layer
            for w in range(Q):
                qml.Hadamard(wires=w)

            if self.rxx_pairing == "brickwork_ring":
                # shift pairs per block to diversify coverage
                shift = (b * s_b) % Q
                for u, v in self._brickwork_ring_pairs(shift=shift):
                    qml.IsingXX(phi=self.theta0, wires=[u, v])

            for w in range(Q):
                qml.Hadamard(wires=w)
