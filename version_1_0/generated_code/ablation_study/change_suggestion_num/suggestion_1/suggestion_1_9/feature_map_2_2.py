import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualRingOppositeEntFeatureMap(BaseFeatureMap):
    """Dual Ring and Opposite Entanglement Feature Map.

    This feature map partitions the 80-dimensional PCA-reduced input into 10 groups of 8 features each,
    with each group encoded on a dedicated qubit via a fixed sequence of RY and RZ rotations. The rotation angles
    are given by scaling constants alpha (for RY) and beta (for RZ). After the local encoding, an entanglement
    layer is applied in two steps. First, a cyclic ring of CNOT gates is applied to connect each qubit with its
    immediate neighbor. Second, for an even number of qubits, an opposite entanglement layer pairs each qubit with
    the qubit located halfway around the register (i.e., qubit i is entangled with qubit i+5 modulo 10).
    The entire encoding-entanglement sequence is repeated for L layers to boost the kernel's expressivity.

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input and 10 groups, this should be 10.
        L (int, optional): Number of repeated encoding-entanglement layers. Default is 1.
        alpha (float, optional): Scaling constant for the RY rotations. Default is 0.5.
        beta (float, optional): Scaling constant for the RZ rotations. Default is 0.3.
    """

    def __init__(self, n_qubits: int, L: int = 1, alpha: float = 0.5, beta: float = 0.3) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.L: int = L
        self.alpha: float = alpha
        self.beta: float = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Creates the quantum circuit for the Dual Ring and Opposite Entanglement Feature Map.

        The circuit partitions the 80-dimensional input into equal blocks (each of size 8) and applies a series of
        RY and RZ rotations on each qubit, where the rotation angles are scaled by alpha and beta respectively.
        Following the local rotations, a cyclic ring entanglement layer is applied with CNOT gates connecting each
        qubit to its immediate neighbor. An opposite entanglement layer is then applied for even qubit counts, pairing
        each qubit with the one halfway around the register. This entire procedure is repeated for L layers.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")

        block_size: int = len(x) // self.n_qubits

        for _ in range(self.L):
            # Apply local rotations: each qubit encodes its block of features using RY and RZ gates.
            for q in range(self.n_qubits):
                start: int = q * block_size
                end: int = (q + 1) * block_size
                block: np.ndarray = x[start:end]
                for feature in block:
                    qml.RY(phi=self.alpha * feature, wires=[q])
                    qml.RZ(phi=self.beta * feature, wires=[q])

            # First entanglement layer: Ring entanglement using CNOT gates between adjacent qubits in a cyclic manner.
            for q in range(self.n_qubits):
                target: int = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])

            # Second entanglement layer: Opposite entanglement (only for even number of qubits) pairing each qubit
            # with the one halfway around the register.
            if self.n_qubits % 2 == 0:
                half: int = self.n_qubits // 2
                for q in range(half):
                    target: int = q + half
                    qml.CNOT(wires=[q, target])
