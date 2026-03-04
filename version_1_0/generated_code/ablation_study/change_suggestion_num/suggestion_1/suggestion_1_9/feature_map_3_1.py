import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RecalibratedBlockRotationCyclicEntFeatureMap(BaseFeatureMap):
    """Recalibrated Block-Rotation with Cyclic Entanglement Feature Map.

    This feature map divides an 80-dimensional input into 10 non-overlapping groups of 8 features each. For each group,
    a single qubit is used to encode the data by applying a series of rotation gates. Each feature in the group first
    controls an RY rotation (with angle scaled by a recalibrated constant alpha) and then an RZ rotation (with angle scaled
    by a recalibrated constant beta). After applying these local rotations across all qubits, a cyclic ring of entanglement
    is established by applying CNOT gates connecting qubit i to qubit (i+1 mod 10). This entire process is repeated
    over L layers to increase the expressiveness of the quantum kernel. 

    Formula:
        |Φ(x)⟩ = (∏ₗ=₁ᴸ U_ring ⊗₍q₌₁₎¹⁰ ∏ₖ=₁⁸ [Rz(β*x₍8(q-1)+k₎) Ry(α*x₍8(q-1)+k₎)]) |0⟩^⊗10
    where U_ring = ∏₍q₌₁₎¹⁰ CNOT_{q,(q+1) mod 10}

    Args:
        n_qubits (int): Number of qubits. For the 80-dimensional input split into 10 groups, this should be 10.
        L (int, optional): Number of repeated encoding and entanglement layers. Default is 1.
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
        """Creates the quantum circuit for the Recalibrated Block-Rotation with Cyclic Entanglement feature map.
        
        The 80-dimensional input vector is partitioned into 10 blocks of 8 features each. For each qubit, the corresponding block
        of features is sequentially encoded by applying an RY rotation followed by an RZ rotation, where the angles are determined
        by the recalibrated constants (alpha for RY and beta for RZ). After the local rotations, a cyclic entanglement layer
        is applied by connecting each qubit to its neighboring qubit in a ring via a CNOT gate. The sequence is repeated for L layers.
        
        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        # Ensure that the input features can be evenly distributed across the qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")
        
        block_size: int = len(x) // self.n_qubits
        
        # Repeat the encoding-entanglement procedure for L layers
        for _ in range(self.L):
            # Local encoding: apply rotations on each qubit with its corresponding block of 8 features
            for q in range(self.n_qubits):
                start_index: int = q * block_size
                end_index: int = (q + 1) * block_size
                block: np.ndarray = x[start_index:end_index]
                for feature in block:
                    # Apply RY rotation with angle scaled by alpha
                    qml.RY(phi=self.alpha * feature, wires=[q])
                    # Apply RZ rotation with angle scaled by beta
                    qml.RZ(phi=self.beta * feature, wires=[q])
            
            # Apply cyclic ring entanglement by connecting each qubit to its immediate neighbor
            for q in range(self.n_qubits):
                target: int = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
