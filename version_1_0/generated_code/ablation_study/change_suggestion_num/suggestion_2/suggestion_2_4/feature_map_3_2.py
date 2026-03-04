import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Partitioned Two-Stage Single-Rotation Feature Map with Chain Entanglement.

    This feature map divides the 80 input features into 10 groups (one per qubit). For each qubit,
    a two-stage encoding is performed:
      - First Stage: Four sequential RY rotations are applied with angles computed as π times each of the first four features.
      - Chain Entanglement: CNOT gates are applied between neighboring qubits to promote local interactions.
      - Second Stage: Four sequential RY rotations are applied with angles computed as π times each of the remaining four features.

    The overall circuit is given by:
      |Φ(x)⟩ = [⊗₍i=1₎¹⁰ ∏₍j=5₎⁸ RY(π·x₍8(i-1)+j₎)] · [∏₍i=1₎⁹ CNOT(i, i+1)] · [⊗₍i=1₎¹⁰ ∏₍j=1₎⁴ RY(π·x₍8(i-1)+j₎)] |0⟩^(⊗10)
    where the first stage is applied first, followed by entanglement, and then the second stage.
    """

    def __init__(self, n_qubits: int, ry_scale: float = np.pi) -> None:
        """Initialize the Partitioned Two-Stage Single-Rotation Feature Map with Chain Entanglement.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            ry_scale (float, optional): Scaling factor for the RY rotations. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.ry_scale: float = ry_scale

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Partitioned Two-Stage Single-Rotation Feature Map with Chain Entanglement.

        The 80-dimensional input vector is partitioned into 10 groups of 8 features each.
        For each qubit:
          - The first 4 features are encoded via sequential RY rotations (first stage).
          - A chain of CNOT gates is applied between neighboring qubits to establish entanglement.
          - The remaining 4 features are then encoded via sequential RY rotations (second stage).

        Args:
            x (np.ndarray): Input data array of shape (80,). The length of x must equal 8 * n_qubits.
        """
        total_features: int = x.shape[0]
        expected_features: int = self.n_qubits * 8
        if total_features != expected_features:
            raise ValueError(f"Input feature vector length ({total_features}) must be equal to 8 * n_qubits ({expected_features}).")
        
        # First Stage: For each qubit, apply four sequential RY rotations using the first 4 features of its group.
        for qubit in range(self.n_qubits):
            base_index = qubit * 8
            for j in range(4):
                angle: float = self.ry_scale * x[base_index + j]
                qml.RY(phi=angle, wires=[qubit])
        
        # Chain Entanglement: Apply CNOT gates between neighboring qubits (from qubit 0 to qubit n_qubits-2).
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
        
        # Second Stage: For each qubit, apply four sequential RY rotations using the remaining 4 features of its group.
        for qubit in range(self.n_qubits):
            base_index = qubit * 8
            for j in range(4, 8):
                angle: float = self.ry_scale * x[base_index + j]
                qml.RY(phi=angle, wires=[qubit])
