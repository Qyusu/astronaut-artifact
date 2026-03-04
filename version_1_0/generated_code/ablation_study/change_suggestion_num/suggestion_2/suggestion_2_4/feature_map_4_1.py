import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Alternating Chain-Cyclic Reuploading Feature Map with Global Overlay.

    This feature map splits the 80-dimensional PCA-reduced input into eight sequential blocks of 10 features.
    For each block (layer):
      - Each qubit is rotated using an RY gate with an angle set to π times the corresponding input feature.
      - An entanglement layer is applied immediately after the rotations. On odd-numbered layers, a chain of CNOT gates
        connects qubits 1 through 10; on even-numbered layers, the same chain is applied with an additional cyclic
        connection from qubit 10 back to qubit 1.
    After all eight layers, a final global entanglement layer is applied via CZ gates connecting every pair of qubits.

    The overall circuit is described by

        |Φ(x)⟩ = U_global ∏_(j=1)^8 [ U_ent^(j) ∏_(i=1)^10 RY(π * x_(10(j-1)+i)) ] |0⟩^(⊗10)

    where
        U_ent^(j) = { ∏_(i=1)^9 CNOT(i,i+1)         if j is odd
                     { (∏_(i=1)^9 CNOT(i,i+1)) ⋅ CNOT(10,1)   if j is even
    and
        U_global = ∏_(i<j) CZ(i,j).

    Note: Although the design does not explicitly depend on the number of qubits, the full input vector is expected to have
    a length equal to 8 times the number of qubits. For the 80-dimensional input provided, n_qubits should be 10.
    """

    def __init__(self, n_qubits: int, ry_scale: float = np.pi) -> None:
        """Initialize the Alternating Chain-Cyclic Reuploading Feature Map with Global Overlay.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            ry_scale (float, optional): Scaling factor for the RY rotations. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.ry_scale: float = ry_scale
        self.n_layers: int = 8  # There are 8 sequential blocks/layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Alternating Chain-Cyclic Reuploading Feature Map with Global Overlay.

        The 80-dimensional input vector is divided into eight blocks, each of size n_qubits (i.e., 10 for an 80-dimensional input).
        For each block j (with j from 0 to 7):
          1. Apply an RY rotation on each qubit with an angle = ry_scale * x[layer_index].
          2. Apply an entanglement layer:
             - If the layer (j+1) is odd: apply a chain of CNOT gates from qubit 0 to qubit n_qubits-1.
             - If the layer (j+1) is even: apply the same chain plus an extra CNOT connecting the last qubit back to the first.
        After processing all layers, apply a final global entanglement layer using CZ gates between every pair of qubits.

        Args:
            x (np.ndarray): Input data array of shape (n_qubits * n_layers,). For a 10-qubit system, this should be (80,).
        """
        expected_features: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Input feature vector length ({x.shape[0]}) must be equal to n_qubits * n_layers ({expected_features}).")

        # Process each of the 8 layers (blocks)
        for layer in range(self.n_layers):
            # Apply RY rotations for the current block; each qubit gets its corresponding feature
            for qubit in range(self.n_qubits):
                feature_index: int = layer * self.n_qubits + qubit
                angle: float = self.ry_scale * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])

            # Apply entanglement layer based on whether the current layer is odd or even (1-indexed)
            if ((layer + 1) % 2) == 1:
                # Odd-numbered layer: chain entanglement with CNOT gates from qubit 0 to qubit n_qubits-1
                for ctrl in range(self.n_qubits - 1):
                    qml.CNOT(wires=[ctrl, ctrl + 1])
            else:
                # Even-numbered layer: chain entanglement plus cyclic connection from last qubit to the first
                for ctrl in range(self.n_qubits - 1):
                    qml.CNOT(wires=[ctrl, ctrl + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])

        # Final Global Entanglement Layer: Apply CZ between every pair of distinct qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
