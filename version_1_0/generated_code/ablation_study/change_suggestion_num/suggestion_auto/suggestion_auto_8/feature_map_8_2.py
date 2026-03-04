import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PermutationEnhancedHybridEntanglementFeatureMap(BaseFeatureMap):
    """Permutation-Enhanced Hybrid Entanglement Two-Layer Feature Map with 1.3π Scaling and Secondary Intermediate Entanglement.

    This feature map begins with a classical preprocessing step that applies a fixed permutation on the 80 PCA features,
    based on classical correlation and information density measures. The permuted input is split evenly into two groups of 40.

    Layer 1:
      - Each qubit encodes a subset of features (from the first 40 permuted values) using a modulo-based assignment.
      - A fixed cyclic order of rotation gates is applied: Rz, then Rx, then Ry, with each rotation angle given by 1.3π multiplied
        by the corresponding feature value.

    Intermediate Entanglement Stages:
      1. Bipartite Entanglement: Pairs of qubits are entangled using CNOT gates on pairs (0,1), (2,3), ...
      2. Cross-connected Entanglement: Each qubit is entangled with its diametrically opposite partner, via CNOT gates.
      3. Ring Entanglement: A ring structure is applied by connecting each qubit to its adjacent neighbor.

    Layer 2:
      - An offset mapping (offset = Q/2) is used to encode the remaining 40 permuted features using the same cyclic rotation order (Rz, Rx, Ry).

    Final Entanglement:
      - A final ring entanglement using CNOT gates consolidates the overall quantum state.

    Overall, the applied unitary is:
      U(x) = U_ent^(final) [ ⊗_q U_q^(2)(x) ] U_ent^(ring) U_ent^(cross) U_ent^(bip) [ ⊗_q U_q^(1)(x) ],
    where U_q^(1)(x) and U_q^(2)(x) represent the encoding layers.

    Note:
      - The input x is an 80-dimensional numpy array with values in [0.0, 1.0].
      - It is assumed that 40 (features per layer) is exactly divisible by the number of qubits.
      - The number of qubits (Q) should be even to allow for cross-connected entanglement.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, scaling: float = 1.3 * np.pi) -> None:
        """Initialize the Permutation-Enhanced Hybrid Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits to be used in the circuit.
            total_features (int, optional): Total number of PCA features (default is 80).
            scaling (float, optional): Scaling factor for the rotation angles (default is 1.3π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features
        self.scaling: float = scaling

        if total_features != 80:
            raise ValueError("Total features must be 80 for this feature map.")

        # Ensure that features per layer (40) is evenly divisible by the number of qubits
        if 40 % self.n_qubits != 0:
            raise ValueError("40 features per layer must be evenly divisible by the number of qubits.")

        # The number of rotations each qubit will undergo per layer
        self.n_rotations: int = 40 // self.n_qubits

        # Offset used in Layer 2: Q/2
        if self.n_qubits % 2 != 0:
            raise ValueError("Number of qubits should be even to define an offset of Q/2 for layer 2.")
        self.offset: int = self.n_qubits // 2

        # Define a fixed permutation for the 80 features based on classical correlation and information density.
        # For demonstration, we use interleaving of even and odd indices.
        self.permutation: np.ndarray = np.concatenate((np.arange(0, total_features, 2),
                                                         np.arange(1, total_features, 2)))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.

        Steps:
          1. Apply a fixed permutation to the 80-dimensional input and split into two groups (first 40 for layer 1 and second 40 for layer 2).
          2. Layer 1 Encoding: For each qubit, apply a sequence of rotations using features from the first 40 values.
             Rotation order (cyclic): Rz, Rx, Ry with angles computed as scaling * feature_value.
          3. Intermediate Entanglement Stages:
             a. Bipartite Entanglement: Entangle paired qubits using CNOT gates.
             b. Cross-connected Entanglement: Entangle each qubit with its diametrical partner using CNOT gates.
             c. Ring Entanglement: Entangle qubits in a ring structure.
          4. Layer 2 Encoding: For each qubit, apply a sequence of rotations using features from the second 40 values with an offset mapping.
          5. Final Entanglement: Apply a final ring entanglement using CNOT gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Validate the input dimension
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input feature vector must have {self.total_features} features.")

        # Apply the fixed permutation to the input vector
        x_permuted = x[self.permutation]

        # ------------------------- Layer 1 Encoding -------------------------
        # Encode the first 40 features (indices 0 to 39 of the permuted array)
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                # Calculate feature index for Layer 1
                feature_index = qubit + r * self.n_qubits  # mapping within the first 40 features
                angle = self.scaling * x_permuted[feature_index]
                # Apply rotations in fixed cyclic order: Rz, then Rx, then Ry
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # --------------- First Intermediate Entanglement: Bipartite ---------------
        for i in range(self.n_qubits // 2):
            qml.CNOT(wires=[2 * i, 2 * i + 1])

        # ------------ Second Intermediate Entanglement: Cross-connected ------------
        for qubit in range(self.n_qubits):
            target = (qubit + self.offset) % self.n_qubits
            qml.CNOT(wires=[qubit, target])

        # --------------- Intermediate Ring Entanglement ---------------
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # ------------------------- Layer 2 Encoding -------------------------
        # Encode the second set of 40 features (indices 40 to 79 of the permuted array)
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                # Calculate feature index for Layer 2 with offset mapping
                feature_index = ((qubit + self.offset) % self.n_qubits) + 40 + r * self.n_qubits
                angle = self.scaling * x_permuted[feature_index]
                # Apply rotations in the same fixed cyclic order: Rz, then Rx, then Ry
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ------------------------ Final Entanglement: Ring Structure ------------------------
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
