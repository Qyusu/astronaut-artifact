import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PermutationEnhancedTwoLayerFeatureMap(BaseFeatureMap):
    """Permutation-Enhanced Two-Layer Feature Map with Intermediate Distributed-Star and Ring Entanglement and 1.15π Scaling.

    This feature map applies a fixed permutation (derived offline via classical correlation, variance, and mutual information analysis)
    to the 80-dimensional, normalized input. The permuted features are split evenly into two groups of 40 features each.

    Layer 1 Encoding:
      - Each qubit encodes features (from the first 40) via a modulo assignment.
      - A cyclic rotation sequence (Rz, Rx, Ry) is applied with angles θ = 1.15π · x, where the mapping for qubit q is
        based on the index: x[P(q + 1 + r · Q)] (converted to 0-indexed: q + r·Q).

    Intermediate Entanglement:
      - Distributed-Star Entanglement: Two hub qubits (taken as qubits 0 and Q/2) are used. Each non-hub qubit is
        connected bidirectionally with both hubs via CNOT gates.
      - Ring Entanglement: A ring connection is established by applying CNOT gates between adjacent qubits.

    Layer 2 Encoding:
      - The second set of 40 features is encoded using an offset mapping (offset = Q/2), with the same cyclic rotation
        sequence (Rz, Rx, Ry) and scaling factor. In 0-indexed notation, the feature index is given by:
            ((q + Q/2) mod Q) + 40 + r · Q

    Final Entanglement:
      - A final ring entanglement using CNOT gates is applied to consolidate the quantum state.

    Overall, the circuit implements the unitary:
      U(x) = U_ring_final [ ⨂_q U_q^(2)(x) ] U_ring U_DST [ ⨂_q U_q^(1)(x) ],
    where U_q^(1)(x) and U_q^(2)(x) are the encoding unitaries for layers 1 and 2, respectively.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, scaling: float = 1.15 * np.pi) -> None:
        """Initialize the Permutation-Enhanced Two-Layer Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit.
            total_features (int, optional): Total number of input features (default is 80).
            scaling (float, optional): Scaling factor for the rotation angles (default is 1.15π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features
        self.scaling: float = scaling

        # Validate total features
        if total_features != 80:
            raise ValueError("Total features must be 80 for this feature map.")

        # For even splitting, each layer uses 40 features. Ensure that 40 features can be evenly divided among qubits.
        if 40 % self.n_qubits != 0:
            raise ValueError("40 features per layer must be evenly divisible by the number of qubits.")

        # Ensure that the number of qubits is even for the distributed-star entanglement (two hubs required)
        if self.n_qubits % 2 != 0:
            raise ValueError("Number of qubits should be even to define two hub qubits for distributed-star entanglement.")

        # Number of rotations each qubit will undergo per layer
        self.n_rotations: int = 40 // self.n_qubits

        # Offset for second layer encoding: Q/2
        self.offset: int = self.n_qubits // 2

        # Define a fixed permutation for the 80 features based on classical analysis.
        # For demonstration purposes, we use an interleaving of even and odd indices.
        self.permutation: np.ndarray = np.concatenate((np.arange(0, total_features, 2),
                                                         np.arange(1, total_features, 2)))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.

        The circuit applies the following sequence of operations:
          1. Layer 1 Encoding: Each qubit undergoes a series of rotations (Rz, Rx, Ry) based on the first 40 permuted features.
          2. Intermediate Entanglement:
             a. Distributed-Star Entanglement: Non-hub qubits (all except qubits 0 and Q/2) are bidirectionally connected
                with hub qubits via CNOTs.
             b. Ring Entanglement: A ring of CNOT connections between adjacent qubits.
          3. Layer 2 Encoding: Each qubit is further rotated using the remaining 40 permuted features with an offset assignment.
          4. Final Entanglement: A final ring entanglement is applied via CNOT gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Validate input dimension
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input feature vector must have {self.total_features} features.")

        # Apply the fixed permutation to the input features
        x_permuted = x[self.permutation]

        # ------------------------- Layer 1 Encoding -------------------------
        # For each qubit, apply rotations based on modulo assignment from the first 40 features
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                # Map the feature index for Layer 1 (0-indexed): q + r * n_qubits 
                feature_index = qubit + r * self.n_qubits
                angle = self.scaling * x_permuted[feature_index]
                # Apply the cyclic rotation sequence: Rz, Rx, Ry
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ---------------- Intermediate Entanglement: Distributed-Star ----------------
        # Define hub qubits (using qubit 0 and qubit Q/2 as hubs)
        hubs = {0, self.offset}
        for qubit in range(self.n_qubits):
            if qubit not in hubs:
                for hub in hubs:
                    # Connect hub to non-hub
                    qml.CNOT(wires=[hub, qubit])
                    # Connect non-hub to hub (bidirectional connection)
                    qml.CNOT(wires=[qubit, hub])

        # ---------------- Intermediate Entanglement: Ring ----------------
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # ------------------------- Layer 2 Encoding -------------------------
        # For each qubit, apply rotations based on the offset modulo assignment from features 41 to 80
        # Conversion from one-indexed formula: original formula used (((q + Q/2) mod Q) + 1 + 40 + r*Q), so for 0-indexed we use:
        # (((q + Q/2) mod Q)) + 40 + r*Q
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                feature_index = ((qubit + self.offset) % self.n_qubits) + 40 + r * self.n_qubits
                angle = self.scaling * x_permuted[feature_index]
                # Apply rotations in the same cyclic order: Rz, Rx, Ry
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ------------------------ Final Entanglement: Ring ------------------------
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
