import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PermutationEnhancedAlternatingRotationTwoLayerFeatureMap(BaseFeatureMap):
    """Permutation-Enhanced Alternating Rotation Two-Layer Feature Map with 1.25π Scaling and Double Intermediate Entanglement.

    This feature map applies a fixed permutation (derived offline via classical correlation, variance, and mutual information analysis)
    to an 80-dimensional normalized input. The permuted features are split into two groups of 40. In Layer 1, each qubit encodes features
    from the first 40 using a modulo mapping and applies rotations in the order [Rz, Rx, Ry] with rotation angles given by
    1.25π multiplied by the feature value. Afterwards, two entanglement stages are performed:
      1. Bipartite entanglement: Adjacent qubits are paired via CNOT operations.
      2. Distributed-Star entanglement: Non-hub qubits are connected to designated hub qubits (qubit 0 and qubit Q/2) via CNOTs.
    In Layer 2, the second group of 40 features is encoded using an offset (Q/2) in the modulo assignment, and an alternating
    rotation order [Rx, Rz, Ry] is applied with the same 1.25π scaling. Finally, a ring entanglement (CNOT chain) is applied
    to ensure overall state coherence.

    Overall, the circuit implements the unitary:
       U(x) = U_ent^(final) [ ⨂_q U_q^(2)(x) ] U_ent^(dst) U_ent^(bip) [ ⨂_q U_q^(1)(x) ],
    where the kernel is defined as K(x, x') = |⟨0| U†(x) U(x') |0⟩|².
    """

    def __init__(self, n_qubits: int, total_features: int = 80, scaling: float = 1.25 * np.pi) -> None:
        """Initialize the Permutation-Enhanced Alternating Rotation Two-Layer Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit.
            total_features (int, optional): Total number of input features (default is 80).
            scaling (float, optional): Scaling factor for the rotation angles (default is 1.25π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features
        self.scaling: float = scaling

        # The feature map expects exactly 80 features
        if total_features != 80:
            raise ValueError("Total features must be 80 for this feature map.")

        # Each layer uses 40 features. Ensure that 40 is divisible by the number of qubits
        if 40 % self.n_qubits != 0:
            raise ValueError("40 features per layer must be evenly divisible by the number of qubits.")

        # For the distributed-star entanglement, we define hub qubits. Here, we require an even number of qubits.
        if self.n_qubits % 2 != 0:
            raise ValueError("Number of qubits must be even to define two hub qubits for distributed-star entanglement.")

        # Number of rotations per qubit per layer
        self.n_rotations: int = 40 // self.n_qubits
        
        # Offset used for Layer 2 encoding (Q/2)
        self.offset: int = self.n_qubits // 2

        # Define a fixed permutation for the 80 features based on offline classical analysis.
        # For demonstration, an interleaving of even and odd indices is used.
        self.permutation: np.ndarray = np.concatenate((np.arange(0, total_features, 2),
                                                         np.arange(1, total_features, 2)))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.

        The circuit applies the following sequence of operations:
          1. Layer 1 Encoding:
             Each qubit receives a series of rotations (in the order Rz, Rx, Ry) based on modulo-assigned features from the
             first 40 permuted features, with rotation angles = 1.25π · x.
          2. First Intermediate Entanglement (Bipartite):
             Adjacent qubits are paired via CNOT operations.
          3. Second Intermediate Entanglement (Distributed-Star):
             Non-hub qubits (all except qubits 0 and Q/2) are connected to the hub qubits via CNOT operations in both directions.
          4. Layer 2 Encoding:
             An offset assignment from the remaining 40 features is used with an alternating rotation order (Rx, Rz, Ry) and the
             same 1.25π scaling factor.
          5. Final Entanglement (Ring):
             A ring of CNOT operations is applied to establish global coherence.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Validate the input feature vector length
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input feature vector must have {self.total_features} features.")

        # Apply the fixed permutation to the input features
        x_permuted = x[self.permutation]

        # ---------------------------- Layer 1 Encoding ----------------------------
        # Each qubit applies n_rotations rotations with the order: Rz, Rx, Ry
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                # Compute feature index for Layer 1 (0-indexed) from the first 40 features
                feature_index = qubit + r * self.n_qubits
                angle = self.scaling * x_permuted[feature_index]

                # Apply the rotation based on r mod 3
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ---------------- First Intermediate Entanglement: Bipartite ----------------
        # Pair adjacent qubits via CNOT operations
        for i in range(self.n_qubits // 2):
            control = 2 * i
            target = 2 * i + 1
            qml.CNOT(wires=[control, target])

        # -------- Second Intermediate Entanglement: Distributed-Star Entanglement --------
        # Define hub qubits: qubit 0 and qubit (Q/2)
        hubs = {0, self.offset}
        for qubit in range(self.n_qubits):
            if qubit not in hubs:
                for hub in hubs:
                    # Connect hub to non-hub
                    qml.CNOT(wires=[hub, qubit])
                    # Connect non-hub to hub
                    qml.CNOT(wires=[qubit, hub])

        # ---------------------------- Layer 2 Encoding ----------------------------
        # Apply alternating rotations with the order: Rx, Rz, Ry. The feature assignment uses an offset of Q/2.
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                # Compute feature index for Layer 2 (0-indexed) from features 41 to 80
                feature_index = ((qubit + self.offset) % self.n_qubits) + 40 + r * self.n_qubits
                angle = self.scaling * x_permuted[feature_index]

                # Apply rotations in the order: Rx, Rz, Ry
                if r % 3 == 0:
                    qml.RX(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ----------------------------- Final Entanglement -----------------------------
        # Apply ring entanglement by connecting each qubit with its neighbor
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
