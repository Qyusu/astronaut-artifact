import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class PermutationEnhancedControlledSummationHybridMap(BaseFeatureMap):
    """
    Permutation-Enhanced Controlled Summation Hybrid Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input (sorted by eigenvalue significance) into a quantum state.
    The input features are uniformly allocated among the qubits such that each qubit encodes 8 features. These 8 features
    are partitioned into 8 distinct blocks. For each block b, a fixed rotation gate R_{α(b)} is applied with an
    angle computed as π times the normalized feature value. The rotation axis α(b) cycles deterministically as follows:
      Block 1: R_x
      Block 2: R_y
      Block 3: R_z
      Block 4: R_x
      Block 5: R_y
      Block 6: R_z
      Block 7: R_x
      Block 8: R_y

    After processing the 8 rotation blocks, a fixed multi-qubit controlled rotation layer (U_ctrl) is applied that
    aggregates contributions from the first four blocks. For each block b (b = 1,...,4), the features from that block
    (from all qubits) are summed to form a control parameter, and a controlled rotation gate is applied with angle
    π · λ(b) · (sum of features), where λ(b) is a pre-calibrated normalization factor.

    Next, a deterministic qubit permutation layer (U_swap) is implemented via a fixed SWAP network to redistribute
    the encoded states.

    Finally, a hybrid entanglement layer (U_hyb) is applied that first entangles qubits locally within clusters
    (simulated here by splitting the qubits into two groups and applying nearest-neighbor CZ gates in a ring
    within each group, followed by inter-group CZ connections), and then a final global fully-connected entanglement
    layer (U_global) is applied to capture higher-order correlations.

    The overall circuit is given by:
      |Φ(x)⟩ = U_global · U_hyb · U_swap · U_ctrl · (∏_(b=1)^(8) U_rot^(b)) |0⟩^(⊗n)

    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
        lambdas (list[float]): Normalization factors for the controlled rotation layer for blocks 1-4.
                               Must be a list of 4 floats. Default is [1.0, 1.0, 1.0, 1.0].
    """

    def __init__(self, n_qubits: int = 10, lambdas: list = None) -> None:
        """
        Initialize the Permutation-Enhanced Controlled Summation Hybrid Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            lambdas (list of float, optional): Normalization factors for controlled rotation for blocks 1-4. 
                                                 Must be of length 4. Default is [1.0, 1.0, 1.0, 1.0].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if lambdas is None:
            self.lambdas = [1.0, 1.0, 1.0, 1.0]
        else:
            if len(lambdas) != 4:
                raise ValueError("lambdas must be a list of 4 float values")
            self.lambdas = lambdas

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        Args:
            x (np.ndarray): 1D input data array of shape (n_qubits * 8,).
                            For a 10-qubit system, the expected shape is (80,).
        """
        total_features = len(x)
        expected_features = self.n_qubits * 8
        if total_features != expected_features:
            raise ValueError(f"Input feature vector length {total_features} does not match the expected length {expected_features} (n_qubits * 8).")

        # Step 1: Apply rotation blocks U_rot^(b) for b = 1 to 8.
        # For each qubit q with features x_{q,1}, ..., x_{q,8}, apply:
        #   U_rot^(b) = ⊗_{q=1}^{n} R_{α(b)}(π * x_{q,b})
        # with rotation axis determined cyclically: if (b mod 3 == 1) -> R_x, if (b mod 3 == 2) -> R_y, if (b mod 3 == 0) -> R_z.
        features_per_qubit = 8

        def get_rotation_gate(block_number: int):
            rem = block_number % 3
            if rem == 1:
                return qml.RX
            elif rem == 2:
                return qml.RY
            else:  # rem == 0
                return qml.RZ

        for block in range(8):
            block_number = block + 1  # 1-indexed block number
            rotation_gate = get_rotation_gate(block_number)
            for qubit in range(self.n_qubits):
                feature_index = qubit * features_per_qubit + block
                angle = np.pi * x[feature_index]
                rotation_gate(phi=angle, wires=[qubit])

        # Step 2: U_ctrl: Multi-qubit controlled rotation layer for blocks 1-4.
        # For each block b = 1,...,4, sum the corresponding feature from all qubits and apply a controlled rotation gate.
        # Compute phi_ctrl = π * λ(b) * (sum_{q in all qubits} x_{q,b}).
        # Here, we use qml.CRZ as the controlled rotation, with control and target wires chosen deterministically.
        for b in range(4):
            block_number = b + 1
            control_sum = 0.0
            for qubit in range(self.n_qubits):
                feature_index = qubit * features_per_qubit + b
                control_sum += x[feature_index]
            phi_ctrl = np.pi * self.lambdas[b] * control_sum
            # Choose control qubit = b and target qubit = (b+1) mod n_qubits.
            control = b
            target = (b + 1) % self.n_qubits
            qml.CRZ(phi=phi_ctrl, wires=[control, target])

        # Step 3: U_swap: Deterministic qubit permutation layer via a fixed SWAP network.
        # Implement a simple SWAP network with two rounds of parallel SWAP gates.
        for i in range(0, self.n_qubits - 1, 2):
            qml.SWAP(wires=[i, i + 1])
        for i in range(1, self.n_qubits - 1, 2):
            qml.SWAP(wires=[i, i + 1])

        # Step 4: U_hyb: Hybrid entanglement layer.
        # First, apply local entanglement within clusters based on feature similarity.
        # For simplicity, split qubits into two groups.
        group_size = self.n_qubits // 2
        group1 = list(range(group_size))
        group2 = list(range(group_size, self.n_qubits))

        def local_entanglement(group):
            if len(group) > 1:
                # Apply nearest-neighbor entanglement in a ring within the group
                for i in range(len(group)):
                    current = group[i]
                    nxt = group[(i + 1) % len(group)]
                    qml.CZ(wires=[current, nxt])

        local_entanglement(group1)
        local_entanglement(group2)

        # Then, interconnect the groups via fully-connected entanglement between qubits in different groups.
        for q1 in group1:
            for q2 in group2:
                qml.CZ(wires=[q1, q2])

        # Step 5: U_global: Final global fully-connected entanglement layer.
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
