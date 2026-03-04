import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternateDualBranchMidHadamardDoubleGlobalEntanglementFeatureMap(BaseFeatureMap):
    """
    Alternate Dual-Branch with Mid-Hadamard and Double Global Entanglement feature map.

    This feature map splits the 80 input features into two branches:
      - Branch A: comprises the odd-indexed 40 features (taken as every other feature starting from the first element)
      - Branch B: comprises the even-indexed 40 features (taken as every other feature starting from the second element)

    The features from each branch are uniformly interleaved over all qubits so that each qubit encodes 4 features
    from Branch A and 4 features from Branch B. On each qubit, the encoding uses a predefined cyclic sequence of rotations:
      - For Branch A: the rotation sequence is Rz, Rx, Rz, Rx.
      - For Branch B: the rotation sequence is Rx, Rz, Rx, Rz.

    Each rotation angle is computed as π times the corresponding feature value.

    Following the initial encoding, a mid-layer Hadamard is applied on each qubit, which is then followed by a full global
    entanglement layer that applies CZ gates among every pair of qubits. Finally, a concluding Hadamard layer is applied
    to harmonize the amplitudes of the resulting state.

    The circuit is given by:
        |Φ(x)⟩ = H^(⊗n)  (∏_{i<j} CZ(i,j))  H^(⊗n)  ⨂_{q=1}^n [ (∏_{k=1}^4 R_{a(k)}(π x_{odd(q,k)}) ) (∏_{k=1}^4 R_{b(k)}(π x_{even(q,k)}) ) ] |0⟩^(⊗n)
    where n is the number of qubits, a(k) = {Rz, Rx, Rz, Rx} for Branch A and b(k) = {Rx, Rz, Rx, Rz} for Branch B.

    Note: The input feature vector x must have a length equal to 8 * n_qubits.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Alternate Dual-Branch feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, use n_qubits = 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Alternate Dual-Branch with Mid-Hadamard and Double Global Entanglement feature map.

        The circuit implements the following steps:
          1. Validate that the input vector has length 8 * n_qubits.
          2. Split the input x into two branches:
                - Branch A: odd-indexed features (using x[0::2]), containing 4 * n_qubits elements.
                - Branch B: even-indexed features (using x[1::2]), containing 4 * n_qubits elements.
          3. For each qubit q (q = 0,..., n_qubits-1):
                - Apply Branch A rotations using the sequence: Rz, Rx, Rz, Rx with angles π * feature_value.
                - Apply Branch B rotations using the sequence: Rx, Rz, Rx, Rz with angles π * feature_value.
          4. Apply a mid-layer Hadamard transformation on all qubits.
          5. Implement full global entanglement by applying CZ gates between every pair of distinct qubits.
          6. Apply a final Hadamard layer on all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,).
        """
        total_features: int = x.shape[0]
        expected_features: int = 8 * self.n_qubits
        if total_features != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, got {total_features}.")

        # Split features into two branches: Branch A uses features at indices 0,2,4,... and Branch B uses indices 1,3,5,...
        branch_a: np.ndarray = x[0::2]  # Should have 4 * n_qubits elements
        branch_b: np.ndarray = x[1::2]  # Should have 4 * n_qubits elements

        # Step 1: Encode features on each qubit
        # Each qubit q encodes 4 features from Branch A and 4 from Branch B.
        for q in range(self.n_qubits):
            # Get the 4 features for Branch A for qubit q
            a_start: int = q * 4
            a_end: int = a_start + 4
            features_a: np.ndarray = branch_a[a_start:a_end]
            
            # Apply rotations for Branch A on qubit q using the sequence: Rz, Rx, Rz, Rx
            for k, feature in enumerate(features_a):
                angle: float = np.pi * feature
                if k % 2 == 0:  
                    # For k=0,2: apply Rz
                    qml.RZ(phi=angle, wires=[q])
                else:
                    # For k=1,3: apply Rx
                    qml.RX(phi=angle, wires=[q])
            
            # Get the 4 features for Branch B for qubit q
            b_start: int = q * 4
            b_end: int = b_start + 4
            features_b: np.ndarray = branch_b[b_start:b_end]
            
            # Apply rotations for Branch B on qubit q using the sequence: Rx, Rz, Rx, Rz
            for k, feature in enumerate(features_b):
                angle: float = np.pi * feature
                if k % 2 == 0:
                    # For k=0,2: apply Rx
                    qml.RX(phi=angle, wires=[q])
                else:
                    # For k=1,3: apply Rz
                    qml.RZ(phi=angle, wires=[q])

        # Step 2: Apply a mid-layer Hadamard transformation on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 3: Implement full global entanglement with a complete graph of CZ gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Step 4: Apply a final Hadamard layer on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])
