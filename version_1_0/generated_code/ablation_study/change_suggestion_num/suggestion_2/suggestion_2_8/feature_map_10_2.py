import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class DualCycleWithFixedPermutationAndLinearPhaseShiftFeatureMap(BaseFeatureMap):
    """
    Dual Cycle with Fixed Permutation and Linear Phase Shift Feature Map

    This feature map first normalizes an 80-dimensional input vector and then distributes the features among Q qubits
    using a modulo-based cyclic assignment. It applies two cycles of rotations and entanglement:

    Cycle 1:
      - Each qubit encodes its allocated features with the rotation sequence [Rz, Rx, Ry].
      - The rotation angle for a feature assigned to qubit q at local position p (1-indexed) is computed as:
            angle = k_vals_cycle1[q] * π * x_(q,p)
      - Immediately after the rotations, a nearest-neighbor ring entanglement (via CNOTs in a closed ring) is applied.

    Cycle 2:
      - A fixed permutation P is applied to the normalized features, reordering them based on classical analysis.
      - Each qubit encodes its permuted features using the rotation order [Rx, Rz, Ry] with a linear phase shift:
            angle = (k_vals_cycle2[q] + β * p) * π * x_(P(q,p))
        where p denotes the local feature index (1-indexed).
      - A second ring entanglement is then applied.

    Finally, a layered bipartite tree entanglement (first pairing adjacent qubits, then connecting representative qubits
    in a balanced tree arrangement) is applied to capture global correlations.

    Overall, the unitary applied is given by:
      U(x) = U_bp · U_ring^(2) (⊗[q=1]^Q U_q^(2)(x)) · U_ring^(1) (⊗[q=1]^Q U_q^(1)(x))

    The implicit quantum kernel is:
         K(x,x') = |⟨0| U†(x) U(x') |0⟩|²
    """

    def __init__(self,
                 n_qubits: int,
                 k_vals_cycle1: Optional[List[float]] = None,
                 k_vals_cycle2: Optional[List[float]] = None,
                 beta: float = 0.1,
                 permutation: Optional[np.ndarray] = None) -> None:
        """Initialize the Dual Cycle with Fixed Permutation and Linear Phase Shift Feature Map.
        
        Args:
            n_qubits (int): Number of qubits used to encode the features.
            k_vals_cycle1 (Optional[List[float]]): Scaling factors for Cycle 1 rotations (per qubit).
                Defaults to 1.0 for each qubit if not provided.
            k_vals_cycle2 (Optional[List[float]]): Scaling factors for Cycle 2 rotations (per qubit).
                Defaults to 1.0 for each qubit if not provided.
            beta (float): Constant for the linear phase shift in Cycle 2. Default is 0.1.
            permutation (Optional[np.ndarray]): Fixed permutation array of length 80 to reorder features in Cycle 2.
                Defaults to the identity permutation if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Set scaling factors; if not provided, default to 1.0 for each qubit
        if k_vals_cycle1 is None or len(k_vals_cycle1) != n_qubits:
            self.k_vals_cycle1: List[float] = [1.0] * n_qubits
        else:
            self.k_vals_cycle1 = k_vals_cycle1
        
        if k_vals_cycle2 is None or len(k_vals_cycle2) != n_qubits:
            self.k_vals_cycle2: List[float] = [1.0] * n_qubits
        else:
            self.k_vals_cycle2 = k_vals_cycle2
        
        self.beta: float = beta
        
        # Set the fixed permutation for Cycle 2; it must be an array of length 80
        if permutation is None or permutation.shape[0] != 80:
            self.permutation: np.ndarray = np.arange(80)
        else:
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map given an 80-dimensional input x.
        
        The circuit execution proceeds as follows:
          1. Normalize the input features to ensure uniform scaling.
          2. Cycle 1: For each qubit, encode its assigned features using rotations in the order [Rz, Rx, Ry] and
             apply a ring entanglement over all qubits.
          3. Cycle 2: Reorder the normalized features based on a fixed permutation, then encode using the
             rotation sequence [Rx, Rz, Ry] with an added linear phase shift proportional to the local feature index.
             A second ring entanglement is applied.
          4. Global entanglement: Apply layered bipartite tree entanglement (adjacent pairing and balanced tree
             connections) to capture the multi-scale correlations.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Normalize the input vector to ensure uniform feature scaling
        norm_x = np.linalg.norm(x)
        if norm_x == 0:
            x_normalized = x
        else:
            x_normalized = x / norm_x

        n_features: int = x_normalized.shape[0]  # Expected to be 80
        Q: int = self.n_qubits

        # ---------------------- Cycle 1 ----------------------
        # Rotation order: [Rz, Rx, Ry]
        for qubit in range(Q):
            p = 0  # Local feature counter for the qubit
            while (qubit + p * Q) < n_features:
                idx: int = qubit + p * Q
                local_index: int = p + 1  # Converting to 1-indexed local position
                angle: float = self.k_vals_cycle1[qubit] * np.pi * x_normalized[idx]
                # Apply rotations based on (local_index mod 3):
                # 1 -> Rz, 2 -> Rx, 0 -> Ry
                if local_index % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif local_index % 3 == 2:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
                p += 1

        # Ring entanglement for Cycle 1: nearest-neighbor CNOTs in a closed ring
        for q in range(Q):
            next_q: int = (q + 1) % Q
            qml.CNOT(wires=[q, next_q])

        # ---------------------- Cycle 2 ----------------------
        # Apply fixed permutation to reorder features and use rotation order: [Rx, Rz, Ry]
        for qubit in range(Q):
            p = 0
            while (qubit + p * Q) < n_features:
                original_idx: int = qubit + p * Q
                # Get permuted feature index using the fixed permutation
                permuted_idx: int = int(self.permutation[original_idx])
                local_index: int = p + 1
                angle: float = (self.k_vals_cycle2[qubit] + self.beta * local_index) * np.pi * x_normalized[permuted_idx]
                # Apply rotations based on (local_index mod 3):
                # 1 -> RX, 2 -> RZ, 0 -> RY
                if local_index % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif local_index % 3 == 2:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
                p += 1

        # Ring entanglement for Cycle 2
        for q in range(Q):
            next_q: int = (q + 1) % Q
            qml.CNOT(wires=[q, next_q])

        # ---------------------- Global Entanglement ----------------------
        # Layered Bipartite Tree Entanglement
        # Layer 1: Pair adjacent qubits via CNOT gates (e.g., qubits 0-1, 2-3, ...)
        for q in range(0, Q, 2):
            if q + 1 < Q:
                qml.CNOT(wires=[q, q + 1])

        # Layer 2: Connect representative qubits (first qubit of each pair) in a balanced tree arrangement
        representatives = [q for q in range(0, Q, 2)]
        for i in range(0, len(representatives) - 1, 2):
            qml.CNOT(wires=[representatives[i], representatives[i + 1]])

        # End of the feature map circuit
