import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class GroupSpecificHybridScalingWithPermutedDualCycleEntanglementFeatureMap(BaseFeatureMap):
    """
    Group-Specific Hybrid Scaling with Permuted Dual-Cycle Entanglement Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into groups (one per qubit).
    For a system with n_qubits, the 80 features are split into groups of size (80/n_qubits) and assigned
    to individual qubits. In each group, an alternating sequence of RZ and RY rotations is applied, where
    the rotation angle for each feature is computed via a group-specific scaling function:

        angle = (α_i * π + β_i * δ) * feature_value,

    Here, α_i and β_i are fixed, non-trainable parameters provided for each qubit (group), while δ is a
    normalized measure of the group’s variance (computed as np.var(group_features)/0.25). This encoding is
    applied twice in the circuit. Between the two encoding layers, a cyclic ring entanglement (U_ring) via CNOT
    gates couples neighboring qubits. After the second encoding, a permutation is applied via classical reordering
    (without incurring extra gate overhead) to adjust qubit connectivity, and then a reversed cyclic ring
    entanglement (U_ring^(rev)) is applied using CNOT gates on the permuted order.

    Note:
      - The design is independent of the number of qubits provided that 80 features can be evenly divided among them.
      - For a 10-qubit simulator, a specific permutation is used; otherwise, an identity permutation is applied.
    """
    def __init__(self, n_qubits: int, alpha_list: np.ndarray = None, beta_list: np.ndarray = None) -> None:
        """Initialize the Group-Specific Hybrid Scaling with Permuted Dual-Cycle Entanglement feature map.
        
        Args:
            n_qubits (int): Number of qubits. Typically for 80 features, 10 qubits are used.
            alpha_list (np.ndarray, optional): Array of scaling parameters α_i (one per qubit). Default is 1.0 for each qubit.
            beta_list (np.ndarray, optional): Array of scaling parameters β_i (one per qubit). Default is 0.5 for each qubit.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Set default group-specific parameters if not provided
        if alpha_list is None:
            alpha_list = np.ones(n_qubits) * 1.0
        if beta_list is None:
            beta_list = np.ones(n_qubits) * 0.5
        
        if len(alpha_list) != n_qubits or len(beta_list) != n_qubits:
            raise ValueError(f"Length of alpha_list and beta_list must be equal to n_qubits ({n_qubits}).")
        
        self.alpha_list: np.ndarray = alpha_list
        self.beta_list: np.ndarray = beta_list
        
        # Define the qubit permutation for U_perm.
        # For a 10-qubit system, use a predetermined permutation to redistribute qubit indices efficiently.
        if n_qubits == 10:
            # This permutation corresponds to a reordering equivalent to swapping qubits:
            # swap(1,6), swap(2,7), swap(3,8), swap(4,9) on the natural ordering [0,1,2,3,4,5,6,7,8,9]
            # Resulting permutation: [0,6,7,8,9,5,1,2,3,4]
            self.permutation = [0, 6, 7, 8, 9, 5, 1, 2, 3, 4]
        else:
            # For other numbers of qubits, use the identity permutation.
            self.permutation = list(range(n_qubits))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The circuit is built as follows:
          1. First Encoding Block: For each qubit, based on its assigned group of features, apply a series of RZ and RY
             rotations. The rotation angle is computed as:
                 angle = (α_i * π + β_i * δ) * feature_value,
             where δ is the normalized variance for the group (np.var(group_features)/0.25).
          2. U_ring: Apply a cyclic ring entanglement layer using CNOT gates on the natural qubit ordering.
          3. Second Encoding Block: Repeat the same local encoding as in step 1 on the natural ordering.
          4. U_perm: Apply an inter-cycle permutation via classical reordering (no quantum gate overhead) by using a
             predetermined qubit order.
          5. U_ring^(rev): Apply a reversed cyclic ring entanglement layer using CNOT gates on the permuted qubit order.
        
        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Validate the input dimensions
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        if 80 % self.n_qubits != 0:
            raise ValueError(f"The number of qubits (self.n_qubits = {self.n_qubits}) does not evenly divide 80 features.")
        
        group_size: int = 80 // self.n_qubits
        
        # Helper function to apply an encoding block on qubits using a given wire order
        def apply_encoding_block(data: np.ndarray, wire_order: list) -> None:
            for i in range(self.n_qubits):
                # Extract features for group i
                group_features: np.ndarray = data[i * group_size : (i + 1) * group_size]
                
                # Compute normalized variance for the group; maximum variance for features in [0,1] is 0.25
                normalized_variance: float = np.var(group_features) / 0.25
                
                # Apply alternating RZ and RY rotations for each feature in the group
                for feature in group_features:
                    angle: float = (self.alpha_list[i] * np.pi + self.beta_list[i] * normalized_variance) * feature
                    qml.RZ(phi=angle, wires=[wire_order[i]])
                    qml.RY(phi=angle, wires=[wire_order[i]])
        
        # Define the natural qubit order
        natural_order = list(range(self.n_qubits))
        
        # 1. First Encoding Block on natural ordering
        apply_encoding_block(x, natural_order)
        
        # 2. U_ring: Cyclic ring entanglement layer using CNOT gates (natural ordering)
        for i in range(self.n_qubits):
            next_qubit: int = (i + 1) % self.n_qubits
            qml.CNOT(wires=[natural_order[i], natural_order[next_qubit]])
        
        # 3. Second Encoding Block on natural ordering
        apply_encoding_block(x, natural_order)
        
        # 4. U_perm: Implemented as a classical reordering of qubit indices
        permuted_order = self.permutation
        
        # 5. U_ring^(rev): Reversed cyclic ring entanglement on the permuted qubit order
        for i in range(self.n_qubits):
            prev_index: int = (i - 1) % self.n_qubits
            qml.CNOT(wires=[permuted_order[i], permuted_order[prev_index]])
