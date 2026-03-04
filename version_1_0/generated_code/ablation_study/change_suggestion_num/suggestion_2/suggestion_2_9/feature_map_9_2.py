import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class GroupSpecificHybridBlockWithDualCycleEntanglementFeatureMap(BaseFeatureMap):
    """
    Group-Specific Hybrid Block with Dual-Cycle Entanglement Feature Map.

    This feature map divides the 80-dimensional PCA-reduced input into 10 distinct groups of 8 features,
    each corresponding to a qubit. For each group i, the encoding applies an alternating sequence of RZ and RY
    rotations using group-specific scaling parameters, alpha_i and beta_i. The rotation angle for the j-th feature
    in group i is computed as:

        angle = (alpha_i * π + beta_i * δ_{ij}) * x

    where δ_{ij} is calculated as (x*(1 - x))/0.25, representing a normalized measure of the feature's variance.

    After the local encoding, a dual-cycle entanglement strategy is applied:
      1. U_ring: A cyclic ring entanglement layer that applies CNOT gates between adjacent qubits in natural order.
      2. U_ring^(rev): A reversed cyclic ring entanglement layer that applies CNOT gates on the reversed qubit order
         to further consolidate global correlations.

    Note:
      - This design does not use any permutation between the entanglement layers.
      - The hyperparameters alpha_i and beta_i are non-trainable and can be adjusted based on the statistical
        properties of each feature group.
    """
    
    def __init__(self, n_qubits: int, alpha_list: list = None, beta_list: list = None) -> None:
        """Initialize the feature map with group-specific scaling parameters.

        Args:
            n_qubits (int): Number of qubits. For this design, it is expected to be 10.
            alpha_list (list, optional): List of scaling constants for each group. Default is [1.0] * n_qubits.
            beta_list (list, optional): List of scaling factors for each group. Default is [0.5] * n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Set default group-specific parameters if none provided
        if alpha_list is None:
            alpha_list = [1.0 for _ in range(n_qubits)]
        if beta_list is None:
            beta_list = [0.5 for _ in range(n_qubits)]
        
        if len(alpha_list) != n_qubits or len(beta_list) != n_qubits:
            raise ValueError("alpha_list and beta_list must have length equal to n_qubits")

        self.alpha_list = alpha_list
        self.beta_list = beta_list

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The circuit proceeds in two parts:
          1. Encoding Block:
             The 80 features are split into groups of size 8 for each of the n_qubits.
             For each feature in group i, the rotation angle is computed as:
                 angle = (alpha_list[i] * π + beta_list[i] * δ_{ij}) * feature_value,
             where δ_{ij} = (feature_value * (1 - feature_value)) / 0.25.
             Alternating RZ and RY rotations are applied on the qubit corresponding to the group.

          2. Dual-Cycle Entanglement:
             - First, a cyclic ring entanglement (U_ring) is applied using CNOT gates between neighboring qubits in natural order.
             - Second, a reversed cyclic ring entanglement (U_ring^(rev)) is applied using CNOT gates on the reversed qubit order.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        # Validate input dimensions
        if x.shape[0] != 80:
            raise ValueError(f"Expected input vector of length 80, got {x.shape[0]}.")
        
        # Ensure that features can be evenly divided among qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"Number of qubits ({self.n_qubits}) does not evenly divide 80 features.")
        
        group_size: int = 80 // self.n_qubits
        
        # 1. Encoding Block: Apply group-specific rotations to each qubit
        for i in range(self.n_qubits):
            # Extract the features for the i-th qubit
            group_features = x[i * group_size : (i + 1) * group_size]
            
            for feature in group_features:
                # Compute normalized variance (Bernoulli variance normalized in [0, 1]) for the feature
                delta = (feature * (1 - feature)) / 0.25
                angle = (self.alpha_list[i] * np.pi + self.beta_list[i] * delta) * feature
                
                # Apply alternating RZ and RY rotations on the corresponding qubit
                qml.RZ(phi=angle, wires=[i])
                qml.RY(phi=angle, wires=[i])
        
        # 2. Dual-Cycle Entanglement
        # 2a. First entanglement layer: U_ring (cyclic entanglement in natural order)
        for i in range(self.n_qubits):
            next_qubit = (i + 1) % self.n_qubits
            qml.CNOT(wires=[i, next_qubit])
        
        # 2b. Second entanglement layer: U_ring^(rev) (reversed cyclic entanglement)
        reversed_order = list(reversed(range(self.n_qubits)))
        for i in range(self.n_qubits):
            next_idx = (i + 1) % self.n_qubits
            qml.CNOT(wires=[reversed_order[i], reversed_order[next_idx]])
