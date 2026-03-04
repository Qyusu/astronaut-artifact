import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformSingleCycleWithIntegratedPermutedEntangledFeatureMap(BaseFeatureMap):
    """
    Uniform Single-Cycle with Integrated Permuted Entanglement Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into groups (one group per qubit).
    For each group (of size 8), alternating RZ and RY rotations are applied using rotation angles computed as:
        angle = (alpha * π + beta * δ_{ij}) * feature_value,
    where alpha and beta are fixed, non-trainable constants and δ_{ij} represents the normalized variance of the j-th feature.
    Here, δ_{ij} is computed using the Bernoulli variance of the feature, i.e. δ_{ij} = (x*(1-x))/0.25, ensuring values in [0, 1].
    After the single encoding block, a composite entanglement operation is applied:
      1. A cyclic ring entanglement layer (U_ring) couples neighboring qubits using CNOT gates.
      2. A mild permutation operator (U_perm) is implemented via a structured half-cycle cyclic shift (for 10-qubit systems).
      3. A reversed cyclic ring entanglement layer (U_ring^(rev)) is applied on the permuted qubit order to fuse global feature information.

    Note:
      - The design assumes that the 80 features can be evenly divided among the qubits.
      - For a 10-qubit simulator, a half-cycle cyclic shift is used as the permutation operator.
    """

    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 0.5) -> None:
        """Initialize the Uniform Single-Cycle with Integrated Permuted Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits.
            alpha (float, optional): Scaling constant multiplied by π in the rotation angle computation. Default is 1.0.
            beta (float, optional): Scaling factor for the normalized variance term in the rotation angle. Default is 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta

        # Define the permutation operator for U_perm.
        # For a 10-qubit system, we use a structured half-cycle cyclic shift which reorders the qubits.
        if n_qubits == 10:
            # A half-cycle cyclic shift: [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]
            self.permutation = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]
        else:
            # Use identity permutation for systems with a different number of qubits
            self.permutation = list(range(n_qubits))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The circuit construction proceeds as follows:
          1. Encoding Block: 
             Each qubit is assigned a group of 8 features. For every feature in the group, a pair of rotations
             (RZ followed by RY) is applied. The rotation angle for a feature is computed as:
                angle = (alpha * π + beta * δ_{ij}) * feature_value,
             where δ_{ij} is determined as (feature * (1 - feature)) / 0.25, reflecting its normalized Bernoulli variance.
          2. U_ring: A cyclic ring entanglement layer is implemented by applying CNOT gates between neighboring qubits
             in the natural ordering.
          3. U_perm: A permutation is applied by reordering the qubit indices according to a structured half-cycle
             cyclic shift (for a 10-qubit system).
          4. U_ring^(rev): A reversed cyclic ring entanglement layer is applied on the permuted qubit order using CNOT gates.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Validate input length
        if x.shape[0] != 80:
            raise ValueError(f"Expected input vector of length 80, got {x.shape[0]}.")

        # Ensure that features can be evenly divided among qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"Number of qubits ({self.n_qubits}) does not evenly divide 80 features.")

        group_size: int = 80 // self.n_qubits

        # Helper function: Apply the encoding block across qubits using a given wire order
        def apply_encoding(data: np.ndarray, wire_order: list) -> None:
            for i in range(self.n_qubits):
                # Get features for qubit i
                group_features: np.ndarray = data[i * group_size : (i + 1) * group_size]
                for feature in group_features:
                    # Compute the normalized variance (Bernoulli variance normalized to [0,1]) for the feature
                    delta: float = (feature * (1 - feature)) / 0.25
                    angle: float = (self.alpha * np.pi + self.beta * delta) * feature
                    qml.RZ(angle, wires=[wire_order[i]])
                    qml.RY(angle, wires=[wire_order[i]])

        # Define natural qubit order
        natural_order = list(range(self.n_qubits))

        # 1. Encoding Block
        apply_encoding(x, natural_order)

        # 2. U_ring: Standard cyclic ring entanglement via CNOT gates in natural order
        for i in range(self.n_qubits):
            next_qubit: int = (i + 1) % self.n_qubits
            qml.CNOT(wires=[natural_order[i], natural_order[next_qubit]])

        # 3. U_perm: Implement permutation via a structured half-cycle cyclic shift (classical reordering)
        permuted_order: list = self.permutation

        # 4. U_ring^(rev): Reversed cyclic ring entanglement on the permuted qubit order
        for i in range(self.n_qubits):
            prev_idx: int = (i - 1) % self.n_qubits
            qml.CNOT(wires=[permuted_order[i], permuted_order[prev_idx]])