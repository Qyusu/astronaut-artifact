import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple


class SeedFeatureMap(BaseFeatureMap):
    """
    Hybrid Covariance-Fixed Reupload Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input that is first reordered using a hybrid scheme
    (combining covariance-based reordering with fixed grouping). The data is split into eight sequential groups of
    10 features each. For each group, local encoding is performed by applying R_Z and R_X rotations with angles
    computed as π multiplied by the feature value and a group-specific scaling factor. Intra-group entanglement
    is introduced via CNOT gates. After groups 3 and 6, sparse global entanglement blocks are applied using
    predetermined qubit pairings followed by a reuploading layer that reinforces the encoding by applying
    additional R_Z and R_X rotations with a separate scaling factor.

    The overall circuit structure is given by:
      Φ(x) = (∏(g=1 to 3) U_local^(g)) · U_sparse^(1) · U_reupload^(1) · (∏(g=4 to 6) U_local^(g))
             · U_sparse^(2) · U_reupload^(2) · (∏(g=7 to 8) U_local^(g))

    where:
      U_local^(g) = ⨂[j=1 to 10] [ R_Z(π · s_g · x[σ(10*(g-1)+j)])  R_X(π · s_g · x[σ(10*(g-1)+j)]) ],
      U_sparse^(k) = ∏[(a,b) ∈ S_k] CNOT(a,b),
      U_reupload^(k) = ⨂[j=1 to 10] [ R_Z(π · r_k · x[σ(j)])  R_X(π · r_k · x[σ(j)]) ],
    with σ representing the hybrid reordering operator, s_g the local scaling factors and r_k the reupload scaling factors.

    A bit flip tolerance threshold parameter is also provided for potential noise mitigation calibration
    (handled externally), although it is not applied directly within the circuit.
    """

    def __init__(
        self,
        n_qubits: int,
        local_scaling: List[float] = None,
        reupload_scaling_1: float = 1.0,
        reupload_scaling_2: float = 1.0,
        sparse_pairs_1: List[Tuple[int, int]] = None,
        sparse_pairs_2: List[Tuple[int, int]] = None,
        permutation: List[int] = None,
        bit_flip_threshold: float = 0.1
    ) -> None:
        """
        Initialize the Hybrid Covariance-Fixed Reupload Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            local_scaling (List[float], optional): A list of 8 scaling factors for the 8 feature groups. 
                Defaults to ones if not provided.
            reupload_scaling_1 (float, optional): Scaling factor for the first reuploading block. Defaults to 1.0.
            reupload_scaling_2 (float, optional): Scaling factor for the second reuploading block. Defaults to 1.0.
            sparse_pairs_1 (List[Tuple[int, int]], optional): List of qubit pairs for the first sparse entanglement block. 
                Defaults to [(0, 5), (1, 6)] if not provided.
            sparse_pairs_2 (List[Tuple[int, int]], optional): List of qubit pairs for the second sparse entanglement block. 
                Defaults to [(2, 7), (3, 8)] if not provided.
            permutation (List[int], optional): Permutation of indices (length 80) representing the hybrid reordering operator.
                Defaults to the identity permutation if not provided.
            bit_flip_threshold (float, optional): A fixed noise calibration threshold for bit flip tolerance. 
                This parameter can be used externally for noise mitigation. Defaults to 0.1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Validate and set local scaling factors for 8 groups
        if local_scaling is None:
            self.local_scaling = np.ones(8)
        else:
            if len(local_scaling) != 8:
                raise ValueError("local_scaling must be a list of 8 floats.")
            self.local_scaling = np.array(local_scaling)

        # Reupload scaling factors for the two reupload blocks
        self.reupload_scaling_1: float = reupload_scaling_1
        self.reupload_scaling_2: float = reupload_scaling_2

        # Set sparse entanglement qubit pairings for the two blocks
        if sparse_pairs_1 is None:
            self.sparse_pairs_1: List[Tuple[int, int]] = [(0, 5), (1, 6)]
        else:
            self.sparse_pairs_1 = sparse_pairs_1

        if sparse_pairs_2 is None:
            self.sparse_pairs_2: List[Tuple[int, int]] = [(2, 7), (3, 8)]
        else:
            self.sparse_pairs_2 = sparse_pairs_2

        # Set the hybrid reordering permutation for 80 input features
        if permutation is None:
            self.permutation = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("permutation must be a list of 80 integers.")
            self.permutation = np.array(permutation)

        # Bit flip tolerance threshold (for noise mitigation calibration, used externally)
        self.bit_flip_threshold: float = bit_flip_threshold

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum feature map circuit using the Hybrid Covariance-Fixed Reupload scheme.

        The 80-dimensional input is first reordered using a hybrid reordering operator. The data is then
        segmented into eight groups of 10 features each. Groups 1-3 and 4-6 are encoded with local rotations
        and intra-group entanglement, interleaved with sparse global entanglement and reuploading layers applied
        after groups 3 and 6, respectively. Finally, groups 7-8 are encoded with local rotations.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 features.")

        # Apply the hybrid reordering to the features
        x_reordered = x[self.permutation]

        # Process groups 1 to 3 (indices 0, 1, 2)
        for group in range(0, 3):
            self._apply_local_block(group, x_reordered)

        # Apply first sparse global entanglement block
        self._apply_sparse_entanglement(self.sparse_pairs_1)

        # Apply first reuploading layer (using the first 10 features from reordered input)
        self._apply_reupload_block(block=1, x_reordered=x_reordered)

        # Process groups 4 to 6 (indices 3, 4, 5)
        for group in range(3, 6):
            self._apply_local_block(group, x_reordered)

        # Apply second sparse global entanglement block
        self._apply_sparse_entanglement(self.sparse_pairs_2)

        # Apply second reuploading layer (using the first 10 features from reordered input)
        self._apply_reupload_block(block=2, x_reordered=x_reordered)

        # Process groups 7 and 8 (indices 6 and 7)
        for group in range(6, 8):
            self._apply_local_block(group, x_reordered)

    def _apply_local_block(self, group: int, x_reordered: np.ndarray) -> None:
        """
        Apply local encoding for one group using R_Z and R_X rotations on each qubit followed by intra-group entanglement.

        Args:
            group (int): The group index (0 to 7 corresponding to groups 1 to 8).
            x_reordered (np.ndarray): Reordered input vector of 80 features.
        """
        # Each group consists of 10 features
        start_idx = group * 10
        for qubit in range(self.n_qubits):
            feature_val = x_reordered[start_idx + qubit]
            angle = np.pi * self.local_scaling[group] * feature_val
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])

        # Apply intra-group entanglement using a circular chain of CNOT gates
        self._apply_local_entanglement()

    def _apply_local_entanglement(self) -> None:
        """
        Introduce local intra-group entanglement with a circular chain of CNOT gates across all qubits.
        """
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target])

    def _apply_sparse_entanglement(self, pairs: List[Tuple[int, int]]) -> None:
        """
        Apply sparse global entanglement using predetermined qubit pairings.

        Args:
            pairs (List[Tuple[int, int]]): List of qubit pairs to apply CNOT gates.
        """
        for control, target in pairs:
            qml.CNOT(wires=[control, target])

    def _apply_reupload_block(self, block: int, x_reordered: np.ndarray) -> None:
        """
        Apply the reuploading layer which reinforces encoding by applying R_Z and R_X rotations using the first 10
        features of the reordered input.

        Args:
            block (int): Identifier for the reupload block (1 or 2).
            x_reordered (np.ndarray): Reordered input feature vector of shape (80,).
        """
        # Select reupload scaling factor based on block identifier
        if block == 1:
            scale = self.reupload_scaling_1
        elif block == 2:
            scale = self.reupload_scaling_2
        else:
            raise ValueError("Reupload block identifier must be 1 or 2.")

        # Use the first 10 features of the reordered input for reuploading
        for qubit in range(self.n_qubits):
            feature_val = x_reordered[qubit]  # using indices 0-9 from the hybrid permutation
            angle = np.pi * scale * feature_val
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])
