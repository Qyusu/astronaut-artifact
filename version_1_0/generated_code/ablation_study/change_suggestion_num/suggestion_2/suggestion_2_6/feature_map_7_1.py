import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Stable Fixed Reordering with Fixed Scaling Feature Map.

    In this design the 80-dimensional input is partitioned into eight fixed groups of 10 features each.
    Each group (g = 1,...,8) is encoded by applying sequential R_Z and R_X rotations on the 10 qubits, 
    with rotation angles computed as π multiplied by the corresponding feature value and a fixed, pre-tuned scaling factor s_g.
    Local correlations are captured via intra-group entanglement implemented as a circular chain of CNOT gates.
    Sparse global entanglement stages (with fixed qubit pairings) are interleaved after groups 3 and 6 to capture 
    long-range dependencies, and are followed by simple reuploading layers that use only R_Z and R_X rotations with fixed 
    scaling factors (r_1 and r_2) to refresh the encoding without adding circuit depth.

    The overall circuit structure is given by:
      Φ(x) = (∏(g=1 to 3) U_local^(g)) · U_sparse^(1) · U_reupload^(1) ·
             (∏(g=4 to 6) U_local^(g)) · U_sparse^(2) · U_reupload^(2) ·
             (∏(g=7 to 8) U_local^(g))
    with
      U_local^(g) = ⨂[j=1 to 10] [ R_Z(π * s_g * x[10*(g-1)+j]) · R_X(π * s_g * x[10*(g-1)+j]) ],
      U_sparse^(k) = ∏[(a,b) in S_k] CNOT(a,b),
      U_reupload^(k) = ⨂[j=1 to 10] [ R_Z(π * r_k * x[j]) · R_X(π * r_k * x[j]) ].

    Note: The reordering operator is the identity in this design and all scaling factors (s_g, r_1, and r_2) are fixed.
    The circuit is designed to run on a 10-qubit simulator.
    """

    def __init__(
        self,
        n_qubits: int,
        local_scaling: Optional[List[float]] = None,
        reupload_scaling_1: float = 1.0,
        reupload_scaling_2: float = 1.0,
        sparse_pairs_1: Optional[List[Tuple[int, int]]] = None,
        sparse_pairs_2: Optional[List[Tuple[int, int]]] = None
    ) -> None:
        """
        Initialize the Stable Fixed Reordering with Fixed Scaling Feature Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            local_scaling (Optional[List[float]]): A list of 8 fixed scaling factors (s_1 to s_8) for the eight groups.
                Defaults to an array of ones if not provided.
            reupload_scaling_1 (float): Fixed scaling factor r_1 used in the first reupload block.
            reupload_scaling_2 (float): Fixed scaling factor r_2 used in the second reupload block.
            sparse_pairs_1 (Optional[List[Tuple[int, int]]]): List of qubit pairs for the first sparse entanglement stage.
                Defaults to [(0, 5), (1, 6)] if not provided.
            sparse_pairs_2 (Optional[List[Tuple[int, int]]]): List of qubit pairs for the second sparse entanglement stage.
                Defaults to [(2, 7), (3, 8)] if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Set fixed local scaling factors for each of the 8 groups
        if local_scaling is None:
            self.local_scaling = np.ones(8)
        else:
            if len(local_scaling) != 8:
                raise ValueError("local_scaling must be a list of 8 floats.")
            self.local_scaling = np.array(local_scaling)

        # Set fixed reupload scaling factors for the two reupload layers
        self.reupload_scaling_1: float = reupload_scaling_1
        self.reupload_scaling_2: float = reupload_scaling_2

        # Set sparse global entanglement pairings for the two global stages
        if sparse_pairs_1 is None:
            self.sparse_pairs_1: List[Tuple[int, int]] = [(0, 5), (1, 6)]
        else:
            self.sparse_pairs_1 = sparse_pairs_1
        if sparse_pairs_2 is None:
            self.sparse_pairs_2: List[Tuple[int, int]] = [(2, 7), (3, 8)]
        else:
            self.sparse_pairs_2 = sparse_pairs_2

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum feature map circuit using the Stable Fixed Reordering with Fixed Scaling scheme.

        The 80-dimensional input is divided into eight groups of 10 features each. For each group, encoding is performed by
        sequentially applying R_Z and R_X rotations (with fixed scaling factors) on each qubit, followed by intra-group
        entanglement via a circular CNOT chain. Sparse global entanglement stages and simple reuploading layers (using
        R_Z and R_X rotations) are interleaved after groups 3 and 6 to capture long-range correlations and refresh 
        the encoding.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 features.")

        # Process local encoding for groups 1 to 3 (indices 0, 1, 2)
        for group in range(0, 3):
            self._apply_local_block(group=group, x=x)

        # Apply first sparse global entanglement stage
        self._apply_sparse_entanglement(pairs=self.sparse_pairs_1)

        # Apply first reuploading layer using fixed R_Z and R_X rotations
        self._apply_reupload_block(block=1, x=x)

        # Process local encoding for groups 4 to 6 (indices 3, 4, 5)
        for group in range(3, 6):
            self._apply_local_block(group=group, x=x)

        # Apply second sparse global entanglement stage
        self._apply_sparse_entanglement(pairs=self.sparse_pairs_2)

        # Apply second reuploading layer using fixed R_Z and R_X rotations
        self._apply_reupload_block(block=2, x=x)

        # Process local encoding for groups 7 and 8 (indices 6, 7)
        for group in range(6, 8):
            self._apply_local_block(group=group, x=x)

    def _apply_local_block(self, group: int, x: np.ndarray) -> None:
        """
        Apply local encoding for a given group using R_Z and R_X rotations with fixed scaling factor.
        Also introduces intra-group entanglement via a circular chain of CNOT gates.

        Args:
            group (int): Group index (0 to 7 corresponding to groups 1 to 8).
            x (np.ndarray): The input feature vector of 80 features.
        """
        start_idx = group * 10
        for qubit in range(self.n_qubits):
            feature_val = x[start_idx + qubit]
            angle = np.pi * self.local_scaling[group] * feature_val
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])

        # Apply intra-group entanglement using a circular chain of CNOT gates
        self._apply_local_entanglement()

    def _apply_local_entanglement(self) -> None:
        """
        Apply intra-group entanglement via a circular chain of CNOT gates across all qubits.
        """
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target])

    def _apply_sparse_entanglement(self, pairs: List[Tuple[int, int]]) -> None:
        """
        Apply sparse global entanglement using fixed qubit pairings.

        Args:
            pairs (List[Tuple[int, int]]): List of tuples indicating the qubits to entangle.
        """
        for control, target in pairs:
            qml.CNOT(wires=[control, target])

    def _apply_reupload_block(self, block: int, x: np.ndarray) -> None:
        """
        Apply a simple reuploading layer that refreshes the encoding using only R_Z and R_X rotations.
        For each qubit, the rotation angles are computed as π multiplied by the corresponding feature
        (taken from the first 10 features of x) and a fixed scaling factor specific to the block.

        Args:
            block (int): Identifier for the reupload block (1 or 2).
            x (np.ndarray): The input feature vector of 80 features.
        """
        if block == 1:
            r = self.reupload_scaling_1
        elif block == 2:
            r = self.reupload_scaling_2
        else:
            raise ValueError("Block identifier must be 1 or 2.")

        # For reuploading, use the first 10 features of x (identity mapping)
        for qubit in range(self.n_qubits):
            feature_val = x[qubit]
            angle = np.pi * r * feature_val
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])
