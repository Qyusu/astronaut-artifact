import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OrderedRingGlobalHybridMapWithDynamicReordering(BaseFeatureMap):
    """
    Ordered Ring-Global Hybrid Map with Dynamic Reordering feature map.

    This feature map first normalizes the 80-dimensional input to ensure uniform scaling. For each layer, the input
    features are segmented into blocks of size 2*n_qubits and dynamically reordered via a reordering function (which
    could be based on PCA analysis) so that strongly correlated features are assigned to adjacent qubits. Each layer
    performs dual-axis encoding by applying an R_z rotation followed by an R_y rotation on every qubit, with rotation
    angles set to 2π times the corresponding reordered feature values.

    After the encoding, the circuit alternates between a ring entanglement layer (implemented via cyclic CNOT gates)
    and a global entanglement layer (implemented via a fully-connected CNOT network) on alternating layers.
    The overall circuit is defined as:
        |Φ(x)⟩ = ∏ₗ=1^L [ U_global^(δ(l)) · U_ring^(1-δ(l)) · ⨂₍q=1₎^n ( R_z(2π x_fₗ(2q-1)) · R_y(2π x_fₗ(2q)) ) ] |0⟩,
    where δ(l) = 1 if l is even (in 1-indexing) and 0 if l is odd, and L = 80/(2*n_qubits).
    """

    def __init__(self, n_qubits: int = 10, reps: int = None, reordering_function: callable = None) -> None:
        """
        Initialize the Ordered Ring-Global Hybrid Map with Dynamic Reordering feature map.

        Args:
            n_qubits (int): Number of qubits to use in the circuit. Default is 10.
            reps (int, optional): Number of layers. Each layer encodes 2*n_qubits features. If None, it is computed as
                                  the ceiling of 80/(2*n_qubits).
            reordering_function (callable, optional): A function that takes a numpy array (a block of features) and returns
                                                      a permutation (indices) for dynamic reordering. If None, the default
                                                      reordering (sorting in ascending order) is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Determine the number of layers based on the block size of 2*n_qubits per layer
        if reps is None:
            reps = int(np.ceil(80 / (2 * n_qubits)))
        self.reps: int = reps

        # Set the dynamic reordering function; if not provided, use the default reordering
        if reordering_function is None:
            self.reordering_function = self._default_reordering
        else:
            self.reordering_function = reordering_function

    def _default_reordering(self, block: np.ndarray) -> np.ndarray:
        """
        Default dynamic reordering function.
        This function sorts the features in the block in ascending order and returns the permutation indices.
        In a realistic setting, this could be replaced with a PCA-based or clustering-based reordering method.

        Args:
            block (np.ndarray): A numpy array of shape (2*n_qubits,) containing the features for a layer.

        Returns:
            np.ndarray: Permutation indices that reorder the block.
        """
        return np.argsort(block)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Ordered Ring-Global Hybrid Map with Dynamic Reordering feature map.

        The 80-dimensional input vector x is first normalized (using min-max normalization) to ensure uniform scaling,
        even though it is expected to already lie in [0, 1]. It is then divided into blocks of 2*n_qubits features, one for each
        layer. For each layer, the block is dynamically reordered using the provided reordering function, and dual-axis encoding
        is performed by applying R_z and R_y rotations on each qubit with rotation angles 2π times the reordered feature values.
        Finally, an entanglement layer is applied: a ring entanglement layer (cyclic CNOT) on odd layers (1-indexed) and a
        global entanglement layer (fully-connected CNOT) on even layers (1-indexed).

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features: int = x.shape[0]
        
        # Normalize input using min-max normalization
        x_min: float = np.min(x)
        x_max: float = np.max(x)
        if x_max - x_min > 0:
            x_normalized = (x - x_min) / (x_max - x_min)
        else:
            x_normalized = x
        
        # Process each layer
        for layer in range(self.reps):
            # Determine feature block for this layer (each block has 2*n_qubits features)
            start_index: int = layer * (2 * self.n_qubits)
            end_index: int = start_index + (2 * self.n_qubits)
            
            # If not enough features remain, pad the block with zeros
            if end_index > total_features:
                block = np.zeros(2 * self.n_qubits)
                available: int = total_features - start_index
                if available > 0:
                    block[:available] = x_normalized[start_index:total_features]
            else:
                block = x_normalized[start_index:end_index]
            
            # Dynamically reorder this block using the provided reordering function
            permutation = self.reordering_function(block)
            reordered_block = block[permutation]
            
            # Dual-axis encoding: for each qubit, apply R_z and R_y rotations with angles based on reordered features
            for qubit in range(self.n_qubits):
                index_rz: int = 2 * qubit      # Feature index for R_z rotation
                index_ry: int = index_rz + 1     # Feature index for R_y rotation
                angle_rz: float = 2 * np.pi * reordered_block[index_rz]
                angle_ry: float = 2 * np.pi * reordered_block[index_ry]
                qml.RZ(phi=angle_rz, wires=[qubit])
                qml.RY(phi=angle_ry, wires=[qubit])
            
            # Apply entanglement layer based on layer parity (1-indexed):
            # For odd layers (l = 1, 3, ...): use ring entanglement
            # For even layers (l = 2, 4, ...): use global entanglement
            if (layer + 1) % 2 == 0:
                # Global entanglement: fully-connected CNOT network
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
            else:
                # Ring entanglement: cyclic CNOT connectivity
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
