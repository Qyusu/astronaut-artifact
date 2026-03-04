import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlockReorderingChainReuploadingFeatureMap(BaseFeatureMap):
    """Block Reordering Chain Reuploading Feature Map.

    This feature map splits an 80-dimensional input into 8 blocks of 10 features each, establishing a clear mapping
    between features and qubits. In each layer, the following steps are performed:
      1. A predetermined block reordering (permutation) is applied to the block of features for that layer.
      2. Each qubit undergoes an R_y rotation with an angle equal to π multiplied by the corresponding (permuted) feature value.
      3. A chain entanglement is executed via sequential CNOT gates connecting adjacent qubits (from qubit 0 to 1, 1 to 2, ..., 8 to 9),
         with the entanglement calibrated to avoid over-entanglement.
    After processing all 8 layers, a final global entanglement layer (implemented as a chain of CNOT gates) consolidates
    the diversified information across all qubits.

    The overall quantum state preparation is given by:
      |Φ(x)⟩ = U_global · ∏_(j=1)^8 [ U_chain · U_perm^(j) · ∏_(i=1)^10 R_y(π · x_{σ_j(i)}) ] |0⟩^(⊗10)

    Parameters:
      - n_qubits: Number of qubits (default: 10)
      - n_layers: Number of layers (default: 8, corresponding to 80 features).
      - rotation_scale: Scaling factor for the R_y rotations (default: π).
      - perm_list: A list of predetermined permutations for each layer. Each element is a list of 10 integers representing
                   the reordered indices for that layer. If not provided, a default permutation is used for each layer:
                     sigma_j(i) = (i + j) mod n_qubits, where j is the layer index (0-indexed).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, rotation_scale: float = np.pi, perm_list: list = None) -> None:
        """Initialize the Block Reordering Chain Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers (blocks). For an 80-dimensional input, default is 8.
            rotation_scale (float): Scaling factor for R_y rotations; typically set to π. Default is np.pi.
            perm_list (list): Optional list of permutations for each layer. Each element should be a list of length n_qubits.
                              If None, a default cyclic permutation is used for each layer:
                              sigma_j(i) = (i + j) mod n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.rotation_scale = rotation_scale

        if perm_list is None:
            # Create default permutation for each layer: sigma_j(i) = (i + j) mod n_qubits
            self.perm_list = []
            for j in range(n_layers):
                self.perm_list.append([(i + j) % n_qubits for i in range(n_qubits)])
        else:
            if len(perm_list) != n_layers:
                raise ValueError(f"perm_list must have {n_layers} permutations (one for each layer), but got {len(perm_list)}")
            for idx, perm in enumerate(perm_list):
                if len(perm) != n_qubits:
                    raise ValueError(f"Each permutation must have {n_qubits} elements, but permutation {idx} has {len(perm)}")
            self.perm_list = perm_list

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Block Reordering Chain Reuploading Feature Map.

        The 80-dimensional input vector x is split into n_layers blocks of n_qubits features each.
        For each layer:
          1. A predetermined permutation (block reordering) is applied to select the feature for each qubit.
          2. Each qubit undergoes an R_y rotation with an angle computed as rotation_scale * feature_value.
          3. A chain entanglement is applied by executing CNOT gates sequentially between adjacent qubits.
        After all layers, a final global entanglement layer (chain entanglement) is applied.

        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,), expected to be (80,).
        """
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")

        # Process each layer
        for layer in range(self.n_layers):
            block_start = layer * self.n_qubits
            perm = self.perm_list[layer]
            # Apply R_y rotations using permuted features
            for qubit in range(self.n_qubits):
                permuted_index = perm[qubit]
                feature_index = block_start + permuted_index
                angle = self.rotation_scale * x[feature_index]
                qml.RY(phi=angle, wires=qubit)
            
            # Apply chain entanglement: CNOT gates connecting qubit 0 to 1, 1 to 2, ..., (n_qubits-2) to (n_qubits-1)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        
        # Apply final global entanglement layer
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
