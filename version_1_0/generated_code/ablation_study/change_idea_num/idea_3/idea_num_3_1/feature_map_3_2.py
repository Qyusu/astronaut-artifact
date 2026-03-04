import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SparseGlobalFusionDualAxisMap(BaseFeatureMap):
    """Sparse Global Fusion Dual-Axis Map.

    This feature map partitions an 80-dimensional input into 4 layers. Each layer embeds 20 features into a 10-qubit
    system by encoding 2 features per qubit using a fixed rotation sequence. For every qubit in a layer, an Rz rotation
    is applied followed by an Rx rotation, with rotation angles given by π · α multiplied by the corresponding normalized
    feature values. After these local rotations, a cyclic ring entanglement block is applied using CNOT gates to blend
    local information. Finally, a global entanglement stage is introduced that employs a sparse configuration of CZ gates
    linking each qubit to its immediate neighbor (with wrap-around), thereby capturing long-range correlations without
    excessive mixing.
    
    The overall circuit is given by:
      |Φ(x)⟩ = U_global [ ∏(l=1 to 4) ( U_ring^(l) ( ⊗(j=1 to 10) { Rz(π·α · x_{2((l-1)*10+j)-1})
                                                         Rx(π·α · x_{2((l-1)*10+j)}) } ) ) ] |0⟩
      where U_global = ∏(j=1 to 10) CZ(j, (j+1) mod 10).

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Scaling factor for rotations, such that each rotation angle is π * alpha * feature.
                                   Defaults to 1.0.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0) -> None:
        """Initialize the Sparse Global Fusion Dual-Axis Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
            alpha (float, optional): Scaling factor for rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Sparse Global Fusion Dual-Axis Map.
        
        The input vector x must be a 1D NumPy array of 80 normalized features. These features are divided into 4 layers
        (20 features per layer). In each layer, every qubit encodes 2 features through a fixed sequence of rotations:
          first an Rz rotation followed by an Rx rotation, with angles computed as π * alpha * feature.
        After the local encoding in each layer, a cyclic ring entanglement block is implemented using CNOT gates
        between neighboring qubits. Finally, a global entanglement stage applies a sparse configuration of CZ gates
        connecting each qubit with its immediate neighbor (with wrap-around) to fuse long-range correlations.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        required_features_per_layer: int = 2 * self.n_qubits  # 2 features per qubit, 10 qubits per layer => 20 features per layer
        total_required_features: int = required_features_per_layer * 4  # 4 layers total
        
        if len(x) != total_required_features:
            raise ValueError(f"Input feature vector length must be {total_required_features}, but got {len(x)}.")
        
        num_layers: int = 4
        
        # Process each layer sequentially
        for layer in range(num_layers):
            base_offset: int = layer * required_features_per_layer
            
            # Local encoding: for each qubit, apply an Rz rotation followed by an Rx rotation
            for qubit in range(self.n_qubits):
                idx_rz: int = base_offset + 2 * qubit      # Feature index for Rz rotation
                idx_rx: int = base_offset + 2 * qubit + 1  # Feature index for Rx rotation
                
                qml.RZ(phi=np.pi * self.alpha * x[idx_rz], wires=qubit)
                qml.RX(phi=np.pi * self.alpha * x[idx_rx], wires=qubit)
            
            # Intra-layer cyclic ring entanglement via CNOT gates
            for i in range(self.n_qubits):
                next_qubit: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
        
        # Global entanglement stage: sparse configuration of CZ gates linking each qubit to its immediate neighbor
        for j in range(self.n_qubits):
            next_idx: int = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_idx])