import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class CheckerboardInterLayerEntangledDualAxisMap(BaseFeatureMap):
    """Checkerboard Inter-layer Entangled Dual-Axis Map.

    This feature map partitions 80 normalized features into 4 sequential layers.
    Each layer’s 20 features are encoded onto a 10-qubit system by applying two rotations per qubit.
    For odd layers (layers 1 and 3), an Rz rotation (angle = π·α·feature) is applied before an Rx rotation;
    while for even layers (layers 2 and 4) the order is swapped (first Rx then Rz).
    After the local, feature-specific rotations, a cyclic ring entanglement block is applied using CNOT gates
    to mix local correlations. In addition, starting from the second layer, a checkerboard inter-layer entanglement
    block is executed by applying fixed CZ gates between selected pairs of qubits (using a modular, alternating
    pattern) to amplify global feature interactions. The rotation angles are modulated by a calibrated scaling factor α.

    The overall circuit for an input state |0⟩ is given by:

      |Φ(x)⟩ = ∏ₗ₌₁⁴ [ ( ⨂ⱼ₌₁¹⁰ { 
                      if l is odd: Rz(π·α·x[2((l-1)*10+j)-1]) then Rx(π·α·x[2((l-1)*10+j)])
                      if l is even: Rx(π·α·x[2((l-1)*10+j)-1]) then Rz(π·α·x[2((l-1)*10+j)])
                    } ) · U_ring^(l) · U_checker^(l) ] |0⟩,

    where for each layer l (with 1-indexing) the features are taken in order such that for qubit j (j = 1,...,10),
    the first feature is x[20*(l-1) + 2*j - 2] and the second is x[20*(l-1) + 2*j - 1].
    Note that U_checker^(1) is an identity operation as there is no previous layer for inter-layer entanglement.

    Args:
        n_qubits (int, optional): Number of qubits to use per layer. Defaults to 10.
        alpha (float, optional): Calibrated scaling factor such that each rotation angle = π * alpha * feature.
                                   Defaults to 1.0.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0) -> None:
        """Initialize the Checkerboard Inter-layer Entangled Dual-Axis Map.
        
        Args:
            n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
            alpha (float, optional): Scaling factor for rotations. Each rotation angle is computed as π * alpha * feature.
                                       Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Checkerboard Inter-layer Entangled Dual-Axis Map.
        
        The input feature vector x is assumed to be a one-dimensional NumPy array with 80 normalized features.
        These features are segmented into 4 layers, each containing 20 features. Within each layer, every qubit encodes
        2 features. For odd layers (layer indices 0 and 2, corresponding to layers 1 and 3) the qubit undergoes an Rz
        rotation (angle = π·alpha·feature) followed by an Rx rotation (angle = π·alpha·feature).
        For even layers (layer indices 1 and 3, corresponding to layers 2 and 4), the order is reversed (Rx then Rz).
        After the local rotations, a cyclic ring entanglement is implemented using CNOT gates between each qubit and its
        neighbor (with modular wrap-around). Then, for layers beyond the first, a checkerboard inter-layer entanglement
        block is applied by executing CZ gates on selected qubit pairs (e.g. pairing even-indexed qubits with their
        immediate neighbor) to simulate inter-layer connectivity.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        required_features_per_layer: int = 2 * self.n_qubits  # 20 features per layer for 10 qubits
        total_features: int = required_features_per_layer * 4  # For 4 layers
        if len(x) != total_features:
            raise ValueError(f"Input feature vector length must be {total_features}, but got {len(x)}.")

        num_layers: int = 4  # As 80 features correspond to 4 layers when using 2*n_qubits features per layer

        # Process each layer sequentially
        for layer in range(num_layers):
            base_offset: int = layer * required_features_per_layer
            
            # Local encoding: apply two rotations per qubit based on the layer parity
            for qubit in range(self.n_qubits):
                feature_idx1: int = base_offset + 2 * qubit
                feature_idx2: int = base_offset + 2 * qubit + 1
                
                # For odd layers (layer numbers 1 and 3 i.e. layer index 0 and 2): apply Rz then Rx
                # For even layers (layer numbers 2 and 4 i.e. layer index 1 and 3): apply Rx then Rz
                if layer % 2 == 0:
                    qml.RZ(phi=np.pi * self.alpha * x[feature_idx1], wires=qubit)
                    qml.RX(phi=np.pi * self.alpha * x[feature_idx2], wires=qubit)
                else:
                    qml.RX(phi=np.pi * self.alpha * x[feature_idx1], wires=qubit)
                    qml.RZ(phi=np.pi * self.alpha * x[feature_idx2], wires=qubit)
            
            # Intra-layer entanglement: cyclic ring using CNOT gates
            for i in range(self.n_qubits):
                next_qubit: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
            
            # Checkerboard inter-layer entanglement: apply only for layers beyond the first
            if layer > 0:
                # Apply CZ gates on a checkerboard pattern. For simplicity, entangle even-indexed qubits with their immediate neighbor.
                for i in range(0, self.n_qubits, 2):
                    partner: int = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, partner])
