import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class DualAxisRotationalRingEntanglementFeatureMap(BaseFeatureMap):
    """Dual-Axis Rotational Map with Ring Entanglement feature map.
    
    This feature map partitions the 80 normalized features into 4 layers (with 20 features per layer).
    Within each layer, each qubit encodes two features sequentially: the qubit first undergoes an RZ rotation
    with an angle equal to π multiplied by a calibrated scaling factor (α) times one feature value, followed by
    an RX rotation with an angle computed in the same way from the subsequent feature value. 
    After encoding the features on all qubits in a layer, a ring entanglement is applied by performing
    CNOT gates in a cyclic fashion over the qubits. 
    
    The circuit effectively implements:
    |Φ(x)⟩ = ∏ₗ [ U_ring^(l) ( ⊗ⱼ ( RZ(λ x_{2(l*n_qubits+j)} ) RX(λ x_{2(l*n_qubits+j)+1} ) ) ) ] |0⟩
    where λ = π · α and α is a precomputed scaling factor that calibrates the rotations based on the PCA features' statistics.
    
    Args:
        BaseFeatureMap: Base class for quantum feature maps.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0) -> None:
        """Initialize the Dual-Axis Rotational Map with Ring Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            alpha (float, optional): Scaling factor for the rotations. The rotation angles are computed as π*alpha*x.
                                      Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the dual-axis rotational map with ring entanglement.
        
        The feature vector x is assumed to be a 1D NumPy array with 80 normalized features (or more generally, with
        a total length equal to 2 * n_layers * n_qubits, where n_layers is inferred from the feature length).
        For each layer, the first rotation RZ encodes one feature and the subsequent RX encodes the next feature
        on each qubit. After the rotations of a layer, a ring entanglement is applied via CNOT gates between each
        qubit and its neighbor (with cyclic boundary conditions).
        
        Args:
            x (np.ndarray): Input data sample with shape (80,) (or 2 * n_layers * n_qubits, where n_layers = 4 for 80 features).
        """
        # Check if the number of features is compatible with the number of qubits
        expected_features = 2 * self.n_qubits
        if len(x) % expected_features != 0:
            raise ValueError(f"The length of the feature vector (got {len(x)}) must be divisible by 2 * n_qubits ({expected_features}).")

        num_layers: int = len(x) // expected_features
        # lambda_factor is the product of π and the scaling factor α
        lambda_factor: float = np.pi * self.alpha
        
        # Loop over each layer
        for layer in range(num_layers):
            base_offset: int = layer * expected_features
            # For each qubit, encode two features using RZ and RX rotations
            for qubit in range(self.n_qubits):
                # Compute feature indices
                index_rz: int = base_offset + 2 * qubit      # Feature for RZ rotation
                index_rx: int = base_offset + 2 * qubit + 1  # Feature for RX rotation
                
                # Apply RZ rotation with angle = λ * feature value
                qml.RZ(phi=lambda_factor * x[index_rz], wires=qubit)
                # Apply RX rotation with angle = λ * feature value
                qml.RX(phi=lambda_factor * x[index_rx], wires=qubit)
            
            # Apply ring entanglement using CNOT gates in a cyclic fashion among qubits
            for i in range(self.n_qubits):
                next_qubit: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
