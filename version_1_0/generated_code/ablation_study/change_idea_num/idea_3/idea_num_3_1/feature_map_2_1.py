import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class AlternatingDualAxisQubitMapWithInterLayerCZEntanglement(BaseFeatureMap):
    """Alternating Dual-Axis Qubit Map with Inter-layer CZ Entanglement.

    This feature map segments 80 normalized PCA features into 4 layers. Each layer is conceptually assigned to a 10-qubit
    system so that every qubit encodes 2 features. For odd-numbered layers (layer 1 and 3) the encoding sequence applies an
    Rz rotation (with angle π·α·feature) followed by an Rx rotation; for even-numbered layers (layer 2 and 4) the order
    is reversed (Rx then Rz). Within each layer, after local rotations on each qubit, a cyclic ring entanglement block
    is applied using CNOT gates in a ring topology. In addition, for layers 1–3 an inter-layer entanglement block is
    applied. Ideally, this block applies fixed CZ gates between corresponding qubits in successive layers to correlate the
    encoded features globally. In this implementation on a fixed 10-qubit device (with operations applied sequentially),
    we simulate the inter-layer entanglement by adding an extra entangling block using CZ gates between paired qubits.

    The overall unitary is conceptually given by:
      For layers l = 1 to 3:
        U^(l) = [ ⨂_{j=1}^{10} ( 
              { if l is odd: Rz(π·α·x[2((l-1)*10+j)-1]) then Rx(π·α·x[2((l-1)*10+j)])
                if l is even: Rx(π·α·x[2((l-1)*10+j)-1]) then Rz(π·α·x[2((l-1)*10+j)]) }
              ) ]
              followed by a cyclic ring entanglement (via CNOT gates) and an inter-layer CZ entanglement block.
      For layer l = 4 (final layer with no inter-layer CZ):
        U^(4) = [ ⨂_{j=1}^{10} ( Rx(π·α·x[2((4-1)*10+j)-1]) then Rz(π·α·x[2((4-1)*10+j)]) ) ]
              followed by a cyclic ring entanglement.
    
    In this implementation the 80 features are assumed to be ordered such that for layer L (L=1,...,4) and qubit j (j=1,...,10),
    the features used are (in 0-indexed Python):
       first feature: x[20*(L-1) + 2*j - 2] and second feature: x[20*(L-1) + 2*j - 1].

    Args:
        n_qubits (int, optional): Number of qubits per layer. For this implementation on a single register, defaults to 10.
        alpha (float, optional): Calibrated scaling factor such that each rotation angle = π·α·feature. Defaults to 1.0.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0) -> None:
        """Initialize the Alternating Dual-Axis Qubit Map with Inter-layer CZ Entanglement.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            alpha (float, optional): Scaling factor for the rotations. Each rotation angle is computed as π * alpha * feature.
                                      Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the alternating dual-axis qubit map with inter-layer CZ entanglement.
        
        The input feature vector x is assumed to be a one-dimensional NumPy array with 80 normalized features. These features
        are segmented into 4 layers, each using 2 features per qubit (for a total of 20 features per layer). In each layer, the
        following operations are applied:
          1. Local encoding on each qubit using two rotations with angles π·α·feature. The order of rotations depends on the
             layer number: odd-numbered layers (1 and 3) apply Rz then Rx, while even-numbered layers (2 and 4) apply Rx then Rz.
          2. A cyclic ring entanglement block is implemented via CNOT gates between each qubit and its neighbor (cyclically).
          3. For layers 1–3, an additional inter-layer entanglement block is simulated by applying CZ gates between paired qubits.
             (In a multi-register implementation, these would act between corresponding qubits in successive layers.)
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        total_required: int = 2 * self.n_qubits
        if len(x) % total_required != 0:
            raise ValueError(f"Input feature vector length must be divisible by {total_required}, but got {len(x)}.")

        num_layers: int = len(x) // total_required  # For 80 features and 10 qubits, num_layers should be 4

        # Process each layer sequentially
        for layer in range(num_layers):
            base_offset: int = layer * total_required  # Each layer uses 2*n_qubits features
            
            # Local encoding: for each qubit, apply two rotations with calibrated angle π*alpha*feature
            for qubit in range(self.n_qubits):
                feature_idx1: int = base_offset + 2 * qubit
                feature_idx2: int = base_offset + 2 * qubit + 1
                
                # Determine the rotation order based on the layer number (1-indexed):
                # Odd-numbered layers (layer 1 and 3, corresponding to layer indices 0 and 2) use Rz then Rx;
                # Even-numbered layers (layer 2 and 4, corresponding to layer indices 1 and 3) use Rx then Rz.
                if layer % 2 == 0:
                    # Odd-numbered layer: Rz then Rx
                    qml.RZ(phi=np.pi * self.alpha * x[feature_idx1], wires=qubit)
                    qml.RX(phi=np.pi * self.alpha * x[feature_idx2], wires=qubit)
                else:
                    # Even-numbered layer: Rx then Rz
                    qml.RX(phi=np.pi * self.alpha * x[feature_idx1], wires=qubit)
                    qml.RZ(phi=np.pi * self.alpha * x[feature_idx2], wires=qubit)

            # Intra-layer entanglement: apply cyclic ring entanglement via CNOT gates
            for i in range(self.n_qubits):
                next_qubit: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
            
            # Inter-layer entanglement: for layers 1 to 3, simulate CZ coupling between paired (corresponding) qubits
            if layer < num_layers - 1:
                # Since the layers are applied sequentially on the same register, we simulate inter-layer
                # CZ entanglement by applying CZ gates between fixed pairs of qubits.
                # Here we pair qubit i with qubit (i + n_qubits/2) mod n_qubits. For n_qubits=10, pairs are (0,5), (1,6), ..., (4,9).
                for i in range(self.n_qubits // 2):
                    partner: int = (i + self.n_qubits // 2) % self.n_qubits
                    qml.CZ(wires=[i, partner])
