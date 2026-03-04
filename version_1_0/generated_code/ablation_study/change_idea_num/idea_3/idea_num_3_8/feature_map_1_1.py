import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class CyclicAngleEncodingNearestNeighborFeatureMap(BaseFeatureMap):
    """Cyclic Angle-Encoding with Nearest-Neighbor Entanglement feature map.
    
    This feature map takes an 80-dimensional normalized input vector and encodes it
    onto a quantum state using a cyclic, round-robin assignment of features to qubits.
    For each qubit, the assigned features (determined in a round-robin fashion) are
    encoded via single-qubit RY rotations with an angle of 2π times the feature value.
    After the rotations, a nearest-neighbor entanglement layer (using CZ gates) is applied
    to couple adjacent qubits. This rotation-entanglement cycle is repeated for a number
    of layers (reps) to build a complex quantum representation of the input data.
    
    The mapping of features to qubits is performed as follows. Given N qubits and 80 features,
    each qubit q (0-indexed) is assigned features at indices:
         idx = (q + n_qubits * k) mod 80,  for k = 0,1,...,K-1,  where K = ceil(80/n_qubits).
    For the special case when n_qubits=10, K will be exactly 8 and each qubit gets features
    {q, q+10, q+20, ..., q+70}. 
    
    Hyperparameters:
        reps (int): The number of rotation-entanglement layers. Default is 2.
    
    Args:
        BaseFeatureMap: The base feature map class.
    """

    def __init__(self, n_qubits: int, reps: int = 2) -> None:
        """Initialize the Cyclic Angle-Encoding with Nearest-Neighbor Entanglement feature map.
        
        Args:
            n_qubits (int): Number of qubits available in the simulator.
            reps (int, optional): Number of repetition layers (rotation + entanglement). Default is 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        # Determine the number of features per qubit using round-robin assignment.
        # This ensures that every feature from the 80-dimensional vector is used.
        self.K: int = int(np.ceil(80 / float(n_qubits)))

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the cyclic angle-encoding feature map with nearest-neighbor entanglement.
        
        Each qubit is rotated by a sequence of RY gates, each with an angle defined as
        2π multiplied by the assigned feature. After the rotations, a CZ gate is applied
        between adjacent qubits to entangle them. The process is repeated for the number of
        layers specified by self.reps.
        
        Args:
            x (np.ndarray): Input data with shape (80,), where each feature is in [0.0, 1.0].
        """
        # Repeat the layer of rotations and entanglement self.reps times
        for rep in range(self.reps):
            # Apply cyclic rotations: assign features to qubits in a round-robin manner
            for q in range(self.n_qubits):
                for k in range(self.K):
                    # Compute the index in the 80-dimensional vector in a cyclic manner
                    idx = (q + self.n_qubits * k) % 80
                    angle: float = 2 * np.pi * float(x[idx])
                    # Apply single-qubit RY rotation on qubit q
                    qml.RY(phi=angle, wires=[q])
            
            # Apply nearest-neighbor entanglement using CZ gates
            for i in range(self.n_qubits - 1):
                qml.CZ(wires=[i, i + 1])
