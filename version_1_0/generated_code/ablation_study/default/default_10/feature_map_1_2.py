import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicPartitionFeatureMap(BaseFeatureMap):
    """Cyclic Partition Feature Map.

    This feature map works by segmenting the 80-dimensional input vector into several consecutive blocks,
    each representing one layer of a quantum circuit. For a 10-qubit system, the input is divided into 8 blocks
    (assuming 10*8=80). In each layer, every qubit encodes a unique feature using RX and RZ gates with rotation
    angles computed linearly from the feature values. After the encoding, an entanglement block is applied
    that mixes data across qubits via a balanced configuration of nearest-neighbor CZ gates and selective
    cross-qubit CZ operations. 

    Optional extensions such as calibrating the ratio of local to non-local entangling operations and integrating
    noise mitigation strategies (e.g., Bit Flip Tolerance) can be incorporated to further improve performance.

    The overall circuit is defined as:

        |Φ(x)⟩ = ∏_(l=0)^(layers-1) [ U_ent^(l) ( ⊗_(j=1)^(n_qubits) RX(α * x_[n_qubits*l + j]) · RZ(β * x_[n_qubits*l + j]) ) ] |0⟩^(⊗n_qubits)

    where by default n_qubits=10 and layers=8 for an 80-dimensional input vector. If n_qubits * layers ≠ 80,
    the input features are cycled through accordingly.
    
    Hyperparameters:
      n_qubits: int
          Number of qubits. Default is 10.
      layers: int
          Number of layers (consecutive blocks) to apply. Default is 8.
      alpha: float
          Scaling factor for the RX rotations. Default is 1.0.
      beta: float
          Scaling factor for the RZ rotations. Default is 1.0.
      non_local: bool
          Whether to include selective non-local CZ entangling operations in addition to nearest-neighbor entanglement. Default is True.
      mitigate_noise: bool
          Flag to enable (conceptually) noise mitigation strategies (such as Bit Flip Tolerance). Default is False.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, alpha: float = 1.0, beta: float = 1.0, 
                 non_local: bool = True, mitigate_noise: bool = False) -> None:
        """Initialize the Cyclic Partition Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            layers (int, optional): Number of layers (blocks) of the circuit. Default is 8.
            alpha (float, optional): Scaling factor for RX rotations. Default is 1.0.
            beta (float, optional): Scaling factor for RZ rotations. Default is 1.0.
            non_local (bool, optional): Whether to include non-local entanglement operations. Default is True.
            mitigate_noise (bool, optional): Flag to conceptually enable noise mitigation strategies. Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.non_local: bool = non_local
        self.mitigate_noise: bool = mitigate_noise

        total_expected_features = self.n_qubits * self.layers
        if total_expected_features != 80:
            print(f"Warning: n_qubits * layers = {total_expected_features} != 80. The input vector will be cycled through accordingly.")

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.
        
        The 80-dimensional input vector x is partitioned into consecutive blocks corresponding to each layer.
        Within each layer, each qubit is rotated using RX and RZ gates with angles computed as a linear function
        of its designated input feature (scaled by alpha and beta, respectively). An entanglement block is applied
        after the rotations, consisting of a ring of nearest-neighbor CZ gates and additional selective cross-qubit
        CZ operations if enabled.
        
        Args:
            x (np.ndarray): Input data array of shape (80,), with values normalized to [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80

        # Loop over each layer
        for layer in range(self.layers):
            # Encode data on each qubit using RX and RZ rotations
            for qubit in range(self.n_qubits):
                # Compute feature index and cycle if necessary
                feature_index = (layer * self.n_qubits + qubit) % num_features
                angle_rx = self.alpha * x[feature_index]
                angle_rz = self.beta * x[feature_index]

                qml.RX(phi=angle_rx, wires=[qubit])
                qml.RZ(phi=angle_rz, wires=[qubit])
            
            # Entanglement block: nearest-neighbor CZ gates in a ring
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Selective cross-qubit CZ operations for non-local entanglement
            if self.non_local:
                half = self.n_qubits // 2
                for qubit in range(half):
                    partner = qubit + half
                    qml.CZ(wires=[qubit, partner])
            
            # Optional: Integrate noise mitigation strategies (e.g., Bit Flip Tolerance)
            if self.mitigate_noise:
                # Placeholder for noise mitigation operations. 
                # Currently, no specific PennyLane operation is used for noise mitigation.
                pass
