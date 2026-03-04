import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class GlobalFixedCyclicPairingWithUniformTwoStepEncodingFeatureMap(BaseFeatureMap):
    """Global Fixed Cyclic Pairing with Uniform Two-Step Encoding feature map.
    
    This feature map encodes an 80-dimensional normalized input vector (with each feature in [0, 1])
    by partitioning it into 40 sequential, disjoint pairs. A fixed cyclic shift δ is applied uniformly across
    the re-uploading layers. In the l-th layer (l = 1, ..., L), the i-th pair is computed as follows:
      
      Using 0-indexing, let shift = δ * (l - 1). Then, for each pair index i (with i = 0, 1, ..., 39):
          first feature index  = (2 * i + shift) mod 80
          second feature index = (2 * i + 1 + shift) mod 80
      
    For each pair, the encoding is done in two steps:
      1. A controlled-Rz rotation is applied with angle = 2π * (first feature value).
      2. An Ry rotation is applied with angle = 2π * (second feature value).
      
    The pairs are mapped onto available qubits in a cyclic manner. For the global pair index j (ranging from 0 to 39):
          target_wire  = j mod n_qubits
          control_wire = (j + 1) mod n_qubits
    
    After processing all pairs in a layer, a uniform nearest-neighbor entanglement layer is applied
    via CZ gates between adjacent qubits (with periodic boundary conditions).

    Hyperparameters:
      n_qubits (int): Number of qubits available in the simulator. Default is 10.
      reps (int): Number of re-uploading (encoding) layers (L). Default is 2.
      delta (int): Fixed cyclic shift constant δ. Default is 1.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, delta: int = 1) -> None:
        """Initialize the Global Fixed Cyclic Pairing with Uniform Two-Step Encoding feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Number of encoding layers. Default is 2.
            delta (int, optional): Fixed cyclic shift constant δ. Default is 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.delta: int = delta
        self.input_size: int = 80  # Fixed input dimension
        self.num_pairs: int = self.input_size // 2  # 40 pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Global Fixed Cyclic Pairing with Uniform Two-Step Encoding feature map.
        
        The 80-dimensional input vector is assumed to be normalized such that each feature lies in [0, 1].
        For each encoding layer l (with l starting at 1), a cyclic shift is applied uniformly:
              shift = delta * (l - 1).
        Then, the input is divided into 40 pairs. For each pair index i (0-indexed):
              first_index  = (2 * i + shift) mod 80
              second_index = (2 * i + 1 + shift) mod 80
        The first feature controls a controlled-Rz rotation and the second controls an Ry rotation,
        with rotation angles scaled by 2π. The pairs are mapped onto the qubits in a cyclic manner:
              target_wire  = (global_pair_index) mod n_qubits
              control_wire = (global_pair_index + 1) mod n_qubits
        After processing all pairs in the layer, a uniform nearest-neighbor entanglement layer is applied
        by using CZ gates to entangle each qubit with its neighbor (with periodic boundary conditions).
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element normalized to [0, 1].
        """
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input vector must have {self.input_size} features.")

        # Loop over the re-uploading layers
        for rep in range(self.reps):
            # Compute the cyclic shift for current layer (l = rep + 1)
            shift = (self.delta * rep) % self.input_size
            
            global_pair_index = 0  # used for mapping pairs to qubits cyclically
            
            # Process each of the 40 pairs
            for i in range(self.num_pairs):
                first_idx = (2 * i + shift) % self.input_size
                second_idx = (2 * i + 1 + shift) % self.input_size

                # Compute rotation angles by scaling with 2π
                angle_crz = 2 * np.pi * float(x[first_idx])
                angle_ry  = 2 * np.pi * float(x[second_idx])

                # Map the pair onto available qubits in a cyclic manner
                target_wire = global_pair_index % self.n_qubits
                control_wire = (global_pair_index + 1) % self.n_qubits

                # Apply controlled-Rz rotation with control_wire controlling target_wire
                qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                # Apply Ry rotation on the target qubit
                qml.RY(phi=angle_ry, wires=[target_wire])

                global_pair_index += 1
            
            # Apply a uniform nearest-neighbor entanglement layer with periodic boundary conditions
            for j in range(self.n_qubits):
                next_qubit = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_qubit])
