import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedReuploadingCrossDynamicPairingFeatureMap(BaseFeatureMap):
    """Interleaved Re-uploading with Cross-Dynamic Pairing and Extended Axis Rotation feature map.
    
    This feature map encodes an 80-dimensional normalized input vector over L re-uploading layers using an
    interleaved pairing strategy. For each layer l (with l starting from 1) and for each pair index i (ranging
    from 1 to 40), the pairing is determined dynamically as follows:
      
      - For odd layers (l odd): The pair is (x_{((2i-1+l) mod 80)+1}, x_{((2i+l) mod 80)+1}).
      - For even layers (l even): The pair is (x_{((2i+l) mod 80)+1}, x_{((2i-1+l) mod 80)+1}).
      
    Here, the angles are computed as 2π multiplied by the normalized feature values. For each pair, the
    encoding consists of a controlled-R_z gate (with the first feature in the pair), followed by an R_y rotation
    and an additional R_z rotation (both with the second feature in the pair). 
    
    After encoding all 40 pairs in a layer, an entangling operation is applied that alternates with the layer:
      - Odd layers use nearest-neighbor entanglement (via CZ gates between adjacent qubits) to capture local correlations.
      - Even layers employ global entanglement (via CZ gates between every distinct pair of qubits) to capture long-range dependencies.
    
    The 40 pairs are mapped onto the available qubits in a cyclic manner. For a simulator with n_qubits (default 10),
    the mapping is defined as:
         target_wire = (i - 1) mod n_qubits
         control_wire = i mod n_qubits
    
    Hyperparameters:
        n_qubits (int): Number of qubits in the simulator. Default is 10.
        reps (int): Number of re-uploading layers. Default is 2.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2) -> None:
        """Initialize the Interleaved Re-uploading with Cross-Dynamic Pairing Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Number of re-uploading layers. Default is 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the interleaved re-uploading feature map with cross-dynamic pairing and extended axis rotations.
        
        The 80-dimensional input vector is encoded over multiple layers. For each layer l (with l = rep + 1) and each pair index i (from 1 to 40):
          - For odd layers, the pair is determined as:
                first feature: x[((2*i - 1 + l) mod 80)]
                second feature: x[((2*i + l) mod 80)]
          - For even layers, the order is reversed:
                first feature: x[((2*i + l) mod 80)]
                second feature: x[((2*i - 1 + l) mod 80)]
          (Here, the indices are computed in 0-indexed fashion.)
          
        For each bipartite pair, the following operations are applied on the target qubit (with a cyclic assignment):
          1. A controlled-R_z rotation with an angle 2π multiplied by the first feature value.
          2. An R_y rotation with an angle 2π multiplied by the second feature value.
          3. An additional R_z rotation with an angle 2π multiplied by the second feature value.
        
        After processing all 40 pairs in a layer, an entangling layer is applied:
          - If the layer is odd, nearest-neighbor entanglement (using CZ gates between adjacent qubits) is applied.
          - If the layer is even, global entanglement (using CZ gates between every distinct pair of qubits) is applied.
        
        Args:
            x (np.ndarray): Input feature vector with shape (80,), where each element is normalized to [0.0, 1.0].
        """
        
        for rep in range(self.reps):
            # Layer index, starting from 1
            layer = rep + 1
            
            # Process 40 pairs (i from 1 to 40)
            for i in range(1, 41):
                if layer % 2 == 1:
                    # Odd layer: pairing (x_{((2i-1+layer) mod 80)}, x_{((2i+layer) mod 80)})
                    idx_first = ((2 * i - 1 + layer) % 80)
                    idx_second = ((2 * i + layer) % 80)
                else:
                    # Even layer: reversed pairing (x_{((2i+layer) mod 80)}, x_{((2i-1+layer) mod 80)})
                    idx_first = ((2 * i + layer) % 80)
                    idx_second = ((2 * i - 1 + layer) % 80)
                
                # Calculate rotation angles using a scaling factor of 2π
                angle_crz = 2 * np.pi * float(x[idx_first])
                angle_ry = 2 * np.pi * float(x[idx_second])
                angle_rz = 2 * np.pi * float(x[idx_second])
                
                # Map the pair onto qubits in a cyclic manner
                target_wire = (i - 1) % self.n_qubits
                control_wire = i % self.n_qubits
                
                # Apply controlled-R_z rotation (control: control_wire, target: target_wire)
                qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                
                # Apply R_y and subsequent R_z rotations on the target qubit
                qml.RY(phi=angle_ry, wires=[target_wire])
                qml.RZ(phi=angle_rz, wires=[target_wire])
            
            # Apply entangling operation based on the layer parity
            if layer % 2 == 1:
                # Odd layers: nearest-neighbor entanglement using CZ gates
                for j in range(self.n_qubits - 1):
                    qml.CZ(wires=[j, j + 1])
            else:
                # Even layers: global entanglement using CZ gates between every distinct pair of qubits
                for m in range(self.n_qubits):
                    for n in range(m + 1, self.n_qubits):
                        qml.CZ(wires=[m, n])
