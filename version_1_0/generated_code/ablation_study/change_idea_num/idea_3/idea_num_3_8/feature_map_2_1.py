import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DynamicPairingMultiAxisHybridEntanglementFeatureMap(BaseFeatureMap):
    """Dynamic Pairing with Multi-Axis Rotations and Hybrid Entanglement feature map.
    
    This feature map encodes an 80-dimensional normalized input vector over L re-uploading layers using a
    dynamic feature pairing strategy. For layer l (indexed from 1) and for each pair index i (also indexed
    from 1 to 40), the features are selected dynamically as follows:

      - First feature: x[((2*i - 1 + l - 1) mod 80) + 1]
      - Second feature: x[((2*i + l - 1) mod 80) + 1]

    These indices are converted to 0-indexing in the implementation. Each pair is encoded by applying a
    controlled-R_z gate with an angle of 2π times the first feature, followed by an R_y rotation and
    an additional R_z rotation with an angle of 2π times the second feature. 
    
    After processing all 40 pairs in the layer, a hybrid entangling operation is applied:
      - For odd layers (l odd): nearest-neighbor entanglement is applied using CZ gates between adjacent qubits.
      - For even layers (l even): global entanglement is achieved by applying CZ gates between every pair of qubits.
    
    The mapping of the 40 pairs onto the available qubits is performed in a cyclic manner, where for each pair
    index i, the target qubit is chosen as (i mod n_qubits) and the control qubit as ((i + 1) mod n_qubits).
    
    Hyperparameters:
      n_qubits (int): Number of qubits available in the simulator. Default is 10.
      reps (int): Number of re-uploading layers. Default is 2.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2) -> None:
        """Initialize the Dynamic Pairing with Multi-Axis Rotations and Hybrid Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Number of re-uploading layers. Default is 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the dynamic pairing feature map with multi-axis rotations
        and hybrid entanglement.
        
        The 80-dimensional input vector is re-uploaded over multiple layers. In each layer (indexed by rep,
        where rep+1 corresponds to layer l), the following steps are performed:
          1. For each pair index i (ranging from 0 to 39 corresponding to 1 to 40 in 1-indexing):
             - Compute the dynamic feature indices:
                   first_index  = (2*i + rep + 1) mod 80
                   second_index = (2*i + rep + 2) mod 80
             - Calculate rotation angles as 2π multiplied by the corresponding feature values.
             - Map the pair to qubits in a cyclic manner:
                   target_wire = i mod n_qubits
                   control_wire = (i + 1) mod n_qubits
             - Apply a controlled-R_z rotation on the target qubit with the control qubit, followed by an
               R_y and an R_z rotation on the target, using the computed angles.
          2. Apply a hybrid entangling operation:
             - If the current layer (rep+1) is odd, perform nearest-neighbor entanglement using CZ gates between
               adjacent qubits.
             - If the current layer is even, perform global entanglement by applying CZ gates between every pair
               of distinct qubits.
        
        Args:
            x (np.ndarray): Input data vector with shape (80,), where each element is normalized in [0.0, 1.0].
        """
        for rep in range(self.reps):
            # Process 40 pairs per layer
            for i in range(40):
                # Compute feature indices (0-indexed)
                first_index: int = (2 * i + rep + 1) % 80
                second_index: int = (2 * i + rep + 2) % 80

                # Calculate rotation angles using a fixed scaling factor of 2π
                angle_crz: float = 2 * np.pi * float(x[first_index])
                angle_ry: float = 2 * np.pi * float(x[second_index])
                angle_rz: float = 2 * np.pi * float(x[second_index])

                # Map the pair onto qubits in a cyclic manner
                target_wire: int = i % self.n_qubits
                control_wire: int = (i + 1) % self.n_qubits

                # Apply controlled-R_z rotation
                qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                # Apply R_y rotation on the target qubit
                qml.RY(phi=angle_ry, wires=[target_wire])
                # Apply an additional R_z rotation on the target qubit
                qml.RZ(phi=angle_rz, wires=[target_wire])
            
            # Apply hybrid entanglement based on the current layer
            if ((rep + 1) % 2 == 1):
                # Odd layers: nearest-neighbor entanglement
                for j in range(self.n_qubits - 1):
                    qml.CZ(wires=[j, j + 1])
            else:
                # Even layers: global entanglement (apply CZ between every distinct pair of qubits)
                for m in range(self.n_qubits):
                    for n in range(m + 1, self.n_qubits):
                        qml.CZ(wires=[m, n])
