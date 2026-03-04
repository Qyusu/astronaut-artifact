import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicReuploadingAlternatingBipartitePairingFeatureMap(BaseFeatureMap):
    """Cyclic Re-uploading with Alternating Bipartite Pairing and Augmented Rotations feature map.
    
    This feature map splits the 80-dimensional input vector into two halves: the first 40 features
    and the remaining 40 features. In each layer l (with l starting from 1), a cyclic shift is applied
    to the second half so that for each pair index i (from 1 to 40) the pairing becomes:
        ( x_i, x_{40 + ((i + l - 1) mod 40) + 1} ),
    where the first element is taken from the first half and the second element from the cyclically
    shifted second half. For each bipartite pair, a controlled-R_z gate is applied with an angle of 2π
    times the first feature, followed by an R_y rotation and an extra R_z rotation, both with angles of
    2π times the shifted feature from the second half. 
    
    After encoding all 40 pairs in a layer, an entangling operation is applied:
      - In odd layers: nearest-neighbor entanglement using CZ gates to capture local correlations.
      - In even layers: global entanglement via CZ gates applied between every pair of distinct qubits
        to capture long-range interactions.
    
    Since the design inherently supports 40 bipartite pairs, these operations are mapped onto the available
    qubits in a cyclic manner. For a simulator with n_qubits (default 10), the target qubit for pair i is
    defined as (i mod n_qubits) and the control qubit as ((i+1) mod n_qubits).
    
    Hyperparameters:
        n_qubits (int): Number of qubits available in the simulator. Default is 10.
        reps (int): Number of re-uploading layers. Default is 2.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2) -> None:
        """Initialize the cyclic re-uploading feature map with alternating bipartite pairing and augmented rotations.
        
        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Number of re-uploading layers. Default is 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the cyclic re-uploading feature map with alternating bipartite pairing and augmented rotations.
        
        The input 80-dimensional data is split into two halves: the first 40 features and the last 40 features.
        In each layer (indexed by l, where l = rep + 1), for each pairing index i (0-indexed from 0 to 39):
          - The first feature is selected as x[i] (corresponding to x_{i+1} in 1-indexing).
          - The second feature is chosen from the second half with a cyclic shift: x[40 + ((i + rep + 1) % 40)].
        These features are used to define rotation angles (multiplied by 2π) as follows:
          - A controlled-R_z rotation is applied with the angle based on the first feature.
          - An R_y rotation and an additional R_z rotation are applied on the target qubit with angles based
            on the cyclically shifted second feature.
        The bipartite pair is mapped onto a pair of qubits in a cyclic manner:
          - target_wire = i % n_qubits
          - control_wire = (i + 1) % n_qubits
        After processing all 40 pairs, a layer-dependent entangling operation is performed:
          - Odd layers: nearest-neighbor entanglement with CZ gates.
          - Even layers: global entanglement using CZ gates between every distinct pair of qubits.
        
        Args:
            x (np.ndarray): Input feature vector with shape (80,), with each element normalized to [0.0, 1.0].
        """
        for rep in range(self.reps):
            # Set layer index (starting from 1)
            layer: int = rep + 1
            
            # Process 40 bipartite pairs
            for i in range(40):
                # First feature from the first half (0-indexed: 0 to 39)
                first_index: int = i
                # Second feature from the second half with cyclic shift
                second_index: int = 40 + ((i + rep + 1) % 40)
                
                # Compute rotation angles scaled by 2π
                angle_crz: float = 2 * np.pi * float(x[first_index])
                angle_ry: float = 2 * np.pi * float(x[second_index])
                angle_rz: float = 2 * np.pi * float(x[second_index])
                
                # Map the pair onto available qubits in a cyclic manner
                target_wire: int = i % self.n_qubits
                control_wire: int = (i + 1) % self.n_qubits
                
                # Apply controlled-R_z rotation with control and target qubits
                qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                # Apply R_y rotation on the target qubit
                qml.RY(phi=angle_ry, wires=[target_wire])
                # Apply an additional R_z rotation on the target qubit
                qml.RZ(phi=angle_rz, wires=[target_wire])
            
            # Apply entangling operations based on the current layer
            if (layer % 2 == 1):
                # Odd layers: nearest-neighbor entanglement using CZ gates
                for j in range(self.n_qubits - 1):
                    qml.CZ(wires=[j, j + 1])
            else:
                # Even layers: global entanglement using CZ gates between every pair of distinct qubits
                for m in range(self.n_qubits):
                    for n in range(m + 1, self.n_qubits):
                        qml.CZ(wires=[m, n])
