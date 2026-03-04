import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StaticPairingWithUniformNearestNeighborEntanglementFeatureMap(BaseFeatureMap):
    """Static Pairing with Uniform Nearest-Neighbor Entanglement feature map.
    
    This feature map partitions an 80-dimensional normalized input vector into 40 fixed pairs:
    (x₁, x₂), (x₃, x₄), ..., (x₇₉, x₈₀). For each pair, the encoding consists of two sequential operations:
      1. A controlled-Rz gate applied with a rotation angle of 2π times the first feature of the pair.
      2. An Ry rotation applied with an angle of 2π times the second feature of the pair.
    
    After processing all 40 pairs within a layer, a nearest-neighbor entanglement layer (using CZ gates) is applied
    to interconnect adjacent qubits and propagate local correlations. This entire process is repeated over multiple
    layers (re-uploading the same static pairing structure each time), thereby reinforcing the encoded information.
    
    The mapping of the 40 pairs onto the available qubits is done in a cyclic manner. For a given pair with index i
    (0-indexed), the target qubit is chosen as (i mod n_qubits) and the control qubit is selected as ((i+1) mod n_qubits).
    
    Hyperparameters:
      n_qubits (int): Number of qubits available in the simulator. Default is 10.
      reps (int): Number of re-uploading layers. Default is 2.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2) -> None:
        """Initialize the Static Pairing with Uniform Nearest-Neighbor Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Number of re-uploading layers. Default is 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the static pairing feature map with uniform nearest-neighbor entanglement.
        
        The 80-dimensional input vector is partitioned into 40 fixed pairs as follows:
            (x[0], x[1]), (x[2], x[3]), ..., (x[78], x[79]).
        For each pair, the following operations are performed:
          1. A controlled-Rz rotation with angle = 2π * (first feature).
          2. An Ry rotation on the target qubit with angle = 2π * (second feature).
        The pair is mapped onto qubits in a cyclic manner (target: i mod n_qubits, control: (i+1) mod n_qubits).
        After processing all pairs in a layer, a nearest-neighbor entanglement layer using CZ gates is applied
        between adjacent qubits.
        
        Args:
            x (np.ndarray): Input data vector with shape (80,), with each element normalized to [0.0, 1.0].
        """
        # Repeat the static pairing and entanglement process over multiple layers
        for rep in range(self.reps):
            # Process 40 fixed pairs from the input vector
            for i in range(40):
                # Compute indices for the current pair (0-indexed)
                idx_first = 2 * i       # corresponds to x₁, x₃, ..., x₇₉
                idx_second = 2 * i + 1  # corresponds to x₂, x₄, ..., x₈₀
                
                # Calculate rotation angles using a scaling factor of 2π
                angle_crz = 2 * np.pi * float(x[idx_first])
                angle_ry = 2 * np.pi * float(x[idx_second])
                
                # Map the pair onto available qubits in a cyclic manner
                target_wire = i % self.n_qubits
                control_wire = (i + 1) % self.n_qubits
                
                # Apply controlled-Rz rotation on the target qubit, controlled by the control qubit
                qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                
                # Apply Ry rotation on the target qubit
                qml.RY(phi=angle_ry, wires=[target_wire])
            
            # Apply a uniform nearest-neighbor entanglement layer using CZ gates
            for j in range(self.n_qubits - 1):
                qml.CZ(wires=[j, j + 1])
