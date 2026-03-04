import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimpleStaticPairingWithUniformNearestNeighborEntanglementFeatureMap(BaseFeatureMap):
    """Simple Static Pairing with Uniform Nearest-Neighbor Entanglement feature map.
    
    This feature map statically pairs the 80-dimensional normalized input vector into 40 fixed pairs:
    (x₁, x₂), (x₃, x₄), ..., (x₇₉, x₈₀). For each pair, the encoding process is as follows:
      1. A controlled-Rz rotation is applied with an angle equal to 2π times the first feature of the pair.
      2. An Ry rotation is applied with an angle equal to 2π times the second feature of the pair.
    After encoding all pairs in a layer, a uniform nearest-neighbor entanglement layer is executed using CZ gates
    that connect adjacent qubits in a cyclic manner (i.e., with periodic boundary conditions). Repeating this process
    over L layers (re-uploading layers) helps capture higher-order correlations while maintaining a linear, non-trainable
    encoding strategy, which is beneficial for QSVM classification on NISQ devices.
    
    Hyperparameters:
      n_qubits (int): Number of qubits available in the simulator. Default is 10.
      reps (int): Number of encoding (re-uploading) layers. Default is 2.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2) -> None:
        """Initialize the Simple Static Pairing with Uniform Nearest-Neighbor Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Number of encoding (re-uploading) layers. Default is 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Simple Static Pairing with Uniform Nearest-Neighbor Entanglement feature map.
        
        The input vector x is assumed to be 80-dimensional with each feature normalized to [0, 1]. It is partitioned into 40 fixed pairs:
          (x[0], x[1]), (x[2], x[3]), ..., (x[78], x[79]).
        For each pair, the following operations are applied:
          1. A controlled-Rz rotation with an angle of 2π * x[first_index], with a designated control and target qubit.
          2. An Ry rotation on the target qubit with an angle of 2π * x[second_index].
        The pair indexing is mapped onto the available qubits in a cyclic manner:
          target_wire = (i mod n_qubits) and control_wire = ((i + 1) mod n_qubits).
        After processing all pairs in a layer, a uniform nearest-neighbor entanglement layer is applied by connecting each qubit
        with its neighbor via a CZ gate (using periodic boundary conditions).
        
        Args:
            x (np.ndarray): 80-dimensional input feature vector with values normalized to [0, 1].
        """
        if x.shape[0] != 80:
            raise ValueError("Input vector must have 80 features.")
        
        # Repeat the encoding process over the specified number of layers
        for rep in range(self.reps):
            # Encode 40 fixed pairs
            for i in range(40):
                first_index = 2 * i          # Corresponds to x₁, x₃, ..., x₇₉
                second_index = 2 * i + 1       # Corresponds to x₂, x₄, ..., x₈₀
                
                # Compute rotation angles scaled by 2π
                angle_crz = 2 * np.pi * float(x[first_index])
                angle_ry = 2 * np.pi * float(x[second_index])
                
                # Map the pair to qubits in a cyclic fashion
                target_wire = i % self.n_qubits
                control_wire = (i + 1) % self.n_qubits
                
                # Apply controlled-Rz rotation (control: control_wire, target: target_wire)
                qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                
                # Apply Ry rotation on the target qubit
                qml.RY(phi=angle_ry, wires=[target_wire])
            
            # Apply uniform nearest-neighbor entanglement
            for j in range(self.n_qubits):
                next_qubit = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_qubit])
