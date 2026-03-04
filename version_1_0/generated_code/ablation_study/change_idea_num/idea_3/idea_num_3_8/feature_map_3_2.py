import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MildDynamicPairingWithFixedOffsetUniformEntanglementFeatureMap(BaseFeatureMap):
    """Mild Dynamic Pairing with Fixed Offset and Uniform Entanglement feature map.
    
    This feature map builds on the static pairing method by introducing a mild dynamic element.
    In each re-uploading layer (l), a fixed offset (δ) is added to the pairing indices so that
    the pairing for i = 1,...,40 is defined as:
        ( x_{((2i-1 + δ*(l-1)) mod 80) + 1}, x_{((2i + δ*(l-1)) mod 80) + 1} )
    where the input vector x is 80-dimensional (with features x₁, …, x₈₀ in one-indexed notation).
    In the Python implementation (0-indexed), the indices become:
        first_index  = ((2*i - 1 + δ*(l-1)) mod 80)
        second_index = ((2*i + δ*(l-1)) mod 80)
    Each pair is encoded sequentially by applying a controlled-R_z gate with a rotation angle of
    2π times the first feature value, followed by an R_y rotation with angle 2π times the second feature value.
    After processing all 40 pairs in a layer, a uniform nearest-neighbor entanglement layer with periodic
    boundary conditions (implemented using CZ gates) is applied to propagate local correlations.
    
    Hyperparameters:
      n_qubits (int): Number of qubits available in the simulator. Default is 10.
      reps (int): Number of re-uploading layers. Default is 2.
      delta (int): Fixed offset δ added in each layer to the pairing indices. Default is 1.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, delta: int = 1) -> None:
        """Initialize the Mild Dynamic Pairing with Fixed Offset and Uniform Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Number of re-uploading layers. Default is 2.
            delta (int, optional): Fixed offset δ for dynamic pairing. Default is 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.delta: int = delta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the mild dynamic pairing feature map with uniform entanglement.
        
        The 80-dimensional input vector is partitioned into 40 fixed pairs with a mild dynamic offset.
        For each layer l (with l = rep + 1) and for each pair index i (ranging from 1 to 40), the pair is defined as:
            first feature = x[((2*i - 1 + delta*(l-1)) mod 80)]
            second feature = x[((2*i     + delta*(l-1)) mod 80)]
        (Note: indices are converted from one-indexed formula to zero-indexed Python notation.)
        The encoding for each pair comprises:
          - A controlled-R_z rotation with angle = 2π * (first feature value).
          - An R_y rotation on the target qubit with angle = 2π * (second feature value).
        Each pair is mapped onto available qubits in a cyclic manner:
          target_wire = (i - 1) mod n_qubits
          control_wire = i mod n_qubits
        After processing all 40 pairs, a uniform nearest-neighbor entanglement layer with periodic boundary
        conditions is applied using CZ gates.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element normalized in [0.0, 1.0].
        """
        for rep in range(self.reps):
            # Determine the current layer (1-indexed)
            layer = rep + 1
            
            # Process 40 pairs with a fixed offset dynamic pairing
            for i in range(1, 41):
                # Compute 0-indexed feature indices based on the formula
                idx_first = ((2 * i - 1 + self.delta * (layer - 1)) % 80)
                idx_second = ((2 * i + self.delta * (layer - 1)) % 80)
                
                # Calculate rotation angles using a scaling factor of 2π
                angle_crz = 2 * np.pi * float(x[idx_first])
                angle_ry = 2 * np.pi * float(x[idx_second])
                
                # Map the current pair onto available qubits cyclically
                target_wire = (i - 1) % self.n_qubits
                control_wire = i % self.n_qubits
                
                # Apply the controlled-R_z rotation (control: control_wire, target: target_wire)
                qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                
                # Apply the R_y rotation on the target qubit
                qml.RY(phi=angle_ry, wires=[target_wire])
            
            # Apply a uniform nearest-neighbor entanglement layer with periodic boundary conditions
            for j in range(self.n_qubits):
                next_wire = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_wire])
