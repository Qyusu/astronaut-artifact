import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ReuploadingControlledRotationFeatureMap(BaseFeatureMap):
    """Re-uploading Controlled Rotation Feature Map.
    
    This feature map takes an 80-dimensional normalized input vector and segments it into 40 pairs.
    For every pair, the first feature is used to set the rotation angle of a controlled-R_z (CRZ) gate,
    and the second feature defines the rotation angle of an R_y gate on the target qubit. A fixed scaling
    factor (default is 2π) modulates these angles. The encoding process is re-uploaded across several
    layers, and after each re-uploading stage, an entangling operation is applied in a ring topology
    (using CZ gates) to correlate the qubits.
    
    The circuit is constructed as:
    
    |Φ(x)⟩ = ∏ₗ [ U_ent ⨂₍ᵢ₌₁₎⁴⁰ ( CR_z(α · x[2*i]) · R_y(α · x[2*i+1]) ) ] |0⟩^⊗N,
    
    where α is a fixed scaling factor (default: 2π) and N is the number of qubits (default: 10).
    
    Hyperparameters:
        n_qubits (int): Number of qubits available in the simulator. Default is 10.
        reps (int): Number of re-uploading layers (each consisting of controlled rotations and entanglement). Default is 2.
        scaling (float): Fixed scaling factor for the rotation angles. Default is 2π.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, scaling: float = 2 * np.pi) -> None:
        """Initialize the Reuploading Controlled Rotation Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            reps (int, optional): Number of re-uploading layers. Default is 2.
            scaling (float, optional): Scaling factor for rotation angles. Default is 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.scaling: float = scaling
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Re-uploading Controlled Rotation Feature Map.
        
        The input vector (of shape (80,)) is divided into 40 pairs. For each pair, a controlled-R_z gate
        and an R_y gate are applied with rotation angles given by scaling * x[2*i] and scaling * x[2*i+1],
        respectively. The pair is assigned to a pair of qubits determined in a cyclic manner based on the
        available number of qubits. After processing all 40 pairs in a layer, a global entangling operation
        (ring of CZ gates) is applied.
        
        Args:
            x (np.ndarray): Input data with shape (80,), with each element normalized in [0.0, 1.0].
        """
        # Repeat the re-uploading layers
        for rep in range(self.reps):
            # Process 40 pairs from the 80-dimensional input
            for i in range(40):
                # Assign target and control qubits in a cyclic manner
                target_wire: int = i % self.n_qubits
                control_wire: int = (i + 1) % self.n_qubits  
                
                # Determine rotation angles with scaling factor
                angle_crz: float = self.scaling * float(x[2 * i])
                angle_ry: float = self.scaling * float(x[2 * i + 1])

                # Apply controlled-R_z rotation
                qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                # Apply R_y rotation on the target qubit
                qml.RY(phi=angle_ry, wires=[target_wire])
            
            # Global entanglement: apply CZ gates in a ring configuration
            for j in range(self.n_qubits):
                next_wire: int = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_wire])
