import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# additional imports can be added below


class BlockInterleavedRotationFeatureMap(BaseFeatureMap):
    """Block-Interleaved Rotation Feature Map.
    
    This feature map encodes an 80-dimensional PCA-reduced MNIST input into a 10-qubit circuit.
    The 80 features are divided into 10 sequential blocks of 8 features, where each block is used to
    parameterize a series of rotations on an individual qubit. For each qubit q, a sequence of 8 rotations
    is applied: odd-indexed features (1, 3, 5, 7) are encoded via RZ rotations, and even-indexed features (2, 4, 6, 8)
    are encoded via RY rotations, with the rotation angle given by θ = c_k * x, where c_k is a coefficient.
    After local rotations, a ring of CNOT gates is applied to entangle adjacent qubits. Optionally, additional
    layers (repetitions) of the rotation and entanglement blocks can be stacked.
    
    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
        reps (int): Number of times to repeat the rotation+entanglement layers. Default is 1.
        rotation_coeffs (np.ndarray): A length-8 array of coefficients for the rotations. Default is π for all rotations.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 1, rotation_coeffs: np.ndarray = None) -> None:
        """Initialize the Block-Interleaved Rotation Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, n_qubits * 8 must equal 80.
                Default is 10.
            reps (int, optional): Number of repetition layers to stack. Default is 1.
            rotation_coeffs (np.ndarray, optional): Array of 8 coefficients for the rotations. If None, defaults to π for each.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        
        # Set default rotation coefficients (length 8) if not provided
        if rotation_coeffs is None:
            self.rotation_coeffs: np.ndarray = np.pi * np.ones(8)
        else:
            if len(rotation_coeffs) != 8:
                raise ValueError("rotation_coeffs must be an array of length 8")
            self.rotation_coeffs = rotation_coeffs

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit encoding for the Block-Interleaved Rotation Feature Map.
        
        The 80-dimensional input is divided into n_qubits blocks of 8 features each. For each qubit, a series of 8 rotations
        is applied: odd indexed rotations use RZ and even indexed rotations use RY with rotation angles computed as
        θ = c_k * x_value. Then, a ring of CNOT gates is applied to entangle the qubits.
        
        Args:
            x (np.ndarray): Input data of shape (80, ) if n_qubits is 10, or generally (n_qubits * 8, ).
        """
        total_features = self.n_qubits * 8
        if x.shape[0] != total_features:
            raise ValueError(f"Input data must have {total_features} features, but got {x.shape[0]}")
        
        # Repeat the layer structure as specified by reps
        for rep in range(self.reps):
            # Local rotations for each qubit
            for q in range(self.n_qubits):
                # Each qubit q is assigned a block of 8 features
                for k in range(8):
                    feature_index = 8 * q + k
                    angle = self.rotation_coeffs[k] * x[feature_index]
                    # Use RZ rotation for odd-indexed features (1-indexed) and RY for even-indexed features
                    if (k + 1) % 2 == 1:
                        qml.RZ(phi=angle, wires=[q])
                    else:
                        qml.RY(phi=angle, wires=[q])
            
            # Entanglement layer: Apply a ring of CNOT gates connecting each qubit to its neighbor
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
