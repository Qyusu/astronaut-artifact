import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class UniformDenseProjectionWithConsistentCyclicRotationFeatureMap(BaseFeatureMap):
    """
    Uniform Dense Projection with Consistent Cyclic Rotation Feature Map.

    This feature map partitions an 80-dimensional normalized input into 10 segments of 8 features each, with each segment
    assigned to a dedicated qubit. A single fixed dense mapping matrix W (of size 8×8) is applied to each segment to
    uniformly scale and mix the features. The transformed vector y = W · x (for the respective 8-feature block) is then
    used to determine the rotation angles via a fixed rotation sequence:
      RZ(π·y₁), RX(π·y₂), RZ(π·y₃), RY(π·y₄), RZ(π·y₅), RX(π·y₆), RY(π·y₇), RZ(π·y₈).
    Following these rotations, an all-to-all controlled-phase (CP) entanglement layer uniformly couples all qubits to capture
    global correlations. Additionally, a cyclic permutation σ(l) of the feature segments is applied in each layer so that
    every qubit eventually processes a balanced mixture of the original features.
    """
    
    def __init__(self,
                 n_qubits: int = 10,
                 reps: int = 3,
                 cp_angle: float = np.pi/2,
                 W: Optional[np.ndarray] = None,
                 normalize: bool = False) -> None:
        """
        Initialize the Uniform Dense Projection with Consistent Cyclic Rotation feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 3.
            cp_angle (float, optional): Phase angle for the all-to-all controlled-phase entanglement layer. Defaults to π/2.
            W (np.ndarray, optional): Fixed 8×8 dense mapping matrix. If None, a default orthogonal matrix is generated.
            normalize (bool, optional): If True, input features are normalized from [0, 1] to [-1, 1].
                                        Defaults to False (assuming inputs are already normalized).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.cp_angle = cp_angle
        self.normalize = normalize
        
        # Initialize the dense mapping matrix W
        if W is None:
            rng = np.random.RandomState(0)
            Q, _ = np.linalg.qr(rng.randn(8, 8))
            self.W = Q
        else:
            self.W = np.array(W, dtype=float)
            if self.W.shape != (8, 8):
                raise ValueError(f"Projection matrix W must be of shape (8,8), got {self.W.shape}.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Uniform Dense Projection with Consistent Cyclic Rotation feature map.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must have {expected_features} features, but got {x.shape[0]}")
        
        # Optionally normalize input features from [0, 1] to [-1, 1]
        if self.normalize:
            x_proc = 2 * x - 1
        else:
            x_proc = x
        
        # Fixed rotation sequence
        rotation_sequence = ["RZ", "RX", "RZ", "RY", "RZ", "RX", "RY", "RZ"]
        
        # Loop over each encoding layer
        for l in range(self.reps):
            # For each qubit, determine the feature segment via cyclic permutation
            for j in range(self.n_qubits):
                # Cyclic permutation: assign segment index as (j + l) mod n_qubits
                segment_index = (j + l) % self.n_qubits
                start_idx = segment_index * 8
                end_idx = start_idx + 8
                feature_block = x_proc[start_idx:end_idx]  
                
                # Apply dense projection: y = W * feature_block
                y = np.dot(self.W, feature_block)
                
                # Apply the fixed rotation sequence to qubit j
                for m, gate in enumerate(rotation_sequence):
                    angle = np.pi * y[m]
                    if gate == "RZ":
                        qml.RZ(phi=angle, wires=j)
                    elif gate == "RX":
                        qml.RX(phi=angle, wires=j)
                    elif gate == "RY":
                        qml.RY(phi=angle, wires=j)
                    else:
                        raise ValueError(f"Unsupported gate {gate} encountered in rotation sequence.")
            
            # Apply an all-to-all controlled-phase entanglement layer
            for i in range(self.n_qubits):
                for k in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_angle, wires=[i, k])
