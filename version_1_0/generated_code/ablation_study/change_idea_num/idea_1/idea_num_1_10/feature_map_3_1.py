import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class AdaptiveTripleInterleavedEntangledRotations(BaseFeatureMap):
    """
    Adaptive Triple-Interleaved Entangled Rotations feature map.

    This feature map encodes an 80-dimensional PCA-reduced MNIST sample into a quantum state. The input
    features, assumed to be sorted in descending order by PCA eigenvalues, are evenly distributed among the
    available qubits such that each qubit receives 8 features. These 8 features are partitioned into three blocks
    with sizes 3, 3, and 2 respectively. 

    In the first rotation block, the top three features on each qubit are embedded using a sequence that
    depends on qubit parity: even-indexed qubits use RY, RZ, RY while odd-indexed qubits use RZ, RY, RZ.
    The rotation angles are computed as α₁ * π * feature, where α₁ is a scaling factor. 

    An entanglement layer (fully-connected via CZ gates) follows this block to propagate global correlations.
    
    In the second rotation block, the next three features are encoded using a parity-dependent sequence:
    even qubits use RZ, RX, RZ and odd qubits use RX, RZ, RX. These rotations are scaled by α₂ * π.
    Another fully-connected entanglement layer is applied afterward.
    
    Finally, the third rotation block encodes the remaining two features. Even qubits use RX then RY, while odd
    qubits use RY then RX, with rotations scaled by α₃ * π.
    
    The overall circuit is given by:
        |Φ(x)⟩ = U_rot^(3) · U_FC^(2) · U_rot^(2) · U_FC^(1) · U_rot^(1) |0⟩^(⊗n)
    
    Attributes:
        n_qubits (int): Number of qubits (default 10).
        alpha1 (float): Scaling factor for the first rotation block (default 1.0).
        alpha2 (float): Scaling factor for the second rotation block (default 1.0).
        alpha3 (float): Scaling factor for the third rotation block (default 1.0).
    """

    def __init__(self, n_qubits: int = 10, alpha1: float = 1.0, alpha2: float = 1.0, alpha3: float = 1.0) -> None:
        """
        Initialize the Adaptive Triple-Interleaved Entangled Rotations feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            alpha1 (float, optional): Scaling factor for the first rotation block. Default is 1.0.
            alpha2 (float, optional): Scaling factor for the second rotation block. Default is 1.0.
            alpha3 (float, optional): Scaling factor for the third rotation block. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2
        self.alpha3: float = alpha3

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit representing the feature map.

        The 80-dimensional input vector is divided evenly among the qubits (8 features per qubit).
        For each qubit q, features are split into three blocks:
            Block 1 (features 1-3):
                Even qubits: RY, RZ, RY
                Odd qubits:  RZ, RY, RZ
                (Angles scaled by alpha1 * π)

            Block 2 (features 4-6):
                Even qubits: RZ, RX, RZ
                Odd qubits:  RX, RZ, RX
                (Angles scaled by alpha2 * π)

            Block 3 (features 7-8):
                Even qubits: RX, RY
                Odd qubits:  RY, RX
                (Angles scaled by alpha3 * π)

        Between the rotation blocks, fully-connected entanglement layers are applied using CZ gates between
        every pair of qubits.

        Args:
            x (np.ndarray): 1D input data array of shape (n_qubits * 8,), expected to be 80-dimensional.
        """
        total_features = len(x)
        expected_features = self.n_qubits * 8
        if total_features != expected_features:
            raise ValueError(f"Input feature vector length {total_features} does not match the expected length {expected_features} (n_qubits * 8).")

        # For each qubit, allocate its 8 features
        features_per_qubit = 8  # fixed based on problem definition
        
        # Block 1 rotations
        for qubit in range(self.n_qubits):
            base_idx = qubit * features_per_qubit
            # Extract features for block 1: indices base_idx, base_idx+1, base_idx+2
            f1 = x[base_idx]
            f2 = x[base_idx + 1]
            f3 = x[base_idx + 2]
            
            if qubit % 2 == 0:  # even qubit index
                qml.RY(phi=self.alpha1 * np.pi * f1, wires=[qubit])
                qml.RZ(phi=self.alpha1 * np.pi * f2, wires=[qubit])
                qml.RY(phi=self.alpha1 * np.pi * f3, wires=[qubit])
            else:  # odd qubit index
                qml.RZ(phi=self.alpha1 * np.pi * f1, wires=[qubit])
                qml.RY(phi=self.alpha1 * np.pi * f2, wires=[qubit])
                qml.RZ(phi=self.alpha1 * np.pi * f3, wires=[qubit])

        # First fully-connected entanglement layer (U_FC^(1))
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
                
        # Block 2 rotations
        for qubit in range(self.n_qubits):
            base_idx = qubit * features_per_qubit
            # Extract features for block 2: indices base_idx+3, base_idx+4, base_idx+5
            f4 = x[base_idx + 3]
            f5 = x[base_idx + 4]
            f6 = x[base_idx + 5]
            
            if qubit % 2 == 0:  # even qubit index
                qml.RZ(phi=self.alpha2 * np.pi * f4, wires=[qubit])
                qml.RX(phi=self.alpha2 * np.pi * f5, wires=[qubit])
                qml.RZ(phi=self.alpha2 * np.pi * f6, wires=[qubit])
            else:  # odd qubit index
                qml.RX(phi=self.alpha2 * np.pi * f4, wires=[qubit])
                qml.RZ(phi=self.alpha2 * np.pi * f5, wires=[qubit])
                qml.RX(phi=self.alpha2 * np.pi * f6, wires=[qubit])

        # Second fully-connected entanglement layer (U_FC^(2))
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
                
        # Block 3 rotations
        for qubit in range(self.n_qubits):
            base_idx = qubit * features_per_qubit
            # Extract features for block 3: indices base_idx+6, base_idx+7
            f7 = x[base_idx + 6]
            f8 = x[base_idx + 7]
            
            if qubit % 2 == 0:  # even qubit index
                qml.RX(phi=self.alpha3 * np.pi * f7, wires=[qubit])
                qml.RY(phi=self.alpha3 * np.pi * f8, wires=[qubit])
            else:  # odd qubit index
                qml.RY(phi=self.alpha3 * np.pi * f7, wires=[qubit])
                qml.RX(phi=self.alpha3 * np.pi * f8, wires=[qubit])

        # Note: Additional hardware-aware calibration and error mitigation routines
        # can be integrated here if noise profiles are available.
