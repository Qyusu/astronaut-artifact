import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualOverlapDualLayerEntanglementMap(BaseFeatureMap):
    """Dual-Overlap and Dual-Layer Entanglement Map feature map.
    
    This feature map encodes an 80-dimensional input vector (from PCA-reduced MNIST data) onto a quantum circuit with a fixed number of qubits.
    The design assigns each qubit a unique block of features and a shared block (overlapping with its neighbor), such that each qubit processes 16 features in total.
    For each of these 16 features, an RZ rotation by (pi/2 * feature) and an RY rotation by (pi * feature) are applied sequentially.
    Following the local encoding, a ring entanglement layer is applied using Controlled-Z gates between adjacent qubits, and a secondary
    entanglement layer is applied using controlled-phase shift gates between qubits two positions apart. 
    
    Note: The overlapping assignment is implemented in a cyclic manner (i.e. the last qubit shares features with the first qubit).
    
    The circuit is designed to be independent of the number of qubits, though it will be executed on a 10-qubit simulator.
    
    Hyperparameters:
        r_y (float): Multiplier for Ry rotations (default pi).
        r_z (float): Multiplier for Rz rotations (default pi/2).
        secondary_phase (float): Phase angle for the secondary entanglement layer (default pi/4).
    """

    def __init__(self, n_qubits: int, r_y: float = np.pi, r_z: float = np.pi/2, secondary_phase: float = np.pi/4) -> None:
        """Initialize the DualOverlapDualLayerEntanglementMap feature map.

        Args:
            n_qubits (int): Number of qubits.
            r_y (float, optional): Multiplier for Ry rotations. Defaults to np.pi.
            r_z (float, optional): Multiplier for Rz rotations. Defaults to np.pi/2.
            secondary_phase (float, optional): Phase angle for secondary entanglement. Defaults to np.pi/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.r_y: float = r_y
        self.r_z: float = r_z
        self.secondary_phase: float = secondary_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Overlap and Dual-Layer Entanglement Map.
        
        The 80-dimensional input vector is divided into unique and shared feature blocks. Each qubit is assigned a unique block of features
        and additionally receives the unique block of its neighbor (with cyclic wrap-around) as shared features, leading to 16 features per qubit.
        For each feature, an RZ rotation (angle = (pi/2)*feature) is applied followed by an RY rotation (angle = pi*feature).
        After all local rotations, a ring entanglement layer (using Controlled-Z gates between adjacent qubits) and a secondary entanglement
        layer (using ControlledPhaseShift gates between qubits two positions apart) are applied.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Determine the size of the unique block for each qubit
        unique_block_size: int = len(x) // self.n_qubits  # For 80 features and 10 qubits, this is 8

        # Local encoding: process each qubit's assigned features
        for j in range(self.n_qubits):
            # Unique features for qubit j
            start_idx: int = j * unique_block_size
            end_idx: int = (j + 1) * unique_block_size
            unique_features: np.ndarray = x[start_idx:end_idx]

            # Shared features: the unique block of the next qubit (with cyclic wrap-around)
            next_start: int = ((j + 1) % self.n_qubits) * unique_block_size
            next_end: int = (((j + 1) % self.n_qubits) + 1) * unique_block_size
            shared_features: np.ndarray = x[next_start:next_end]

            # Combine the unique and shared features to form 16 features for qubit j
            qubit_features: np.ndarray = np.concatenate((unique_features, shared_features))

            # Apply sequential rotations for each feature on qubit j
            for feature in qubit_features:
                # Rz rotation with angle (pi/2 * feature value)
                qml.RZ(phi=self.r_z * feature, wires=[j])
                # Ry rotation with angle (pi * feature value)
                qml.RY(phi=self.r_y * feature, wires=[j])

        # First entanglement layer: Ring entanglement with Controlled-Z gates between adjacent qubits
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 1) % self.n_qubits])

        # Second entanglement layer: Controlled-phase gates connecting qubits two positions apart
        for j in range(self.n_qubits):
            qml.ControlledPhaseShift(phi=self.secondary_phase, wires=[j, (j + 2) % self.n_qubits])
