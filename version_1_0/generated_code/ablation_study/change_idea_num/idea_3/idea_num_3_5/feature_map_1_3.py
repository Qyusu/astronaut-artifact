import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlochSphereLinearEmbeddingControlledZZInteractions(BaseFeatureMap):
    """
    Bloch Sphere Linear Embedding with Controlled ZZ Interactions feature map.

    In this design, each qubit encodes a pair of input features by applying an R_x rotation followed by an R_z rotation,
    where the rotation angles are given by 2π times the corresponding normalized feature value.
    After the individual qubit rotations, controlled ZZ interactions are introduced using controlled phase shift gates
    to establish entanglement between qubits. This sequence is repeated for L layers, where L = 80 / (2 * n_qubits).
    
    The overall circuit is given by:
      |Φ(x)⟩ = ∏ₗ [ U_ZZ^(l) ⨂₍q₌₁₎ⁿ { R_x(2π x_{2q-1+(l-1)2n}) R_z(2π x_{2q+(l-1)2n}) } ] |0⟩,
    with U_ZZ^(l) representing the controlled ZZ interactions applied in layer l.
    """

    def __init__(self, n_qubits: int = 10, reps: int = None, zz_angle: float = np.pi/4) -> None:
        """
        Initialize the Bloch Sphere Linear Embedding with Controlled ZZ Interactions feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            reps (int, optional): Number of layers. Each layer encodes 2 * n_qubits features. 
                                  If None, it is computed as the ceiling of 80 / (2 * n_qubits).
            zz_angle (float): Fixed angle for the controlled ZZ (controlled phase shift) interactions. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Determine the number of layers based on encoding 2 features per qubit per layer
        if reps is None:
            reps = int(np.ceil(80 / (2 * n_qubits)))
        self.reps: int = reps
        
        # Fixed angle for controlled ZZ interactions
        self.zz_angle: float = zz_angle

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Bloch Sphere Linear Embedding with Controlled ZZ Interactions feature map.

        The 80-dimensional input vector x is partitioned into layers, each containing 2 * n_qubits features.
        In every layer, each qubit q is encoded with two rotations:
          - An R_x rotation with angle 2π * x[index_rx]
          - An R_z rotation with angle 2π * x[index_rz]
        where index_rx = layer * (2 * n_qubits) + 2 * q and index_rz = index_rx + 1.
        After these rotations, controlled ZZ interactions are applied using controlled phase shift gates between every pair of qubits.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features: int = x.shape[0]
        
        # Process each layer
        for layer in range(self.reps):
            # Encode each qubit with two rotations per layer
            for qubit in range(self.n_qubits):
                # Calculate feature indices for this qubit and layer
                index_rx: int = layer * (2 * self.n_qubits) + 2 * qubit
                index_rz: int = index_rx + 1
                
                angle_rx: float = 2 * np.pi * x[index_rx] if index_rx < total_features else 0.0
                angle_rz: float = 2 * np.pi * x[index_rz] if index_rz < total_features else 0.0
                
                # Apply rotations for Bloch sphere embedding
                qml.RX(phi=angle_rx, wires=[qubit])
                qml.RZ(phi=angle_rz, wires=[qubit])
            
            # Apply controlled ZZ interactions across all qubit pairs
            for control in range(self.n_qubits):
                for target in range(control + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.zz_angle, wires=[control, target])
