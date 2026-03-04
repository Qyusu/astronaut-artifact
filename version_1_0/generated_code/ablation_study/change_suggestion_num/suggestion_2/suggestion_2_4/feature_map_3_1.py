import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Simplified Global Reuploading Feature Map with Chain Entanglement.

    This feature map encodes an 80-dimensional input (after PCA reduction) into a quantum state using a 10-qubit
    register. The 80 features are partitioned into eight sequential layers (each with 10 features) for reuploading:
      - In each layer, every qubit is subjected to an RY rotation with angle = π * (feature value), encoding the data.
      - Following the rotations, a chain entanglement block is applied using CNOT gates to connect qubits 0→1, 1→2, …, 8→9.
      - Optionally, a cyclic entanglement CNOT between qubit 9 and qubit 0 is applied to mitigate boundary effects.

    The overall circuit registers the data repeatedly across 8 layers:
      |Φ(x)⟩ = ∏[Layer_j] |0⟩^(⊗10),
    where each layer j implements the mapping:
      (∏_{i=0}^{8} CNOT(i, i+1) [optionally CNOT(9, 0)] · ∏_{k=0}^{9} RY(π·x_{10*j+k}))
    """
    
    def __init__(self, n_qubits: int, ry_scale: float = np.pi, cyclic: bool = True) -> None:
        """Initialize the Simplified Global Reuploading Feature Map with Chain Entanglement.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            ry_scale (float, optional): Scaling factor for RY rotations. Default is π.
            cyclic (bool, optional): Whether to add a cyclic entanglement (CNOT between last and first qubit) in each layer.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.ry_scale: float = ry_scale
        self.cyclic: bool = cyclic
        
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Simplified Global Reuploading Feature Map with Chain Entanglement.
        
        The 80-dimensional input vector is partitioned into layers, with each layer encoding n_qubits (10) features.
        In each layer, the encoding is done by applying an RY rotation on each qubit with an angle of π multiplied by
        the corresponding feature value. This is followed by a chain entanglement block using CNOT gates, and optionally
        a cyclic CNOT to enhance global connectivity.
        
        Args:
            x (np.ndarray): Input data array. Its length must be a multiple of n_qubits (e.g., 80 features for 10 qubits).
        """
        total_features = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input feature vector length ({total_features}) must be a multiple of the number of qubits ({self.n_qubits}).")
        
        # Determine the number of layers based on the input size
        n_layers = total_features // self.n_qubits
        
        # Loop over each layer for global reuploading
        for layer in range(n_layers):
            offset = layer * self.n_qubits
            
            # Encoding stage: Apply RY rotation on each qubit using the corresponding feature
            for qubit in range(self.n_qubits):
                feature_value = x[offset + qubit]
                qml.RY(phi=self.ry_scale * feature_value, wires=[qubit])
            
            # Chain Entanglement Block: Apply CNOT gates sequentially among qubits
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
            
            # Optionally add cyclic entanglement between the last and first qubit
            if self.cyclic:
                qml.CNOT(wires=[self.n_qubits - 1, 0])
