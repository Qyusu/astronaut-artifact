import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class CyclicReuploadingHybridRingSkip3RzAugmentationFeatureMap(BaseFeatureMap):
    """Cyclic Re-uploading with Hybrid Ring-Skip3 and Rz Augmentation Feature Map.

    This feature map embeds an 80-dimensional normalized input into a 10-qubit circuit using a cyclic re-uploading scheme.
    Each of the 80 PCA-reduced features is encoded by applying an RY rotation (with angle π * feature value) immediately
    followed by an RZ rotation (with angle π * feature value augmented by a fixed phase offset for the layer).
    After the rotations in each cyclic layer, an entanglement block is applied which consists of two parts:
      1. Ring entanglement: Each qubit is entangled with its immediate neighbor (cyclically).
      2. Skip entanglement: Each qubit is entangled with the qubit three positions ahead (cyclically).
    To mitigate systematic biases, the order of the two entanglement operations alternates between layers:
      - Odd layers: ring entanglement is applied first, followed by skip entanglement.
      - Even layers: skip entanglement is applied first, followed by ring entanglement.

    The overall unitary is given by:
        U(x) = ∏ₗ₌₁ᴸ [ E_hybrid^(l) ⋅ ⨂₍ᵢ₌₁₎¹⁰ ∏₍ⱼ₌₀₎⁷ ( R_y(π * x_{i+10j}) followed by R_z(π * x_{i+10j} + φₗ) ) ],
    where φₗ is the fixed phase offset for layer l.

    Attributes:
        n_qubits (int): Number of qubits in the circuit (default is 10).
        layers (int): Number of cyclic re-uploading layers (default is 2).
        phase_offsets (List[float]): List of fixed phase offsets for each layer. If not provided, a default cyclic pattern
                                     [π/4, π/3, π/4, π/3, ...] is used.

    Note:
        The input x must be a one-dimensional numpy array with shape (80,), with each value in [0.0, 1.0].
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2, phase_offsets: Optional[List[float]] = None) -> None:
        """Initialize the Cyclic Re-uploading with Hybrid Ring-Skip3 and Rz Augmentation Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits in the quantum circuit. Defaults to 10.
            layers (int, optional): Number of cyclic re-uploading layers. Defaults to 2.
            phase_offsets (Optional[List[float]], optional): List of fixed phase offsets for each layer. If None,
                                                               a default alternating pattern is used. Defaults to None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers

        # If phase offsets are not provided, use a default alternating pattern, e.g., [π/4, π/3, π/4, π/3, ...]
        if phase_offsets is None:
            self.phase_offsets = [np.pi/4 if i % 2 == 0 else np.pi/3 for i in range(layers)]
        else:
            if len(phase_offsets) != layers:
                raise ValueError("Length of phase_offsets must match the number of layers.")
            self.phase_offsets = phase_offsets

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map using cyclic re-uploading with hybrid entanglement and Rz augmentation.

        For each of the L layers, the circuit performs the following steps:
          1. For each qubit (from 0 to n_qubits-1), apply 8 pairs of rotations using a cyclic assignment of the 80 features:
             - An RY rotation with angle = π * feature value.
             - An RZ rotation with angle = π * feature value + φ, where φ is the fixed phase offset for the layer.
          2. Apply an entanglement block E_hybrid^(l) that entangles qubits using:
             - Ring entanglement: Each qubit is entangled with its immediate neighbor.
             - Skip entanglement: Each qubit is entangled with the qubit three positions ahead.
             The order of these two entanglement operations alternates between layers to mitigate systematic biases.

        Args:
            x (np.ndarray): 1D numpy array of shape (80,) with values in the range [0.0, 1.0].
        """
        n_features: int = x.shape[0]
        rotations_per_qubit: int = int(n_features / self.n_qubits)  # For 80 features and 10 qubits, this equals 8

        # Iterate over each re-uploading layer
        for layer in range(self.layers):
            phase_offset: float = self.phase_offsets[layer]
            
            # Apply cyclic re-uploading rotations for each qubit
            for qubit in range(self.n_qubits):
                for j in range(rotations_per_qubit):
                    feature_index: int = qubit + self.n_qubits * j
                    # Calculate rotation angles for the current feature
                    angle_y: float = np.pi * x[feature_index]
                    angle_z: float = np.pi * x[feature_index] + phase_offset
                    
                    # Apply RY rotation followed by RZ rotation
                    qml.RY(phi=angle_y, wires=[qubit])
                    qml.RZ(phi=angle_z, wires=[qubit])
            
            # Determine the order of entanglement operations based on layer parity
            # Treating the first layer as odd (layer index 0 corresponds to layer 1)
            if (layer + 1) % 2 == 1:
                # Odd layer: apply ring entanglement first, then skip entanglement
                # Ring entanglement: connect each qubit with its immediate neighbor in a cyclic manner
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
                
                # Skip entanglement: connect each qubit with the qubit three positions ahead
                for qubit in range(self.n_qubits):
                    skip_target: int = (qubit + 3) % self.n_qubits
                    qml.CNOT(wires=[qubit, skip_target])
            else:
                # Even layer: apply skip entanglement first, then ring entanglement
                for qubit in range(self.n_qubits):
                    skip_target: int = (qubit + 3) % self.n_qubits
                    qml.CNOT(wires=[qubit, skip_target])
                
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
