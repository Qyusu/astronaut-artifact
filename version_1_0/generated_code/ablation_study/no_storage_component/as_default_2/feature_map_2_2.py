import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FullyConnectedDualAxisEncodingWithGlobalCZEntanglement(BaseFeatureMap):
    """Fully-Connected Dual-Axis Encoding with Global CZ Entanglement.
    
    This feature map divides an 80-dimensional input (normalized to [0, 1]) evenly among 10 qubits, assigning 8 features
to each qubit. For every qubit, a dual-axis rotation scheme is applied: an R_y rotation is first executed with an
angle of 2π multiplied by the corresponding feature value, followed by an R_z rotation using the same scaling. 
This sequential application modulates both the amplitude and phase components of the quantum state in a fixed, linear manner.

    After encoding all qubits, a fully-connected entanglement layer is applied using controlled-Z (CZ) gates that connect
every pair of qubits, capturing global correlations among all features. This entire process can be repeated for multiple
layers (specified by 'reps') to deepen the state representation.

    The overall circuit is mathematically described as:

      Φ(x) = ∏ₗ₌₁ᴸ [ U_CZ^(global) · ⨂ⱼ₌₁¹⁰ ∏ᵣ₌₁⁸ ( R_y(2π·x₍₈(j-1)+r₎) R_z(2π·x₍₈(j-1)+r₎) ) ] |0⟩,

    where U_CZ^(global) = ∏₁₍ᵢ < j₎¹⁰ CZ(i, j).
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, input_dim: int = 80) -> None:
        """Initialize the Fully-Connected Dual-Axis Encoding with Global CZ Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits to be used. Default is 10.
            reps (int, optional): Number of encoding layers to apply. Default is 2.
            input_dim (int, optional): Dimensionality of the input data. Default is 80.
                                         It is assumed that input_dim is divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.input_dim: int = input_dim

        if self.input_dim % self.n_qubits != 0:
            raise ValueError("input_dim must be divisible by n_qubits.")
        self.group_size: int = self.input_dim // self.n_qubits

    def _apply_global_entanglement(self) -> None:
        """Apply a fully-connected global CZ entanglement layer.
        
        This layer applies a controlled-Z (CZ) gate between every unique pair of qubits to capture global correlations.
        """
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Fully-Connected Dual-Axis Encoding with Global CZ Entanglement feature map.
        
        The 80-dimensional input is divided equally among the qubits (each qubit encodes 8 features). For every qubit, 
        and for each feature in its corresponding group, an R_y rotation is applied with an angle of 2π·x followed by
        an R_z rotation with the same angle. After the local rotations, a fully-connected entanglement layer using CZ gates
        is applied, linking every pair of qubits.
        
        Args:
            x (np.ndarray): Input data as a 1D numpy array of shape (input_dim,). Values are expected to be in [0, 1].
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: Expected {self.input_dim}, got {x.shape[0]}.")

        # Repeat the encoding and entanglement layers for the specified number of repetitions
        for _ in range(self.reps):
            # Apply dual-axis rotations on each qubit
            for qubit in range(self.n_qubits):
                for r in range(self.group_size):
                    index = qubit * self.group_size + r
                    angle: float = 2 * np.pi * x[index]
                    # First apply R_y rotation, then R_z rotation for dual-axis encoding
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
            
            # Apply the fully-connected global entanglement layer using CZ gates
            self._apply_global_entanglement()
