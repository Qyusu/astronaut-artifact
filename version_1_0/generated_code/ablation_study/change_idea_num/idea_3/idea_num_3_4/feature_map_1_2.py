import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MultiAxisLayeredFeatureMap(BaseFeatureMap):
    """Multi-Axis Layered Feature Map.

    This feature map divides the input vector into four layers, each responsible for 20 features.
    For each layer ℓ (ℓ = 0, …, 3) and for each qubit i (i = 0, …, n_qubits-1), two sequential rotations are applied:
      - An R_y rotation with angle θ^(ℓ)_(i,y) = 2π · x[20ℓ + 2i] (using 0-indexing),
      - Followed by an R_z rotation with angle θ^(ℓ)_(i,z) = 2π · x[20ℓ + 2i + 1].
    After the rotations in each layer, a fixed entangling operation is applied between neighboring qubits
    using a cyclic (ring) pattern of CNOT gates to disseminate the encoded information across the circuit.

    The overall circuit implements the following mapping:
        |Φ(x)⟩ = ∏_(ℓ=0)^3 [ U_ent^(ℓ) ( ⊗_(i=0)^(n_qubits-1) R_z(2π·x[20ℓ+2i+1]) R_y(2π·x[20ℓ+2i]) ) ] |0⟩^(⊗ n_qubits)

    Args:
        n_qubits (int): Number of qubits (default is 10). Note that the expected input feature length is 2 * n_qubits * 4 (80 when n_qubits=10).
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """Initialize the Multi-Axis Layered Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = 4  # The input is divided into 4 layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Multi-Axis Layered Feature Map.

        The input x is expected to be a 1D numpy array of length 2 * n_qubits * n_layers (e.g., 80 for n_qubits=10),
        with each value normalized to the range [0, 1].

        For each layer ℓ and for each qubit i:
            - Apply an R_y rotation with angle 2π · x[20ℓ + 2i]
            - Apply an R_z rotation with angle 2π · x[20ℓ + 2i + 1]
        Then, apply a cyclic entanglement using CNOT gates between each qubit and its neighbor.

        Args:
            x (np.ndarray): Input feature vector of shape (2 * n_qubits * 4,).
        """
        expected_length: int = self.n_layers * 2 * self.n_qubits
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got length {x.shape[0]}.")

        # Process each layer
        for layer in range(self.n_layers):
            # For each qubit, apply the two sequential rotations
            for i in range(self.n_qubits):
                # Calculate the base index for the current qubit in the current layer
                idx_base: int = layer * 2 * self.n_qubits + 2 * i
                # R_y rotation with angle (2π * feature value)
                angle_ry: float = 2 * np.pi * x[idx_base]
                qml.RY(phi=angle_ry, wires=[i])
                # R_z rotation with angle (2π * feature value)
                angle_rz: float = 2 * np.pi * x[idx_base + 1]
                qml.RZ(phi=angle_rz, wires=[i])

            # Apply a fixed entangling operation: cyclic (ring) entanglement using CNOT gates
            for i in range(self.n_qubits):
                target: int = (i + 1) % self.n_qubits  # Ensures the last qubit is entangled with the first
                qml.CNOT(wires=[i, target])
