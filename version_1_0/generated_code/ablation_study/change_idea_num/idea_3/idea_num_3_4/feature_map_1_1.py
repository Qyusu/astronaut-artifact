import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class LayeredCyclicRotationMap(BaseFeatureMap):
    """Layered Cyclic Rotation Map feature map.

    This feature map segments the 80-dimensional input (PCA-reduced features) into 8 layers, each of which is encoded on a 10-qubit circuit.
    For each layer L (L = 0,...,7) and qubit i (i = 0,...,9), an RZ rotation is applied with angle:
        θ(L, i) = 2π * x[10*L + i]
    followed by cyclic entanglement on the 10 qubits using a ring of CNOT gates (with qubit 9 wrapping around to qubit 0).
    Optionally, after every two layers, a global mixing operator is applied to promote long-range correlations. The mixing operator
    can be either a Quantum Fourier Transform (QFT) or a layer of Hadamard gates. When disabled, the mixing operator acts as the identity.

    Args:
        n_qubits (int): Number of qubits in the circuit (default is 10).
        use_global_mixing (bool): Whether to use the global mixing operator after every two layers (default True).
        mixing_operator (str): The type of mixing operator to use. Options are 'qft' or 'hadamard' (default is 'qft').
    """

    def __init__(self, n_qubits: int = 10, use_global_mixing: bool = True, mixing_operator: str = "qft") -> None:
        """Initialize the Layered Cyclic Rotation Map feature map.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            use_global_mixing (bool): Flag to apply a global mixing operator after every two layers (default: True).
            mixing_operator (str): Type of global mixing operator to use ('qft' or 'hadamard', default: 'qft').
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.use_global_mixing: bool = use_global_mixing
        self.mixing_operator: str = mixing_operator.lower()  # normalize to lowercase for comparison

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit corresponding to the Layered Cyclic Rotation Map feature map.

        The input x should be an 80-dimensional NumPy array, where each value is normalized to the range [0, 1].
        The array is segmented into 8 layers (each using n_qubits features).

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Expected input length based on 8 layers of n_qubits features each
        expected_length: int = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got length {x.shape[0]}.")

        # Determine the number of layers (should be 8 with an 80-feature input)
        n_layers: int = int(x.shape[0] / self.n_qubits)

        # Loop over each layer
        for L in range(n_layers):
            # Apply RZ rotations for each qubit in the current layer
            for i in range(self.n_qubits):
                # Compute rotation angle: 2π * normalized feature value
                angle: float = 2 * np.pi * x[L * self.n_qubits + i]
                qml.RZ(phi=angle, wires=[i])

            # Apply cyclic entanglement using a ring of CNOT gates
            for i in range(self.n_qubits):
                target: int = (i + 1) % self.n_qubits  # wrap-around for the last qubit
                qml.CNOT(wires=[i, target])

            # After every two layers, optionally apply a global mixing operator to increase long-range correlations
            if self.use_global_mixing and (L % 2 == 1):
                if self.mixing_operator == "qft":
                    qml.QFT(wires=list(range(self.n_qubits)))
                elif self.mixing_operator == "hadamard":
                    # Apply a layer of Hadamard gates on all qubits
                    for wire in range(self.n_qubits):
                        qml.Hadamard(wires=[wire])
                else:
                    # If an unrecognized mixing operator is provided, do nothing (identity operation)
                    pass
