import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if necessary


class AlternatingLayeredDataReuploadingFeatureMapV2(BaseFeatureMap):
    """Alternating Layered Data Reuploading Feature Map v2.

    This feature map segments an 80-dimensional input into multiple layers,
    and for each layer applies an alternating sequence of rotations followed by
    a ladder-style entanglement (chain of CNOTs) among adjacent qubits.

    In odd-numbered layers (using 1-indexing), the rotations are applied in the order:
    RX -> RY -> RZ. In even-numbered layers, the order is reversed to:
    RY -> RZ -> RX. Each rotation gate is parameterized by an angle equal to 2π
    times the corresponding feature component. The entangling layer connects adjacent
    qubits in a chain via CNOT gates.

    The overall unitary is constructed by stacking these operations across layers.
    
    Note: The implementation is designed for an input vector whose length is equal to
    n_qubits * reps. For the MNIST-based feature map, it is expected that n_qubits=10 and
    reps=8, resulting in an 80-dimensional input.
    
    Kernel computed by K(x,x') = |⟨0|U†(x')U(x)|0⟩|² can be obtained using this mapping.
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        """Initialize the Alternating Layered Data Reuploading Feature Map v2.

        Args:
            n_qubits (int): Number of qubits. For an 80-dim input, typically 10 qubits are used.
            reps (int, optional): Number of layers. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum feature map circuit.

        The input vector x is segmented into layers, where each layer uses a distinct
        group of features. In each layer, every qubit is rotated with angles determined
        by the corresponding feature value (scaled by 2π). The order of rotations alternates
        based on the layer index. A ladder entanglement pattern (chain of CNOTs) is applied
        after the rotations in each layer.

        Args:
            x (np.ndarray): Input data with shape (n_qubits * reps,). For a 10-qubit system
                            with 8 layers, the expected shape is (80,).
        """
        # Ensure the input dimension matches the expected size
        expected_length = self.n_qubits * self.reps
        if len(x) != expected_length:
            raise ValueError(f"Input x must be of length {expected_length}, but got {len(x)}")

        # Loop over each layer
        for layer in range(self.reps):
            # Define the starting index for this layer's features
            start_idx = layer * self.n_qubits
            
            # Apply data reuploading rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                # Scale the feature by 2π
                angle = 2 * np.pi * x[start_idx + qubit]
                
                # Determine the rotation order based on the layer index (1-indexed odd/even)
                if (layer % 2) == 0:
                    # For odd-numbered layers (layer+1 is odd): RX -> RY -> RZ
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    # For even-numbered layers (layer+1 is even): RY -> RZ -> RX
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])
            
            # Apply a ladder entanglement pattern (chain of CNOTs) between adjacent qubits
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
