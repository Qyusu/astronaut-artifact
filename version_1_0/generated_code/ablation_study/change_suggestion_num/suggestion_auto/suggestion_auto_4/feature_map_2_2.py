import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingAxisAndReorderedReuploadingFeatureMap(BaseFeatureMap):
    """Alternating Axis and Reordered Reuploading Feature Map.

    This feature map takes an 80-dimensional PCA-reduced input and encodes it into a 10-qubit circuit
    using 8 sequential layers. Each layer uses a cyclic permutation of the features to dynamically
    assign a different subset of 10 features (one per qubit) in each layer. In odd-numbered layers, 
    single-qubit RY rotations with an angle equal to π multiplied by the corresponding feature value
    are applied, while in even-numbered layers, RX rotations with an angle equal to 2π multiplied by the
    feature value are used.
    
    After the rotation operations in each layer, a star entanglement pattern is implemented where a
    designated central qubit (qubit 0) is entangled with all other qubits via controlled-Z (CZ) gates.
    These CZ gates can be conceptually applied in parallel to reduce circuit depth.

    The encoding for each layer l (l = 1,...,8) is given by:
        |Φ(x)⟩ = ∏_(l=1)^8 [ U_star^(l) ∏_(j=1)^(10) R_{α(l)}(θ_(l,j)) ] |0⟩^(⊗10),
    where for each qubit j (with j interpreted in one-indexed notation):
        θ_(l,j) = π * x[p_l(j)]    if l is odd
        θ_(l,j) = 2π * x[p_l(j)]   if l is even
    and p_l(j) is the cyclic permutation function defined as:
        p_l(j) = ((j + l - 1) mod 80) + 1
    When converting p_l(j) to zero-indexed notation, the feature index used is:
        index = (j + l - 1) mod 80
    The star entanglement unitary U_star^(l) applies CZ gates between qubit 0 and all other qubits.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Alternating Axis and Reordered Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. For this design, default is 10.
            n_layers (int): Number of layers in the feature map. Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Alternating Axis and Reordered Reuploading Feature Map.

        The input x is an 80-dimensional numpy array. For each layer l (from 1 to 8), each of the 10 qubits
        is assigned a feature value from x using a cyclic permutation:
            index = (j + l - 1) mod 80,   with j = 0,...,9
        In odd layers (l odd), an RY rotation with angle π * x[index] is applied on each qubit.
        In even layers (l even), an RX rotation with angle 2π * x[index] is applied on each qubit.
        Finally, a star entanglement layer is implemented by applying a CZ gate between the central
        qubit (qubit 0) and every other qubit. Note: In a hardware implementation, these CZ gates may be
        scheduled in parallel to reduce circuit depth.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        # Loop over each layer (using 1-indexing for the formula)
        for layer in range(1, self.n_layers + 1):
            # Apply single-qubit rotations with cyclically permuted features
            for qubit in range(self.n_qubits):
                # Calculate the feature index using the cyclic permutation function p_l(j)
                # Here, j is qubit index in one-indexed form: j+1, so feature index = ((j+1 + layer - 1) mod 80) - 1 in 0-indexing
                feature_index = ((qubit + layer - 1) % 80)
                feature_val = x[feature_index]

                # Apply rotations based on the layer parity
                if layer % 2 == 1:  # Odd layers: use RY with angle π * feature_val
                    qml.RY(phi=np.pi * feature_val, wires=[qubit])
                else:  # Even layers: use RX with angle 2π * feature_val
                    qml.RX(phi=2 * np.pi * feature_val, wires=[qubit])

            # Apply a star entanglement pattern: entangle central qubit (qubit 0) with all other qubits
            # In a hardware-aware implementation, these gates can be applied in parallel
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])
