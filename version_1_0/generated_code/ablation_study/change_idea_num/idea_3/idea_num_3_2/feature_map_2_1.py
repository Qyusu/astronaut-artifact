import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MultiScaleLayeredRotationMapWithAlternatingEntanglement(BaseFeatureMap):
    """Multi-Scale Layered Rotation Map with Alternating Entanglement feature map.

    This feature map assumes that the 80-dimensional input vector is pre-sorted by PCA variance so that the
    most significant features are grouped together. The sorted vector is partitioned into 8 groups (layers) of 10 features each.
    In each layer l, every qubit undergoes an RZ gate followed by an RX gate, with rotation angles given by
    θ = α_l * π * x, where α_l is a layer-dependent scaling factor. After the local rotations, an entanglement step
    is applied. In odd-numbered layers (1, 3, 5, 7), a ring entanglement is implemented using CNOT gates connecting
    each qubit in a cyclic manner. In even-numbered layers (2, 4, 6, 8), a ladder entanglement pattern is used,
    where qubits are paired (e.g., (0,1), (2,3), ...).

    The final quantum state is used to compute the QSVM kernel via |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
        n_qubits (int): Number of qubits (default: 10).
        n_layers (int): Number of layers (default: 8). For an 80-dimensional input, n_layers * n_qubits must equal 80.
        scaling_factors (np.ndarray): An array of layer-dependent scaling multipliers of length n_layers.
            The rotation angle on layer l is computed as (scaling_factors[l] * π * x). If None, defaults to
            [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5], corresponding to rotation angles π, 1.5π, ...
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, scaling_factors: np.ndarray = None) -> None:
        """Initialize the Multi-Scale Layered Rotation Map with Alternating Entanglement.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            n_layers (int): Number of layers (default: 8). Must satisfy n_layers * n_qubits = dimension of input (80).
            scaling_factors (np.ndarray): Layer-dependent scaling factors. Default is None, in which case
                it is set to np.array([1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5]).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        if scaling_factors is None:
            self.scaling_factors = np.array([1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5])
        else:
            # Validate that the provided scaling_factors has the correct length
            scaling_factors = np.array(scaling_factors)  # ensure numpy array
            if scaling_factors.shape[0] != n_layers:
                raise ValueError(f"scaling_factors must have length {n_layers}, but got {scaling_factors.shape[0]}")
            self.scaling_factors = scaling_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Multi-Scale Layered Rotation Map with Alternating Entanglement.

        The input x is assumed to be an 80-dimensional vector sorted by PCA variance. It is partitioned into n_layers groups
        (each of size n_qubits). In each layer l, for each qubit q, the rotation angle is computed as:
            angle = scaling_factors[l] * π * x_{l * n_qubits + q}
        and gates RZ and RX are applied in that order. After the local rotations:
            - In odd layers (1-indexed), a ring of CNOT gates is applied (each qubit connected cyclically).
            - In even layers (1-indexed), a ladder entanglement pattern is applied (pairwise CNOTs: (0,1), (2,3), etc.).

        Args:
            x (np.ndarray): Input feature vector with shape (n_layers * n_qubits, ) (i.e., 80 elements for default settings).
        """
        expected_length = self.n_layers * self.n_qubits
        if x.shape[0] != expected_length:
            raise ValueError(f"Input feature vector must have {expected_length} elements, but got {x.shape[0]}.")

        # Process each layer
        for l in range(self.n_layers):
            # Apply local rotations on each qubit in the layer
            for q in range(self.n_qubits):
                feature_index = l * self.n_qubits + q
                # Compute the rotation angle: alpha_l * π * x_value
                angle = self.scaling_factors[l] * np.pi * x[feature_index]
                qml.RZ(phi=angle, wires=q)
                qml.RX(phi=angle, wires=q)

            # Apply entanglement step depending on the layer index (1-indexed):
            # If the layer is odd -> ring entanglement using CNOT gates
            # If the layer is even -> ladder entanglement using pairwise CNOT gates
            if (l + 1) % 2 == 1:
                # Odd layer: ring entanglement
                for q in range(self.n_qubits):
                    target = (q + 1) % self.n_qubits
                    qml.CNOT(wires=[q, target])
            else:
                # Even layer: ladder entanglement
                for q in range(0, self.n_qubits, 2):
                    if q + 1 < self.n_qubits:
                        qml.CNOT(wires=[q, q + 1])
