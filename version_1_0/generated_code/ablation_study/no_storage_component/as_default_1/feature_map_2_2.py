import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class InterlacedAdaptiveBlockEntanglementFeatureMap(BaseFeatureMap):
    """
    Interlaced Adaptive Block Entanglement Feature Map.

    This feature map begins by applying Hadamard gates to all qubits to prepare an equal superposition.
    The pre-normalized 80-dimensional input (assumed to be organized as 8 layers of 10 features each)
    is divided into 4 modules. Each module consists of two sub-layers:
      - In the first sub-layer, 10 features are encoded via R_y rotations using an adaptive scaling factor s_{2m-1}.
        This is followed by a block-wise entanglement operation using Controlled-Z (CZ) gates within two blocks
        (qubits 0–4 and qubits 5–9) to accentuate local correlations.
      - In the second sub-layer, the same normalized data is re-uploaded via R_y rotations with a different adaptive
        scaling factor s_{2m}, followed by full pairwise CZ entanglement across all qubits to capture global interactions.

    Formula:
      U(x) = (⊗_{q=1}^{10} H_{q}) ∏_{m=1}^{4} { [∏_{i=1}^{10} R_y(s_{2m-1} * x_{10*(2m-2)+i})]
               · [Block-wise CZ on qubits {0,…,4} and {5,…,9}]
               · [∏_{i=1}^{10} R_y(s_{2m} * x_{10*(2m-1)+i})]
               · [Full pairwise CZ on all qubits] }

    Note:
      - It is assumed that the input x is pre-normalized. If further normalization is required, it should be done prior to
        encoding.
    """

    def __init__(self, n_qubits: int = 10, modules: int = 4, scaling_factors: Optional[List[float]] = None) -> None:
        """
        Initialize the Interlaced Adaptive Block Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            modules (int, optional): Number of modules. Each module contains two sub-layers. Defaults to 4.
            scaling_factors (Optional[List[float]], optional): A list of adaptive scaling factors for each sub-layer.
                The total number of scaling factors must equal 2 * modules (i.e., 8 for the default setting).
                If None, each scaling factor defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.modules: int = modules
        self.total_layers: int = modules * 2  # Two sub-layers per module

        if scaling_factors is None:
            self.scaling_factors: List[float] = [1.0] * self.total_layers
        else:
            if len(scaling_factors) != self.total_layers:
                raise ValueError(f"scaling_factors must have length equal to 2 * modules ({self.total_layers}), but got {len(scaling_factors)}.")
            self.scaling_factors: List[float] = scaling_factors

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Interlaced Adaptive Block Entanglement Feature Map.

        The pre-normalized 80-dimensional input x is expected to have a shape of (n_qubits * total_layers, ),
        corresponding to 8 layers (for 10 qubits) organized into 4 modules. For each module m (with m from 0 to modules-1):
          1. First sub-layer (using scaling factor s[2*m]):
             - Extract 10 features from x starting at index 10*(2*m).
             - Apply R_y rotations on each qubit with angle = s[2*m] * feature_value.
          2. Apply block-wise entanglement by splitting the qubits into two blocks:
             - Block 1: qubits 0 to 4
             - Block 2: qubits 5 to 9
             and applying CZ gates within each block.
          3. Second sub-layer (using scaling factor s[2*m+1]):
             - Extract the next 10 features from x starting at index 10*(2*m + 1).
             - Apply R_y rotations on each qubit with angle = s[2*m+1] * feature_value.
          4. Apply full pairwise entanglement by applying CZ gates between every pair of qubits.

        Args:
            x (np.ndarray): Input data of shape (n_qubits * total_layers, ). For 10 qubits and 8 layers, this should be (80,).
        """
        expected_length: int = self.n_qubits * self.total_layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}.")

        # Step 1: Apply Hadamard gates to all qubits to prepare an equal superposition
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=[wire])

        # Process each module (each module consists of two sub-layers)
        for m in range(self.modules):
            # First sub-layer: adaptive R_y rotations with scaling factor s_{2m-1} (indexed as 2*m)
            start_index_first = self.n_qubits * (2 * m)
            first_layer_features = x[start_index_first : start_index_first + self.n_qubits]
            scaling_first = self.scaling_factors[2 * m]
            for i in range(self.n_qubits):
                angle = scaling_first * first_layer_features[i]
                qml.RY(phi=angle, wires=[i])

            # Block-wise entanglement: split qubits into two blocks (0-4 and 5-9) and apply CZ gates within each block
            # Block 1: qubits 0 to 4
            for i in range(0, self.n_qubits // 2 - 1):
                for j in range(i + 1, self.n_qubits // 2):
                    qml.CZ(wires=[i, j])
            # Block 2: qubits 5 to 9
            for i in range(self.n_qubits // 2, self.n_qubits - 1):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

            # Second sub-layer: adaptive R_y rotations with scaling factor s_{2m} (indexed as 2*m + 1)
            start_index_second = self.n_qubits * (2 * m + 1)
            second_layer_features = x[start_index_second : start_index_second + self.n_qubits]
            scaling_second = self.scaling_factors[2 * m + 1]
            for i in range(self.n_qubits):
                angle = scaling_second * second_layer_features[i]
                qml.RY(phi=angle, wires=[i])

            # Full pairwise entanglement: apply CZ gates between every pair of qubits
            for i in range(self.n_qubits - 1):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
