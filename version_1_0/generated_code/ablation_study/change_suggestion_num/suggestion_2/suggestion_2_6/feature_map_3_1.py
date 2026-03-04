import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Sparse Global Entanglement with Tuned PCA Scaling feature map.

    This feature map encodes an 80-dimensional PCA-reduced input (divided into 8 sequential groups of n_qubits features)
    into a quantum circuit. For each of the 8 layers, each feature is embedded using two rotations (RZ and RX) with an
    angle given by π multiplied by a layer-specific PCA-derived scaling factor and the feature value. Local correlations
    are captured by an alternating CNOT entanglement pattern between neighboring qubits. To integrate long-range
    correlations without over-mixing the local features, a sparse global entanglement stage is applied after layers 3
    and 6, using fixed qubit pairings (for n_qubits = 10, pairing qubits 0 with 5, 1 with 6, 2 with 7, 3 with 8, and 4 with 9).

    Note:
      - The design is implemented for an input consisting of 8*n_qubits features. Although it does not depend on
        the specific number of qubits, it is expected to be executed on a 10-qubit simulator for 80-dimensional inputs.
    """

    def __init__(self, n_qubits: int, scaling_factors: list[float] = None) -> None:
        """Initialize the Sparse Global Entanglement with Tuned PCA Scaling feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for 80-dimensional feature input).
            scaling_factors (list[float], optional): List of 8 PCA-derived scaling factors for each layer.
                Defaults to all ones if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Ensure that the number of qubits is even for the sparse global entanglement stage
        if n_qubits % 2 != 0:
            raise ValueError("Number of qubits must be even for sparse global entanglement.")

        # Expect 8 scaling factors for 8 layers
        if scaling_factors is None:
            scaling_factors = np.ones(8)
        else:
            if len(scaling_factors) != 8:
                raise ValueError("Scaling factors must be a list or array of length 8.")
            scaling_factors = np.array(scaling_factors)
        self.scaling_factors: np.ndarray = scaling_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Sparse Global Entanglement with Tuned PCA Scaling feature map.

        The 80-dimensional input vector x is divided into 8 groups of n_qubits features each.
        In each of the 8 layers:
          - Each feature is encoded into the quantum state by applying RZ and RX rotations with angle π * s_l * feature_value.
          - An alternating local entanglement pattern using CNOT gates is applied to capture neighboring correlations.

        Additionally, after layers 3 and 6 (i.e. after processing the third and sixth layers, corresponding to layer indices
        2 and 5 in 0-index), a sparse global entanglement stage is inserted using fixed qubit pairings to connect
        distant features.

        Args:
            x (np.ndarray): Input data with shape (8 * n_qubits, ).
        """
        expected_features = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input length must be {expected_features}, but got {x.shape[0]}")

        # Loop over 8 layers
        for layer in range(8):
            group_start = layer * self.n_qubits
            # Embed features using rotations
            for qubit in range(self.n_qubits):
                angle = np.pi * self.scaling_factors[layer] * x[group_start + qubit]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            
            # Apply alternating local entanglement pattern
            self._apply_local_entanglement(layer)
            
            # Insert sparse global entanglement after layers 3 and 6 (1-indexed layers 3 and 6 correspond to 0-indexed 2 and 5)
            if layer in [2, 5]:
                self._apply_sparse_global_entanglement()

    def _apply_local_entanglement(self, layer: int) -> None:
        """Apply an alternating CNOT local entanglement pattern based on the layer index.

        For odd-numbered layers (1-indexed), apply CNOT pairs (0,1), (2,3), ...
        For even-numbered layers (1-indexed), apply CNOT pairs (1,2), (3,4), ...

        Args:
            layer (int): 0-indexed layer number (use layer+1 for 1-indexed numbering).
        """
        layer_number = layer + 1
        if layer_number % 2 == 1:
            # Odd layer (1, 3, 5, ...): apply CNOT pairs (0,1), (2,3), ...
            for j in range(0, self.n_qubits - 1, 2):
                qml.CNOT(wires=[j, j + 1])
        else:
            # Even layer (2, 4, 6, ...): apply CNOT pairs (1,2), (3,4), ...
            for j in range(1, self.n_qubits - 1, 2):
                qml.CNOT(wires=[j, j + 1])

    def _apply_sparse_global_entanglement(self) -> None:
        """Apply a sparse global entanglement stage using fixed qubit pairings.

        This stage pairs the qubits in the first half with the qubits in the second half.
        For example, with n_qubits = 10, pairs are (0,5), (1,6), (2,7), (3,8), (4,9).
        """
        half = self.n_qubits // 2
        for j in range(half):
            qml.CNOT(wires=[j, j + half])
