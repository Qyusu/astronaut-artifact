import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CorrelatedDualAxisEncodingWithInterleavedGlobalEntanglementMap(BaseFeatureMap):
    """
    Correlated Dual-Axis Encoding with Interleaved Global Entanglement feature map.

    This feature map first reorders the 80-dimensional input based on a given permutation (e.g., from PCA correlations)
    so that strongly correlated features are mapped to nearby positions. The reordered features are partitioned into pairs,
    which encode the qubits via sequential R_z and R_y rotations with angles 2π times the corresponding normalized value.
    After single-qubit rotations, a ring entanglement layer is applied using cyclic CNOT operations connecting adjacent qubits.
    Every second layer, a fixed-pattern global entanglement operator is interleaved to promote non-local correlations.
    The entire sequence is repeated over L layers, where L = 80 / (2 * n_qubits).

    The overall circuit is given by:
        |Φ(x)⟩ = ∏_(l=1)^L [ G^(l) U_ring ( ⨂_(q=1)^n ( R_z(2π·x_{π(2q-1+(l-1)2n)}) R_y(2π·x_{π(2q+(l-1)2n)}) ) ) ]|0⟩,
    with G^(l) = I for odd layers and U_global for even layers.
    """

    def __init__(self, n_qubits: int = 10, reps: int = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Correlated Dual-Axis Encoding with Interleaved Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            reps (int, optional): Number of layers. Each layer encodes 2*n_qubits features. 
                                  If None, it is computed as the ceiling of 80 / (2*n_qubits).
            permutation (np.ndarray, optional): A permutation array of length 80 that reorders the input features according
                                                  to their correlations. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Determine the number of layers based on encoding 2 features per qubit per layer
        if reps is None:
            reps = int(np.ceil(80 / (2 * n_qubits)))
        self.reps: int = reps

        # Set the permutation for reordering features; default to identity if not provided
        if permutation is None:
            self.permutation = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Correlated Dual-Axis Encoding with Interleaved Global Entanglement feature map.

        The 80-dimensional input vector x is first reordered according to the permutation provided at initialization.
        The reordered features are then partitioned into layers, each with 2*n_qubits features. In every layer, for each qubit q:
          - An R_z rotation is applied using the feature at index (2*q + layer*2*n_qubits) (after reordering).
          - An R_y rotation is applied using the feature at index (2*q + 1 + layer*2*n_qubits).
        A ring entanglement layer is applied after the single-qubit rotations via cyclic CNOT operations.
        Additionally, every second layer (i.e. even-numbered layers in 1-indexing) a fixed-pattern global entanglement
        operator is interleaved to promote non-local correlations.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features: int = x.shape[0]
        
        # Reorder the features based on the provided permutation
        x_ordered = x[self.permutation]
        
        for layer in range(self.reps):
            # Encode each qubit with dual rotations using two features per qubit
            for qubit in range(self.n_qubits):
                # Calculate indices for the features corresponding to R_z and R_y rotations
                index_rz: int = layer * (2 * self.n_qubits) + 2 * qubit
                index_ry: int = index_rz + 1
                
                angle_rz: float = 2 * np.pi * x_ordered[index_rz] if index_rz < total_features else 0.0
                angle_ry: float = 2 * np.pi * x_ordered[index_ry] if index_ry < total_features else 0.0
                
                # Apply R_z followed by R_y rotations to encode the feature pair on the qubit
                qml.RZ(phi=angle_rz, wires=[qubit])
                qml.RY(phi=angle_ry, wires=[qubit])
            
            # Apply ring entanglement: cyclically entangle adjacent qubits via CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])
            
            # Interleave global entanglement on every second layer (i.e., when layer index is odd in 0-indexing)
            if (layer % 2) == 1:
                # For even number of qubits, pair each qubit with the one half the total number away
                if self.n_qubits % 2 == 0:
                    half: int = self.n_qubits // 2
                    for i in range(half):
                        qml.CNOT(wires=[i, i + half])
                else:
                    # For odd number of qubits, pair qubits in a fixed pattern to achieve global entanglement
                    for i in range(self.n_qubits):
                        j: int = (i + self.n_qubits // 2) % self.n_qubits
                        if i < j:
                            qml.CNOT(wires=[i, j])
