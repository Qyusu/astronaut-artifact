import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StaticPCAAlternatingEntanglementMap(BaseFeatureMap):
    """
    Static PCA Alternating Entanglement Map feature map.

    This feature map assumes that the 80-dimensional input has already been reduced via PCA and reordered
    using a PCA correlation matrix such that strongly correlated features are assigned to consecutive positions.
    The reordered vector is partitioned into segments of 2*n elements, where each segment encodes the input on n qubits.
    For each layer, each qubit undergoes an R_z rotation followed by an R_y rotation with angles given by 2π times
    the corresponding feature value. Following the single-qubit rotations, an entanglement operation is applied 
    according to an alternating schedule: odd layers (in 1-indexing) use ring entanglement (cyclic CNOTs), 
    while even layers use a predetermined global entanglement (fully-connected CNOTs).

    The overall circuit is defined as:
      |Φ(x)⟩ = ∏(l=1 to L) [ E(l) ⨂(q=1 to n) ( R_z(2π·x_{π(2q-1+(l-1)2n)}) R_y(2π·x_{π(2q+(l-1)2n)}) ) ] |0⟩,
    where E(l) = U_ring for odd l and U_global for even l, with L = 80/(2*n) layers.
    """

    def __init__(self, n_qubits: int = 10, reps: int = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Static PCA Alternating Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits to use in the circuit. Default is 10.
            reps (int, optional): Number of layers. Each layer encodes 2*n_qubits features.
                                  If None, it is computed as ceil(80 / (2*n_qubits)).
            permutation (np.ndarray, optional): A permutation array of length 80 that reorders the input features according
                                                  to the PCA correlation matrix. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Determine the number of layers based on encoding 2 features per qubit per layer
        if reps is None:
            self.reps: int = int(np.ceil(80 / (2 * n_qubits)))
        else:
            self.reps: int = reps

        # Set the static permutation; default to identity if not provided
        if permutation is None:
            self.permutation: np.ndarray = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Static PCA Alternating Entanglement Map feature map.

        The 80-dimensional input vector x is first reordered according to the provided permutation (derived from PCA correlations).
        The reordered vector is then partitioned into layers, each containing 2*n_qubits features.
        For each layer, every qubit is encoded by applying an R_z rotation followed by an R_y rotation, with rotation angles
        set to 2π multiplied by the corresponding feature value. After the rotations, an entanglement operator is applied:
          - For odd layers (l = 1, 3, ...), ring entanglement is implemented via cyclic CNOT gates.
          - For even layers (l = 2, 4, ...), global entanglement is applied via a fully-connected network of CNOT gates.
        
        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features: int = x.shape[0]
        
        # Reorder the input using the static PCA-based permutation
        x_reordered = x[self.permutation]
        
        for layer in range(self.reps):
            offset: int = layer * (2 * self.n_qubits)
            # Dual-axis encoding for each qubit in the layer
            for qubit in range(self.n_qubits):
                index_rz: int = offset + 2 * qubit
                index_ry: int = offset + 2 * qubit + 1
                angle_rz: float = 2 * np.pi * (x_reordered[index_rz] if index_rz < total_features else 0.0)
                angle_ry: float = 2 * np.pi * (x_reordered[index_ry] if index_ry < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[qubit])
                qml.RY(phi=angle_ry, wires=[qubit])
            
            # Apply entanglement layer based on layer parity (1-indexed)
            # For odd layers (layer index 0, 2, ... -> l=1,3,...): use ring entanglement
            # For even layers (layer index 1, 3, ... -> l=2,4,...): use global entanglement
            if layer % 2 == 0:
                # Ring entanglement: cyclic CNOT connectivity
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            else:
                # Global entanglement: fully-connected CNOT network
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
