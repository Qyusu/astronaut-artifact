import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class IntraLayerDualAxisMapWithPeriodicGlobalIntermission(BaseFeatureMap):
    """
    Intra-Layer Dual-Axis Map with Periodic Global Intermission feature map.

    This feature map applies a static PCA-derived reordering to the 80-dimensional input so that strongly correlated
    features are mapped to adjacent qubits. The encoding is structured in blocks, where each block consists of two
    encoding layers followed by a global entanglement intermission.

    In each encoding layer, every qubit undergoes dual-axis encoding by sequentially applying an R_z rotation
    and an R_y rotation with angles given by 2π multiplied by the corresponding (reordered) input feature value.
    After the rotations, a ring entanglement layer (implemented with cyclic CNOT gates) is applied to capture
    local interactions. Once two such layers are executed (forming a block), a fully-connected global entanglement
    layer (using CNOT gates between every pair of qubits) is applied to propagate global feature correlations.

    The overall circuit is described by the formula:
        |Φ(x)⟩ = ∏_{b=1}^{B} [ (∏_{l=1}^{2} ( U_ring ⨂_{q=1}^{n} [ R_z(2π x_{π(2q-1 + 2n(2b-2+l))})
                                               R_y(2π x_{π(2q + 2n(2b-2+l))}) ] ) U_global ],
    where B = L/2 and L = 80/(2n). For a 10-qubit simulator the default L becomes 4 (i.e. B = 2).
    """

    def __init__(self, n_qubits: int = 10, total_layers: int = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Intra-Layer Dual-Axis Map with Periodic Global Intermission feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            total_layers (int, optional): Total number of encoding layers. Each layer uses 2*n_qubits features.
                                           If None, it is set to ceil(80/(2*n_qubits)) and adjusted to be even.
            permutation (np.ndarray, optional): A permutation array of length 80 to reorder the input features based on
                                                  static PCA correlations. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Determine total encoding layers (L) such that each layer consumes 2*n_qubits features.
        # Default: L = ceil(80/(2*n_qubits)). Ensure L is even, since layers are grouped in blocks of 2.
        if total_layers is None:
            total_layers = int(np.ceil(80 / (2 * n_qubits)))
            if total_layers % 2 != 0:
                total_layers += 1
        self.total_layers: int = total_layers
        self.blocks: int = self.total_layers // 2

        # Set the static permutation based on PCA-derived correlations; default to identity if not provided
        if permutation is None:
            self.permutation: np.ndarray = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Intra-Layer Dual-Axis Map with Periodic Global Intermission feature map.

        The 80-dimensional input vector x is first reordered using a static PCA-derived permutation. The reordered
        vector is partitioned into total_layers segments (each of size 2*n_qubits). The circuit is applied in blocks.
        In each block, two encoding layers are executed. In each encoding layer, for every qubit:
          - An R_z rotation is applied with an angle 2π*x_value from the corresponding reordered feature.
          - An R_y rotation is applied with an angle 2π*x_value from the subsequent feature.
        After each encoding layer, a ring entanglement (cyclic CNOTs among neighboring qubits) is applied.
        Following the two layers in a block, a fully-connected global entanglement layer (CNOTs between all qubit pairs)
        is interleaved to promote global correlations.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features: int = x.shape[0]
        
        # Reorder the input using the provided permutation
        x_reordered: np.ndarray = x[self.permutation]
        
        # Process the circuit in blocks, each block consists of 2 encoding layers followed by global entanglement
        for b in range(self.blocks):
            # Execute two encoding layers in the current block
            for l in range(2):
                # Compute the overall layer index t (0-indexed) so that t = 2*b + l
                t: int = 2 * b + l
                offset: int = 2 * self.n_qubits * t
                
                # Dual-axis encoding for each qubit in this layer
                for q in range(self.n_qubits):
                    index_rz: int = offset + 2 * q
                    index_ry: int = offset + 2 * q + 1
                    angle_rz: float = 2 * np.pi * (x_reordered[index_rz] if index_rz < total_features else 0.0)
                    angle_ry: float = 2 * np.pi * (x_reordered[index_ry] if index_ry < total_features else 0.0)
                    qml.RZ(phi=angle_rz, wires=[q])
                    qml.RY(phi=angle_ry, wires=[q])
                
                # Apply ring entanglement (cyclic CNOT connectivity) for the current layer
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            
            # After two encoding layers, apply a global entanglement layer
            for control in range(self.n_qubits):
                for target in range(control + 1, self.n_qubits):
                    qml.CNOT(wires=[control, target])
