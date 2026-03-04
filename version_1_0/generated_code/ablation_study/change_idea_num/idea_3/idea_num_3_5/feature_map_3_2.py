import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SegmentedDualAxisEntanglementMap(BaseFeatureMap):
    """
    Segmented Dual-Axis Entanglement Map feature map.

    In this design, the 80-dimensional PCA-reduced and statically reordered input (via PCA-based correlations) is
    partitioned into segments, each containing 2*n_qubits features. Within each sub-layer, every qubit undergoes dual-axis
    encoding by applying an R_z rotation followed by an R_y rotation, with rotation angles set to 2π times the corresponding
    input value. The circuit is segmented into two parts:
      - The first set of layers (local layers) applies a ring entanglement using cyclic CNOTs to capture fine-grained, local
        feature interactions.
      - The second set of layers (global layers) applies a fixed-pattern global entanglement using a fully-connected
        network of CNOTs to capture non-local correlations.
    The overall circuit is given by:
      |Φ(x)⟩ = [∏ₗ₌₁^(L_local) ( U_ring · ⨂₍q₌₁₎ⁿ ( R_z(2π x_{π(2q-1+(l-1)2n)}) R_y(2π x_{π(2q+(l-1)2n)}) ) )] ×
               [∏ₗ₌L_local+1^(L_local+L_global) ( U_global · ⨂₍q₌₁₎ⁿ ( R_z(2π x_{π(2q-1+(l-1)2n)}) R_y(2π x_{π(2q+(l-1)2n)}) ) )] |0⟩,
    where L = L_local + L_global and the permutation π reorders the input based on PCA correlations.
    """

    def __init__(self, 
                 n_qubits: int = 10, 
                 local_layers: int = 2, 
                 global_layers: int = 2, 
                 permutation: np.ndarray = None) -> None:
        """
        Initialize the Segmented Dual-Axis Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits to use in the circuit. Default is 10.
            local_layers (int): Number of layers that use ring (local) entanglement. Default is 2.
            global_layers (int): Number of layers that use global entanglement. Default is 2.
            permutation (np.ndarray, optional): A permutation array of length 80 that statically reorders the input features
                                                  based on PCA correlations. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_layers: int = local_layers
        self.global_layers: int = global_layers
        self.total_layers: int = local_layers + global_layers

        # Set the static PCA-based permutation; default to identity if not provided
        if permutation is None:
            self.permutation: np.ndarray = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Segmented Dual-Axis Entanglement Map feature map.

        The 80-dimensional input vector x is first reordered using the provided PCA-based permutation. It is then partitioned
        into segments of 2*n_qubits features. For each layer, dual-axis encoding is performed on each qubit by applying an
        R_z rotation followed by an R_y rotation with angles equal to 2π times the corresponding feature value. After
        the rotations, an entanglement operation is applied. For layers in the first segment (local layers), a ring entanglement
        (cyclic CNOT network) is used, and for layers in the second segment (global layers), a fully-connected CNOT network
        is employed.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features: int = x.shape[0]

        # Reorder the input using the provided permutation
        x_reordered = x[self.permutation]

        # Process local (ring entanglement) layers
        for layer in range(self.local_layers):
            offset: int = layer * (2 * self.n_qubits)
            # Dual-axis encoding for each qubit
            for qubit in range(self.n_qubits):
                index_rz: int = offset + 2 * qubit
                index_ry: int = offset + 2 * qubit + 1
                angle_rz: float = 2 * np.pi * (x_reordered[index_rz] if index_rz < total_features else 0.0)
                angle_ry: float = 2 * np.pi * (x_reordered[index_ry] if index_ry < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[qubit])
                qml.RY(phi=angle_ry, wires=[qubit])
            
            # Apply ring entanglement: cyclic CNOT connectivity
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Process global (fully-connected entanglement) layers
        for g in range(self.global_layers):
            layer_index: int = self.local_layers + g
            offset: int = layer_index * (2 * self.n_qubits)
            # Dual-axis encoding for each qubit
            for qubit in range(self.n_qubits):
                index_rz: int = offset + 2 * qubit
                index_ry: int = offset + 2 * qubit + 1
                angle_rz: float = 2 * np.pi * (x_reordered[index_rz] if index_rz < total_features else 0.0)
                angle_ry: float = 2 * np.pi * (x_reordered[index_ry] if index_ry < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[qubit])
                qml.RY(phi=angle_ry, wires=[qubit])
            
            # Apply global entanglement: fully-connected CNOT network
            for control in range(self.n_qubits):
                for target in range(control + 1, self.n_qubits):
                    qml.CNOT(wires=[control, target])
