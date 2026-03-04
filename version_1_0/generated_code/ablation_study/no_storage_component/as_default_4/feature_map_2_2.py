import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added here if needed


class CompositeMultiSubspaceReuploadingFeatureMap(BaseFeatureMap):
    """
    Composite Multi–Subspace Re–uploading Feature Map

    This feature map divides an 80-dimensional PCA-reduced input into four composite layers (each with 20 features).
    In each composite layer, the first sublayer applies R_z rotations on 10 qubits using 10 features (one per qubit),
    followed by a local entanglement block (a ring of CZ gates connecting adjacent qubits).
    Next, a second sublayer applies R_y rotations on the same 10 qubits using the remaining 10 features, followed
    by a hybrid entanglement block that connects each qubit with its non-adjacent partner (qubit (q+5) mod 10).
    After all composite layers are applied sequentially, a final global entanglement stage is performed using an 
    all-to-all CZ gate structure.

    The rotations are performed with angles given by scaling (default π) multiplied by the corresponding normalized feature value.

    Overall, the circuit implements:
      Φ(x) = E_global ∏_{ℓ=1}^{4} { E_hybrid^(ℓ) [ ( ⊗_{q=1}^{10} R_y(π * x_{20(ℓ-1)+10+q}) ) E_local^(ℓ) ( ⊗_{q=1}^{10} R_z(π * x_{20(ℓ-1)+q}) ) ] } |0⟩^(⊗10)

    Expected input dimension: 80 (for 10 qubits and 4 composite layers).
    """

    def __init__(self, n_qubits: int = 10, composite_layers: int = 4, scaling: float = np.pi) -> None:
        """
        Initialize the Composite Multi–Subspace Re–uploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            composite_layers (int): Number of composite layers. Each layer uses 20 features. Default is 4 (for 80 features).
            scaling (float): Fixed non-trainable scaling constant for rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.composite_layers: int = composite_layers
        self.scaling: float = scaling
        
    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Composite Multi–Subspace Re–uploading Feature Map.

        The input vector x (of length 20 * composite_layers, i.e., 80 for default parameters) is partitioned
        into four composite layers. In each layer:
          - The first 10 features (per layer) are used to apply R_z rotations on the 10 qubits,
            followed by a local entanglement block (ring of CZ gates connecting adjacent qubits).
          - The next 10 features are used to apply R_y rotations on the 10 qubits,
            followed by a hybrid entanglement block (CZ gates linking each qubit with qubit (q+5) mod n_qubits).
        After processing all composite layers, a final global entanglement block (all-to-all CZ gates) is applied.

        Args:
            x (np.ndarray): Input data array with shape (20 * composite_layers,). For default parameters, shape is (80,).

        Raises:
            ValueError: If the input vector x does not have the expected length.
        """
        expected_length = 20 * self.composite_layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        # Process each composite layer
        for layer in range(self.composite_layers):
            block_start = layer * 20
            # Sublayer 1: R_z rotations using the first 10 features of the block
            for qubit in range(self.n_qubits):
                feature_index = block_start + qubit
                theta = self.scaling * float(x[feature_index])
                qml.RZ(phi=theta, wires=[qubit])
            
            # Apply local entanglement: ring of CZ gates (neighbors)
            self._apply_local_entanglement()
            
            # Sublayer 2: R_y rotations using the next 10 features of the block
            for qubit in range(self.n_qubits):
                feature_index = block_start + 10 + qubit
                theta = self.scaling * float(x[feature_index])
                qml.RY(phi=theta, wires=[qubit])
            
            # Apply hybrid entanglement: CZ gates linking each qubit to its partner (q and (q+5) mod n_qubits)
            self._apply_hybrid_entanglement()
            
        # Final global entanglement: all-to-all CZ gates
        self._apply_global_entanglement()

    def _apply_local_entanglement(self) -> None:
        """
        Apply a local entanglement block: a ring of CZ gates connecting each qubit with its neighbor.
        The ring is closed by connecting the last qubit with the first qubit.
        """
        for qubit in range(self.n_qubits - 1):
            qml.CZ(wires=[qubit, qubit + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

    def _apply_hybrid_entanglement(self) -> None:
        """
        Apply a hybrid entanglement block: Connect each qubit with its non-adjacent partner.
        For 10 qubits, connect each qubit q with qubit (q+5) mod 10. To avoid duplications, perform the operation for q in [0, n_qubits/2).
        """
        for qubit in range(self.n_qubits // 2):
            partner = (qubit + self.n_qubits // 2) % self.n_qubits
            qml.CZ(wires=[qubit, partner])

    def _apply_global_entanglement(self) -> None:
        """
        Apply a global entanglement block using an all-to-all CZ gate structure.
        A CZ gate is applied between every pair of distinct qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
