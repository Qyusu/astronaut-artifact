import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class LayeredDataReuploadingFeatureMap(BaseFeatureMap):
    """Layered Data Re-uploading Feature Map.

    This feature map divides the 80-dimensional input vector into several layers. Each layer uses a segment of the input to drive single-qubit RY rotations with angle π * feature_value on each qubit,
    followed by a fixed ring entangler built from CNOT gates. Optionally, between layers (except the last one), a fixed permutation operator is applied via SWAP gates to further mix the qubit ordering and promote inter-layer feature mixing.

    The input vector is assumed to have dimension (n_qubits * num_layers,), which for the current design is 80 when n_qubits=10 and num_layers=8.
    
    The overall unitary is given by:
    U(x) = ∏[ U_ent^(l) * P^(l) * (⊗_{i=1}^{n_qubits} RY(π * x_{l*n_qubits + i}) ) ],
    where U_ent^(l) is a fixed ring of CNOT operations, and P^(l) (if applied) is a fixed permutation operator implemented via SWAP gates.

    Args:
        BaseFeatureMap: The base feature map class.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, apply_permutation: bool = True) -> None:
        """Initialize the Layered Data Re-uploading Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits (and features per layer). Default is 10.
            num_layers (int, optional): Number of layers. Default is 8 (thus total features = 80).
            apply_permutation (bool, optional): Whether to apply an additional permutation operator between layers. Default is True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers  # Total layers; input dimension must be n_qubits * num_layers
        self.apply_permutation: bool = apply_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the layered data re-uploading feature map.

        The input vector x is partitioned into segments of length equal to the number of qubits. For each layer, an RY rotation is applied on each qubit using angle π * feature value,
        followed by a ring of CNOT gates (entangler). Optionally, a fixed permutation (implemented via SWAP gates) is applied between layers to mix the qubit order.

        Args:
            x (np.ndarray): Input data with shape (n_qubits * num_layers,). For example, (80,) when n_qubits=10 and num_layers=8.
        """
        expected_length = self.n_qubits * self.num_layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must have {expected_length} features (got {x.shape[0]})")

        # Loop over each layer
        for layer in range(self.num_layers):
            start_idx = layer * self.n_qubits
            end_idx = (layer + 1) * self.n_qubits
            # Apply single-qubit RY rotations for this layer
            for qubit in range(self.n_qubits):
                angle = np.pi * x[start_idx + qubit]
                qml.RY(phi=angle, wires=[qubit])

            # Apply the ring entangler using CNOT gates
            for qubit in range(self.n_qubits):
                target = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, target])

            # Optionally, apply a fixed permutation operator between layers (except after the last layer)
            if self.apply_permutation and (layer < self.num_layers - 1):
                # Here we implement a reversal permutation: swap qubit i with qubit (n_qubits - 1 - i) for i in 0 to floor(n_qubits/2)-1
                for i in range(self.n_qubits // 2):
                    qml.SWAP(wires=[i, self.n_qubits - 1 - i])
