import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HierarchicalMultiScaleEntanglementFeatureMap(BaseFeatureMap):
    """
    Hierarchical Multi-Scale Entanglement Feature Map

    This feature map partitions the 80-dimensional PCA-reduced input features into 8 sequential layers on a 10-qubit device.
    The layers are grouped into two super-blocks (layers 1–4 and layers 5–8). In each layer:
      - Odd-numbered layers (1-indexed) apply RY rotations with angles set to π multiplied by the assigned feature values.
      - Even-numbered layers use RZ rotations with angles set to 2π multiplied by the assigned feature values.
    Immediately following the rotations in each layer, a local ring entanglement is created by applying nearest-neighbor
    ControlledPhaseShift (CP) gates arranged in a cyclic topology. Between the two super-blocks an inter-block SWAP chain
    is applied to exchange qubit states, promoting cross-block feature mixing. Global entanglement layers using all-to-all
    CP gates are placed at the beginning and at the end of the circuit to homogenize correlations across the qubits.

    The overall circuit structure is given by:
      U(x) = (∏_{i<j} CP_{ij}) · [∏_{l=1}^{4} (⊗_{i=1}^{10} R_l(θ_{l,i}) · ∏_{i=1}^{10} CP_{i,i+1})] ·
             (∏_{i=1}^{5} SWAP_{2i-1,2i}) · [∏_{l=5}^{8} (⊗_{i=1}^{10} R_l(θ_{l,i}) · ∏_{i=1}^{10} CP_{i,i+1})] ·
             (∏_{i<j} CP_{ij})

    where
      R_l = RY for odd layers (with θ_{l,i} = π * x_{10(l-1)+i}), and R_l = RZ for even layers (with θ_{l,i} = 2π * x_{10(l-1)+i}).
    """

    def __init__(self, n_qubits: int, cp_phase: float = np.pi/4, n_layers: int = 8) -> None:
        """Initialize the Hierarchical Multi-Scale Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits to use. Although the design is general, this implementation targets a 10-qubit system.
            cp_phase (float, optional): The phase angle for all ControlledPhaseShift gates. Default is π/4.
            n_layers (int, optional): Number of layers to apply. Expected to satisfy input dimension = n_qubits * n_layers (80 by default).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_phase: float = cp_phase
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Multi-Scale Entanglement Feature Map.

        The input vector x must have a size of n_layers * n_qubits (e.g., 80 for 8 layers and 10 qubits).

        The circuit consists of:
          1. Initial global entanglement: all-to-all CP gates.
          2. First super-block (layers 1–4): each layer applies data encoding (rotations) followed by a cyclic nearest-neighbor CP chain.
          3. An inter-block SWAP chain that exchanges adjacent qubits.
          4. Second super-block (layers 5–8): similar to the first super-block.
          5. Final global entanglement: all-to-all CP gates.

        Args:
            x (np.ndarray): Input data vector with shape (n_layers * n_qubits,).

        Raises:
            ValueError: If the input vector does not have the required dimension.
        """
        expected_dim: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data must be {expected_dim}-dimensional, but got {x.shape[0]}.")

        # Step 1: Global entanglement at the beginning - apply all-to-all CP gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

        # First super-block: layers 1 to 4 (0-indexed: layers 0 to 3)
        for layer in range(4):
            start_idx = layer * self.n_qubits
            # Data encoding: apply rotations based on layer parity
            if (layer + 1) % 2 == 1:  # Odd-numbered layer (1, 3, ...): use RY rotations with angle = π * feature
                for qubit in range(self.n_qubits):
                    angle = np.pi * x[start_idx + qubit]
                    qml.RY(phi=angle, wires=qubit)
            else:  # Even-numbered layer: use RZ rotations with angle = 2π * feature
                for qubit in range(self.n_qubits):
                    angle = 2 * np.pi * x[start_idx + qubit]
                    qml.RZ(phi=angle, wires=qubit)

            # Local ring entanglement: apply cyclic nearest-neighbor CP gates
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[qubit, next_qubit])

        # Inter-block SWAP chain: exchange information between adjacent qubits
        # For a 10-qubit system, swap qubit pairs: (0,1), (2,3), (4,5), (6,7), (8,9)
        for i in range(0, self.n_qubits, 2):
            if i + 1 < self.n_qubits:
                qml.SWAP(wires=[i, i + 1])

        # Second super-block: layers 5 to 8 (0-indexed: layers 4 to 7)
        for layer in range(4, 8):
            start_idx = layer * self.n_qubits
            # Data encoding with rotations based on layer parity
            if (layer + 1) % 2 == 1:  # Odd-numbered layer: use RY rotations with angle = π * feature
                for qubit in range(self.n_qubits):
                    angle = np.pi * x[start_idx + qubit]
                    qml.RY(phi=angle, wires=qubit)
            else:  # Even-numbered layer: use RZ rotations with angle = 2π * feature
                for qubit in range(self.n_qubits):
                    angle = 2 * np.pi * x[start_idx + qubit]
                    qml.RZ(phi=angle, wires=qubit)

            # Local ring entanglement: apply cyclic nearest-neighbor CP gates
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[qubit, next_qubit])

        # Step 5: Final global entanglement - apply all-to-all CP gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])
