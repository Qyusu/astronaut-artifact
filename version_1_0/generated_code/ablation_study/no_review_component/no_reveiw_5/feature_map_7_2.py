import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveLayeredGlobalLocalCorrelationFeatureMap(BaseFeatureMap):
    """
    Adaptive Layered Global-Local Correlation Feature Map

    This feature map maximizes the expressivity of the quantum kernel by combining multiple layers of fixed rotations, global entanglement, local CNOT interactions, and qubit shuffling via SWAP operations.
    The 80-dimensional input is partitioned into 8 segments of 10 features each, which are sequentially encoded onto a 10-qubit system.

    In each layer (l = 1, ..., 8):
      - For odd-numbered layers (1-indexed): apply RY rotations with angles = π * x, encoding the data directly onto each qubit.
      - For even-numbered layers: apply RZ rotations with angles = 2π * x.
      - Followed by an all-to-all ControlledPhaseShift (CP) entanglement block to induce global correlations.
      - Then a cyclic CNOT chain connecting each qubit to its immediate neighbor to reinforce local interactions.
      - Finally a predetermined cyclic SWAP network (swapping pairs (0,1), (2,3), ..., (8,9)) is applied to redistribute qubit states.

    Outside of the layer loop, an initial and a final all-to-all CP entanglement block are added to further unify the quantum state.

    The overall circuit is given by:
      U(x) = (∏_{i<j}^{10} CP_{ij}) · ∏_{l=1}^{8} [ (⊗_{i=1}^{10} R_l(θ_{l,i})) · (∏_{i<j}^{10} CP_{ij}) · (∏_{i=1}^{10} CNOT_{i,(i+1) mod 10}) · (∏_{i=1}^{5} SWAP_{2i-1,2i}) ] · (∏_{i<j}^{10} CP_{ij})
    """

    def __init__(self, n_qubits: int, cp_phase: float = np.pi/4, n_layers: int = 8) -> None:
        """Initialize the Adaptive Layered Global-Local Correlation Feature Map.

        Args:
            n_qubits (int): Number of qubits in the system. Although the design is independent of n_qubits, this implementation targets a 10-qubit simulator.
            cp_phase (float, optional): The phase angle for the ControlledPhaseShift gates. Default is π/4.
            n_layers (int, optional): Number of layers in the feature map. Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_phase: float = cp_phase
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Layered Global-Local Correlation Feature Map.

        The input vector x must have a size of n_layers * n_qubits (expected 80 dimensions for 8 layers and 10 qubits).

        The circuit consists of:
          1. An initial all-to-all CP entanglement block over all qubit pairs.
          2. For each layer l:
               a. Data encoding via single-qubit rotations (RY for odd layers, RZ for even layers), with angles scaled by π or 2π respectively.
               b. A subsequent all-to-all CP entanglement block.
               c. A cyclic CNOT chain connecting each qubit i to (i+1) mod n_qubits.
               d. A predetermined cyclic SWAP network swapping qubit pairs (0,1), (2,3), ..., (n_qubits-2, n_qubits-1).
          3. A final all-to-all CP entanglement block.

        Args:
            x (np.ndarray): Input data array with shape (n_layers * n_qubits,). Each entry is normalized in [0.0, 1.0].

        Raises:
            ValueError: If the input vector does not have the required dimension.
        """
        expected_dim: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data must be {expected_dim}-dimensional, but got {x.shape[0]}.")

        # Step 0: Initial global entanglement - all-to-all CP entanglement
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

        # Process each of the n_layers layers sequentially
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits
            # Step 1: Data encoding via single-qubit rotations
            # Odd-numbered layers (1-indexed) use RY, even-numbered use RZ
            if (layer + 1) % 2 == 1:
                # Odd layer: RY rotations with angle = π * feature
                for qubit in range(self.n_qubits):
                    angle = np.pi * x[start_idx + qubit]
                    qml.RY(phi=angle, wires=qubit)
            else:
                # Even layer: RZ rotations with angle = 2π * feature
                for qubit in range(self.n_qubits):
                    angle = 2 * np.pi * x[start_idx + qubit]
                    qml.RZ(phi=angle, wires=qubit)

            # Step 2: Global entanglement in the layer: all-to-all CP entanglement
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

            # Step 3: Local interactions via cyclic CNOT chain
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])

            # Step 4: Qubit shuffling via predetermined cyclic SWAP network
            # Swap qubit pairs: (0,1), (2,3), (4,5), (6,7), (8,9) assuming an even number of qubits
            for i in range(0, self.n_qubits, 2):
                if i + 1 < self.n_qubits:
                    qml.SWAP(wires=[i, i + 1])

        # Step 5: Final global entanglement - all-to-all CP entanglement
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])
