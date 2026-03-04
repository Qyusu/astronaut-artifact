import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedCrossEntangledDualAxisFeatureMap(BaseFeatureMap):
    """
    Enhanced Cross-Entangled Dual-Axis Feature Map

    This feature map builds on dual-axis designs by intensifying local feature interactions while
    preserving global information flow. It applies an initial global all-to-all CP entanglement layer,
    then divides the 80-dimensional input into four rounds. In each round:
      - The first 10 features are encoded by RZ rotations with angles = β * feature_value.
      - A first bipartite entanglement layer couples odd–even qubit pairs (e.g., qubits (0,1), (2,3), ...).
      - A second bipartite entanglement layer couples shifted even–odd pairs (e.g., (1,2), (3,4), ..., and (9,0)).
      - The next 10 features are encoded by RX rotations with angles = β * feature_value.
      - An intra-round global all-to-all CP entanglement layer is applied.
    Finally, a concluding global entanglement layer is applied.

    The overall unitary is given by:
      U(x) = (Global CP) · ∏[Round r=0,...,3: {RZ, bipartite CP layers, RX, intra-round Global CP}] · (Global CP)

    Hyperparameters:
      - β: scaling parameter for the rotation angles (default 2π).
      - cp_global: phase for global CP entanglement layers (default π/4).
      - cp_odd_even: phase for the first bipartite (odd-even) entanglement (default π/4).
      - cp_shifted: phase for the second (shifted even-odd) bipartite entanglement (default π/4).

    Note: The input x should be an 80-dimensional vector, which is divided into four rounds of 20 features each.
    """

    def __init__(self, n_qubits: int, beta: float = 2 * np.pi, cp_global: float = np.pi/4,
                 cp_odd_even: float = np.pi/4, cp_shifted: float = np.pi/4) -> None:
        """Initialize the Enhanced Cross-Entangled Dual-Axis Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            beta (float, optional): Scaling parameter for rotation angles. Default is 2π.
            cp_global (float, optional): Phase angle for global all-to-all CP entanglement layers. Default is π/4.
            cp_odd_even (float, optional): Phase angle for odd-even bipartite CP gates. Default is π/4.
            cp_shifted (float, optional): Phase angle for shifted even-odd bipartite CP gates. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.beta: float = beta
        self.cp_global: float = cp_global
        self.cp_odd_even: float = cp_odd_even
        self.cp_shifted: float = cp_shifted

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Enhanced Cross-Entangled Dual-Axis Feature Map.

        The circuit structure is as follows:
          1. Apply an initial global all-to-all CP entanglement layer.
          2. For each of the 4 rounds (each round uses 20 features):
             a. Apply RZ rotations on each qubit with angle = β * x[round_start + i] for i in 0...n_qubits-1.
             b. Apply a first bipartite entanglement layer on odd-even pairs ((0,1), (2,3), ...).
             c. Apply a second bipartite entanglement layer on shifted even-odd pairs ((1,2), (3,4), ..., and (n_qubits-1, 0)).
             d. Apply RX rotations on each qubit with angle = β * x[round_start + n_qubits + i].
             e. Apply an intra-round global all-to-all CP entanglement layer.
          3. Apply a final global all-to-all CP entanglement layer.

        Args:
            x (np.ndarray): Input data vector of dimension 80 (4 rounds * 20 features per round).
        """
        n_rounds: int = 4
        features_per_round: int = 20
        expected_dim: int = n_rounds * features_per_round
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data must be {expected_dim}-dimensional, but got {x.shape[0]} elements.")

        # Step 1: Initial global all-to-all CP entanglement layer
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_global, wires=[i, j])

        # Process each round
        for r in range(n_rounds):
            base_idx = r * features_per_round
            
            # a. Apply RZ rotations (first 10 features of the round)
            for qubit in range(self.n_qubits):
                angle = self.beta * x[base_idx + qubit]
                qml.RZ(phi=angle, wires=qubit)

            # b. First bipartite entanglement: odd-even pairs: (0,1), (2,3), ...
            for qubit in range(0, self.n_qubits, 2):
                if qubit + 1 < self.n_qubits:
                    qml.ControlledPhaseShift(phi=self.cp_odd_even, wires=[qubit, qubit + 1])

            # c. Second bipartite entanglement: shifted even-odd pairs: (1,2), (3,4), ..., and (n_qubits-1, 0)
            for qubit in range(1, self.n_qubits - 1, 2):
                qml.ControlledPhaseShift(phi=self.cp_shifted, wires=[qubit, qubit + 1])
            # Add cyclic connection for the last qubit with the first
            qml.ControlledPhaseShift(phi=self.cp_shifted, wires=[self.n_qubits - 1, 0])

            # d. Apply RX rotations (next 10 features of the round)
            for qubit in range(self.n_qubits):
                angle = self.beta * x[base_idx + self.n_qubits + qubit]
                qml.RX(phi=angle, wires=qubit)

            # e. Intra-round global all-to-all CP entanglement layer
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_global, wires=[i, j])

        # Step 3: Final global all-to-all CP entanglement layer
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_global, wires=[i, j])
