import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RefinedSequentialGlobalFeatureMapWithInterleavedCNOTSWAPLayers(BaseFeatureMap):
    """
    Refined Sequential Global Feature Map with Interleaved CNOT-SWAP Layers

    This feature map partitions an 80-dimensional input into 8 groups of 10 features, each corresponding to a 10-qubit system.
    For each layer (l = 1, 2, ..., 8):
      - If l is odd, apply RY rotations to each qubit with angles equal to π times the corresponding feature value.
      - If l is even, apply RZ rotations to each qubit with angles equal to 2π times the corresponding feature value.
      - Next, apply an all-to-all Controlled Phase (CP) entanglement layer where every pair of qubits (i, j) with i < j undergoes a ControlledPhaseShift
        with a fixed phase (cp_phase).
      - Then, apply a cyclic CNOT chain in a ring topology, i.e. each qubit i controls qubit (i+1) mod n_qubits.
      - Finally, apply a cyclic SWAP chain that alternates its pairing pattern between layers:
            * For odd layers: fixed pairs (0,1), (2,3), (4,5), (6,7), (8,9).
            * For even layers: shifted pairs (1,2), (3,4), (5,6), (7,8), (9,0).

    The overall unitary implemented by the feature map is:
      U(x) = ∏[l=1 to 8] [ (⊗[i=1 to 10] R_l(θ_{l,i})) · (∏_{i<j} CP_{ij}) · (∏_{i} CNOT_{i,(i+1) mod 10}) · (SWAP chain) ].
    """
    def __init__(self, n_qubits: int, cp_phase: float = np.pi/4) -> None:
        """Initialize the refined feature map.

        Args:
            n_qubits (int): Number of qubits. For this feature map, it is expected to be 10 (corresponding to 80 input features).
            cp_phase (float, optional): Fixed phase angle for the all-to-all ControlledPhaseShift gate. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_phase: float = cp_phase
        self.n_layers: int = 8  # Since 80 features are partitioned into 8 layers of 10 features each

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the refined sequential global feature map with interleaved CNOT-SWAP layers.

        The circuit processes 80-dimensional input data (8 layers with 10 features each) as follows:
          1. For each layer:
             - Apply single-qubit rotation gates: RY for odd layers (angle = π * feature) and RZ for even layers (angle = 2π * feature).
             - Apply an all-to-all ControlledPhaseShift entanglement layer across every pair of qubits.
             - Apply a cyclic CNOT chain linking each qubit to its neighbor in a ring topology.
             - Apply a cyclic SWAP chain with an alternating pairing pattern to enhance feature mixing:
                 * Odd layers use fixed adjacent pairs: (0,1), (2,3), (4,5), (6,7), (8,9).
                 * Even layers use a shifted pairing: (1,2), (3,4), (5,6), (7,8), (9,0).

        Args:
            x (np.ndarray): Input data array of shape (80,) with values in [0.0, 1.0].

        Raises:
            ValueError: If the input data does not have the expected dimension.
        """
        expected_dim: int = self.n_layers * self.n_qubits
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data must be {expected_dim}-dimensional, but got {x.shape[0]}.")

        # Process each of the 8 layers sequentially
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits

            # Apply the rotation block
            if (layer + 1) % 2 == 1:  # Odd layer: use RY rotations with angle = π * feature
                for qubit in range(self.n_qubits):
                    angle = np.pi * x[start_idx + qubit]
                    qml.RY(phi=angle, wires=qubit)
            else:  # Even layer: use RZ rotations with angle = 2π * feature
                for qubit in range(self.n_qubits):
                    angle = 2 * np.pi * x[start_idx + qubit]
                    qml.RZ(phi=angle, wires=qubit)

            # Apply the all-to-all Controlled Phase (CP) entanglement layer
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

            # Apply the cyclic CNOT chain in a ring topology
            for i in range(self.n_qubits):
                control_qubit = i
                target_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[control_qubit, target_qubit])

            # Apply the cyclic SWAP chain with alternating pairing patterns
            if (layer + 1) % 2 == 1:
                # Odd layers: fixed adjacent pairs (0,1), (2,3), (4,5), (6,7), (8,9)
                swap_pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
            else:
                # Even layers: shifted pairs (1,2), (3,4), (5,6), (7,8), (9,0)
                swap_pairs = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 0)]

            for pair in swap_pairs:
                qml.SWAP(wires=list(pair))
