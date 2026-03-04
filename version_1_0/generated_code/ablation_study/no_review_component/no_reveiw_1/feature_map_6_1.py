import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedPermutationDualEntanglementGlobalLayeredFeatureMap(BaseFeatureMap):
    """Interleaved Permutation & Dual-Entanglement Global Layered Feature Map.

    This feature map partitions the 80-dimensional input (after PCA reduction) into 8 segments of 10 features each.
    Each segment is processed by a dedicated 10-qubit layer. In every layer, the following sequence of operations is applied:
      1. U_R^(l)(x): For each qubit j in the layer, three sequential rotations are applied:
           - R_z with angle = 2π * x
           - R_x with angle = 2π * x
           - R_y with angle = 2π * x
         where x is the corresponding feature value in the segment.
      2. U_E1^(l): A first entanglement stage implemented as a ring of CNOT gates connecting adjacent qubits, which fuses local information.
      3. P^(l): A fixed permutation operator that reorders the qubits:
           - In even-indexed layers (starting at 0), a circular shift is applied via sequential SWAP gates.
           - In odd-indexed layers, a reversal of the qubit order is implemented using pairwise SWAP gates.
      4. U_E2^(l): A secondary entanglement stage where each qubit i is paired with qubit ((i+3) mod 10) via a CNOT gate, introducing cross-connections.

    After processing all 8 layers, a global entanglement stage U_global is applied across the 10 qubits using all-to-all controlled-phase gates
    (with a fixed phase shift) to capture global inter-feature relationships.

    The overall circuit transformation is given by:
      U(x) = U_global · [∏_(l=1)^8 ( U_E2^(l) · P^(l) · U_E1^(l) · U_R^(l)(x^(l)) )]
    which supports a kernel evaluation of the form:
      K(x,x') = |⟨0| U†(x') U(x) |0⟩|^2

    Note: This implementation is designed to be executed on a 10-qubit simulator.
    """
    def __init__(self, n_qubits: int = 10, num_layers: int = 8, global_ent_angle: float = np.pi/4) -> None:
        """Initialize the Interleaved Permutation & Dual-Entanglement Global Layered Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            num_layers (int, optional): Number of layers (segments). For an 80-dimensional input, default is 8.
            global_ent_angle (float, optional): Fixed phase angle for the global entanglement stage. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.total_features: int = self.n_qubits * self.num_layers
        self.global_ent_angle: float = global_ent_angle

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Interleaved Permutation & Dual-Entanglement Global Layered Feature Map.

        Args:
            x (np.ndarray): Input data vector of shape (total_features,). For default parameters, this should be (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be {self.total_features}-dimensional, got {x.shape[0]}")

        two_pi = 2 * np.pi

        # Process each layer/segment
        for layer in range(self.num_layers):
            # Extract current segment of features (10 features per layer)
            start = layer * self.n_qubits
            end = start + self.n_qubits
            segment = x[start:end]

            # 1. U_R^(l)(x): Apply sequential rotations (R_z, R_x, R_y) on each qubit
            for qubit in range(self.n_qubits):
                angle = two_pi * segment[qubit]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])

            # 2. U_E1^(l): First entanglement stage - ring of CNOT gates connecting adjacent qubits
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])

            # 3. P^(l): Fixed permutation operator
            if layer % 2 == 0:
                # Even-indexed layer: Apply circular shift using sequential SWAP gates
                for qubit in range(self.n_qubits - 1):
                    qml.SWAP(wires=[qubit, qubit + 1])
            else:
                # Odd-indexed layer: Apply reversal of qubit order using pairwise SWAP gates
                for qubit in range(self.n_qubits // 2):
                    qml.SWAP(wires=[qubit, self.n_qubits - 1 - qubit])

            # 4. U_E2^(l): Secondary entanglement stage - pair qubit i with qubit ((i+3) mod n_qubits) using CNOT gates
            for qubit in range(self.n_qubits):
                target = (qubit + 3) % self.n_qubits
                qml.CNOT(wires=[qubit, target])

        # Final U_global: All-to-all global entanglement using controlled-phase gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.global_ent_angle, wires=[i, j])
