import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class IterativeDualPermutationWithReuploadingGlobalLayeredFeatureMap(BaseFeatureMap):
    """Iterative Dual-Permutation with Reuploading Global Layered Feature Map.

    This feature map partitions an 80-dimensional input (obtained via PCA) into 8 segments, each of which
    is encoded into a 10-qubit circuit layer. Within each layer, the following operations are performed:

      1. U_R1(x^(l)): For each qubit j in the layer, three successive single-qubit rotations (R_z, R_x, R_y)
         are applied with rotation angles 2π * λ * x, where x corresponds to the j-th feature in the l-th segment.

      2. U_E1^(l): A local entanglement block is implemented as a ring of CNOT gates coupling adjacent qubits
         (using periodic boundary conditions) to capture local correlations.

      3. P^(l): A fixed permutation is applied by executing a cyclic permutation via a series of SWAP gates.

      4. U_R2(x^(l)): A reuploading stage that applies an additional R_z rotation on each qubit with the same
         feature-dependent angle, reinforcing the initial encoding.

      5. U_E2^(l): A secondary entanglement stage is applied via cross-connections (pairing qubit i with qubit
         (i+3) mod 10) to further mix the local information.

    After iterating over all 8 layers, a final global entanglement operator U_global is applied. This operator
    consists of an all-to-all network of controlled-phase gates that interlink all qubits, encouraging complex
    phase interference and ultimately enabling a highly expressive QSVM kernel:

         K(x,x') = |<0| U_global (∏_(l=1)^8 [ U_E2^(l) U_R2^(l)(x^(l)) P^(l) U_E1^(l) U_R1^(l)(x^(l)) ]) |0>|^2

    The scaling factor λ (default 1.0) allows adjustment of the encoding strength. Though the design is
    conceptually general, this implementation is executed on a 10-qubit simulator (with 10 qubits per layer).
    """
    def __init__(self, n_qubits: int = 10, n_layers: int = 8, lam: float = 1.0, global_phase: float = np.pi/4) -> None:
        """Initialize the Iterative Dual-Permutation with Reuploading Global Layered Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. For the 80-dimensional input, this is 10. Default is 10.
            n_layers (int, optional): Number of layers (segments). For an 80-dimensional input, this is 8. Default is 8.
            lam (float, optional): Scaling factor for the rotation angles. Default is 1.0.
            global_phase (float, optional): Fixed phase angle for the global entanglement operator. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits  # qubits per layer
        self.n_layers: int = n_layers
        self.lam: float = lam
        self.global_phase: float = global_phase
        self.total_features: int = self.n_layers * self.n_qubits  # Should be 80 for a PCA-reduced input

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Iterative Dual-Permutation with Reuploading Global Layered Feature Map.

        The circuit performs the following steps for each layer l (l=0,...,n_layers-1) using the corresponding 10 features:
          1. Apply U_R1: For each qubit j, perform R_z, R_x, and R_y rotations with angles 2π * λ * x_j.
          2. Apply U_E1: Implement a local entanglement block as a ring of CNOT gates linking each qubit to its neighbor.
          3. Apply P: Execute a fixed permutation by performing a series of SWAP gates to cyclically shift qubit states.
          4. Apply U_R2: Reupload the feature information via an additional R_z rotation on each qubit.
          5. Apply U_E2: Apply a secondary entanglement block using cross-connections (CNOTs with qubit i and (i+3) mod n_qubits).

        After processing all layers, a final global entanglement stage is applied using all-to-all controlled-phase gates.

        Args:
            x (np.ndarray): Input data vector of shape (total_features,). For default settings, expected shape is (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be {self.total_features}-dimensional, got {x.shape[0]}")

        two_pi = 2 * np.pi

        # Iterate over each layer
        for layer in range(self.n_layers):
            # Determine the segment of features for this layer
            start = layer * self.n_qubits
            end = start + self.n_qubits
            x_segment = x[start:end]

            # U_R1: Apply three successive fixed single-qubit rotations (R_z, R_x, R_y) on each qubit
            for qubit in range(self.n_qubits):
                angle = two_pi * self.lam * x_segment[qubit]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])

            # U_E1: Local entanglement block: Ring of CNOT gates coupling adjacent qubits
            for qubit in range(self.n_qubits):
                target = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, target])

            # P: Fixed permutation operator implemented as a cyclic permutation via SWAP gates
            # Here, we perform a cyclic left shift by swapping qubits sequentially
            for qubit in range(self.n_qubits - 1):
                qml.SWAP(wires=[qubit, qubit + 1])

            # U_R2: Reuploading stage: Apply an additional R_z rotation to re-embed the feature information
            for qubit in range(self.n_qubits):
                angle = two_pi * self.lam * x_segment[qubit]
                qml.RZ(phi=angle, wires=[qubit])

            # U_E2: Secondary entanglement block using cross-connections (pair qubit i with (i+3) mod n_qubits)
            for qubit in range(self.n_qubits):
                target = (qubit + 3) % self.n_qubits
                qml.CNOT(wires=[qubit, target])

        # Final Global Entanglement: All-to-all network of controlled-phase gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.global_phase, wires=[i, j])
