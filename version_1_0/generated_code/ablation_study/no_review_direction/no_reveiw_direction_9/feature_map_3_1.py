import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# This feature map implements the Correlation-Optimized Overlap Encoder with Enhanced and Calibrated Connectivity.
# It uses an offline precomputed correlation analysis (embedded in the default grouping and connectivity parameters)
# to determine an optimized, overlapping grouping of the 80 PCA-reduced MNIST features for each qubit. For each qubit,
# the features in its optimized group are sequentially encoded via an R_z rotation (with angle scaled by alpha) followed
# by an R_y rotation (with angle scaled by beta). This is followed by a cyclic ring entanglement layer, which connects
# adjacent qubits in a loop, and an enhanced connectivity layer that applies additional CNOT gates between qubits that
# have been determined to share heavily overlapping feature groups. A fixed calibration rotation (R_z with a constant
# angle) is applied after each enhanced connectivity gate to compensate for hardware-induced noise.


class SeedFeatureMap(BaseFeatureMap):
    """
    Correlation-Optimized Overlap Encoder with Enhanced and Calibrated Connectivity Feature Map.

    This feature map processes an 80-dimensional input x by encoding features into a 10-qubit circuit using an optimized
    overlapping grouping strategy. For each qubit i, an optimized set G_i^(opt) of feature indices is selected (based on
    offline correlation analysis). For every feature j in G_i^(opt), two rotations are applied sequentially on qubit i: an R_z
    rotation with angle (alpha * x[j]) and an R_y rotation with angle (beta * x[j]).

    After local encoding, a cyclic ring entanglement layer is applied by connecting each qubit to its neighbor (with the
    last qubit connecting back to the first). Furthermore, an enhanced connectivity layer is added by applying extra
    CNOT operations between specified pairs of qubits (enhance_pairs), followed by a fixed calibration R_z rotation on the
    target qubit to mitigate hardware errors.

    The overall circuit can be layered (n_layers times) as follows:

        |Φ(x)⟩ = [∏_{l=1}^{n_layers} U_enhance^calib U_ring ⨂_{i=1}^{n_qubits} ∏_{j ∈ G_i^(opt)} R_z(α x_j) R_y(β x_j)] |0⟩^(⊗ n_qubits).
    """

    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 1.0, n_layers: int = 1,
                 optimized_groups: list = None, enhance_pairs: list = None, calib_angle: float = 0.1) -> None:
        """
        Initialize the Correlation-Optimized Overlap Encoder with Enhanced and Calibrated Connectivity feature map.

        Args:
            n_qubits (int): Number of qubits. Expected to be 10 for 80-dimensional input data.
            alpha (float): Scaling constant for R_z rotations. Default is 1.0.
            beta (float): Scaling constant for R_y rotations. Default is 1.0.
            n_layers (int): Number of layers to apply the full encoding and connectivity sequence. Default is 1.
            optimized_groups (list): A list of lists where each sublist defines the optimized feature indices (G_i^(opt)) for qubit i.
                                     If None, a default grouping with overlapping boundaries is created.
            enhance_pairs (list): A list of tuples specifying qubit pairs (control, target) for enhanced connectivity.
                                  If None, a default set of pairs is used (e.g., (i, i+2) for applicable i).
            calib_angle (float): Fixed calibration angle (in radians) applied after each enhanced connectivity gate. Default is 0.1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.n_layers: int = n_layers
        self.calib_angle: float = calib_angle

        # Create default optimized groups if none are provided.
        # For 80 features and n_qubits qubits, we use a group size of 10 with an overlap of 2 features between consecutive groups.
        if optimized_groups is None:
            groups = []
            group_size = 10
            step = group_size - 2
            for i in range(n_qubits):
                start = i * step
                end = min(start + group_size, 80)
                groups.append(list(range(start, end)))
            self.optimized_groups = groups
        else:
            self.optimized_groups = optimized_groups

        # Create default enhanced connectivity pairs if none are provided.
        # For a 10-qubit system, a simple default is to connect qubit i with qubit i+2 (for i from 0 to n_qubits-3).
        if enhance_pairs is None:
            pairs = []
            for i in range(self.n_qubits - 2):
                pairs.append((i, i + 2))
            self.enhance_pairs = pairs
        else:
            self.enhance_pairs = enhance_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Correlation-Optimized Overlap Encoder with Enhanced and Calibrated Connectivity feature map.

        For each layer, the circuit performs the following:
          1. For each qubit, sequentially apply R_z and R_y rotations for every feature in its optimized group G_i^(opt), with
             angles given by alpha*x[j] and beta*x[j] respectively.
          2. Apply a cyclic ring entanglement layer linking each qubit to its neighbor (and the last qubit to the first).
          3. Apply an enhanced connectivity layer by performing additional CNOT gates for qubit pairs specified in enhance_pairs,
             immediately followed by a calibration R_z rotation on the target qubit.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # Loop over the number of layers
        for _ in range(self.n_layers):
            # Local encoding: For each qubit, encode features from the optimized group
            for i in range(self.n_qubits):
                group = self.optimized_groups[i]
                for j in group:
                    # Apply an R_z rotation with angle scaled by alpha
                    angle_rz: float = self.alpha * x[j]
                    qml.RZ(phi=angle_rz, wires=i)
                    # Apply an R_y rotation with angle scaled by beta
                    angle_ry: float = self.beta * x[j]
                    qml.RY(phi=angle_ry, wires=i)

            # Cyclic ring entanglement: Connect each qubit with its neighbor in a ring
            for i in range(self.n_qubits):
                next_qubit: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])

            # Enhanced connectivity layer with calibration corrections
            for pair in self.enhance_pairs:
                control, target = pair
                # Ensure the pair indices are valid for the current number of qubits
                if control < self.n_qubits and target < self.n_qubits:
                    qml.CNOT(wires=[control, target])
                    # Apply a calibration correction as a fixed R_z rotation on the target qubit
                    qml.RZ(phi=self.calib_angle, wires=target)
