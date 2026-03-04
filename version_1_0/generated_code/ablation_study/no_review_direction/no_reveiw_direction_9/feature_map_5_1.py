import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Interleaved Rotation Encoder with Extended Statistical Grouping feature map.

    This feature map encodes an 80-dimensional normalized input by first partitioning the features
    into extended, statistically optimized overlapping groups. Each qubit is assigned a group, and the
    encoding is performed using an interleaved rotation strategy:
      - For features with an odd index (j % 2 == 1): apply an R_y rotation (with angle β * x[j]) followed by an R_z rotation (with angle α * x[j]).
      - For features with an even index (j % 2 == 0): apply an R_z rotation (with angle α * x[j]) followed by an R_y rotation (with angle β * x[j]).

    After the data embedding, a cyclic ring entanglement layer is applied to connect each qubit with its neighbor
    (forming a ring topology), followed by an adaptive connectivity layer that entangles qubits whose extended
    feature groups have significant overlap (defined by a specified adaptive threshold).

    A Bit Flip Tolerance (BFT) error mitigation step is assumed to be performed as a fixed post-processing
    operation outside the quantum circuit.
    """

    def __init__(self,
                 n_qubits: int,
                 n_layers: int = 1,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 extended_groups: list = None,
                 extended_group_size: int = 10,
                 extended_group_overlap: int = 2,
                 adaptive_threshold: int = 2
                 ) -> None:
        """
        Initialize the Interleaved Rotation Encoder with Extended Statistical Grouping feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for an 80-dimensional input).
            n_layers (int): Number of layers in the circuit. Default is 1.
            alpha (float): Scaling constant for R_z rotations. Default is 1.0.
            beta (float): Scaling constant for R_y rotations. Default is 1.0.
            extended_groups (list): Optional pre-defined list of lists specifying the extended feature groups for each qubit.
                                    If None, groups are generated based on extended_group_size and extended_group_overlap.
            extended_group_size (int): Number of features in each qubit's extended group. Default is 10.
            extended_group_overlap (int): Overlap between consecutive groups. Default is 2.
            adaptive_threshold (int): Minimum number of common features between two qubit groups to trigger adaptive coupling. Default is 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.adaptive_threshold: int = adaptive_threshold

        # Generate default extended feature groups if not provided
        if extended_groups is None:
            groups = []
            step = extended_group_size - extended_group_overlap  # effective step size between groups
            for i in range(n_qubits):
                start = i * step
                end = start + extended_group_size
                if end > 80:
                    end = 80
                groups.append(list(range(start, end)))
            self.extended_groups = groups
        else:
            self.extended_groups = extended_groups

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Interleaved Rotation Encoder with Extended Statistical Grouping.

        Process for each layer:
          1. For each qubit i, iterate over its extended feature group G_ext_i and apply interleaved rotations:
             - If the feature index j is odd (j % 2 == 1): apply R_y(β * x[j]) followed by R_z(α * x[j]).
             - If the feature index j is even (j % 2 == 0): apply R_z(α * x[j]) followed by R_y(β * x[j]).
          2. Apply a cyclic ring entanglement layer using CNOT gates to connect each qubit with its adjacent neighbor (with the last
             qubit connecting back to the first).
          3. Apply an adaptive connectivity layer: for each pair of qubits whose extended groups have an overlap greater than or equal
             to the adaptive threshold, a CNOT gate is applied to entangle them.

        Note: A Bit Flip Tolerance (BFT) error mitigation step is assumed to be applied in post-processing.

        Args:
            x (np.ndarray): Input data array with shape (80,), with values normalized to [0, 1].
        """
        for layer in range(self.n_layers):
            # Step 1: Encode data on each qubit using interleaved rotations
            for i in range(self.n_qubits):
                for j in self.extended_groups[i]:
                    if j % 2 == 1:
                        # For features in odd positions: apply R_y then R_z
                        qml.RY(phi=self.beta * x[j], wires=[i])
                        qml.RZ(phi=self.alpha * x[j], wires=[i])
                    else:
                        # For features in even positions: apply R_z then R_y
                        qml.RZ(phi=self.alpha * x[j], wires=[i])
                        qml.RY(phi=self.beta * x[j], wires=[i])

            # Step 2: Cyclic ring entanglement - connect each qubit with its neighbor to form a ring
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])

            # Step 3: Adaptive connectivity layer - entangle qubits with significantly overlapping extended groups
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    overlap = len(set(self.extended_groups[i]).intersection(set(self.extended_groups[j])))
                    if overlap >= self.adaptive_threshold:
                        qml.CNOT(wires=[i, j])
