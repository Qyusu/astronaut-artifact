import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AnchorBasedGlobalConnectionsWithAdaptivePiecewiseScalingFeatureMap(BaseFeatureMap):
    """
    Anchor-Based Global Connections with Adaptive Piecewise Scaling feature map.

    This feature map processes an 80-dimensional PCA-reduced input by partitioning it into eight blocks,
    each containing 10 features. Each feature is first normalized using fixed min–max normalization
    (using provided minimum and maximum values). Then, an adaptive piecewise linear scaling function
    g(x) is applied to map the normalized feature to a rotation angle for an RY gate. The scaling is defined as:

         g(x) = { 2π * x,    if x ≤ q
                  1.8π * x,  if x > q }

    where q is a threshold parameter determined offline from the dataset.

    Within each block, after applying the RY rotations on the 10 qubits, an intra-block entanglement
    is induced via a fixed CNOT ladder to capture robust local correlations. To further integrate
    these local features into a global representation without over-entangling the circuit, a global
    entanglement layer is applied. This layer interconnects a predefined set of anchor qubits (e.g.,
    selected from blocks 3 and 7) using a cyclic layer of Controlled-Z (CZ) gates. Optionally,
    an error mitigation layer (e.g., Bit Flip Tolerance) can be applied after state preparation to
    enhance noise resilience.

    The overall circuit is given by:

      Φ(x) = E_{CZ}^{anchor} \Big( \bigotimes_{l=1}^{8} \Big[ E_{CNOT}^{(l)} \cdot \bigotimes_{j=1}^{10} R_y\Big(g(x_{10(l-1)+j})\Big) \Big] \Big) |0\rangle^{\otimes 10}

    where g(x)= { 2π * x if x ≤ q, 1.8π * x if x > q } and the input x is an 80-dimensional vector.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 num_blocks: int = 8,
                 normalization_min: float = 0.0,
                 normalization_max: float = 1.0,
                 threshold_q: float = 0.7,
                 anchor_wires: list = None,
                 apply_error_mitigation: bool = False) -> None:
        """
        Initialize the Anchor-Based Global Connections with Adaptive Piecewise Scaling feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            num_blocks (int, optional): Number of blocks to partition the input. Default is 8 (i.e., 80 features total).
            normalization_min (float, optional): Minimum value for fixed min–max normalization. Default is 0.0.
            normalization_max (float, optional): Maximum value for fixed min–max normalization. Default is 1.0.
            threshold_q (float, optional): Threshold parameter q for the adaptive piecewise scaling function.
                                           Features ≤ q are scaled by 2π, and those > q by 1.8π. Default is 0.7.
            anchor_wires (list, optional): List of qubit indices to be used as anchors for global entanglement.
                                           If None, a default of [2, 7] is used.
            apply_error_mitigation (bool, optional): Whether to apply an optional fixed error mitigation layer.
                                                     Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_blocks: int = num_blocks
        self.normalization_min: float = normalization_min
        self.normalization_max: float = normalization_max
        self.threshold_q: float = threshold_q
        self.apply_error_mitigation: bool = apply_error_mitigation

        if self.normalization_max == self.normalization_min:
            raise ValueError("normalization_max and normalization_min must be different.")

        # Ensure that total number of features equals 80
        if self.n_qubits * self.num_blocks != 80:
            raise ValueError(f"Invalid configuration: n_qubits * num_blocks must equal 80. Received {self.n_qubits} * {self.num_blocks} != 80.")

        # Set default anchor wires if not provided
        if anchor_wires is None:
            # Default anchors, e.g., chosen to represent blocks 3 and 7
            self.anchor_wires = [2, 7]
        else:
            self.anchor_wires = anchor_wires

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Anchor-Based Global Connections with Adaptive Piecewise Scaling feature map.

        The circuit performs the following steps:
          1. Partition the 80-dimensional input into blocks of 10 features and apply fixed min–max normalization.
          2. For each feature, compute the rotation angle using the adaptive piecewise scaling function g(x):
                 if normalized_value ≤ threshold_q: theta = 2π * normalized_value
                 else:                          theta = 1.8π * normalized_value
          3. Apply an RY rotation with the computed angle on the corresponding qubit.
          4. Apply an intra-block entanglement layer using a CNOT ladder across adjacent qubits.
          5. After processing all blocks, apply a global entanglement layer by cyclically interconnecting the
             specified anchor qubits via Controlled‑Z (CZ) gates.
          6. Optionally, apply an error mitigation layer (e.g., Bit Flip Tolerance) as a fixed identity operation.

        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        # Process each block sequentially
        for block in range(self.num_blocks):
            # For the current block, process each of the 10 features
            for qubit in range(self.n_qubits):
                feature_index: int = block * self.n_qubits + qubit
                # Apply fixed min–max normalization
                normalized_value: float = (x[feature_index] - self.normalization_min) / (self.normalization_max - self.normalization_min)

                # Apply the adaptive piecewise scaling function g(x)
                if normalized_value <= self.threshold_q:
                    theta: float = 2 * np.pi * normalized_value
                else:
                    theta: float = 1.8 * np.pi * normalized_value

                # Apply the RY rotation on the corresponding qubit
                qml.RY(phi=theta, wires=[qubit])
            
            # Apply intra-block entanglement: CNOT ladder on adjacent qubits
            for wire in range(self.n_qubits - 1):
                qml.CNOT(wires=[wire, wire + 1])

        # Apply global anchor-based entanglement using a cyclic layer of CZ gates
        num_anchors = len(self.anchor_wires)
        if num_anchors > 1:
            for i in range(num_anchors):
                j = (i + 1) % num_anchors
                qml.CZ(wires=[self.anchor_wires[i], self.anchor_wires[j]])

        # Optional error mitigation layer (e.g., Bit Flip Tolerance) as a placeholder
        if self.apply_error_mitigation:
            for qubit in range(self.n_qubits):
                qml.Identity(wires=[qubit])
