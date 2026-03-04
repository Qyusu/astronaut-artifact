import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Deep-Stacked Hybrid Star-Ring Map with Tunable Fusion Weights feature map.

    This feature map splits the 80-dimensional input into eight non-overlapping blocks of 10 features each.
    Each block is encoded in a dual-layer strategy: the first layer applies RY rotations with angles computed via
    a linear calibration function f(x^(l)) = Var(x^(l)) + Median(x^(l)) + IQR(x^(l)) (with IQR being the
    interquartile range), and these angles are normalized by the maximum value across blocks plus a small
    constant ε to yield α_l and β_l for the first and second rotation layers respectively.
    A preset CNOT ladder is interleaved with the rotations to enhance local entanglement.
    The encoding is deep-stacked over three passes to emphasize discriminative features.
    Global entanglement is achieved using a hybrid topology: a star configuration linking a central representative
    qubit with each block’s representative is applied with weight λ, while a ring configuration connecting
    the representatives in a closed loop is applied with weight (1-λ).

    Note:
      - The input vector is expected to have 80 features.
      - This implementation is intended to run on a fixed 10-qubit register.
    """
    def __init__(self, n_qubits: int, c1: float = 1.0, c2: float = 1.0, fusion_weight: float = 0.5, epsilon: float = 1e-8, num_passes: int = 3) -> None:
        """Initialize the Deep-Stacked Hybrid Star-Ring Map with Tunable Fusion Weights feature map.

        Args:
            n_qubits (int): Number of qubits. Must be 10 for this feature map.
            c1 (float, optional): Scaling constant for the first RY rotation layer. Default is 1.0.
            c2 (float, optional): Scaling constant for the second RY rotation layer. Default is 1.0.
            fusion_weight (float, optional): Tunable weight parameter λ for the star configuration component (0 ≤ λ ≤ 1). Default is 0.5.
            epsilon (float, optional): Small constant to avoid division by zero. Default is 1e-8.
            num_passes (int, optional): Number of encoding repetitions (passes). Default is 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        if n_qubits != 10:
            raise ValueError("Deep-Stacked Hybrid Star-Ring Map requires exactly 10 qubits.")
        
        self.n_qubits: int = n_qubits
        self.input_dim: int = 80
        self.num_blocks: int = 8
        self.block_size: int = 10
        self.c1: float = c1
        self.c2: float = c2
        self.fusion_weight: float = fusion_weight
        self.epsilon: float = epsilon
        self.num_passes: int = num_passes

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Deep-Stacked Hybrid Star-Ring Map with Tunable Fusion Weights.

        The encoding process is as follows:
          1. Reshape the 80-dimensional input into 8 blocks of 10 features each.
          2. For each block l, compute the calibration value f(x^(l)) = Var(x^(l)) + Median(x^(l)) + IQR(x^(l)),
             where IQR is the difference between the 75th and 25th percentiles.
          3. Normalize the calibration values by dividing each by the maximum calibration value plus ε,
             and compute scaling factors:
                   α_l = c1 * f(x^(l)) / (max_k f(x^(k)) + ε)
                   β_l = c2 * f(x^(l)) / (max_k f(x^(k)) + ε)
          4. For num_passes times, process each block l via:
             a. First RY layer: Apply RY rotations on each of the 10 qubits with angle = α_l * feature value.
             b. Intra-block entanglement: Apply a CNOT ladder (qubit 0 → 1, 1 → 2, …, 8 → 9).
             c. Second RY layer: Apply RY rotations on each qubit with angle = β_l * feature value.
          5. Global entanglement via a hybrid star-ring topology with tunable fusion weights:
             - Star configuration: Connect a designated central representative qubit to each other representative
               using ControlledPhaseShift gates with phase φ = fusion_weight * π.
             - Ring configuration: Connect the representative qubits in a closed loop using ControlledPhaseShift gates
               with phase φ = (1 - fusion_weight) * π.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features, got {x.shape[0]}.")
        
        # Split the input into 8 blocks of 10 features each
        blocks = np.reshape(x, (self.num_blocks, self.block_size))
        
        # Compute calibration values for each block: f = Var + Median + IQR
        calibrations = []
        for block in blocks:
            var_val = np.var(block)
            median_val = np.median(block)
            iqr_val = np.percentile(block, 75) - np.percentile(block, 25)
            calibration = var_val + median_val + iqr_val
            calibrations.append(calibration)
        
        max_calibration = max(calibrations)
        
        # Compute scaling factors for each block
        alpha_list = []
        beta_list = []
        for cal in calibrations:
            alpha = self.c1 * cal / (max_calibration + self.epsilon)
            beta = self.c2 * cal / (max_calibration + self.epsilon)
            alpha_list.append(alpha)
            beta_list.append(beta)
        
        # Deep-stacked encoding: perform the encoding in num_passes passes
        for _ in range(self.num_passes):
            for l in range(self.num_blocks):
                block = blocks[l]
                # First RY rotation layer: encode features with scaling factor α_l
                for j in range(self.block_size):
                    angle = alpha_list[l] * block[j]
                    qml.RY(phi=angle, wires=[j])
                
                # Intra-block entanglement: CNOT ladder (qubit 0 -> 1, 1 -> 2, ..., 8 -> 9)
                for j in range(self.block_size - 1):
                    qml.CNOT(wires=[j, j + 1])
                
                # Second RY rotation layer: refine encoding with scaling factor β_l
                for j in range(self.block_size):
                    angle = beta_list[l] * block[j]
                    qml.RY(phi=angle, wires=[j])
        
        # Global entanglement: Hybrid Star-Ring topology with tunable fusion weights
        # Use qubits 1 to 8 as the representative qubits for the 8 blocks
        representatives = list(range(1, 9))
        
        # Star configuration: designate the first representative as the central node
        central = representatives[0]
        for rep in representatives[1:]:
            # Apply ControlledPhaseShift with phase weighted by fusion_weight
            qml.ControlledPhaseShift(phi=self.fusion_weight * np.pi, wires=[central, rep])
        
        # Ring configuration: connect representative qubits in a closed loop
        ring_weight = 1 - self.fusion_weight
        for i in range(len(representatives) - 1):
            qml.ControlledPhaseShift(phi=ring_weight * np.pi, wires=[representatives[i], representatives[i + 1]])
        # Close the ring by connecting the last representative to the first
        qml.ControlledPhaseShift(phi=ring_weight * np.pi, wires=[representatives[-1], representatives[0]])
