import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridAdaptiveStarChainFeatureMap(BaseFeatureMap):
    """Hybrid Adaptive Star-Chain Feature Map with Refined Calibration.

    This feature map divides an 80-dimensional PCA-reduced input into 8 sequential blocks (layers) of 10 features each.
    For each block j (j = 1,...,8), every qubit is encoded via an R_y rotation with an angle computed as:

        angle = α_j * π * x

    where α_j is a block-specific scaling factor determined offline using higher-moment statistics for refined calibration.
    Immediately following the local encoding in each block, chain entanglement is established using sequential CNOT gates
    connecting adjacent qubits (from qubit 0 to qubit 9). In the 3rd and 6th blocks (1-indexed), a fixed cyclic connection
    (CNOT from qubit 9 to qubit 0) is incorporated based on offline separability analysis.

    After processing all blocks, a final global entanglement layer is applied conditionally based on a precomputed
    separability metric S(x). If S(x) exceeds a threshold τ, a star topology (with qubit 0 as the hub connecting to
    all other qubits) is used; otherwise, a pure chain topology is applied. This conditional global entanglement
    allows the circuit to best aggregate local and global correlations based on input separability.

    An initial calibration phase via quantum process tomography and robust error mitigation strategies (e.g., Bit Flip
    Tolerance) are assumed to be performed offline to set the scaling factors and separability threshold.

    The overall circuit is described by:

        |Φ(x)⟩ = U_global^(cond) · ∏_(j=1)^8 [ U_chain^(j) · (∏_(i=0)^9 R_y(α_j · π · x_(10*j + i))) ] |0⟩^(⊗10)

    where for each block j:
        U_chain^(j) = (∏_(i=0)^8 CNOT(i, i+1)) × { CNOT(9, 0) if j ∈ {3,6} else I },
    and the conditional global entanglement is defined as:
        U_global^(cond) = U_star = (∏_(i=1)^9 CNOT(0, i))  if S(x) > τ,
                           or U_chain = (∏_(i=0)^8 CNOT(i, i+1)) otherwise.

    Note: Qubit indices in the code are 0-indexed.

    Parameters:
      - n_qubits (int): Number of qubits. Default is 10.
      - n_layers (int): Number of layers (blocks). Default is 8.
      - alpha_list (list of float): List of block-specific scaling factors [α₁, α₂, ..., α₈]. Default is [1.0]*8.
      - cyclic_blocks (list of int): 1-indexed layer numbers where a cyclic connection is applied. Default is [3, 6].
      - sep_threshold (float): Threshold τ for the separability metric S(x) to decide the global entanglement topology.
                                 Default is 0.5.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, alpha_list: list = None,
                 cyclic_blocks: list = None, sep_threshold: float = 0.5) -> None:
        """Initialize the Hybrid Adaptive Star-Chain Feature Map with Refined Calibration.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers (blocks). For an 80-dimensional input, default is 8.
            alpha_list (list of float): Block-specific scaling factors. If None, all are set to 1.0.
            cyclic_blocks (list of int): 1-indexed layer numbers where a cyclic connection is applied. Default is [3, 6].
            sep_threshold (float): Threshold for the separability metric to decide global entanglement topology.
                                     Default is 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.sep_threshold = sep_threshold

        if alpha_list is None:
            self.alpha_list = [1.0 for _ in range(n_layers)]
        else:
            if len(alpha_list) != n_layers:
                raise ValueError(f"alpha_list must have {n_layers} elements, but got {len(alpha_list)}")
            self.alpha_list = alpha_list

        if cyclic_blocks is None:
            self.cyclic_blocks = [3, 6]  # 1-indexed layers to apply cyclic connection
        else:
            self.cyclic_blocks = cyclic_blocks

        # Perform initial calibration phase (simulated here as a placeholder comment)
        # In practice, quantum process tomography and error mitigation strategies would be applied.
        self._calibrate()

    def _calibrate(self) -> None:
        """Simulate the calibration phase using quantum process tomography and error mitigation.
        This is a placeholder for actual calibration routines.
        """
        # Calibration procedures would be implemented here.
        # For demonstration purposes, we simply set a flag.
        self.calibrated = True

    def _compute_separability_metric(self, x: np.ndarray) -> float:
        """Compute a separability metric S(x) from the input vector.

        This function computes a simple surrogate separability metric.
        In practice, a more sophisticated metric using higher moments (e.g. skewness, kurtosis) would be used.

        Args:
            x (np.ndarray): The input data vector.

        Returns:
            float: The computed separability metric.
        """
        # For demonstration, use the standard deviation as a surrogate metric
        return np.std(x)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Hybrid Adaptive Star-Chain Feature Map with Refined Calibration.
        
        The input x is expected to be an 80-dimensional vector (n_layers * n_qubits features).
        For each layer (block):
          1. Apply local R_y rotations on each qubit with angle = α_j * π * x_feature,
             where x_feature is the corresponding feature from the block.
          2. Apply chain entanglement by sequentially applying CNOT gates connecting adjacent qubits (from qubit 0 to 9).
          3. In layers specified in cyclic_blocks (1-indexed), apply an additional cyclic CNOT from qubit 9 to qubit 0.
        After all layers are processed, compute the separability metric S(x) and conditionally apply the global entanglement layer:
          - If S(x) > sep_threshold, apply a star topology (U_star): connect qubit 0 to every other qubit via CNOT gates.
          - Otherwise, apply a pure chain topology (U_chain): sequential CNOT gates from qubit 0 to 9.
        
        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,), expected to be (80,).
        """
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")
        
        # Process each block (layer)
        for layer in range(self.n_layers):
            block_start = layer * self.n_qubits
            # Local encoding: Apply R_y rotations with block-specific scaling
            for qubit in range(self.n_qubits):
                feature_index = block_start + qubit
                angle = self.alpha_list[layer] * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=qubit)
            
            # Local chain entanglement: sequential CNOT gates connecting qubits 0 -> 1, 1 -> 2, ..., 8 -> 9
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Apply fixed cyclic connection in selected layers (using 1-indexed layer numbers)
            if (layer + 1) in self.cyclic_blocks:
                qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Compute the separability metric S(x)
        separability_metric = self._compute_separability_metric(x)
        
        # Conditional global entanglement layer
        if separability_metric > self.sep_threshold:
            # Apply star topology: connect qubit 0 to all other qubits
            for target in range(1, self.n_qubits):
                qml.CNOT(wires=[0, target])
        else:
            # Apply chain topology: sequential CNOTs across all qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
