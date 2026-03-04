import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class VarianceWeightedGlobalEnhancementMap(BaseFeatureMap):
    """
    Variance-Weighted Global Enhancement Map feature map.

    This feature map processes an 80-dimensional input that is first reordered using a PCA-based permutation to group
    features that are highly correlated and exhibit substantial variance. The reordered features are then partitioned
    into non-overlapping pairs so that each qubit consistently encodes two features via sequential R_z and R_y rotations,
    with rotation angles given by 2π times the normalized feature values.

    In each block (where a block corresponds to 2 * n_qubits features), a static ring-based local entanglement pattern
    (implemented via cyclic CNOT gates) is applied across all qubits. Additionally, for each block, the average variance
    (σ_b) of its features is computed. An adaptive threshold τ is provided (or computed as the median of the block variances
    if not specified). If σ_b exceeds τ, a global entanglement operator (a fully-connected CNOT network) is applied immediately
    after the local entanglement for that block. This mechanism dynamically enhances long-range correlations in the blocks
    with the most informative (high variance) PCA components.

    The overall circuit is defined as:
      |Φ(x)⟩ = ∏_{b=1}^{B} [ U_ring · U_global^(δ(σ_b)) · ⨂_{q=1}^{n} ( R_z(2π · x_{π(2q-1+f(b))}) R_y(2π · x_{π(2q+f(b))}) ) ] |0⟩,
    where f(b) = (b-1) * (2 * n_qubits) is the feature offset for block b, δ(σ_b) = 1 if σ_b > τ and 0 otherwise,
    and B is the number of blocks (with B = floor(80 / (2 * n_qubits))).
    """

    def __init__(self, n_qubits: int = 10, tau: float = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Variance-Weighted Global Enhancement Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            tau (float, optional): Adaptive threshold for applying global entanglement. If None, it will be computed as the
                                     median of the block variances from the input sample.
            permutation (np.ndarray, optional): A permutation array of length 80 to reorder the input features based on a PCA
                                                  transformation. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        # Each block uses 2 * n_qubits features; with 80 features, calculate number of blocks (B)
        self.blocks = int(np.floor(80 / (2 * n_qubits)))
        
        # Store the threshold tau (if provided); otherwise it will be computed adaptively
        self.tau = tau
        
        # Set the static PCA-based permutation; default is identity
        if permutation is None:
            self.permutation = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Variance-Weighted Global Enhancement Map feature map.

        The 80-dimensional input vector x is first reordered using the provided permutation. It is then partitioned into
        blocks of 2 * n_qubits features. For each block b:
          1. Each qubit q is encoded via sequential rotations:
             - R_z rotation with angle 2π * x_{π(2q-1 + f(b))}
             - R_y rotation with angle 2π * x_{π(2q + f(b))}
             where f(b) = b * (2 * n_qubits) (using 0-indexed block numbering).
          2. A local ring entanglement is applied via cyclic CNOT operations.
          3. The variance σ_b of the block is computed.
          4. An adaptive threshold τ is defined: if self.tau is None, τ is set to the median of all block variances; otherwise, τ = self.tau.
          5. If σ_b > τ, a global entanglement operator (fully-connected CNOT network) is applied immediately after the local entanglement.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features = x.shape[0]
        # Reorder input features using the static PCA-derived permutation
        x_reordered = x[self.permutation]

        # First, compute block variances for all blocks (classical computation)
        block_variances = []
        for b in range(self.blocks):
            offset = b * (2 * self.n_qubits)
            # Get block features and pad if necessary
            block = x_reordered[offset: offset + (2 * self.n_qubits)]
            if len(block) < (2 * self.n_qubits):
                # Pad with zeros if block is incomplete
                block = np.pad(block, (0, (2 * self.n_qubits) - len(block)), constant_values=0.0)
            # Compute variance for the block
            sigma_b = np.var(block)
            block_variances.append(sigma_b)

        # Determine the adaptive threshold (tau) if not provided
        if self.tau is None and len(block_variances) > 0:
            tau_value = np.median(block_variances)
        else:
            tau_value = self.tau if self.tau is not None else 0.0

        # Now, process each block and apply the corresponding gates
        for b in range(self.blocks):
            offset = b * (2 * self.n_qubits)
            # Dual-axis encoding for each qubit in block b
            for q in range(self.n_qubits):
                idx_rz = offset + 2 * q
                idx_ry = idx_rz + 1
                angle_rz = 2 * np.pi * (x_reordered[idx_rz] if idx_rz < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx_ry] if idx_ry < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q])
                qml.RY(phi=angle_ry, wires=[q])
            
            # Apply local ring entanglement: cyclic CNOT connectivity
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])
            
            # If the block's variance exceeds the threshold, apply global entanglement
            if block_variances[b] > tau_value:
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
