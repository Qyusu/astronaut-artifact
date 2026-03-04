import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class NormalizedAdaptiveFeatureMapWithInterleavedAndExpandedEntanglement(BaseFeatureMap):
    """Normalized Adaptive Feature Map with Interleaved and Expanded Entanglement.

    This feature map allocates 80 normalized PCA features evenly across 8 layers using a cyclic permutation strategy. 
    For each layer l (0 ≤ l ≤ 7) and each qubit j (1 ≤ j ≤ 10), the feature is selected as:
        feature_index = (j - 1) * n_layers + l,
    which corresponds to the one-indexed formula (j-1)*8 + (l+1) when adjusted to zero-indexing.
    
    Each qubit is sequentially acted upon by an RZ gate followed by an RX gate, with the rotation angle given by
        angle = γ * x_feature,
    where the adaptive scaling factor γ is computed using normalized metrics as follows:
        γ = ( (σ(x)/σ_ref + range(x)/r_ref + median(x)/m_ref) ) / 3,
    with σ(x) denoting the standard deviation, range(x) = max(x) - min(x), and median(x) the median of the input,
    and where σ_ref, r_ref, and m_ref are fixed reference values provided from the training dataset.
    
    Intra-layer entanglement is implemented in two interleaved rounds of parallel CNOT gates: one round on disjoint pairs
    connecting the nearest neighbors for qubits in A = {1, 3, 5, 7, 9} (which correspond to wires {0, 2, 4, 6, 8} in 0-index),
    and a second round on disjoint pairs connecting the next-nearest neighbors for qubits in B = {2, 4, 6, 8} (wires {1, 3, 5, 7}).
    
    Global inter-layer entanglement is achieved via a primary inter-layer CNOT connecting the first qubit of
    consecutive layers and a secondary inter-layer CNOT (applied on even-numbered layers) connecting the second qubit.
    
    Note: Although the circuit is conceptually partitioned into 8 layers, it is executed sequentially on a fixed 10-qubit
    simulator via data reuploading.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8,
                 sigma_ref: float = 1.0, r_ref: float = 1.0, m_ref: float = 1.0) -> None:
        """Initialize the Normalized Adaptive Feature Map with Interleaved and Expanded Entanglement.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            n_layers (int, optional): Number of layers (data reuploading blocks). The input feature vector is expected
                                      to have length n_qubits * n_layers (80 features by default).
            sigma_ref (float, optional): Reference value for standard deviation normalization. Default is 1.0.
            r_ref (float, optional): Reference value for range normalization. Default is 1.0.
            m_ref (float, optional): Reference value for median normalization. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.sigma_ref: float = sigma_ref
        self.r_ref: float = r_ref
        self.m_ref: float = m_ref

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Normalized Adaptive Feature Map with Interleaved and Expanded Entanglement.

        Args:
            x (np.ndarray): Input data sample with shape (n_qubits * n_layers,).
        """
        expected_length: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, but got {x.shape[0]}.")
        
        # Compute statistical metrics from the input
        sigma_val: float = np.std(x)
        range_val: float = np.max(x) - np.min(x)
        median_val: float = np.median(x)
        
        # Compute adaptive scaling factor gamma using normalized metrics
        gamma: float = ((sigma_val / self.sigma_ref) + (range_val / self.r_ref) + (median_val / self.m_ref)) / 3.0
        
        # Process each layer sequentially (data reuploading)
        for layer in range(self.n_layers):
            # Data encoding: for each qubit j (1-indexed), determine the feature index and apply rotations
            for j in range(1, self.n_qubits + 1):
                feature_idx: int = (j - 1) * self.n_layers + layer
                angle: float = gamma * x[feature_idx]
                # Apply RZ rotation followed by RX rotation on the corresponding qubit (0-indexed)
                qml.RZ(phi=angle, wires=[j - 1])
                qml.RX(phi=angle, wires=[j - 1])
            
            # Intra-layer entanglement
            # Part 1: Parallel CNOTs on disjoint pairs for set A = {1, 3, 5, 7, 9} -> 0-index: {0, 2, 4, 6, 8}
            for a in [0, 2, 4, 6, 8]:
                if a + 1 < self.n_qubits:
                    qml.CNOT(wires=[a, a + 1])
            
            # Part 2: Parallel CNOTs on disjoint pairs for set B = {2, 4, 6, 8} -> 0-index: {1, 3, 5, 7}
            for b in [1, 3, 5, 7]:
                if b + 2 < self.n_qubits:
                    qml.CNOT(wires=[b, b + 2])
            
            # Inter-layer entanglement: apply if not the final layer
            if layer < self.n_layers - 1:
                # Primary inter-layer CNOT: connects the first qubit (q_1) of the current layer to that of the next layer
                qml.CNOT(wires=[0, 1])
                # Secondary inter-layer CNOT: for even-numbered layers (0-indexed even: 0, 2, 4, 6), connect the second qubit (q_2)
                if layer in {0, 2, 4, 6}:
                    qml.CNOT(wires=[1, 2])
