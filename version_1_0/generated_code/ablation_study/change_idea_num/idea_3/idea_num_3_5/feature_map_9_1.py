import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ThresholdBasedOverlapWithUniformAlternation(BaseFeatureMap):
    """
    Threshold-Based Overlap with Uniform Alternation feature map.

    This feature map begins by reordering an 80-dimensional input vector using a PCA-based
    permutation so that strongly correlated features are grouped together. The reordered input is
    then partitioned into pairs such that each qubit is encoded via sequential R_z and R_y rotations,
    with each rotation angle computed as 2π times the normalized feature value. For each layer l,
    a threshold function δ(l) is computed from the variance (σ_l) of the corresponding block of features
    obtained using the standard non-overlapping segmentation (i.e. block size = 2*n_qubits).
    If σ_l exceeds a preset threshold τ, then δ(l)=1 and the layer adopts a one-feature overlap by
    shifting the segmentation window; otherwise δ(l)=0 and a standard non-overlapping assignment is used.

    Formally, for layer l and qubit q (with 1-indexing):
      if δ(l) = 0:
         f(l,q) = (l-1)*(2*n_qubits) + 2q - 1
      if δ(l) = 1:
         f(l,q) = (l-1)*(2*n_qubits - 1) + 2q - 1

    The qubit is rotated by:
         R_z(2π · x_{π(f(l,q))}) followed by R_y(2π · x_{π(f(l,q)+1)})

    After encoding, an entanglement operation E(l) is applied uniformly in an alternating fashion:
         E(l) = U_ring if l is odd (local ring entanglement via cyclic CNOTs),
         E(l) = U_global if l is even (global entanglement via a fully-connected CNOT network).

    The overall quantum state is given by:
         |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E(l) ⊗ ( ⨂₍q=1₎ⁿ ( R_z(2π · x_{π(f(l,q))})  R_y(2π · x_{π(f(l,q)+1)}) ) ) ] |0⟩.
    """

    def __init__(self, n_qubits: int = 10, L: int = None, tau: float = 0.1, permutation: np.ndarray = None) -> None:
        """
        Initialize the Threshold-Based Overlap with Uniform Alternation feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            L (int, optional): Total number of layers. Each layer encodes a set of feature pairs from the 80-dimensional input.
                               If None, it is computed as ceil(80/(2*n_qubits)). For 10-qubit systems, L defaults to 4.
            tau (float, optional): Pre-set threshold τ used to decide whether a layer adopts an overlapping segmentation.
                                     If the variance σ_l of a layer's block exceeds τ, then the layer uses a one-feature overlap.
                                     Default value is 0.1.
            permutation (np.ndarray, optional): A permutation array of length 80 that reorders the input features based on
                                                  a PCA transformation. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.tau = tau
        
        # Set the total number of layers; default to ceil(80 / (2*n_qubits))
        if L is None:
            self.L = int(np.ceil(80 / (2 * n_qubits)))
        else:
            self.L = L
        
        # Set the static PCA-based permutation (default to identity if not provided)
        if permutation is None:
            self.permutation = np.arange(80)
        else:
            if permutation.shape[0] != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Threshold-Based Overlap with Uniform Alternation feature map.

        The 80-dimensional input x is first reordered using the stored permutation. For each layer l (1-indexed), the
        corresponding block of features for non-overlapping segmentation is extracted from x_reordered. The block variance
        σ_l is computed; if σ_l > τ then we set δ(l)=1 (overlap), otherwise δ(l)=0 (non-overlap).

        For each qubit q (1-indexed) in layer l, the feature index (1-indexed) is defined as:
          - If δ(l)=0: f(l,q) = (l-1)*(2*n_qubits) + 2q - 1
          - If δ(l)=1: f(l,q) = (l-1)*(2*n_qubits - 1) + 2q - 1
        These indices are then converted to 0-indexed to fetch the rotation angles from x_reordered.

        After encoding, the entanglement operation is applied: odd layers use local ring entanglement (U_ring) and even
        layers use global entanglement (U_global).

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features = x.shape[0]
        # Reorder input features using the stored permutation
        x_reordered = x[self.permutation]
        
        for l in range(1, self.L + 1):
            # Determine start and end indices for the non-overlapping block (0-indexed) for layer l
            block_start = (l - 1) * (2 * self.n_qubits)
            block_end = block_start + 2 * self.n_qubits
            # Handle potential incomplete blocks
            block = x_reordered[block_start:block_end] if block_end <= total_features else np.pad(x_reordered[block_start:total_features], (0, block_end - total_features), constant_values=0.0)
            # Compute variance of the block
            sigma_l = np.var(block)
            # Set delta = 1 if variance exceeds threshold, else 0
            delta = 1 if sigma_l > self.tau else 0
            
            # Encode each qubit in layer l
            for q in range(1, self.n_qubits + 1):
                if delta == 0:
                    # Standard non-overlapping segmentation
                    index_1idx = (l - 1) * (2 * self.n_qubits) + 2 * q - 1
                else:
                    # Overlapping segmentation with one-feature overlap
                    index_1idx = (l - 1) * (2 * self.n_qubits - 1) + 2 * q - 1
                # Convert 1-indexed index to 0-indexed
                idx = index_1idx - 1
                angle_rz = 2 * np.pi * (x_reordered[idx] if idx < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx + 1] if (idx + 1) < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q - 1])
                qml.RY(phi=angle_ry, wires=[q - 1])
            
            # Apply entanglement operation for layer l
            if l % 2 == 1:
                # Odd layers: local ring entanglement via cyclic CNOT gates
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            else:
                # Even layers: global entanglement via fully-connected CNOT network
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
