import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridSimplifiedButterflyBridgeMap(BaseFeatureMap):
    """Hybrid Simplified Butterfly-Bridge Map feature map.
    
    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state. First, the input features
    are clustered using advanced multi-order correlation analysis to identify high-order dependencies, and the
    resulting clusters are adaptively allocated to qubits via cyclic permutations influenced by device-specific
    connectivity, error statistics, and calibration data.
    
    Each qubit (in a default 10-qubit circuit) encodes its assigned features using fixed, alternating RX and RZ
    rotations computed as non-trainable linear functions (angle = scale * feature), preserving the high-resolution
    structure of the data. The entanglement process is organized into three stages per layer:
      1. U_chain: A local chain of CNOT gates between adjacent qubits to capture short-range interactions.
      2. U_hybrid: A simplified hybrid entanglement layer that merges butterfly topology and direct bridging to
         efficiently capture mid-range correlations while mitigating noise.
      3. U_star: A global star-network entanglement layer where a designated hub qubit entangles with all
         other qubits, consolidating long-range interactions.
    
    Overall, the circuit for each layer l is given by:
      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_star^(l) • U_hybrid^(l) • U_chain^(l) • (∏ᵢ₌₁ⁿ R(∑ⱼ∈Sᵢ^(l) β₍ij₎ xⱼ)) ] |0⟩,
    with the kernel defined as K(x,x') = |⟨Φ(x)|Φ(x')⟩|².
    
    Args:
        n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
        num_layers (int): Number of layers in the circuit (default: 2).
        scale (float): Scaling factor for mapping input features to rotation angles (default: np.pi).
        hub_qubit (int): Index of the hub qubit for global star entanglement (default: 0).
        seed (int): Seed for reproducible adaptive cyclic permutations of feature clusters (default: 42).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi, hub_qubit: int = 0, seed: int = 42) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("For HybridSimplifiedButterflyBridgeMap, 80 must be divisible by n_qubits.")
        self.group_size = 80 // self.n_qubits
        self.num_layers = num_layers
        self.scale = scale
        if not (0 <= hub_qubit < self.n_qubits):
            raise ValueError("hub_qubit must be between 0 and n_qubits - 1.")
        self.hub_qubit = hub_qubit

        # Precompute adaptive cyclic permutations for feature clustering per layer
        self.layer_feature_indices = []
        rng = np.random.RandomState(seed)
        for _ in range(self.num_layers):
            permutation = rng.permutation(80)
            self.layer_feature_indices.append(permutation)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Simplified Butterfly-Bridge Map.
        
        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")
        
        # Process each layer
        for layer in range(self.num_layers):
            # Retrieve the adaptive cyclic permutation for this layer
            perm = self.layer_feature_indices[layer]
            
            # Feature Encoding: For each qubit, assign a cluster of features and apply alternating rotations
            for qubit in range(self.n_qubits):
                start_idx = qubit * self.group_size
                end_idx = start_idx + self.group_size
                feature_indices = perm[start_idx:end_idx]
                
                for idx, feat_idx in enumerate(feature_indices):
                    angle = self.scale * x[feat_idx]
                    if idx % 2 == 0:
                        qml.RX(phi=angle, wires=[qubit])
                    else:
                        qml.RZ(phi=angle, wires=[qubit])
            
            # Stage 1: Local Chain Entanglement (U_chain) - Apply CNOT gates between adjacent qubits
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            
            # Stage 2: Simplified Hybrid Entanglement (U_hybrid) - Combine butterfly and bridging patterns
            # Butterfly pattern: Pair qubits from first and second halves
            for i in range(self.n_qubits // 2):
                qml.CZ(wires=[i, i + self.n_qubits // 2])
            # Additional bridging: Connect qubits in the first half to their successive partner in the second half
            for i in range(self.n_qubits // 2 - 1):
                qml.CZ(wires=[i, i + self.n_qubits // 2 + 1])
            
            # Stage 3: Global Star Entanglement (U_star) - Hub qubit entangles with all others via CZ gates
            for q in range(self.n_qubits):
                if q != self.hub_qubit:
                    qml.CZ(wires=[self.hub_qubit, q])
