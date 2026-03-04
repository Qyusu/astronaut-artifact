import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveButterflyEntanglementMap(BaseFeatureMap):
    """Adaptive Butterfly Entanglement Map feature map.
    
    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state by first partitioning
    the features into clusters using advanced (simulated) adaptive cyclic permutations. These permutations
    are intended to mimic offline clustering based on multi-order correlation metrics and are continuously
    updated to reflect hardware connectivity and real-time error calibration data.
    
    Each qubit (in a default 10-qubit circuit) encodes its assigned subset of features using fixed, alternating
    RX and RZ rotations (with angles given by a linear mapping: angle = scale * feature_value), thereby
    preserving the intrinsic structure of the input data through non-trainable encoding.
    
    The entanglement procedure is carried out in three stages per layer:
      1. Local Chain Entanglement: A sequence of CNOT gates between adjacent qubits to capture nearest-neighbor
         correlations.
      2. Butterfly Entanglement: A tree-like, multi-qubit connectivity pattern implemented via CZ gates that pairs
         qubits across the register, emulating a butterfly (or tree) structure for efficient, parallelized
         correlation propagation.
      3. Global Star Entanglement: A designated hub qubit (default index 0) entangles with all other qubits via CZ
         gates, fusing the state of the entire register to capture higher-order, multi-qubit interactions.
    
    Overall, the circuit for each layer (l) is conceptually given by:
      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_star^(l) • U_butterfly^(l) • U_chain^(l) • ∏ᵢ₌₁¹⁰ ∏ⱼ∈Aᵢ^(l) R(α₍ij₎ xⱼ) ] |0⟩,
    with the quantum kernel defined as K(x,x') = |⟨Φ(x)|Φ(x')⟩|².
    
    Args:
        n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
        num_layers (int): Number of layers in the circuit (default: 2).
        scale (float): Scaling factor for mapping input features to rotation angles (default: np.pi).
        hub_qubit (int): Index of the hub qubit for global star entanglement (default: 0).
        seed (int): Seed for reproducible adaptive cyclic permutations of feature clusters (default: 42).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi, hub_qubit: int = 0, seed: int = 42) -> None:
        """Initialize the Adaptive Butterfly Entanglement Map.
        
        Args:
            n_qubits (int): Number of qubits; the 80 features must be evenly divisible by n_qubits.
            num_layers (int): Number of encoding layers in the circuit.
            scale (float): Scaling factor for converting feature values to rotation angles.
            hub_qubit (int): The designated qubit for global star-network entanglement.
            seed (int): Seed for reproducible adaptive cyclic permutation of feature clusters.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("For AdaptiveButterflyEntanglementMap, 80 must be divisible by n_qubits.")
        self.group_size: int = 80 // self.n_qubits
        self.num_layers: int = num_layers
        self.scale: float = scale

        if not (0 <= hub_qubit < self.n_qubits):
            raise ValueError("hub_qubit must be between 0 and n_qubits - 1.")
        self.hub_qubit: int = hub_qubit

        # Precompute adaptive cyclic permutations for feature grouping for each layer using the provided seed
        self.layer_feature_indices = []
        rng = np.random.RandomState(seed)
        for _ in range(self.num_layers):
            permutation = rng.permutation(80)  # Simulated adaptive clustering
            self.layer_feature_indices.append(permutation)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Butterfly Entanglement Map.
        
        The 80-dimensional input vector is partitioned into clusters for each qubit based on a
        precomputed adaptive cyclic permutation (simulating advanced clustering). Each qubit encodes
        its assigned features using fixed, alternating RX and RZ rotations with angles computed as:
            angle = scale * feature_value.
        
        Following feature encoding, entanglement is applied in three stages:
          1. Local Chain Entanglement: Sequential CNOT gates between adjacent qubits.
          2. Butterfly Entanglement: A tree-like entanglement pattern using CZ gates that pairs qubits across
             the register (e.g., pairing qubit i with qubit i + n_qubits/2, and additionally pairing select
             qubits to enhance connectivity).
          3. Global Star Entanglement: CZ gates connecting a designated hub qubit with all other qubits.
        
        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        for layer in range(self.num_layers):
            # Retrieve the adaptive cyclic permutation for the current layer
            perm = self.layer_feature_indices[layer]
            
            # Feature Encoding: assign each qubit a cluster of features and apply alternating rotations
            for qubit in range(self.n_qubits):
                start_idx: int = qubit * self.group_size
                end_idx: int = start_idx + self.group_size
                feature_indices = perm[start_idx:end_idx]
                
                for idx, feat_idx in enumerate(feature_indices):
                    angle: float = self.scale * x[feat_idx]
                    if idx % 2 == 0:
                        qml.RX(phi=angle, wires=[qubit])
                    else:
                        qml.RZ(phi=angle, wires=[qubit])
            
            # Entanglement Stage 1: Local Chain Entanglement using CNOT gates between adjacent qubits
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            
            # Entanglement Stage 2: Butterfly Entanglement using a tree-like CZ connectivity pattern
            # For even number of qubits, pair qubits in the two halves
            for i in range(self.n_qubits // 2):
                qml.CZ(wires=[i, i + self.n_qubits // 2])
            # Additional butterfly pairing: connect qubits from the first half to shifted qubits in the second half
            for i in range(self.n_qubits // 2 - 1):
                if (i + self.n_qubits // 2 + 1) < self.n_qubits:
                    qml.CZ(wires=[i, i + self.n_qubits // 2 + 1])
            
            # Entanglement Stage 3: Global Star Entanglement connecting the hub qubit with all others via CZ gates
            for q in range(self.n_qubits):
                if q != self.hub_qubit:
                    qml.CZ(wires=[self.hub_qubit, q])
