import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed


class AdaptiveHardwareGuidedCyclicPermutationMapWithEnhancedBridging(BaseFeatureMap):
    """
    Adaptive Hardware-Guided Cyclic Permutation Map with Enhanced Bridging feature map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state by first clustering
    the features via advanced offline analysis (simulated here by a pseudo-adaptive cyclic permutation).
    In each layer, the 80 features are partitioned into clusters and adaptively assigned to qubits according
    to a cyclic permutation strategy. Each qubit then encodes its allocated group of features using fixed,
    alternating RX and RZ rotations with rotation angles computed via a simple linear mapping
    (angle = scale * feature_value).

    The entanglement structure is hierarchically organized into four stages:
      1. Local Chain Entanglement (U_chain): A sequential chain of CNOT gates between adjacent qubits
         to capture short-range dependencies.
      2. Intermediate Bridge Entanglement (U_bridge): CZ gates applied between qubits separated by a gap of 2
         to link nearby clusters.
      3. Secondary Local Entanglement (U_extra): A reversed chain of CNOT gates for refining mid-range
         correlations.
      4. Global Star Entanglement (U_star): A designated hub qubit entangles with all other qubits via CZ gates
         to integrate global correlations.

    The overall circuit for each layer is given by:
      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_star^(l) • U_extra^(l) • U_bridge^(l) • U_chain^(l) • ∏ᵢ₌₁¹⁰ ∏ⱼ∈Aᵢ^(l) R(α₍ij₎ xⱼ) ] |0⟩,
    where Aᵢ^(l) denotes the set of feature indices assigned to qubit i in layer l. 

    Args:
        n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
        num_layers (int): Number of layers in the circuit (default: 2).
        scale (float): Scaling factor to map input features to rotation angles (default: np.pi).
        hub_qubit (int): Index of the qubit that serves as the hub in the global star entanglement (default: 0).
        seed (int): Seed for reproducible adaptive cyclic permutation of feature clusters (default: 42).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi, hub_qubit: int = 0, seed: int = 42) -> None:
        """Initialize the Adaptive Hardware-Guided Cyclic Permutation Map with Enhanced Bridging feature map.

        Args:
            n_qubits (int): Number of qubits to be used. The input of 80 features must be evenly divisible by n_qubits.
            num_layers (int): Number of encoding layers in the circuit.
            scale (float): Scaling factor for converting input features to rotation angles.
            hub_qubit (int): Qubit index designated as the hub for global star entanglement.
            seed (int): Seed for reproducible cyclic permutation of feature clusters.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("For AdaptiveHardwareGuidedCyclicPermutationMapWithEnhancedBridging, 80 must be divisible by n_qubits.")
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
            # Adaptive permutation: simulate hardware-guided ordering via a random permutation
            permutation = rng.permutation(80)  
            self.layer_feature_indices.append(permutation)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Hardware-Guided Cyclic Permutation Map with Enhanced Bridging.
        
        The input 80-dimensional vector is partitioned into clusters for each qubit based on a precomputed
        adaptive cyclic permutation for the current layer. Each qubit encodes its allocated features using
        alternating RX and RZ rotations. The rotation angle for each feature is computed as:
            angle = scale * feature_value
        
        After encoding, the circuit applies four entanglement stages sequentially in each layer:
          1. Local Chain Entanglement (U_chain): CNOT gates between adjacent qubits.
          2. Intermediate Bridge Entanglement (U_bridge): CZ gates linking qubits separated by a gap of 2.
          3. Secondary Local Entanglement (U_extra): A reversed chain of CNOT gates for additional local coupling.
          4. Global Star Entanglement (U_star): CZ gates connecting a designated hub qubit with all others.
        
        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")
        
        for layer in range(self.num_layers):
            # Retrieve the adaptive cyclic permutation for this layer
            perm = self.layer_feature_indices[layer]
            
            # Feature Encoding: assign clusters to qubits and apply alternating rotations
            for qubit in range(self.n_qubits):
                start = qubit * self.group_size
                end = start + self.group_size
                # Assign the feature indices for this qubit in the current layer
                feature_indices = perm[start:end]
                
                # Apply rotations for each feature in the assigned cluster
                for idx, feat_idx in enumerate(feature_indices):
                    angle = self.scale * x[feat_idx]
                    if idx % 2 == 0:
                        qml.RX(phi=angle, wires=[qubit])
                    else:
                        qml.RZ(phi=angle, wires=[qubit])
            
            # Entanglement Stage 1: Local Chain Entanglement (U_chain) using sequential CNOT gates
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            
            # Entanglement Stage 2: Intermediate Bridge Entanglement (U_bridge) using CZ gates between qubits separated by 2
            bridge_pairs = set()
            for q in range(self.n_qubits):
                target = (q + 2) % self.n_qubits
                pair = tuple(sorted((q, target)))
                bridge_pairs.add(pair)
            for pair in bridge_pairs:
                qml.CZ(wires=[pair[0], pair[1]])
            
            # Entanglement Stage 3: Secondary Local Entanglement (U_extra) using a reversed chain of CNOT gates
            for q in range(self.n_qubits - 1, 0, -1):
                qml.CNOT(wires=[q, q - 1])
            
            # Entanglement Stage 4: Global Star Entanglement (U_star) connecting the hub qubit with all others via CZ gates
            for q in range(self.n_qubits):
                if q != self.hub_qubit:
                    qml.CZ(wires=[self.hub_qubit, q])
