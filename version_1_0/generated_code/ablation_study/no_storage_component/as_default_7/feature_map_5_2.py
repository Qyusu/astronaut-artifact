import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class VariableInterLayerEntanglementMapWithAdaptiveBridgeSequencing(BaseFeatureMap):
    """Variable Inter-Layer Entanglement Map with Adaptive Bridge Sequencing feature map.
    
    This feature map takes an 80-dimensional PCA-reduced input and encodes it into a quantum state
    through a multi-layer process. First, the input features are partitioned into clusters using
    adaptive cyclic permutations, which are precomputed based on a provided seed to simulate
    advanced offline multi-order correlation analysis and hardware-guided adaptations.
    Each qubit (in a circuit with a default of 10 qubits) encodes its assigned feature cluster via
    fixed, alternating RX and RZ rotations. The rotation angles are determined by a simple linear
    mapping (angle = scale * feature_value). 
    
    The entanglement is applied in four adaptive stages per layer:
      1. Local Chain Entanglement (U_chain): A sequential chain of CNOT gates between adjacent qubits
         captures immediate feature interactions.
      2. Adaptive Bridge Entanglement (U_bridge): An enhanced CZ-based bridge stage that adapts its
         bridging pattern based on the layer index. For even layers, a simple zigzag (offset 2) pattern
         is applied; for odd layers, an additional bridging (offset 3) pattern is incorporated, simulating
         dual-CZ configurations and leveraging recent calibration data.
      3. Variable Local Entanglement (U_localVar): A reversed chain of CNOT gates further consolidates
         mid-range correlations.
      4. Global Star Entanglement (U_star): A designated hub qubit entangles with all other qubits via
         CZ gates to unify global interactions.
    
    The overall circuit for each layer is given by:
      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_star^(l) • U_localVar^(l) • U_bridge^(l,adaptive) • U_chain^(l) • ∏ᵢ₌₁¹⁰ R(∑_(j∈Sᵢ^(l)) β₍ij₎ xⱼ) ] |0⟩,
    where Sᵢ^(l) is the set of feature indices assigned to qubit i in layer l and β₍ij₎ are fixed coefficients.
    
    Args:
        n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
        num_layers (int): Number of layers in the circuit (default: 2).
        scale (float): Scaling factor to map input features to rotation angles (default: np.pi).
        hub_qubit (int): Index of the qubit used as the hub for the global star entanglement (default: 0).
        seed (int): Seed for reproducible adaptive cyclic permutation of feature clusters (default: 42).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi, hub_qubit: int = 0, seed: int = 42) -> None:
        """Initialize the Variable Inter-Layer Entanglement Map with Adaptive Bridge Sequencing.
        
        Args:
            n_qubits (int): Number of qubits; the 80 features must be evenly divisible by n_qubits.
            num_layers (int): Number of encoding layers to apply.
            scale (float): Scaling factor for converting input feature values to rotation angles.
            hub_qubit (int): The designated qubit for global star entanglement.
            seed (int): Seed for reproducible adaptive cyclic permutations of feature clusters.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("For VariableInterLayerEntanglementMapWithAdaptiveBridgeSequencing, 80 must be divisible by n_qubits.")
        self.group_size: int = 80 // self.n_qubits
        self.num_layers: int = num_layers
        self.scale: float = scale

        if not (0 <= hub_qubit < self.n_qubits):
            raise ValueError("hub_qubit must be between 0 and n_qubits - 1.")
        self.hub_qubit: int = hub_qubit

        # Precompute adaptive cyclic permutations for feature grouping in each layer
        self.layer_feature_indices = []
        rng = np.random.RandomState(seed)
        for _ in range(self.num_layers):
            # Each layer gets a unique permutation simulating adaptive, hardware-guided clustering
            permutation = rng.permutation(80)
            self.layer_feature_indices.append(permutation)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Variable Inter-Layer Entanglement Map with Adaptive Bridge Sequencing.
        
        The 80-dimensional input vector is partitioned into clusters for each qubit according to a precomputed
        adaptive cyclic permutation for the current layer. Each qubit encodes its assigned features using
        alternating RX and RZ rotations with rotation angles computed as:
            angle = scale * feature_value.
        
        Following feature encoding, the circuit applies a sequence of entanglement stages:
          1. Local Chain Entanglement: CNOT gates connecting adjacent qubits.
          2. Adaptive Bridge Entanglement: For even layers, CZ gates connect qubits with an offset of 2;
             for odd layers, an additional set of CZ gates with an offset of 3 is applied to simulate dual bridging.
          3. Variable Local Entanglement: A reversed chain of CNOT gates consolidates local interactions.
          4. Global Star Entanglement: CZ gates connect a designated hub qubit with all others.
        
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
                start_idx = qubit * self.group_size
                end_idx = start_idx + self.group_size
                # Get the feature indices for this qubit in the current layer
                feature_indices = perm[start_idx:end_idx]
                
                # Apply fixed, alternating RX and RZ rotations for each feature in the cluster
                for idx, feat_idx in enumerate(feature_indices):
                    angle = self.scale * x[feat_idx]
                    if idx % 2 == 0:
                        qml.RX(phi=angle, wires=[qubit])
                    else:
                        qml.RZ(phi=angle, wires=[qubit])
            
            # Entanglement Stage 1: Local Chain Entanglement using sequential CNOT gates
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            
            # Entanglement Stage 2: Adaptive Bridge Entanglement using CZ gates
            bridge_pairs = set()
            if layer % 2 == 0:
                # Even layer: use an offset of 2 (zigzag pattern)
                for q in range(self.n_qubits):
                    target = (q + 2) % self.n_qubits
                    pair = tuple(sorted((q, target)))
                    bridge_pairs.add(pair)
            else:
                # Odd layer: use dual bridging with offsets of 2 and 3
                for q in range(self.n_qubits):
                    target1 = (q + 2) % self.n_qubits
                    target2 = (q + 3) % self.n_qubits
                    bridge_pairs.add(tuple(sorted((q, target1))))
                    bridge_pairs.add(tuple(sorted((q, target2))))
            for pair in bridge_pairs:
                qml.CZ(wires=[pair[0], pair[1]])
            
            # Entanglement Stage 3: Variable Local Entanglement (reversed chain of CNOT gates)
            for q in range(self.n_qubits - 1, 0, -1):
                qml.CNOT(wires=[q, q - 1])
            
            # Entanglement Stage 4: Global Star Entanglement using CZ gates connecting hub qubit to all others
            for q in range(self.n_qubits):
                if q != self.hub_qubit:
                    qml.CZ(wires=[self.hub_qubit, q])
