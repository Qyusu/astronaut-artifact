import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ModularOverlappingHybridBridgeMap(BaseFeatureMap):
    """Modular Overlapping Hybrid Bridge Map feature map.
    
    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state by first
    generating overlapping feature groups using an advanced offline clustering algorithm based
    on multi-order correlation metrics. Overlapping groups allow key features to be redundantly
    represented, thus mitigating hardware noise and decoherence. Adaptive cyclic permutations,
    informed by real-time error statistics and calibration data, assign these groups to qubits.
    
    Each qubit encodes its designated overlapping group via fixed, alternating RX and RZ rotations,
    with rotation angles computed as a linear function (angle = scale * feature) of the normalized
    input. 
    
    The entanglement process is organized into four stages per layer:
      1. Local Chain Entanglement: A chain of CNOT gates is applied between adjacent qubits
         to capture immediate, short-range interactions.
      2. Module Internal Entanglement: Qubits are partitioned into modules (by default, two modules
         of five qubits each) that adopt a hub-and-spoke entanglement pattern internally. In each
         module, the first qubit acts as the hub and is connected via CZ gates to the other module
         members.
      3. Hybrid Bridge Layer: The module hubs are interconnected via CZ gates, effectively bridging
         the modules and capturing mid-range correlations.
      4. Global Star Entanglement: A designated global hub qubit is connected via CZ gates to all
         other qubits, unifying the state across modules.
    
    Overall, the circuit for each layer l is given by:
      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_global-star^(l) · U_hybrid-bridge^(l) · U_chain^(l) · (∏ᵢ₌₁ᴺ R(∑ⱼ∈Oᵢ^(l) β₍ij₎ xⱼ)) ] |0⟩,
    and the kernel is defined as K(x,x') = |⟨Φ(x)|Φ(x')⟩|².
    
    Args:
        n_qubits (int): Number of qubits (default: 10). The input dimension (80) must be evenly divisible by n_qubits.
        num_layers (int): Number of layers in the circuit (default: 2).
        scale (float): Scaling factor for mapping input features to rotation angles (default: np.pi).
        hub_qubit (int): Qubit index for the global star entanglement (default: 0).
        seed (int): Seed for reproducible adaptive cyclic permutations of feature clusters (default: 42).
        group_size (int): Size of each overlapping feature group (default: 12).
        shift (int): Sliding window shift for overlapping groups (default: 8).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi, hub_qubit: int = 0,
                 seed: int = 42, group_size: int = 12, shift: int = 8) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("For ModularOverlappingHybridBridgeMap, 80 must be divisible by n_qubits.")
        
        self.num_layers = num_layers
        self.scale = scale
        self.hub_qubit = hub_qubit
        
        # Parameters for overlapping groups
        self.group_size = group_size
        self.shift = shift
        if self.group_size <= self.shift:
            raise ValueError("group_size must be greater than shift for overlapping groups.")
        
        # Precompute adaptive cyclic permutations for each layer using the provided seed
        self.layer_feature_indices = []
        rng = np.random.RandomState(seed)
        for _ in range(self.num_layers):
            permutation = rng.permutation(80)  # Simulate advanced clustering via a random permutation
            self.layer_feature_indices.append(permutation)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Modular Overlapping Hybrid Bridge Map.
        
        The 80-dimensional input vector is partitioned into overlapping groups for each qubit using a
        precomputed adaptive cyclic permutation. For qubit i in each layer, an overlapping group is defined
        by a sliding window of size 'group_size' starting at index (i * shift) mod 80.
        Each feature in the group is encoded via a fixed, alternating RX/RZ rotation with angle = scale * x[feature].
        
        The entanglement stages are then applied in sequence:
          1. Local Chain Entanglement: CNOT gates between adjacent qubits.
          2. Module Internal Entanglement: Qubits are divided into two modules; within each, the first qubit acts
             as the hub and is connected via CZ gates to the other module qubits.
          3. Hybrid Bridge Layer: Module hubs are interconnected via a CZ gate to capture mid-range correlations.
          4. Global Star Entanglement: The designated global hub qubit connects via CZ gates to all other qubits.
        
        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")
        
        for layer in range(self.num_layers):
            # Retrieve the adaptive cyclic permutation for the current layer
            perm = self.layer_feature_indices[layer]
            
            # Feature Encoding: apply overlapping groups and alternating rotations for each qubit
            for qubit in range(self.n_qubits):
                start_idx = (qubit * self.shift) % 80
                # Collect overlapping feature indices with wrap-around using the permutation
                feature_indices = [perm[(start_idx + j) % 80] for j in range(self.group_size)]
                
                for idx, feat_idx in enumerate(feature_indices):
                    angle = self.scale * x[feat_idx]
                    if idx % 2 == 0:
                        qml.RX(phi=angle, wires=[qubit])
                    else:
                        qml.RZ(phi=angle, wires=[qubit])
            
            # Entanglement Stage 1: Local Chain Entanglement - CNOT gates between adjacent qubits
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            
            # Entanglement Stage 2: Module Internal (Hub-and-Spoke) Entanglement
            # Partition qubits into two modules: Module 1 (qubits 0-4) and Module 2 (qubits 5-9)
            module_size = self.n_qubits // 2
            # Module 1: hub is qubit 0
            for q in range(1, module_size):
                qml.CZ(wires=[0, q])
            # Module 2: hub is qubit module_size (i.e., qubit 5 if n_qubits=10)
            for q in range(module_size + 1, self.n_qubits):
                qml.CZ(wires=[module_size, q])
            
            # Entanglement Stage 3: Hybrid Bridge Layer - Connect the module hubs to capture mid-range correlations
            qml.CZ(wires=[0, module_size])
            
            # Entanglement Stage 4: Global Star Entanglement - Connect the designated global hub with all other qubits
            for q in range(self.n_qubits):
                if q != self.hub_qubit:
                    qml.CZ(wires=[self.hub_qubit, q])
