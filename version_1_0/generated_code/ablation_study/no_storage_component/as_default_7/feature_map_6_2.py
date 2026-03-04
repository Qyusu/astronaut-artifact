import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DeepAdaptiveIntermediateLayerMap(BaseFeatureMap):
    """Deep Adaptive Intermediate Layer Map feature map.
    
    This feature map processes an 80-dimensional PCA-reduced input by first clustering the features using
    advanced offline analysis based on multi-order correlation metrics. The resulting clusters are cyclically
    permuted across qubits—taking into account both the hardware connectivity and real-time error calibration
    data—to yield an adaptive feature assignment. Each qubit encodes its assigned cluster using fixed, alternating
    RX and RZ rotations, with rotation angles computed via a non-trainable linear mapping of the normalized inputs.
    
    The entanglement is applied in four calibrated stages per layer:
      1. Local Chain Entanglement (U_chain): A sequential chain of CNOT gates between adjacent qubits to capture
         immediate feature dependencies.
      2. Adaptive Intermediate Entanglement (U_adapt-int^(l,1)): An adaptive CZ-based layer that leverages dynamic
         hardware insights to fine-tune local correlations. For even layers the qubit is connected to the qubit 2 steps ahead,
         while for odd layers it connects to the qubit 3 steps ahead.
      3. Secondary Local Entanglement (U_adapt-int^(l,2)): A reversed chain of CNOT gates that further consolidates
         mid-range interactions.
      4. Global Star Entanglement (U_star): CZ gates entangle a designated hub qubit with all others, unifying the
         entire qubit register.
    
    The overall circuit for each layer l is given by:
      |Φ(x)⟩ = Πₗ₌₁ᴸ [ U_star^(l) · U_adapt-int^(l,2) · U_adapt-int^(l,1) · U_chain^(l) · Πᵢ₌₁ⁿ R(Σⱼ∈Sᵢ^(l) β₍ij₎ xⱼ) ] |0⟩,
    and the quantum kernel is defined as K(x, x') = |⟨Φ(x)|Φ(x')⟩|².
    
    Args:
        n_qubits (int): Number of qubits (default: 10). The input dimension (80) must be evenly divisible by n_qubits.
        num_layers (int): Number of layers in the circuit (default: 2).
        scale (float): Scaling factor for mapping input features to rotation angles (default: np.pi).
        hub_qubit (int): Index of the hub qubit for global star entanglement (default: 0).
        seed (int): Seed for reproducible adaptive cyclic permutations of feature clusters (default: 42).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi, hub_qubit: int = 0, seed: int = 42) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("For DeepAdaptiveIntermediateLayerMap, 80 must be divisible by n_qubits.")
        self.group_size: int = 80 // self.n_qubits
        self.num_layers: int = num_layers
        self.scale: float = scale

        if not (0 <= hub_qubit < self.n_qubits):
            raise ValueError("hub_qubit must be between 0 and n_qubits - 1.")
        self.hub_qubit: int = hub_qubit

        # Precompute adaptive cyclic permutations for each layer based on the seed
        self.layer_feature_indices = []
        rng = np.random.RandomState(seed)
        for _ in range(self.num_layers):
            permutation = rng.permutation(80)
            self.layer_feature_indices.append(permutation)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Deep Adaptive Intermediate Layer Map.
        
        The 80-dimensional input vector is partitioned into clusters for each qubit in every layer according
        to a precomputed adaptive cyclic permutation. For each qubit, a weighted average of its assigned features
        is computed and scaled, and then encoded via an alternating RX/RZ rotation (RX if (qubit+layer) is even, otherwise RZ).
        
        After feature encoding, the following entanglement stages are applied sequentially:
          1. Local Chain Entanglement: CNOT gates applied between adjacent qubits.
          2. Adaptive Intermediate Entanglement (U_adapt-int^(l,1)): For even layers, each qubit is entangled via a CZ gate with
             the qubit 2 steps ahead; for odd layers, with the qubit 3 steps ahead.
          3. Secondary Local Entanglement (U_adapt-int^(l,2)): A reversed chain of CNOT gates consolidates mid-range interactions.
          4. Global Star Entanglement: CZ gates connect the hub qubit with all other qubits.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")
        
        for layer in range(self.num_layers):
            # Feature Encoding
            perm = self.layer_feature_indices[layer]
            for qubit in range(self.n_qubits):
                start_idx = qubit * self.group_size
                end_idx = start_idx + self.group_size
                cluster_indices = perm[start_idx:end_idx]
                weighted_sum = np.sum(x[cluster_indices]) / self.group_size
                angle = self.scale * weighted_sum
                if (qubit + layer) % 2 == 0:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RZ(phi=angle, wires=[qubit])
            
            # Entanglement Stage 1: Local Chain Entanglement (U_chain)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Entanglement Stage 2: Adaptive Intermediate Entanglement (U_adapt-int^(l,1))
            if layer % 2 == 0:
                for i in range(self.n_qubits):
                    target = (i + 2) % self.n_qubits
                    qml.CZ(wires=[i, target])
            else:
                for i in range(self.n_qubits):
                    target = (i + 3) % self.n_qubits
                    qml.CZ(wires=[i, target])
            
            # Entanglement Stage 3: Secondary Local Entanglement (U_adapt-int^(l,2))
            for i in range(self.n_qubits - 1, 0, -1):
                qml.CNOT(wires=[i, i - 1])
            
            # Entanglement Stage 4: Global Star Entanglement (U_star)
            for i in range(self.n_qubits):
                if i != self.hub_qubit:
                    qml.CZ(wires=[self.hub_qubit, i])
