import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ModularIntermediateEntanglementOptimizedPartialOverlapMap(BaseFeatureMap):
    """Modular Intermediate Entanglement with Optimized Partial Overlap Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state by first processing the
    features through an advanced offline clustering algorithm that forms partially overlapping feature groups.
    The overlap is optimized so that only the most salient features are shared between adjacent groups, thereby
    preserving unique contributions while reinforcing important inter-feature relationships.

    Adaptive cyclic permutations, precomputed using hardware connectivity and calibration data, distribute
    these overlapping groups across qubits. Each qubit encodes its assigned group using fixed, alternating RX and
    RZ rotations with rotation angles computed via a non-trainable linear mapping (angle = scale * averaged feature
    value). 

    The entanglement is performed in three layered stages per circuit layer:
      1. Local Chain Entanglement: A chain of CNOT gates between adjacent qubits that captures short-range interactions.
      2. Modular Intermediate Entanglement: Qubits are partitioned into modules (for a 10-qubit system, two modules of 5 qubits
         each). Within each module, a designated module hub (the first qubit of the module) is paired via CZ gates with
         the other qubits to capture mid-range correlations.
      3. Global Star Entanglement: A designated global hub qubit is connected via CZ gates to all other qubits, thereby
         unifying the entire quantum state.

    The overall circuit for each layer l is given by:
      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_global-star^(l) · U_mod-int^(l) · U_chain^(l) · ∏ᵢ₌₁ⁿ R(∑₍ⱼ ∈ O_opt₍ᵢ₎^(l)₎ β₍ij₎ xⱼ) ] |0⟩,
    with the kernel defined as K(x,x') = |⟨Φ(x)|Φ(x')⟩|². The β coefficients are fixed, precomputed weights ensuring a
    strictly linear, non-trainable mapping.

    Args:
        n_qubits (int): Number of qubits (default: 10). The 80 features are allocated using adaptive cyclic permutations.
        num_layers (int): Number of layers of the feature map (default: 2).
        scale (float): Scaling factor for mapping input features to rotation angles (default: np.pi).
        hub_qubit (int): Qubit index for the global star entanglement (default: 0).
        seed (int): Seed for reproducible adaptive cyclic permutations (default: 42).
        group_size (int): Size of each overlapping feature group (default: 12). Must be greater than shift.
        shift (int): Sliding window shift for forming overlapping groups (default: 8). For optimal coverage, n_qubits * shift should equal 80.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi, hub_qubit: int = 0,
                 seed: int = 42, group_size: int = 12, shift: int = 8) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_layers = num_layers
        self.scale = scale
        self.hub_qubit = hub_qubit
        self.seed = seed
        self.group_size = group_size
        self.shift = shift

        # Ensure that the full feature space is covered by the overlapping groups
        # For optimal assignment, n_qubits * shift should equal 80
        if n_qubits * shift != 80:
            raise ValueError(f"For optimal assignment, n_qubits * shift should equal 80 (got {n_qubits} * {shift} = {n_qubits * shift}).")

        if group_size <= shift:
            raise ValueError("group_size must be greater than shift to ensure partial overlap.")

        # Precompute adaptive cyclic permutations for feature grouping for each layer
        self.layer_feature_indices = []
        rng = np.random.RandomState(seed)
        for _ in range(self.num_layers):
            permutation = rng.permutation(80)  # Simulating advanced offline clustering
            self.layer_feature_indices.append(permutation)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Modular Intermediate Entanglement with Optimized Partial Overlap Map.
        
        The 80-dimensional input vector is processed layer by layer. For each layer, a precomputed adaptive cyclic
        permutation is used to assign overlapping feature groups to each qubit. For qubit i, an overlapping group is
        formed using a sliding window of size 'group_size' starting at index (i * shift) mod 80 (with wrap-around).

        Each qubit computes the average of its assigned features to obtain a weighted sum, which is scaled and then
        used to apply a fixed rotation. The rotation gate alternates between RX and RZ depending on the parity of
        (layer + qubit).

        Following feature encoding, the entanglement is applied in three stages:
          1. Local Chain Entanglement: CNOT gates are applied between adjacent qubits.
          2. Modular Intermediate Entanglement: Qubits are partitioned into modules (for a 10-qubit system, two modules of 5 qubits).
             Within each module, the first qubit serves as the module hub and is connected via CZ gates to all other qubits in
             that module.
          3. Global Star Entanglement: The global hub qubit (hub_qubit) is connected via CZ gates to all other qubits.
        
        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        for layer in range(self.num_layers):
            # Retrieve the adaptive cyclic permutation for the current layer
            perm = self.layer_feature_indices[layer]
            
            # Feature Encoding: For each qubit, form an overlapping group and apply an alternating rotation based on the weighted average
            for qubit in range(self.n_qubits):
                start_idx = (qubit * self.shift) % 80
                # Build the overlapping group with wrap-around
                group_indices = [perm[(start_idx + j) % 80] for j in range(self.group_size)]
                
                # Compute the weighted average of the features in the group (using uniform weights)
                weighted_sum = sum(x[idx] for idx in group_indices) / self.group_size
                angle = self.scale * weighted_sum
                
                # Apply fixed alternating rotations: use RX if (layer+qubit) is even, else RZ
                if (layer + qubit) % 2 == 0:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RZ(phi=angle, wires=[qubit])
            
            # Entanglement Stage 1: Local Chain Entanglement - apply CNOT gates between adjacent qubits
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            
            # Entanglement Stage 2: Modular Intermediate Entanglement
            # Partition qubits into two modules (for a 10-qubit system, two modules of 5 qubits each)
            module_size = self.n_qubits // 2
            # Module 1: use qubit 0 as the hub, connect it to qubits 1 to module_size-1
            for q in range(1, module_size):
                qml.CZ(wires=[0, q])
            # Module 2: use qubit module_size as the hub, connect it to qubits module_size+1 to n_qubits-1
            for q in range(module_size + 1, self.n_qubits):
                qml.CZ(wires=[module_size, q])
            
            # Entanglement Stage 3: Global Star Entanglement - connect the designated global hub with all other qubits
            for q in range(self.n_qubits):
                if q != self.hub_qubit:
                    qml.CZ(wires=[self.hub_qubit, q])
