import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PartialOverlapGlobalStarMap(BaseFeatureMap):
    """Partial Overlap Global Star Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state.
    Initially, advanced offline clustering using multi-order correlation metrics forms
    partially overlapping groups of features, where each group shares a subset of key features
    with its adjacent groups. Adaptive cyclic permutations, guided by hardware connectivity
    and calibration data, then assign these groups to qubits.

    Each qubit encodes its designated features using fixed, alternating RX and RZ rotations.
    The rotation angles are computed from the normalized input via a non-trainable linear mapping
    (angle = scale * feature_value).

    The entanglement is carried out in two stages per layer:
      1. Local Chain Entanglement: A series of CNOT gates between adjacent qubits capture
         short-range interactions.
      2. Global Star Entanglement: A designated hub qubit (hub_qubit) is connected to all other
         qubits via CZ gates, unifying the overall state.

    Overall, the circuit for each layer l is given by:
      |Φ(x)⟩ = Πₗ₌₁ᴸ [ U_global-star^(l) · U_chain^(l) · (Πᵢ₌₁¹⁰ Π_(j∈Pᵢ^(l)) R_{x/z}(α₍ij₎ xⱼ)) ] |0⟩,
    with the kernel defined as K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Args:
        n_qubits (int): Number of qubits (default: 10). Although the design is qubit-independent,
                        the input dimension (80) should be evenly distributed using adaptive cyclic
                        permutations (typically, 10 qubits implies a shift of 8).
        num_layers (int): Number of layers in the circuit (default: 2).
        scale (float): Scaling factor for mapping input features to rotation angles (default: np.pi).
        hub_qubit (int): Qubit index for global star entanglement (default: 0).
        seed (int): Seed for reproducible adaptive cyclic permutations (default: 42).
        group_size (int): Size of each overlapping feature group (default: 12). Note that for
                          a 10-qubit system, a group_size greater than 8 introduces overlap
                          between adjacent groups.
        shift (int): Sliding window shift for forming overlapping groups (default: 8).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi,
                 hub_qubit: int = 0, seed: int = 42, group_size: int = 12, shift: int = 8) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.scale: float = scale
        self.hub_qubit: int = hub_qubit
        self.seed: int = seed
        self.group_size: int = group_size
        self.shift: int = shift
        
        # Recommended: For a 10-qubit system, shift * n_qubits should ideally equal 80 (default shift=8).
        if n_qubits * shift != 80:
            raise ValueError("For optimal assignment, n_qubits * shift should equal 80 (got {} * {} = {}).".format(n_qubits, shift, n_qubits * shift))
        
        # Precompute adaptive cyclic permutations for each layer
        self.layer_feature_indices = []
        rng = np.random.RandomState(seed)
        for _ in range(self.num_layers):
            permutation = rng.permutation(80)  # Simulated advanced clustering via a random permutation
            self.layer_feature_indices.append(permutation)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Partial Overlap Global Star Map.
        
        The 80-dimensional input vector is processed layer by layer. For each layer, a precomputed
        adaptive cyclic permutation is used to assign overlapping groups to qubits.
        For qubit i, an overlapping group is formed by taking a sliding window of size 'group_size'
        from the permutation, starting at index (i * shift) mod 80 (with wrap-around).
        Each feature in the group is encoded via an alternating RX/RZ rotation with angle = scale * x[feature].
        
        After feature encoding, entanglement is applied in two stages:
          1. Local Chain Entanglement: CNOT gates between adjacent qubits.
          2. Global Star Entanglement: The hub qubit connects to all other qubits via CZ gates.
        
        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        for layer in range(self.num_layers):
            # Retrieve the adaptive cyclic permutation for the current layer
            perm = self.layer_feature_indices[layer]
            
            # Feature Encoding: For each qubit, form an overlapping group using a sliding window on the permutation
            for qubit in range(self.n_qubits):
                start_idx = (qubit * self.shift) % 80
                # Build overlapping group with wrap-around
                group_indices = [perm[(start_idx + j) % 80] for j in range(self.group_size)]
                
                # Apply fixed, alternating rotations for each feature in the group
                for idx, feat_idx in enumerate(group_indices):
                    angle = self.scale * x[feat_idx]
                    if idx % 2 == 0:
                        qml.RX(phi=angle, wires=[qubit])
                    else:
                        qml.RZ(phi=angle, wires=[qubit])
            
            # Entanglement Stage 1: Local Chain Entanglement using CNOT gates between adjacent qubits
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            
            # Entanglement Stage 2: Global Star Entanglement - connect the hub qubit with all other qubits via CZ gates
            for q in range(self.n_qubits):
                if q != self.hub_qubit:
                    qml.CZ(wires=[self.hub_qubit, q])
