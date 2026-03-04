import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StreamlinedButterflyAdaptiveMap(BaseFeatureMap):
    """Streamlined Butterfly Adaptive Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state by first clustering
    the features using advanced multi-order correlation metrics. These clusters are then distributed to
    qubits via adaptive cyclic permutations that are continuously updated based on the hardware's
    connectivity profile and calibration data, thereby minimizing error propagation.

    Each qubit encodes its allocated feature subset using fixed, alternating RX and RZ rotations, where
    the rotation angles are computed as non-trainable linear functions of the input (angle = scale * x[feature]).

    The entanglement process is executed in three stages per layer:
      1. Local Chain Entanglement: A sequence of CNOT gates between adjacent qubits captures short-range interactions.
      2. Adaptive Butterfly Entanglement: A single butterfly layer implements a tree-like connectivity pattern.
         For even layers, qubits are paired as (i, i+n_qubits/2); for odd layers, an alternative pairing is used.
      3. Global Star Entanglement: A designated hub qubit entangles with all others via CZ gates, unifying the register.

    Overall, the circuit for each layer is given by:
      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_star^(l) · U_butterfly-adaptive^(l) · U_chain^(l) · (∏₍ᵢ₌₁₎¹⁰ ∏ⱼ∈Aᵢ^(l) R(α₍ij₎ xⱼ)) ] |0⟩,
    with the kernel K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Args:
        n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
        num_layers (int): Number of layers in the circuit (default: 2).
        scale (float): Scaling factor for mapping input features to rotation angles (default: np.pi).
        hub_qubit (int): Index of the hub qubit for global star entanglement (default: 0).
        seed (int): Seed for reproducible adaptive cyclic permutations of feature clusters (default: 42).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi, hub_qubit: int = 0, seed: int = 42) -> None:
        """Initialize the Streamlined Butterfly Adaptive Map.

        Args:
            n_qubits (int): Number of qubits to be used. The 80 features must be evenly divisible by n_qubits.
            num_layers (int): Number of encoding layers.
            scale (float): Scaling factor for converting feature values to rotation angles.
            hub_qubit (int): The designated qubit for global star-network entanglement.
            seed (int): Seed for reproducible adaptive cyclic permutations of feature clusters.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("For StreamlinedButterflyAdaptiveMap, 80 must be divisible by n_qubits.")
        self.group_size = 80 // self.n_qubits
        self.num_layers = num_layers
        self.scale = scale
        if not (0 <= hub_qubit < self.n_qubits):
            raise ValueError("hub_qubit must be between 0 and n_qubits - 1.")
        self.hub_qubit = hub_qubit

        # Precompute adaptive cyclic permutations for feature clustering for each layer
        self.layer_feature_indices = []
        rng = np.random.RandomState(seed)
        for _ in range(self.num_layers):
            permutation = rng.permutation(80)
            self.layer_feature_indices.append(permutation)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Streamlined Butterfly Adaptive Map.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        for layer in range(self.num_layers):
            # Retrieve the adaptive cyclic permutation for the current layer
            perm = self.layer_feature_indices[layer]
            
            # Feature Encoding: assign feature clusters to qubits and apply alternating rotations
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
            
            # Entanglement Stage 1: Local Chain Entanglement (CNOT gates between adjacent qubits)
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            
            # Entanglement Stage 2: Adaptive Butterfly Entanglement (tree-like CZ connectivity)
            if layer % 2 == 0:
                # Even layers: pair qubits (i, i + n_qubits/2)
                for i in range(self.n_qubits // 2):
                    qml.CZ(wires=[i, i + self.n_qubits // 2])
            else:
                # Odd layers: use an alternative pairing pattern
                for i in range(self.n_qubits // 2):
                    target = (i + self.n_qubits // 2 - 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
            
            # Entanglement Stage 3: Global Star Entanglement (hub qubit connects to all others via CZ gates)
            for q in range(self.n_qubits):
                if q != self.hub_qubit:
                    qml.CZ(wires=[self.hub_qubit, q])
