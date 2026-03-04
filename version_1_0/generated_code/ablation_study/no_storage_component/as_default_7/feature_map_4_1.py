import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HierarchicalProgressiveMapWithSecondaryLocalEntanglement(BaseFeatureMap):
    """Hierarchical Progressive Map with Secondary Local Entanglement feature map.

    This feature map processes an 80-dimensional PCA-reduced input by first clustering the features
    (via an advanced offline algorithm, here simulated by a cyclic grouping scheme) and then cyclically
    permuting these clusters across qubits in each layer. Each qubit encodes its assigned features
    using alternating RX and RZ rotations with angles computed as the product of a scaling factor
    and the normalized feature value.

    The entanglement procedure is hierarchically organized into four stages per layer:
      1. Local Chain Entanglement: A sequential chain of CNOT gates connecting adjacent qubits to
         capture short-range interactions.
      2. Intermediate Bridge Entanglement: CZ gates connect qubits separated by a fixed gap (here, 2)
         to merge adjacent clusters for mid-range correlations.
      3. Secondary Local Entanglement: A reversed chain of CNOT gates further blends local interactions.
      4. Global Star Entanglement: A designated hub qubit entangles with all other qubits via CZ gates to
         consolidate long-range correlations.

    The overall circuit for each layer is given by:
       |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_star^(l) · U_local2^(l) · U_bridge^(l) · U_chain^(l) · ∏ᵢ₌₁ᴺ ∏ⱼ∈Cᵢ^(l) R(αᵢⱼ xⱼ) ] |0⟩,
    where N is the number of qubits (default 10) and Cᵢ^(l) represents the feature cluster assigned to qubit i in layer l.

    Args:
        n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
        num_layers (int): Number of encoding layers (default: 2).
        scale (float): Scaling factor for converting input features to rotation angles (default: np.pi).
        hub_qubit (int): Qubit index designated as the hub for the global star entanglement (default: 0).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi, hub_qubit: int = 0) -> None:
        """Initialize the Hierarchical Progressive Map with Secondary Local Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. The input dimension (80) must be divisible by n_qubits.
            num_layers (int): Number of layers to apply.
            scale (float): Scaling factor for computing rotation angles from input features.
            hub_qubit (int): The designated qubit for global star entanglement.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("For HierarchicalProgressiveMapWithSecondaryLocalEntanglement, 80 must be divisible by n_qubits.")
        self.group_size: int = 80 // self.n_qubits
        self.num_layers: int = num_layers
        self.scale: float = scale

        if not (0 <= hub_qubit < self.n_qubits):
            raise ValueError("hub_qubit must be between 0 and n_qubits - 1.")
        self.hub_qubit: int = hub_qubit

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Progressive Map with Secondary Local Entanglement.
        
        The 80-dimensional input vector is partitioned into clusters using a cyclic interlacing strategy:
          For layer l and qubit i, the cluster index is determined as (i + l) mod n_qubits, and the corresponding
          features are taken as a block of size group_size from the input.
        Each feature within the cluster is encoded via an alternating rotation (RX for even indices, RZ for odd indices),
        with the rotation angle calculated as:
            angle = scale * feature_value.
        
        Following the encoding, four entanglement stages are applied sequentially:
          1. Local Chain Entanglement: CNOT gates connect qubits i and i+1 for i = 0,..., n_qubits-2.
          2. Intermediate Bridge Entanglement: CZ gates connect qubits separated by two positions (using unique pairs).
          3. Secondary Local Entanglement: A reversed chain of CNOT gates connects qubits in reverse order.
          4. Global Star Entanglement: The hub qubit entangles with every other qubit via CZ gates.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")
        
        for layer in range(self.num_layers):
            # Encode features via cyclic interlacing per qubit
            for qubit in range(self.n_qubits):
                # Determine feature cluster for current layer and qubit
                cluster_index: int = (qubit + layer) % self.n_qubits
                start_idx: int = cluster_index * self.group_size
                end_idx: int = start_idx + self.group_size
                
                # Apply alternating rotations for features in the cluster
                for idx in range(self.group_size):
                    angle: float = self.scale * x[start_idx + idx]
                    if idx % 2 == 0:
                        qml.RX(phi=angle, wires=[qubit])
                    else:
                        qml.RZ(phi=angle, wires=[qubit])
            
            # Phase 1: Local Chain Entanglement using CNOT gates between adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Phase 2: Intermediate Bridge Entanglement using CZ gates between qubits separated by 2 positions
            bridge_pairs = set()
            for i in range(self.n_qubits):
                j = (i + 2) % self.n_qubits
                pair = tuple(sorted((i, j)))
                bridge_pairs.add(pair)
            for pair in bridge_pairs:
                qml.CZ(wires=[pair[0], pair[1]])
            
            # Phase 3: Secondary Local Entanglement using a reversed chain of CNOT gates
            for i in range(self.n_qubits - 1, 0, -1):
                qml.CNOT(wires=[i, i - 1])
            
            # Phase 4: Global Star Entanglement: connect the hub qubit with all other qubits via CZ gates
            for i in range(self.n_qubits):
                if i != self.hub_qubit:
                    qml.CZ(wires=[self.hub_qubit, i])
