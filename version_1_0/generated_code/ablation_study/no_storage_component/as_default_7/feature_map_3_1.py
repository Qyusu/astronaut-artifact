import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class CorrelationAwareTripleEntanglementMap(BaseFeatureMap):
    """Correlation-Aware Triple Entanglement Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by leveraging an offline analysis of inter-feature
    correlations. The 80 features are clustered (approximately 8 features per qubit in a 10-qubit circuit) and then
    assigned to qubits using a predetermined cyclic permutation scheme that reassigns the clusters between layers.
    Each qubit encodes its assigned features by applying alternating RX and RZ rotations with angles computed as a
    fixed linear function (angle = scale * feature_value) of the normalized input features.

    After the encoding, a three-phase entanglement process is applied to capture correlations at different scales:
      1. A local chain of CNOT gates for short-range entanglement.
      2. An intermediate bridge using CZ gates connecting qubits with a gap of two for mid-range interactions.
      3. A global star entanglement layer where a designated hub qubit entangles with all others via CZ gates to
         consolidate long-range correlations.

    The overall circuit is described by:
      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_star^(l) · U_bridge^(l) · U_chain^(l) · ∏ᵢ₌₁¹⁰ ∏ⱼ∈Cᵢ^(l) R(α₍ij₎ xⱼ) ] |0⟩,
    with the corresponding kernel K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Args:
        n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
        num_layers (int): Number of layers to apply (default: 2).
        scale (float): Scaling factor for converting input features to rotation angles (default: π).
        hub_qubit (int): Qubit index used as the hub in the global star entanglement layer (default: 0).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi, hub_qubit: int = 0) -> None:
        """Initialize the Correlation-Aware Triple Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits to be used. The input dimension (80) must be divisible by n_qubits.
            num_layers (int): Number of repeated layers in the circuit.
            scale (float): Scaling factor for computing rotation angles from input features.
            hub_qubit (int): The designated qubit for global star entanglement.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("For CorrelationAwareTripleEntanglementMap, 80 must be divisible by n_qubits.")
        self.group_size: int = 80 // self.n_qubits
        self.num_layers: int = num_layers
        self.scale: float = scale

        if not (0 <= hub_qubit < self.n_qubits):
            raise ValueError("hub_qubit must be between 0 and n_qubits - 1.")
        self.hub_qubit: int = hub_qubit

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Correlation-Aware Triple Entanglement Map.
        
        The 80-dimensional input vector is partitioned into clusters using a predetermined cyclic permutation
        scheme. For each layer l and each qubit, the assigned cluster is determined by computing
            cluster_index = (qubit + l) mod n_qubits
        so that a different grouping of the 80 features (with group_size = 80/n_qubits) is used in each layer.
        Each qubit then applies alternating RX and RZ rotations for each feature in its cluster with angles
        computed as:
            angle = scale * (feature value).
        
        After encoding, three entanglement phases are applied:
          1. Local chain: A sequence of CNOT gates connecting adjacent qubits.
          2. Intermediate bridge: CZ gates connecting qubits separated by a gap of 2 (to capture mid-range correlations).
          3. Global star: CZ gates linking a designated hub qubit with all other qubits for long-range entanglement.
        
        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Process each layer
        for layer in range(self.num_layers):
            # Encode features into qubits using cyclic permutation of clusters
            for qubit in range(self.n_qubits):
                # Determine the cluster index for this qubit in the current layer
                cluster_index: int = (qubit + layer) % self.n_qubits
                start_idx: int = cluster_index * self.group_size
                end_idx: int = start_idx + self.group_size
                
                # Apply alternating RX and RZ rotations for each feature in the cluster
                for idx in range(self.group_size):
                    angle: float = self.scale * x[start_idx + idx]
                    if idx % 2 == 0:
                        qml.RX(phi=angle, wires=[qubit])
                    else:
                        qml.RZ(phi=angle, wires=[qubit])
            
            # Phase 1: Local chain entanglement using CNOT gates connecting adjacent qubits
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            
            # Phase 2: Intermediate bridge entanglement using CZ gates between qubits separated by a gap of 2
            for q in range(self.n_qubits):
                target: int = (q + 2) % self.n_qubits
                # To avoid duplicate gate application, apply only if q is less than target
                if q < target:
                    qml.CZ(wires=[q, target])
            
            # Phase 3: Global star entanglement connecting the hub qubit with all other qubits via CZ gates
            for q in range(self.n_qubits):
                if q != self.hub_qubit:
                    qml.CZ(wires=[self.hub_qubit, q])
