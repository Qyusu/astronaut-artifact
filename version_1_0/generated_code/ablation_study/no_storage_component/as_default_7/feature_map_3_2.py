import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ProgressiveInterlacedEncoderWithIntermediateBridgeEntanglement(BaseFeatureMap):
    """Progressive Interlaced Encoder with Intermediate Bridge Entanglement feature map.
    
    This feature map partitions the 80-dimensional PCA-reduced input into groups for each qubit via a
    cyclic interlacing approach. In each layer, a unique subset of features is assigned to every qubit,
    ensuring diverse exposure to the feature space. Each qubit encodes its assigned features using alternating
    RX and RZ rotations with angles computed as a fixed linear function (angle = scale * feature_value).
    
    After encoding, three sequential entanglement stages are applied:
      1. A local chain entanglement using a sequential chain of CNOT gates captures short-range correlations.
      2. An intermediate bridge entanglement using CZ gates links qubits separated by two positions to merge
         localized interactions.
      3. A global star-network entanglement, where a designated hub qubit connects via CZ gates to all other
         qubits, consolidates long-range correlations.
    
    The overall circuit per layer is given by:
       |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_star^(l) · U_bridge^(l) · U_chain^(l) · ∏ᵢ₌₁ᴺ R(Σ₍ⱼ ∈ Sᵢ^(l)₎ β₍ij₎ xⱼ) ] |0⟩,
    where N is the number of qubits, and Sᵢ^(l) is the feature subset assigned to qubit i in layer l.

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10). Must evenly divide 80.
        num_layers (int): Number of encoding layers (default: 2).
        scale (float): Scaling factor to convert input features to rotation angles (default: np.pi).
        hub_qubit (int): Qubit index designated as the hub for the global star entanglement (default: 0).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi, hub_qubit: int = 0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("For ProgressiveInterlacedEncoderWithIntermediateBridgeEntanglement, 80 must be divisible by n_qubits.")
        self.group_size: int = 80 // self.n_qubits
        
        self.num_layers: int = num_layers
        self.scale: float = scale
        
        if not (0 <= hub_qubit < self.n_qubits):
            raise ValueError("hub_qubit must be between 0 and n_qubits-1.")
        self.hub_qubit: int = hub_qubit

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Progressive Interlaced Encoder with Intermediate Bridge Entanglement.
        
        The 80-dimensional input vector is partitioned into groups for each qubit using a cyclic interlacing
        strategy. For layer l and qubit i, the assigned feature group is determined by the index:
            group_index = (i + l) mod n_qubits
        and consists of group_size consecutive features. Each feature in the group is encoded via alternating
        RX and RZ rotations with angles computed as:
            angle = scale * feature_value
        
        After feature encoding in each layer, three entanglement stages are applied in sequence:
          1. Local Chain Entanglement: A sequential chain of CNOT gates connecting adjacent qubits.
          2. Intermediate Bridge Entanglement: CZ gates connect qubits separated by two positions.
          3. Global Star Entanglement: A designated hub qubit entangles with all others via CZ gates.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")
        
        # Process each layer sequentially
        for layer in range(self.num_layers):
            # Encode features for each qubit using cyclic interlaced grouping
            for qubit in range(self.n_qubits):
                # Determine the group index based on cyclic interlacing
                group_index: int = (qubit + layer) % self.n_qubits
                start_idx: int = group_index * self.group_size
                end_idx: int = start_idx + self.group_size
                
                # Apply alternating rotations for each feature in the assigned group
                for idx in range(self.group_size):
                    angle: float = self.scale * x[start_idx + idx]
                    if idx % 2 == 0:
                        qml.RX(phi=angle, wires=[qubit])
                    else:
                        qml.RZ(phi=angle, wires=[qubit])
            
            # Phase 1: Local Chain Entanglement using CNOT gates connecting adjacent qubits
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            
            # Phase 2: Intermediate Bridge Entanglement using CZ gates between qubits separated by two positions
            for q in range(self.n_qubits):
                target: int = (q + 2) % self.n_qubits
                # Apply CZ gate only if the target index is greater to avoid duplicate connections
                if target > q:
                    qml.CZ(wires=[q, target])
            
            # Phase 3: Global Star Entanglement connecting the hub qubit with all other qubits via CZ gates
            for q in range(self.n_qubits):
                if q != self.hub_qubit:
                    qml.CZ(wires=[self.hub_qubit, q])
