import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports if needed
from typing import List, Optional


class OptimizedOverlappingBlockMapWithSimplifiedLadderEntanglement(BaseFeatureMap):
    """
    Optimized Overlapping Block Map with Simplified Ladder Entanglement feature map class.

    In this design, the normalized 80-dimensional PCA-reduced input is first analyzed offline to determine an optimal
    overlapping block assignment. Each block corresponds to a set of complementary features and is assigned to a
    dedicated qubit. On each qubit, a fixed non-commuting rotation sequence is applied, for instance:
      [RX, RY, RZ, RX, RY, RZ, RX, RY],
    with each rotation angle set to 2π multiplied by the corresponding normalized feature value (selected
    according to the block assignment mapping π_q). This sequence encodes the local feature information in a
    linear, non-trainable manner. Subsequently, a simplified ladder entangler, which connects only adjacent qubits
    via CNOT gates, introduces local quantum correlations.

    The overall quantum kernel is defined as:
      K(x,x') = |⟨0| U_E^(ladder) [ ⨂_(q=1)^10 ∏_(i=1)^8 R_{σ_q(i)}(2π x_{π_q(i)}) ] |0⟩|^2,
    where U_E^(ladder) entangles adjacent qubits, and the mappings π_q and rotation orders σ_q(i) are determined
    by the optimized overlapping block assignment and fixed non-commuting rotation sequence, respectively.

    By design, no global reuploading layer is applied, preserving the integrity of the local encodings.

    Args:
        BaseFeatureMap: Base feature map class.
    """

    def __init__(self, 
                 n_qubits: int = 10, 
                 block_size: int = 8, 
                 scaling: float = 1.0, 
                 rotation_orders: Optional[List[List[str]]] = None, 
                 overlap_mappings: Optional[List[List[int]]] = None) -> None:
        """Initialize the Optimized Overlapping Block Map with Simplified Ladder Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            block_size (int, optional): Number of features per block. With 10 qubits, the total input dimension is
                                          n_qubits * block_size (default 80).
            scaling (float, optional): Scaling parameter s for computing rotation angles as 2π * s * x. Defaults to 1.0.
            rotation_orders (Optional[List[List[str]]], optional): A list of length n_qubits specifying the fixed non-commuting
                                          rotation sequence for each qubit. Each inner list must have block_size elements.
                                          If not provided, the default sequence ["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"]
                                          is used for every qubit.
            overlap_mappings (Optional[List[List[int]]], optional): A list of length n_qubits containing the mapping for selecting
                                          the block features from the 80-dimensional input. Each mapping is a list of indices (of length block_size)
                                          into the input vector. If not provided, the identity mapping is used for each qubit, i.e.,
                                          for qubit q: [q*block_size, q*block_size+1, ..., (q+1)*block_size - 1].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.total_features: int = self.n_qubits * self.block_size  # Expected to be 80
        # Effective scaling factor: each rotation angle = 2π * scaling * x
        self.scaling: float = 2 * np.pi * scaling
        
        # Set default rotation orders if not provided
        if rotation_orders is None:
            # Default rotation order for every qubit
            self.rotation_orders = [["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"] for _ in range(n_qubits)]
        else:
            if len(rotation_orders) != n_qubits:
                raise ValueError(f"rotation_orders must have {n_qubits} elements, one for each qubit.")
            for order in rotation_orders:
                if len(order) != block_size:
                    raise ValueError(f"Each rotation order must have {block_size} elements.")
            self.rotation_orders = rotation_orders
        
        # Set default overlapping mappings if not provided
        if overlap_mappings is None:
            # Default to identity (contiguous non-overlapping) mapping for each qubit
            self.overlap_mappings = [list(range(q * block_size, (q + 1) * block_size)) for q in range(n_qubits)]
        else:
            if len(overlap_mappings) != n_qubits:
                raise ValueError(f"overlap_mappings must have {n_qubits} elements, one for each qubit.")
            for mapping in overlap_mappings:
                if len(mapping) != block_size:
                    raise ValueError(f"Each overlap mapping must have {block_size} elements.")
            self.overlap_mappings = overlap_mappings

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Overlapping Block Map with Simplified Ladder Entanglement.
        
        The circuit performs local encoding on each qubit by applying a fixed, non-commuting rotation sequence determined by
        rotation_orders and using features selected by overlap_mappings. After local encoding, a simplified ladder entangler
        connects adjacent qubits.
        
        Args:
            x (np.ndarray): Input data array with shape (total_features,), typically (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")
        
        # Local Block Encoding
        for q in range(self.n_qubits):
            mapping = self.overlap_mappings[q]  # indices for qubit q
            rot_order = self.rotation_orders[q]  # rotation sequence for qubit q
            for i in range(self.block_size):
                angle = self.scaling * x[mapping[i]]
                if rot_order[i] == 'RX':
                    qml.RX(phi=angle, wires=[q])
                elif rot_order[i] == 'RY':
                    qml.RY(phi=angle, wires=[q])
                elif rot_order[i] == 'RZ':
                    qml.RZ(phi=angle, wires=[q])
                else:
                    raise ValueError(f"Unsupported rotation gate: {rot_order[i]}")

        # Simplified Ladder Entangler: Connect adjacent qubits using CNOT gates
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
