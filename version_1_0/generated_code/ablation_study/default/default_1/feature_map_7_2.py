import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports
from typing import List, Optional


class CorrelationGuidedPartialOverlapMapWithFixedLadderEntanglement(BaseFeatureMap):
    """
    Correlation-Guided Partial Overlap Map with Fixed Ladder Entanglement

    This feature map implements a local encoding scheme for an 80-dimensional, normalized PCA-reduced input.
    The input is partitioned into blocks for each qubit according to an offline, correlation-guided mapping.
    In the default configuration, each qubit is assigned a block of 8 features with no overlap (i.e. the identity
    mapping), but users can supply custom mappings (ψ_q) to achieve partial overlapping (for example, to ensure
    that each block shares exactly one common feature with its adjacent blocks). On each qubit, a fixed, non-commuting
    rotation sequence is applied, here defined as:

        [RX, RY, RZ, RX, RY, RZ, RX, RY]

    Each rotation angle is computed as 2πλ x, where x is a normalized feature and λ is a fixed scaling parameter.
    Following local encoding, a fixed ladder entangler that connects only adjacent qubits (nearestneighbors via CNOT gates)
    is applied to induce local quantum correlations in a noise-resilient manner.

    The quantum kernel is then defined via:
        K(x,x') = |⟨0| U_E^(ladder) ( ⨂_(q=1)^10 ∏_(i=1)^8 R_{ρ(i)}(2πλ x_{ψ_q(i)}) ) |0⟩|²
    where ρ(i) is the fixed rotation order and ψ_q is the mapping for qubit q.

    By default, the input is assumed to be 80-dimensional and the blocks are disjoint (i.e. no overlap), but custom
    mappings can be provided to implement partial overlap as desired.
    """

    def __init__(self, 
                 n_qubits: int = 10, 
                 block_size: int = 8, 
                 scaling: float = 1.0, 
                 psi_mappings: Optional[List[List[int]]] = None,
                 fixed_rotation_order: Optional[List[str]] = None) -> None:
        """Initialize the Correlation-Guided Partial Overlap Map with Fixed Ladder Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            block_size (int, optional): Number of features per block. With 10 qubits, the total input dimension
                                          is n_qubits * block_size (default 80).
            scaling (float, optional): Fixed scaling parameter λ used to compute rotation angles as 2π * λ * x.
                                         Defaults to 1.0.
            psi_mappings (Optional[List[List[int]]], optional): A list of length n_qubits containing the mapping for
                                          selecting features for each qubit. Each inner list should have block_size
                                          elements and reference indices in the range [0, n_qubits*block_size).
                                          If not provided, the identity mapping is used for each qubit.
            fixed_rotation_order (Optional[List[str]], optional): The fixed rotation sequence to be applied on each qubit.
                                          Must be a list of length block_size. Defaults to
                                          ["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.total_features: int = n_qubits * block_size
        # Effective scaling: each rotation angle = 2π * scaling * x
        self.scaling: float = 2 * np.pi * scaling
        
        # Set default mapping: identity mapping for each qubit
        if psi_mappings is None:
            self.psi_mappings: List[List[int]] = [list(range(q * block_size, (q + 1) * block_size)) for q in range(n_qubits)]
        else:
            if len(psi_mappings) != n_qubits:
                raise ValueError(f"psi_mappings must have {n_qubits} elements, one per qubit.")
            for mapping in psi_mappings:
                if len(mapping) != block_size:
                    raise ValueError(f"Each psi mapping must have {block_size} elements.")
            self.psi_mappings = psi_mappings
        
        # Set fixed rotation order
        if fixed_rotation_order is None:
            self.fixed_rotation_order: List[str] = ["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"]
        else:
            if len(fixed_rotation_order) != block_size:
                raise ValueError(f"fixed_rotation_order must have {block_size} elements.")
            self.fixed_rotation_order = fixed_rotation_order

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Correlation-Guided Partial Overlap Map with Fixed Ladder Entanglement.
        
        This function encodes the input x by applying, for each qubit q, a fixed sequence of rotations determined by
        fixed_rotation_order using features selected via psi_mappings[q]. Following local encoding, a ladder entangler
        (CNOT gates connecting adjacent qubits) is applied.
        
        Args:
            x (np.ndarray): Input data array with shape (total_features,), typically (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")
        
        # Local Encoding on each qubit
        for q in range(self.n_qubits):
            mapping = self.psi_mappings[q]  # Mapping for qubit q
            for i in range(self.block_size):
                angle = self.scaling * x[mapping[i]]
                gate = self.fixed_rotation_order[i]
                if gate == "RX":
                    qml.RX(phi=angle, wires=[q])
                elif gate == "RY":
                    qml.RY(phi=angle, wires=[q])
                elif gate == "RZ":
                    qml.RZ(phi=angle, wires=[q])
                else:
                    raise ValueError(f"Unsupported rotation gate: {gate}")
        
        # Fixed Ladder Entangler: Connect only nearest neighbor qubits
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
