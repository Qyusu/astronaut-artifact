import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports
from typing import List, Optional, Tuple


class AdaptiveOverlapMapWithSparseGlobalEntanglement(BaseFeatureMap):
    """
    Adaptive Overlap Map with Sparse Global Entanglement

    This feature map encodes an 80-dimensional, normalized PCA-reduced input into a 10-qubit circuit by
    partitioning the input into (potentially overlapping) feature blocks. The block assignment (defined by
    psi_mappings) can be customized via offline correlation analysis to achieve adaptive overlap. Each block
    is encoded on a dedicated qubit using a fixed non-commuting rotation sequence (defined by rotation_orders),
    where the rotation angle for the i-th gate on qubit q is computed as:

        angle = 2π * λ * x[psi_mappings[q][i]]

    with λ being a fixed global scaling parameter. No global reuploading layer is applied in order to
    preserve the fidelity of the local encoding. 

    After local encoding, a standard ladder entangler is implemented by connecting adjacent qubits via
    CNOT gates. Furthermore, a sparse layer of long-range entanglement links (U_E^(long)) is selectively
    added based on offline correlation thresholds to capture essential global correlations without
    significantly increasing circuit depth. The overall kernel is given by:

      K(x,x') = |⟨0| U_E^(sparse) [ ⨂₍q=1₎¹⁰ ∏₍i=1₎⁸ R_{σ_q(i)}(2πλ · x[ψ_q(i)]) ] |0⟩|²

    where U_E^(sparse) is the combination of the ladder entangler and the sparse long-range links.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 block_size: int = 8,
                 scaling: float = 1.0,
                 rotation_orders: Optional[List[List[str]]] = None,
                 psi_mappings: Optional[List[List[int]]] = None,
                 long_range_links: Optional[List[Tuple[int, int]]] = None) -> None:
        """Initialize the Adaptive Overlap Map with Sparse Global Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            block_size (int, optional): Number of features per block. With 10 qubits, the total input dimension is
                                          n_qubits * block_size (default 80).
            scaling (float, optional): Global scaling parameter (λ) used to compute rotation angles as
                                         2π * λ * x. Defaults to 1.0.
            rotation_orders (Optional[List[List[str]]], optional): A list of length n_qubits specifying the fixed
                                         rotation sequence for each qubit. Each inner list must have block_size elements.
                                         If not provided, the default sequence
                                         ["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"] is used for every qubit.
            psi_mappings (Optional[List[List[int]]], optional): A list of length n_qubits containing the mapping for
                                         selecting the input features for each qubit. Each mapping is a list of indices (of
                                         length block_size) into the input vector (assumed to be 80-dimensional).
                                         If not provided, the identity (contiguous, non-overlapping) mapping is used.
            long_range_links (Optional[List[Tuple[int, int]]], optional): A list of tuples representing additional
                                         long-range entanglement links to be applied after the ladder entangler.
                                         If not provided, a default set [(0, 5), (2, 7)] is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.block_size = block_size
        self.total_features = n_qubits * block_size
        # Effective scaling factor: each rotation angle = 2π * scaling * x
        self.scaling_factor = 2 * np.pi * scaling

        # Set default rotation orders if not provided
        if rotation_orders is None:
            self.rotation_orders = [["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"] for _ in range(n_qubits)]
        else:
            if len(rotation_orders) != n_qubits:
                raise ValueError(f"rotation_orders must have {n_qubits} elements.")
            for order in rotation_orders:
                if len(order) != block_size:
                    raise ValueError(f"Each rotation order must have {block_size} elements.")
            self.rotation_orders = rotation_orders

        # Set default psi mappings if not provided
        if psi_mappings is None:
            # Default: contiguous, non-overlapping blocks
            self.psi_mappings = [list(range(q * block_size, (q + 1) * block_size)) for q in range(n_qubits)]
        else:
            if len(psi_mappings) != n_qubits:
                raise ValueError(f"psi_mappings must have {n_qubits} elements.")
            for mapping in psi_mappings:
                if len(mapping) != block_size:
                    raise ValueError(f"Each psi mapping must have {block_size} elements.")
            self.psi_mappings = psi_mappings

        # Set default long-range links if not provided
        if long_range_links is None:
            self.long_range_links = [(0, 5), (2, 7)]
        else:
            self.long_range_links = long_range_links

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Overlap Map with Sparse Global Entanglement.
        
        For each qubit q, the circuit applies a fixed non-commuting rotation sequence using input features selected
        according to psi_mappings[q] and rotation order specified in rotation_orders[q]. The rotation angle is computed as
            angle = 2π * scaling_factor * x[psi_mappings[q][i]]
        Then, a standard ladder entangler (connecting adjacent qubits) is applied followed by selective long-range
        entanglement links as defined in long_range_links.
        
        Args:
            x (np.ndarray): Input data array with shape (total_features,), typically (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")

        # Local encoding on each qubit
        for q in range(self.n_qubits):
            mapping = self.psi_mappings[q]       # Mapping for qubit q
            rot_order = self.rotation_orders[q]   # Rotation order for qubit q
            for i in range(self.block_size):
                angle = self.scaling_factor * x[mapping[i]]
                if rot_order[i] == "RX":
                    qml.RX(phi=angle, wires=[q])
                elif rot_order[i] == "RY":
                    qml.RY(phi=angle, wires=[q])
                elif rot_order[i] == "RZ":
                    qml.RZ(phi=angle, wires=[q])
                else:
                    raise ValueError(f"Unsupported rotation gate: {rot_order[i]}")

        # Ladder entangler: Connect adjacent qubits
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])

        # Sparse long-range entanglement links
        for (q1, q2) in self.long_range_links:
            qml.CNOT(wires=[q1, q2])
