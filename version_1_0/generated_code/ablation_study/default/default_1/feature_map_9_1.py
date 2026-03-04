import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports
from typing import List, Optional, Tuple


class AdaptiveOverlapMapWithSparseGlobalEntanglement(BaseFeatureMap):
    """
    Adaptive Overlap Map with Sparse Global Entanglement

    This feature map encodes an 80-dimensional, normalized PCA-reduced input into a 10-qubit circuit by partitioning
    the input into overlapping blocks. The block assignment is guided by offline feature correlation metrics and
    can be adapted via custom mappings (psi_mappings). Each block is assigned to a dedicated qubit and is encoded
    using a fixed, non-commuting rotation sequence. For qubit q, the i-th rotation is implemented as

        R_{σ_q(i)}(2π · s_q · x[ψ_q(i)])

    where:
      • σ_q(i) is the fixed rotation order for qubit q (e.g. "RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY")
      • ψ_q is the mapping selecting the feature indices from the 80-dimensional input for qubit q
      • s_q is the ensemble scaling factor for qubit q, provided as a list of fixed parameters (one per qubit)
      • The global scaling parameter is also applied.

    After local encoding, a hybrid entangler is applied. It consists of a standard ladder entangler (CNOT gates connecting
    adjacent qubits) and a sparse set of long-range (butterfly-style) entanglement links that are selectively added
    based on offline analysis.

    The resulting quantum kernel is given by:
        K(x,x') = |⟨0| U_E^(hybrid) [ ⨂_(q=1)^10 ∏_(i=1)^8 R_{σ_q(i)}(2π · s_q · x[ψ_q(i)]) ] |0⟩|²

    By default, if no custom mappings are provided, the input is partitioned into 10 contiguous non-overlapping blocks.
    The default rotation sequence for every qubit is:
        ["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"]
    and the default long-range links are set to [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)].
    """

    def __init__(self,
                 n_qubits: int = 10,
                 block_size: int = 8,
                 scaling: float = 1.0,
                 ensemble_scaling: Optional[List[float]] = None,
                 rotation_orders: Optional[List[List[str]]] = None,
                 psi_mappings: Optional[List[List[int]]] = None,
                 long_range_links: Optional[List[Tuple[int, int]]] = None) -> None:
        """Initialize the Adaptive Overlap Map with Sparse Global Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            block_size (int, optional): Number of features per block. With 10 qubits, the total input dimension is
                                          n_qubits * block_size (default 80).
            scaling (float, optional): Global scaling parameter used to compute rotation angles as
                                         2π * scaling * x. Defaults to 1.0.
            ensemble_scaling (Optional[List[float]], optional): A list of length n_qubits containing fixed scaling factors
                                         for each qubit (s_q). If not provided, each is set to 1.0.
            rotation_orders (Optional[List[List[str]]], optional): A list of length n_qubits specifying the fixed rotation
                                         sequence for each qubit. Each inner list must have block_size elements.
                                         If not provided, the default sequence
                                         ["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"] is used for every qubit.
            psi_mappings (Optional[List[List[int]]], optional): A list of length n_qubits containing the mapping for
                                         selecting input feature indices for each qubit. Each mapping is a list of
                                         block_size indices (0 to n_qubits*block_size - 1). If not provided, the
                                         identity mapping (contiguous, non-overlapping blocks) is used.
            long_range_links (Optional[List[Tuple[int, int]]], optional): Additional long-range entanglement links (as
                                         tuples of qubit indices) to be applied after the ladder entangler.
                                         If not provided, a default set [(0,5), (1,6), (2,7), (3,8), (4,9)] is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.block_size = block_size
        self.total_features = n_qubits * block_size
        self.scaling = scaling
        # Effective global scaling factor: each rotation angle is computed as 2π * scaling * (ensemble scaling) * x
        self.effective_scaling = 2 * np.pi * scaling

        # Set ensemble scaling factors for each qubit
        if ensemble_scaling is None:
            self.ensemble_scaling = [1.0] * n_qubits
        else:
            if len(ensemble_scaling) != n_qubits:
                raise ValueError(f"ensemble_scaling must have {n_qubits} elements.")
            self.ensemble_scaling = ensemble_scaling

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

        # Set default psi_mappings if not provided (identity mapping: contiguous, non-overlapping blocks)
        if psi_mappings is None:
            self.psi_mappings = [list(range(q * block_size, (q + 1) * block_size)) for q in range(n_qubits)]
        else:
            if len(psi_mappings) != n_qubits:
                raise ValueError(f"psi_mappings must have {n_qubits} elements.")
            for mapping in psi_mappings:
                if len(mapping) != block_size:
                    raise ValueError(f"Each psi mapping must have {block_size} elements.")
            self.psi_mappings = psi_mappings

        # Set default long-range entanglement links if not provided
        if long_range_links is None:
            self.long_range_links = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        else:
            self.long_range_links = long_range_links

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Overlap Map with Sparse Global Entanglement.
        
        For each qubit q, a fixed non-commuting rotation sequence is applied using input features selected
        via psi_mappings[q] and the rotation order specified in rotation_orders[q]. The rotation angle for the
        i-th gate on qubit q is computed as:
            angle = 2π * scaling * ensemble_scaling[q] * x[ psi_mappings[q][i] ]
        After local encoding, a standard ladder entangler (adjacent qubits connected by CNOT gates) is applied,
        and then additional sparse long-range entanglement links are inserted as defined in long_range_links.
        
        Args:
            x (np.ndarray): Input data array with shape (total_features,), typically 80-dimensional.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")

        # Local Encoding: apply fixed rotation sequence on each qubit
        for q in range(self.n_qubits):
            mapping = self.psi_mappings[q]      # Feature indices for qubit q
            rot_order = self.rotation_orders[q]  # Rotation order for qubit q
            scale_q = self.ensemble_scaling[q]   # Ensemble scaling for qubit q
            for i in range(self.block_size):
                angle = self.effective_scaling * scale_q * x[mapping[i]]
                if rot_order[i] == "RX":
                    qml.RX(phi=angle, wires=[q])
                elif rot_order[i] == "RY":
                    qml.RY(phi=angle, wires=[q])
                elif rot_order[i] == "RZ":
                    qml.RZ(phi=angle, wires=[q])
                else:
                    raise ValueError(f"Unsupported rotation gate: {rot_order[i]}")

        # Ladder Entangler: Connect adjacent qubits
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])

        # Sparse Long-Range (Butterfly-Style) Entangler: Apply additional entanglement links
        for (q1, q2) in self.long_range_links:
            qml.CNOT(wires=[q1, q2])
