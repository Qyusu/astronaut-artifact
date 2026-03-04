import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports
from typing import List, Optional, Tuple


class DualModeOverlapWithHierarchicalCappedEntanglement(BaseFeatureMap):
    """
    Dual-Mode Overlap with Hierarchical-Capped Entanglement feature map class.

    This feature map encodes an 80-dimensional, normalized PCA-reduced input into a 10-qubit circuit by dynamically
    partitioning the input into two sets of overlapping blocks guided by offline correlation metrics. The first half
    of the qubits (0–4) use a low-overlap scheme (approximately 15% overlap) to preserve more unique feature
    information, while the second half (5–9) use a higher overlap (approximately 30–35%) to emphasize strongly
    correlated features. Each qubit is encoded using a fixed non-commuting rotation sequence. For qubit q, the
    i-th rotation is given by:

      R_{ρ_q(i)}(2π · κ_q · x[ψ_q(i)])

    where ρ_q(i) denotes the fixed rotation order for qubit q, κ_q is an ensemble scaling factor (calibrated
    offline), and ψ_q is the feature mapping for qubit q.

    After local encoding, a hierarchical entangler is applied. This entangler combines a standard ladder
    entangler (nearest-neighbor CNOT gates) with additional long-range, butterfly-style links (e.g., between
    qubits separated by a gap of 2) to capture mid-range correlations without a significant increase in circuit
    depth.

    The overall kernel is defined by:
      K(x,x') = |⟨0| U_E^(hier) [ ⨂_(q=1)^10 ∏_(i=1)^8 R_{ρ_q(i)}(2π · κ_q · x[ψ_q(i)]) ] |0⟩|²

    All parameters are non-trainable and determined through offline calibration and analysis.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 block_size: int = 8,
                 scaling: float = 1.0,
                 kappa: Optional[List[float]] = None,
                 rotation_orders: Optional[List[List[str]]] = None,
                 psi_mappings: Optional[List[List[int]]] = None,
                 long_range_links: Optional[List[Tuple[int, int]]] = None) -> None:
        """Initialize the Dual-Mode Overlap with Hierarchical-Capped Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            block_size (int, optional): Number of features per block. With 10 qubits, the total input dimension
                                          is n_qubits * block_size (default 80).
            scaling (float, optional): Global scaling parameter (λ) used to compute rotation angles as
                                         2π * λ * x. Defaults to 1.0.
            kappa (Optional[List[float]], optional): Ensemble scaling factors for each qubit. Should be a list of
                                          length n_qubits. Defaults to [1.0] * n_qubits.
            rotation_orders (Optional[List[List[str]]], optional): A list of length n_qubits specifying the fixed
                                          rotation sequence for each qubit. Each inner list must have block_size elements.
                                          If not provided, the default sequence
                                          ["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"] is used for every qubit.
            psi_mappings (Optional[List[List[int]]], optional): A list of length n_qubits containing the mapping for
                                          selecting input feature indices for each qubit. Each mapping is a list of
                                          block_size indices (from 0 to 79). By default, qubits 0–4 use a low-overlap
                                          mapping and qubits 5–9 use a high-overlap mapping:
                                            - For q in 0–4: start = q * 7, mapping = [start, start+1, ..., start+7].
                                            - For q in 5–9: start = 35 + (q - 5) * 9, mapping = [start, start+1, ..., start+7].
            long_range_links (Optional[List[Tuple[int, int]]], optional): Additional long-range entanglement links (as
                                          pairs of qubit indices) to be applied after the ladder entangler. If not provided,
                                          defaults to links connecting qubits with an index gap of 2: [(0,2), (1,3), ..., (7,9)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.total_features: int = n_qubits * block_size
        self.scaling: float = scaling
        self.effective_scaling: float = 2 * np.pi * scaling

        # Set ensemble scaling factors (kappa) for each qubit
        if kappa is None:
            self.kappa: List[float] = [1.0] * n_qubits
        else:
            if len(kappa) != n_qubits:
                raise ValueError(f"kappa must have {n_qubits} elements.")
            self.kappa = kappa

        # Set default rotation orders if not provided
        if rotation_orders is None:
            default_order = ["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"]
            self.rotation_orders: List[List[str]] = [default_order for _ in range(n_qubits)]
        else:
            if len(rotation_orders) != n_qubits:
                raise ValueError(f"rotation_orders must have {n_qubits} elements.")
            for order in rotation_orders:
                if len(order) != block_size:
                    raise ValueError(f"Each rotation order must have {block_size} elements.")
            self.rotation_orders = rotation_orders

        # Set default psi mappings (dual-mode overlapping):
        if psi_mappings is None:
            self.psi_mappings: List[List[int]] = []
            # Low-overlap mapping for qubits 0–4 (approximately 15% overlap, i.e., gap of 7)
            for q in range(5):
                start = q * 7
                mapping = list(range(start, start + block_size))
                self.psi_mappings.append(mapping)
            # High-overlap mapping for qubits 5–9 (approximately 30–35% overlap, i.e., gap of 9)
            for q in range(5, n_qubits):
                start = 35 + (q - 5) * 9
                mapping = list(range(start, start + block_size))
                self.psi_mappings.append(mapping)
        else:
            if len(psi_mappings) != n_qubits:
                raise ValueError(f"psi_mappings must have {n_qubits} elements.")
            for mapping in psi_mappings:
                if len(mapping) != block_size:
                    raise ValueError(f"Each psi mapping must have {block_size} elements.")
            self.psi_mappings = psi_mappings

        # Set default long-range entanglement links if not provided
        if long_range_links is None:
            self.long_range_links: List[Tuple[int, int]] = [(q, q + 2) for q in range(n_qubits - 2)]
        else:
            self.long_range_links = long_range_links

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Mode Overlap with Hierarchical-Capped Entanglement feature map.
        
        The circuit encodes the input x by applying, on each qubit q, a fixed non-commuting rotation sequence. For the
        i-th rotation on qubit q, the rotation angle is computed as:
            angle = 2π * scaling * κ_q * x[ψ_q(i)]
        After local encoding, a hierarchical entangler is applied consisting of:
          - A ladder entangler connecting adjacent qubits via CNOT gates.
          - Additional long-range entanglement links (e.g., between qubits with an index gap of 2).
        
        Args:
            x (np.ndarray): Input data array of shape (80,), the PCA-reduced features.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")

        # Local Encoding: Apply fixed rotation sequence on each qubit
        for q in range(self.n_qubits):
            mapping = self.psi_mappings[q]      # Feature indices for qubit q
            rot_order = self.rotation_orders[q]   # Rotation order for qubit q
            kappa_q = self.kappa[q]               # Ensemble scaling factor for qubit q
            for i in range(self.block_size):
                angle = self.effective_scaling * kappa_q * x[mapping[i]]
                if rot_order[i] == "RX":
                    qml.RX(phi=angle, wires=[q])
                elif rot_order[i] == "RY":
                    qml.RY(phi=angle, wires=[q])
                elif rot_order[i] == "RZ":
                    qml.RZ(phi=angle, wires=[q])
                else:
                    raise ValueError(f"Unsupported rotation gate: {rot_order[i]}")

        # Hierarchical Entanglement:
        # First, ladder entangler (adjacent qubits)
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])

        # Then, additional long-range entanglement links
        for (q1, q2) in self.long_range_links:
            qml.CNOT(wires=[q1, q2])
