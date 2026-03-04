import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports
from typing import List, Optional, Tuple


class CorrelationGuidedPartialOverlapMapWithFixedLadderEntanglement(BaseFeatureMap):
    """
    Correlation-Guided Partial Overlap Map with Fixed Ladder Entanglement

    This feature map encodes an 80-dimensional, normalized PCA-reduced input by partitioning it into
    feature blocks based on offline correlation analysis. In a selective overlapping strategy, each block
    (assigned to a qubit) is allowed to share features with adjacent blocks according to a custom mapping
    (ψ₍q₎). On each qubit, a fixed non-commuting rotation sequence is applied. The rotation for the i-th
    element on qubit q is given by R_{σ_q(i)} with an angle computed as 2πλ · s_{q,i} · x₍φ_q(i)₎, where:
      • σ_q(i) is the fixed, customized rotation order (e.g. "RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY")
      • φ_q is a mapping function selecting the input feature indices for qubit q
      • s_{q,i} is an offline-calibrated scaling factor for the i-th rotation on qubit q
      • λ is a fixed global scaling parameter.

    After local encoding, a fixed ladder entangler that connects adjacent qubits via CNOT gates is applied.
    Additionally, selective long-range entanglement links (based on offline separability metrics) are inserted
    to capture essential global correlations while keeping the circuit shallow.

    The quantum kernel is defined as:
      K(x,x') = |⟨0| U_E^(sparse) [ ⨂_(q=1)^(10) ∏_(i=1)^(8) R_{σ_q(i)}(2πλ · s_{q,i} · x₍φ_q(i)₎) ] |0⟩|².

    By default, if no custom mappings are provided, the input is divided into 10 contiguous (non-overlapping) blocks.
    All parameters are non-trainable and set via offline calibration.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 block_size: int = 8,
                 scaling: float = 1.0,
                 rotation_orders: Optional[List[List[str]]] = None,
                 phi_mappings: Optional[List[List[int]]] = None,
                 custom_scaling_factors: Optional[List[List[float]]] = None,
                 long_range_links: Optional[List[Tuple[int, int]]] = None) -> None:
        """Initialize the Correlation-Guided Partial Overlap Map with Fixed Ladder Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            block_size (int, optional): Number of features per block. With 10 qubits, the total input dimension
                                          is n_qubits * block_size (default 80).
            scaling (float, optional): Global fixed scaling parameter λ used to compute rotation angles as 2π * λ * x.
                                         Defaults to 1.0.
            rotation_orders (Optional[List[List[str]]], optional): A list of length n_qubits specifying the fixed
                                          rotation order for each qubit. Each inner list must have block_size elements.
                                          If not provided, the default sequence
                                          ["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"] is used for every qubit.
            phi_mappings (Optional[List[List[int]]], optional): A list of length n_qubits containing the feature index mapping
                                          for each qubit. Each mapping (ψ₍q₎) is a list of block_size indices referring to the input
                                          feature vector (of length n_qubits*block_size). If not provided, the identity mapping is used
                                          for each qubit (i.e. contiguous non-overlapping blocks).
            custom_scaling_factors (Optional[List[List[float]]], optional): A list of length n_qubits, each containing a list
                                          of block_size scaling factors (s_{q,i}) for customizing rotation angles on each qubit.
                                          If not provided, a default value of 1.0 is used for every rotation.
            long_range_links (Optional[List[Tuple[int, int]]], optional): A list of tuples specifying additional long-range
                                          entanglement links (as pairs of qubit indices) to be applied after the ladder entangler.
                                          If not provided, a default set [(0,2), (3,5), (6,8)] is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.block_size = block_size
        self.total_features = n_qubits * block_size
        self.scaling = scaling
        # Effective global scaling: angle = 2π * scaling * (custom factor) * x
        self.effective_scaling = 2 * np.pi * scaling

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

        # Set default phi mappings (overlap mapping) if not provided
        if phi_mappings is None:
            # Default: contiguous, non-overlapping blocks
            self.phi_mappings = [list(range(q * block_size, (q + 1) * block_size)) for q in range(n_qubits)]
        else:
            if len(phi_mappings) != n_qubits:
                raise ValueError(f"phi_mappings must have {n_qubits} elements.")
            for mapping in phi_mappings:
                if len(mapping) != block_size:
                    raise ValueError(f"Each phi mapping must have {block_size} elements.")
            self.phi_mappings = phi_mappings

        # Set default custom scaling factors if not provided
        if custom_scaling_factors is None:
            self.custom_scaling_factors = [[1.0] * block_size for _ in range(n_qubits)]
        else:
            if len(custom_scaling_factors) != n_qubits:
                raise ValueError(f"custom_scaling_factors must have {n_qubits} elements.")
            for factors in custom_scaling_factors:
                if len(factors) != block_size:
                    raise ValueError(f"Each scaling factor list must have {block_size} elements.")
            self.custom_scaling_factors = custom_scaling_factors

        # Set default long-range entanglement links if not provided
        if long_range_links is None:
            self.long_range_links = [(0, 2), (3, 5), (6, 8)]
        else:
            self.long_range_links = long_range_links

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Correlation-Guided Partial Overlap Map with Fixed Ladder Entanglement.
        
        The circuit first applies, on each qubit, a local encoding using a fixed non-commuting rotation sequence.
        For qubit q and its i-th rotation, the angle is computed as:
            angle = 2π * scaling * s_{q,i} * x[φ_q(i)]
        Following this local encoding, a ladder entangler (CNOT gates connecting adjacent qubits) is applied,
        and then additional selective long-range entanglement links are inserted.
        
        Args:
            x (np.ndarray): Input data array with shape (total_features,), typically 80-dimensional.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")

        # Local encoding on each qubit
        for q in range(self.n_qubits):
            mapping = self.phi_mappings[q]           # Mapping φ_q
            rot_order = self.rotation_orders[q]       # Rotation order σ_q
            scale_factors = self.custom_scaling_factors[q]  # Custom scaling s_{q,i}
            for i in range(self.block_size):
                angle = self.effective_scaling * scale_factors[i] * x[mapping[i]]
                if rot_order[i] == "RX":
                    qml.RX(phi=angle, wires=[q])
                elif rot_order[i] == "RY":
                    qml.RY(phi=angle, wires=[q])
                elif rot_order[i] == "RZ":
                    qml.RZ(phi=angle, wires=[q])
                else:
                    raise ValueError(f"Unsupported rotation gate: {rot_order[i]}")

        # Apply fixed ladder entangler: connect adjacent qubits
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        
        # Apply selective long-range entanglement links
        for (q1, q2) in self.long_range_links:
            qml.CNOT(wires=[q1, q2])
