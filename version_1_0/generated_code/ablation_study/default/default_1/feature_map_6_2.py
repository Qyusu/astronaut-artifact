import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports
from typing import List, Optional


class HierarchicalOverlappingBlockMapWithGlobalReuploading(BaseFeatureMap):
    """
    Hierarchical Overlapping Block Map with Global Reuploading

    This feature map implements a hierarchical encoding strategy over a 10-qubit circuit using an 80-dimensional input.
    The encoding proceeds in three stages:

      1. Local Overlapping Block Encoding:
         The 80-dimensional input is segmented into blocks according to an overlapping mapping defined via offline
         feature correlation and separability analyses. Each qubit q is assigned a block of features specified by a
         mapping ψ₍q₎ (a list of indices into the input vector). On each qubit, a fixed non-commuting rotation
         sequence ρ₍q₎ (which can be distinct for each qubit) is applied over the block. Each rotation uses an angle
         computed as 2π * s * x, where s is a fixed scaling parameter and x is the normalized feature value.

      2. Global Reuploading:
         Independently, the same 80-dimensional input is partitioned into 8 layers (with 10 features per layer) and
         applied uniformly on all qubits using a fixed rotation order (RX, then RY, then RZ). This layer integrates
         global context into the encoding.

      3. Hierarchical Entanglement:
         A hierarchical entangler is applied in two stages. First, a ladder (adjacent qubit) entangler connects qubits
         sequentially. Then, a second-tier "tree-like" entanglement is applied by connecting qubits across the circuit
         (e.g., pairing qubits separated by n_qubits//2) to capture multi-scale correlations analogous to multi-scale
         (convolutional) feature extraction in classical networks.

    The final quantum kernel is given by:
      K(x, x') = |⟨0| U_E^(hier) · U_R^(global)(x) · (⊗₍q=1₎^(10) ∏₍i=1₎^(8) R_{ρ₍q₎(i)}(2π x_{ψ₍q₎(i)})) |0⟩|²

    All parameters are non-trainable and set by default. Optional hardware-aware error mitigation strategies
    (e.g., bit-flip tolerance protocols) may be integrated externally if necessary.

    Args:
        BaseFeatureMap: Base feature map class that provides common structure for quantum feature maps.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 block_size: int = 8,
                 n_layers: int = 8,
                 scaling: float = 1.0,
                 rotation_orders: Optional[List[List[str]]] = None,
                 overlap_mappings: Optional[List[List[int]]] = None) -> None:
        """Initialize the Hierarchical Overlapping Block Map with Global Reuploading feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            block_size (int, optional): Number of features per local block assigned to each qubit. Defaults to 8.
            n_layers (int, optional): Number of layers for the global reuploading stage. With 10 qubits, the global
                                        input dimension is n_qubits * n_layers (default 80).
            scaling (float, optional): Scaling factor s used to compute rotation angles as 2π * s * x. Defaults to 1.0.
            rotation_orders (Optional[List[List[str]]], optional): A list of length n_qubits containing the local rotation
                                        sequence for each qubit. Each inner list must have length equal to block_size.
                                        If not provided, a default is used: for odd-indexed qubits (1-indexed),
                                        ["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"], and for even-indexed
                                        qubits, ["RZ", "RX", "RY", "RZ", "RX", "RY", "RZ", "RX"].
            overlap_mappings (Optional[List[List[int]]], optional): A list of length n_qubits containing mappings (lists of indices)
                                        that select the local block features from the 80-dimensional input. Each mapping must
                                        have length equal to block_size and indices in the range [0, n_qubits * n_layers).
                                        If not provided, a default contiguous (non-overlapping) mapping is used: for qubit q,
                                        mapping = range(q * block_size, (q+1) * block_size).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.n_layers: int = n_layers
        
        # The global input dimension is n_qubits * n_layers, which must equal 80 for the default PCA-reduced input
        self.global_dim: int = n_qubits * n_layers
        if self.global_dim != 80:
            raise ValueError(f"Global input dimension (n_qubits * n_layers) must be 80, got {self.global_dim}.")

        # For local encoding, each qubit uses block_size features; the input x remains 80-dimensional.
        self.total_features: int = self.global_dim  # Expected to be 80
        
        # Define the effective scaling factor for rotations
        self.scaling: float = 2 * np.pi * scaling
        
        # Set default local rotation orders if not provided
        if rotation_orders is None:
            self.rotation_orders = []
            for q in range(self.n_qubits):
                if (q + 1) % 2 == 1:  # odd-indexed qubits (1-indexed)
                    self.rotation_orders.append(["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"])
                else:  # even-indexed qubits
                    self.rotation_orders.append(["RZ", "RX", "RY", "RZ", "RX", "RY", "RZ", "RX"])
        else:
            if len(rotation_orders) != self.n_qubits:
                raise ValueError(f"rotation_orders must have {self.n_qubits} elements.")
            for order in rotation_orders:
                if len(order) != self.block_size:
                    raise ValueError(f"Each rotation order must have {self.block_size} elements.")
            self.rotation_orders = rotation_orders

        # Set default overlapping mappings if not provided
        if overlap_mappings is None:
            self.overlap_mappings = []
            # Default: for each qubit q, assign the contiguous block [q*block_size, (q+1)*block_size)
            for q in range(self.n_qubits):
                mapping = list(range(q * self.block_size, (q + 1) * self.block_size))
                self.overlap_mappings.append(mapping)
        else:
            if len(overlap_mappings) != self.n_qubits:
                raise ValueError(f"overlap_mappings must have {self.n_qubits} elements.")
            for mapping in overlap_mappings:
                if len(mapping) != self.block_size:
                    raise ValueError(f"Each overlap mapping must have {self.block_size} elements.")
                if any(idx < 0 or idx >= self.total_features for idx in mapping):
                    raise ValueError(f"Each index in overlap mapping must be between 0 and {self.total_features - 1}.")
            self.overlap_mappings = overlap_mappings
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Overlapping Block Map with Global Reuploading.
        
        The circuit is constructed as follows:
          1. Local Overlapping Block Encoding:
             For each qubit q, select features according to overlap_mappings[q] and apply the fixed non-commuting
             rotation sequence specified by rotation_orders[q].
          2. Global Reuploading:
             The input x is partitioned into n_layers layers (each of n_qubits features) and, for each layer, the same
             fixed rotation sequence (RX, then RY, then RZ) is applied to every qubit.
          3. Hierarchical Entanglement:
             First, a ladder entangler connects adjacent qubits.
             Then, a tree-like entangler connects qubits in a higher-level structure (here implemented by connecting
             each qubit with the qubit at index (q + n_qubits//2), for q in range(n_qubits//2)).
        
        Args:
            x (np.ndarray): Input data array of shape (total_features,), typically (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")
        
        # Stage 1: Local Overlapping Block Encoding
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
        
        # Stage 2: Global Reuploading
        # Partition x into n_layers blocks of n_qubits features each (contiguous partitioning)
        for layer in range(self.n_layers):
            for q in range(self.n_qubits):
                idx = layer * self.n_qubits + q
                angle = self.scaling * x[idx]
                # Apply fixed rotation sequence: RX -> RY -> RZ
                qml.RX(phi=angle, wires=[q])
                qml.RY(phi=angle, wires=[q])
                qml.RZ(phi=angle, wires=[q])
        
        # Stage 3: Hierarchical Entanglement
        # Part A: Ladder Entangler - connect adjacent qubits
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        
        # Part B: Tree-like Entangler - connect each qubit with the qubit at index q + n_qubits//2
        half = self.n_qubits // 2
        for q in range(half):
            target = q + half
            if target < self.n_qubits:
                qml.CNOT(wires=[q, target])
