import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# New imports can be added below this line
from typing import List, Optional


class HybridOverlappingBlockWithGlobalReuploadingAndButterflyEntanglement(BaseFeatureMap):
    """Hybrid Overlapping Block with Global Reuploading & Butterfly Entanglement feature map.

    This feature map implements a three-stage encoding strategy for an 80-dimensional PCA-reduced input in a 10-qubit circuit.
    
    Stage 1 (Local Overlapping Block Encoding):
      The input is reconfigured into overlapping blocks based on offline feature correlation analysis. Each qubit
      is assigned a block of 8 features (the block assignment is defined by a mapping, which can be supplied via
      the 'overlap_mappings' argument). On each qubit, a fixed non-commuting rotation sequence is applied. The
      rotation sequence for qubit q is given by a preset pattern σ₍q₎ (e.g., one pattern for odd-indexed qubits and
      another for even-indexed qubits), and each rotation uses an angle computed as 2π * s * x, where s is a fixed
      scaling parameter.
    
    Stage 2 (Global Reuploading):
      The same 80-dimensional input is partitioned into 8 layers (with 10 features per layer) and applied uniformly
      on all qubits using a fixed rotation order (RX, then RY, then RZ). This reuploading layer integrates global
      context into every qubit.
    
    Stage 3 (Butterfly Entanglement):
      A butterfly connectivity pattern is applied to entangle the qubits. The butterfly entangler connects qubits
      at different scales to capture both short-range and long-range correlations.
    
    The overall kernel is defined as:
      K(x,x') = |⟨0| U_E^(butterfly) ⋅ U_R^(global)(x) ⋅ (⊗₍q=1₎^(10) ∏₍i=1₎^(8) R_{σ₍q₎(i)}(2π x_{π₍q₎(i)})) |0⟩|²
    where π₍q₎ is the overlapping block assignment for qubit q and U_R^(global)(x) applies global reuploading,
    and U_E^(butterfly) is implemented via a fixed butterfly network of CNOT gates.

    NOTE: By default, if no overlapping block mapping or local rotation orders are provided, the circuit uses a
          contiguous (non-overlapping) block assignment and two default rotation patterns:
            - For qubits with odd 1-index (q+1 odd): ['RX', 'RY', 'RZ', 'RX', 'RY', 'RZ', 'RX', 'RY']
            - For qubits with even 1-index (q+1 even): ['RZ', 'RX', 'RY', 'RZ', 'RX', 'RY', 'RZ', 'RX']

    All hyperparameters (such as n_qubits, block_size, n_layers, scaling, etc.) are set with default values
    suitable for execution on a 10-qubit simulator with an 80-dimensional input.
    """

    def __init__(self, n_qubits: int = 10, block_size: int = 8, n_layers: int = 8,
                 scaling: float = 1.0,
                 rotation_orders: Optional[List[List[str]]] = None,
                 overlap_mappings: Optional[List[List[int]]] = None) -> None:
        """Initialize the Hybrid Overlapping Block with Global Reuploading & Butterfly Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            block_size (int, optional): Number of features per local block. Defaults to 8 (total local features = 10*8 = 80).
            n_layers (int, optional): Number of layers in the global reuploading stage. Defaults to 8 (global features = 10*8 = 80).
            scaling (float, optional): Scaling parameter s for rotation angles; each angle is computed as 2π * s * x.
                                         Defaults to 1.0.
            rotation_orders (Optional[List[List[str]]], optional): A list (length n_qubits) of rotation order patterns for
                                         the local block encoding stage. Each inner list must have length equal to block_size.
                                         If not provided, a default alternating pattern is used.
            overlap_mappings (Optional[List[List[int]]], optional): A list (length n_qubits) of mappings for selecting the
                                         local block features from the input vector. Each mapping is a list of indices (length block_size)
                                         into the 80-dimensional input. If not provided, a default contiguous mapping is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.n_layers: int = n_layers
        
        # For local encoding, expected input dimension is n_qubits * block_size
        self.local_dim: int = self.n_qubits * self.block_size  
        # For global reuploading, expected input dimension is n_qubits * n_layers
        self.global_dim: int = self.n_qubits * self.n_layers
        
        # By design, the 80-dimensional input is assumed to serve both stages; hence, we require:
        if self.local_dim != self.global_dim:
            raise ValueError(f"For consistent input, local_dim (n_qubits*block_size) must equal global_dim (n_qubits*n_layers). Got {self.local_dim} != {self.global_dim}.")
        self.total_features: int = self.local_dim  # Expected input dimension (default 80)
        
        # Scaling factor: angle = 2π * scaling * x
        self.scaling: float = 2 * np.pi * scaling
        
        # Set default local rotation orders if not provided
        if rotation_orders is None:
            self.rotation_orders: List[List[str]] = []
            for q in range(self.n_qubits):
                # Using 1-indexing for pattern selection: if (q+1) is odd use Pattern A, else Pattern B
                if (q + 1) % 2 == 1:
                    self.rotation_orders.append(['RX', 'RY', 'RZ', 'RX', 'RY', 'RZ', 'RX', 'RY'])
                else:
                    self.rotation_orders.append(['RZ', 'RX', 'RY', 'RZ', 'RX', 'RY', 'RZ', 'RX'])
        else:
            if len(rotation_orders) != self.n_qubits:
                raise ValueError(f"rotation_orders must have {self.n_qubits} elements.")
            for order in rotation_orders:
                if len(order) != self.block_size:
                    raise ValueError(f"Each rotation order must have {self.block_size} elements.")
            self.rotation_orders = rotation_orders
        
        # Set default overlapping block mappings if not provided
        if overlap_mappings is None:
            self.overlap_mappings: List[List[int]] = []
            # Default: contiguous non-overlapping blocks over the 80 features
            for q in range(self.n_qubits):
                start = q * self.block_size
                mapping = list(range(start, start + self.block_size))
                self.overlap_mappings.append(mapping)
        else:
            if len(overlap_mappings) != self.n_qubits:
                raise ValueError(f"overlap_mappings must have {self.n_qubits} elements.")
            for mapping in overlap_mappings:
                if len(mapping) != self.block_size:
                    raise ValueError(f"Each overlap mapping must have {self.block_size} elements.")
            self.overlap_mappings = overlap_mappings

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Overlapping Block with Global Reuploading & Butterfly Entanglement.
        
        The encoding proceeds in three stages:
          1. Local Overlapping Block Encoding:
             For each qubit q, the input features are selected according to overlap_mappings[q] and then
             encoded using a fixed non-commuting rotation sequence given by rotation_orders[q].
          2. Global Reuploading:
             The input is also partitioned into n_layers layers (each with n_qubits features) and applied uniformly
             on all qubits using the fixed rotation order RX → RY → RZ.
          3. Butterfly Entanglement:
             A butterfly connectivity pattern is implemented using a predefined set of CNOT gates to entangle qubits
             across different scales.
        
        Args:
            x (np.ndarray): Input data array with shape (total_features,), typically (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")
        
        # Stage 1: Local Overlapping Block Encoding
        for q in range(self.n_qubits):
            mapping = self.overlap_mappings[q]  # List of indices for qubit q
            rot_order = self.rotation_orders[q]  # Rotation order for qubit q (length should be block_size)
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
        # Partition x into n_layers blocks of n_qubits features each (using contiguous partitioning)
        for layer in range(self.n_layers):
            for q in range(self.n_qubits):
                idx = layer * self.n_qubits + q
                angle = self.scaling * x[idx]
                # Fixed rotation order for global reuploading: RX -> RY -> RZ
                qml.RX(phi=angle, wires=[q])
                qml.RY(phi=angle, wires=[q])
                qml.RZ(phi=angle, wires=[q])
        
        # Stage 3: Butterfly Entanglement
        # Define a fixed butterfly connectivity pattern as a list of qubit pairs
        butterfly_pairs = [
            (0, 5), (1, 6), (2, 7), (3, 8), (4, 9),  # Connecting first half with second half
            (0, 3), (1, 4), (2, 5), (3, 6), (4, 7), (5, 8), (6, 9)  # Additional cross connections
        ]
        for (a, b) in butterfly_pairs:
            qml.CNOT(wires=[a, b])
