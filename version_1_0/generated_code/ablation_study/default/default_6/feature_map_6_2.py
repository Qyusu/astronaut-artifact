import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

from typing import Optional, List


class AdaptiveOverlapExtendedPermutationFeatureMap(BaseFeatureMap):
    """Adaptive Overlap and Non-local Boost Feature Map.

    This feature map implements an adaptive overlapping segmentation of an 80-dimensional pre-ordered input
    (where feature ordering is determined offline via ranking based on correlation and importance metrics).
    The input is partitioned into 8 layers using a sliding window scheme. The feature assignment for layer l
    is defined by the function:

        h(l, j) = (sum_{k=0}^{l-1} strides[k]) + j

    for j = 0,...,9 (using 0-indexing), where strides is a list of variable stride values (of length layers-1).
    With a fixed window size of 10 per layer, the required input dimension is:

        required_dim = 10 + sum(strides)

    In our default setting (layers=8), we choose strides so that required_dim = 80. Each layer encodes 10 features
    using fixed (non-trainable) rotations R_Z and R_X with angles given by (α_l * π * x), where α_l is a layer-
    specific scaling factor determined offline. After encoding, a compounded permutation operator U_perm^(l) is applied,
    which is designed to combine a cyclic shift with an interleaving operation and (in selected layers) an additional reversal,
    thereby selectively reordering qubit registers in a manner optimized for hardware connectivity.

    Local entanglement is then introduced by a hybrid scheme: for odd-numbered layers (1-indexed odd, i.e. 0-index even)
    a sequential CNOT chain is applied, and for even-numbered layers (0-index odd) a circular ControlledPhaseShift network
    is executed. Additionally, in layers 2 and 6 (i.e. 1-indexed layers 2 and 6, corresponding to 0-indexed layers 1 and 5),
    an extra non-local entanglement module U_NL is inserted to provide long-range controlled-phase connections across
    predetermined qubit pairs; here, the set E of qubit pairs is chosen based on global correlation and hardware noise
    mitigation considerations.

    Overall, the circuit implements the transformation:

      Φ(x) = ∏_{l=1}^{8} [ U_{NL}^{(l)}  U_{ent}^{(l)}  U_{perm}^{(l)}  (⊗_{j=1}^{10} R_Z(α_l π x_{h(l,j)})  R_X(α_l π x_{h(l,j)})) ]

    where, for each layer l:
      - U_{perm}^{(l)} is the compounded permutation operator,
      - U_{ent}^{(l)} = { sequential CNOT chain if l is odd, circular CPHASE network if l is even }, and
      - U_{NL}^{(l)} = I unless l ∈ {2,6} (1-indexed), in which case U_{NL}^{(l)} applies fixed long-range CPHASE gates.

    Hyperparameters:
      - n_qubits (int): Number of qubits. Default is 10.
      - layers (int): Number of layers. Default is 8.
      - scaling_factors (np.ndarray): Array of layer-specific scaling factors α_l (length must equal layers).
                                      If None, defaults to an array of ones.
      - strides (List[int]): List of stride values for overlapping segmentation (length must equal layers - 1).
                              The required input dimension is 10 + sum(strides). For layers=8 and 80-dimensional input,
                              a valid default is [10, 10, 10, 10, 10, 10, 10].
      - layer_permutations (List[List[int]]): List of compounded permutation patterns for each layer.
                                               Each permutation is a list of length n_qubits. If None (and n_qubits==10 and layers==8),
                                               a default set is generated.
      - entangler_phase (float): Phase angle for ControlledPhaseShift in the local (hybrid) entanglement stage.
                                 Default is π/4.
      - non_local_phase (float): Phase angle for non-local entanglement applied in layers 2 and 6.
                                 Default is π/4.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 layers: int = 8,
                 scaling_factors: Optional[np.ndarray] = None,
                 strides: Optional[List[int]] = None,
                 layer_permutations: Optional[List[List[int]]] = None,
                 entangler_phase: float = np.pi/4,
                 non_local_phase: float = np.pi/4) -> None:
        """Initialize the Adaptive Overlap and Non-local Boost Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            layers (int, optional): Number of layers. Default is 8.
            scaling_factors (np.ndarray, optional): Array of scaling factors α_l for each layer (length must equal layers).
                                                    If None, defaults to ones.
            strides (List[int], optional): List of stride values for segmentation (length must equal layers - 1).
                                           For an 80-dimensional input with window size 10, a valid default is [10]*7.
            layer_permutations (List[List[int]], optional): Compounded permutation patterns for each layer.
                                                              Each must be a list of length n_qubits.
                                                              If None and n_qubits==10 and layers==8, a default set is generated.
            entangler_phase (float, optional): Phase angle for local entanglement (CPHASE in even layers).
                                               Default is π/4.
            non_local_phase (float, optional): Phase angle for non-local entanglement (applied in layers 2 and 6).
                                               Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.entangler_phase: float = entangler_phase
        self.non_local_phase: float = non_local_phase
        self.window_size: int = 10  # Each layer encodes 10 features

        # Set scaling factors α_l; default to ones if not provided
        if scaling_factors is None:
            self.scaling_factors = np.ones(layers)
        else:
            if len(scaling_factors) != layers:
                raise ValueError(f"scaling_factors must have length {layers} (got {len(scaling_factors)}).")
            self.scaling_factors = scaling_factors

        # Set strides for adaptive overlapping segmentation
        if layers > 1:
            if strides is None:
                # For an 80-dimensional input with 8 layers and window size 10, strides must sum to 70.
                # A valid default is uniform segmentation: [10, 10, 10, 10, 10, 10, 10] (no overlap).
                # For overlap, one could use smaller strides, but that would require an input < 80 dims.
                self.strides = [10] * (layers - 1)
            else:
                if len(strides) != layers - 1:
                    raise ValueError(f"strides must have length {layers - 1} (got {len(strides)}).")
                if sum(strides) + self.window_size != 80:
                    raise ValueError(f"The sum of strides plus window size must equal 80 (got {sum(strides) + self.window_size}).")
                self.strides = strides
        else:
            self.strides = []

        # Compute the required input dimension based on the sliding window approach
        self.required_dim: int = self.window_size + sum(self.strides)  # Should be 80

        # Initialize layer-specific compounded permutation patterns
        if layer_permutations is None:
            if n_qubits == 10 and layers == 8:
                # Default compounded permutations optimized for connectivity:
                # These examples combine cyclic shift and interleaving (with reversal in selected layers).
                self.layer_permutations = [
                    [1, 3, 5, 7, 9, 0, 2, 4, 6, 8],              # Layer 1
                    [2, 4, 6, 8, 0, 9, 7, 5, 3, 1],              # Layer 2
                    [8, 6, 4, 2, 0, 1, 3, 5, 7, 9],              # Layer 3
                    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],              # Layer 4 (reversal)
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],              # Layer 5 (identity)
                    [3, 5, 7, 9, 0, 1, 2, 4, 6, 8],              # Layer 6
                    [1, 2, 4, 6, 8, 9, 7, 5, 3, 0],              # Layer 7
                    [1, 3, 5, 7, 9, 0, 2, 4, 6, 8]               # Layer 8
                ]
            else:
                self.layer_permutations = [list(range(n_qubits)) for _ in range(layers)]
        else:
            if len(layer_permutations) != layers:
                raise ValueError(f"layer_permutations must be a list of {layers} permutations (got {len(layer_permutations)}).")
            for perm in layer_permutations:
                if len(perm) != n_qubits:
                    raise ValueError(f"Each permutation must have length equal to n_qubits ({n_qubits}).")
            self.layer_permutations = layer_permutations

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum feature map circuit.
        
        The input x is assumed to be a 1D numpy array representing the pre-ordered feature vector.
        Only the first 'required_dim' features are used (required_dim should be 80 by default).
        An error is raised if x has fewer features than required.
        
        For each layer l (0-indexed):
          - A sliding window of 10 features is extracted from x starting at index (sum of strides for previous layers).
          - Each feature is encoded using R_Z and R_X rotations with angles = scaling_factors[l] * π * feature.
          - A compounded permutation operator U_perm^(l) is applied via SWAP gates using the layer-specific permutation.
          - In layers 2 and 6 (0-indexed l == 1 or l == 5), a non-local entanglement module U_NL is applied.
          - Finally, local entanglement U_ent^(l) is executed: sequential CNOT chain for odd (1-indexed) layers and
            circular ControlledPhaseShift network for even (1-indexed) layers.
        
        Args:
            x (np.ndarray): Input data array. Its length must be at least {req}.
        """.format(req=self.required_dim)
        
        if x.shape[0] < self.required_dim:
            raise ValueError(f"Input dimension must be at least {self.required_dim} (got {x.shape[0]}).")
        
        # Use only the first 'required_dim' features from x
        x_used = x[:self.required_dim]
        
        # Process each layer sequentially
        for l in range(self.layers):
            # Determine the starting index for layer l using the adaptive sliding window
            base_idx = sum(self.strides[:l]) if l > 0 else 0
            
            # Step 1: Encoding - apply R_Z and R_X rotations for the 10 features of this layer
            for j in range(self.window_size):
                feature_index = base_idx + j
                angle = self.scaling_factors[l] * np.pi * x_used[feature_index]
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])
            
            # Step 2: Apply the compounded permutation operator U_perm^(l)
            permutation = self.layer_permutations[l]
            self._apply_permutation(permutation)
            
            # Step 3: For layers 2 and 6 (0-index l == 1 or l == 5), apply the non-local entanglement module U_NL^(l)
            if l in [1, 5]:
                self._apply_non_local_entanglement()
            
            # Step 4: Apply local entanglement U_ent^(l)
            if l % 2 == 0:
                # For odd-numbered layers (1-indexed odd; 0-indexed even): sequential CNOT chain
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
            else:
                # For even-numbered layers (1-indexed even; 0-indexed odd): circular ControlledPhaseShift network
                for q in range(self.n_qubits):
                    target = (q + 1) % self.n_qubits
                    qml.ControlledPhaseShift(phi=self.entangler_phase, wires=[q, target])

    def _apply_permutation(self, permutation: List[int]) -> None:
        """Apply a compounded permutation to the qubit register using SWAP gates.
        
        The permutation is decomposed into cycles. For each cycle, SWAP gates are applied to reorder the qubits
        according to the given permutation pattern.
        
        Args:
            permutation (List[int]): A list of length n_qubits representing the permutation. For each index i,
                                       permutation[i] specifies the target position for the qubit originally at i.
        """
        visited = [False] * self.n_qubits
        for i in range(self.n_qubits):
            if not visited[i]:
                cycle = []
                j = i
                while not visited[j]:
                    visited[j] = True
                    cycle.append(j)
                    j = permutation[j]
                if len(cycle) > 1:
                    for k in range(len(cycle) - 1):
                        qml.SWAP(wires=[cycle[k], cycle[k + 1]])

    def _apply_non_local_entanglement(self) -> None:
        """Apply the fixed non-local entanglement module U_NL.
        
        In layers 2 and 6, this module establishes long-range controlled-phase connections among predetermined
        qubit pairs. The default set E of qubit pairs is chosen based on global correlation and hardware noise
        mitigation considerations. Here, we use the set:
            E = [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]
        Each pair receives a ControlledPhaseShift gate with phase = non_local_phase.
        """
        E = [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]
        for (u, v) in E:
            qml.ControlledPhaseShift(phi=self.non_local_phase, wires=[u, v])
