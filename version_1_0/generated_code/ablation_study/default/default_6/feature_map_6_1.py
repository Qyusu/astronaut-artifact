import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

from typing import Optional, List


class AdaptiveOverlapExtendedPermutationFeatureMap(BaseFeatureMap):
    """Adaptive Overlap and Extended Permutation Feature Map.
    
    This feature map first assumes that the 80-dimensional normalized input has been pre-ordered
    (via offline feature ranking based on correlation and importance metrics).
    It then segments the input into 8 layers using an adaptive overlapping scheme. For each layer l,
    a sliding window selects 10 features based on the mapping function:

         f(l, j) = sum_{k=1}^{l-1} s_k + (j - 1)   (using 0-indexing),

    where s_k is the stride for the transition between layers (determined offline).
    Each selected feature is encoded via consecutive R_Z and R_X rotations with angles
    computed as (α_l * π * x), where α_l is the layer-dependent scaling factor (also calibrated offline).
    
    Immediately after the rotations, a compounded permutation operator U_perm^(l) is applied;
    this operator is a combination of a cyclic shift, an interleaving step, and in selected layers an additional reversal,
    designed to thoroughly reassign qubit registers and enhance intra-layer mixing.
    
    The entanglement stage is hybrid. For layers with odd indices (1-indexed odd, i.e. 0-index even), a sequential
    CNOT chain (linking adjacent qubits) is applied; for even layers (0-index odd), a circular ControlledPhaseShift (CPHASE)
    network is used. Additionally, in layers 4 and 8 (i.e. 0-indexed layers 3 and 7), a fixed non-local entanglement module
    U_NL is executed, which applies long-range CPHASE connections over predetermined qubit pairs to capture global associations.
    
    The overall circuit for an input x is given by:

      Φ(x) = ∏_{l=1}^{8} [ U_NL^(l) · U_ent^(l) · U_perm^(l) · (⊗_{j=1}^{10} R_Z(α_l π x_{f(l,j)}) R_X(α_l π x_{f(l,j)}) ) ]

    Note that in the circuit, the operations are applied in the order they are called, effectively
    performing the rotations first, followed by the permutation, then (if applicable) non-local entanglement,
    and finally the hybrid entanglement stage.
    
    Hyperparameters:
      - n_qubits (int): Number of qubits. Default is 10.
      - layers (int): Number of layers. Default is 8.
      - scaling_factors (np.ndarray): Array of layer-specific scaling factors α_l (length must equal layers).
                                      If None, defaults to an array of ones.
      - strides (List[int]): List of stride values s_k for k = 1,...,layers-1. Determines the sliding window offset.
                             Required input dimension = window_size + sum(strides), where window_size is fixed at 10.
                             If None, defaults to [8] * (layers - 1).
      - layer_permutations (List[List[int]]): List of compounded permutation patterns for each layer.
                                               Each permutation is a list of length n_qubits. If None (and n_qubits == 10 and layers == 8),
                                               a default set is generated.
      - entangler_phase (float): Phase angle for ControlledPhaseShift in the hybrid entanglement stage (even layers).
                                 Default is π/4.
      - non_local_phase (float): Phase angle for non-local entanglement (applied in layers 4 and 8).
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
        """Initialize the Adaptive Overlap and Extended Permutation Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            layers (int, optional): Number of layers. Default is 8.
            scaling_factors (np.ndarray, optional): Array of scaling factors α_l for each layer (length must equal layers).
                                                    If None, defaults to ones.
            strides (List[int], optional): List of stride values for the sliding window (length must equal layers - 1).
                                           If None, defaults to [8] * (layers - 1).
            layer_permutations (List[List[int]], optional): Compounded permutation patterns for each layer.
                                                              Each must be a list of length n_qubits.
                                                              If None and n_qubits==10 and layers==8, a default set is generated.
            entangler_phase (float, optional): Phase angle for ControlledPhaseShift gates in the hybrid entanglement stage.
                                               Default is π/4.
            non_local_phase (float, optional): Phase angle for non-local entanglement (in layers 4 and 8).
                                               Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.entangler_phase: float = entangler_phase
        self.non_local_phase: float = non_local_phase
        self.window_size: int = 10  # Fixed window size per layer
        
        # Set scaling factors; default to ones if not provided
        if scaling_factors is None:
            self.scaling_factors = np.ones(layers)
        else:
            if len(scaling_factors) != layers:
                raise ValueError(f"scaling_factors must have length {layers} (got {len(scaling_factors)}).")
            self.scaling_factors = scaling_factors

        # Set strides for overlapping segmentation; expected length is layers - 1
        if layers > 1:
            if strides is None:
                self.strides = [8] * (layers - 1)
            else:
                if len(strides) != layers - 1:
                    raise ValueError(f"strides must have length {layers - 1} (got {len(strides)}).")
                self.strides = strides
        else:
            self.strides = []

        # Compute the required input dimension: window_size + sum(strides)
        self.required_dim: int = self.window_size + sum(self.strides)
        
        # Initialize layer-specific compounded permutation patterns
        if layer_permutations is None:
            if n_qubits == 10 and layers == 8:
                self.layer_permutations = [
                    [1, 2, 3, 4, 5, 6, 7, 8, 9, 0],            # Layer 1: cyclic shift by 1
                    [0, 2, 4, 6, 8, 1, 3, 5, 7, 9],                # Layer 2: interleaving
                    [2, 3, 4, 5, 6, 7, 8, 9, 0, 1],                # Layer 3: cyclic shift by 2
                    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],                # Layer 4: reversal
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],                # Layer 5: identity
                    [3, 4, 5, 6, 7, 8, 9, 0, 1, 2],                # Layer 6: cyclic shift by 3
                    [0, 2, 4, 6, 8, 1, 3, 5, 7, 9],                # Layer 7: interleaving (repeat)
                    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]                 # Layer 8: reversal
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
        Only the first 'required_dim' features are used. An error is raised if x has fewer features than required.
        
        For each layer l (0-indexed):
          - A sliding window of 10 features is extracted from x starting at index (sum of strides for previous layers).
          - Each feature is encoded using R_Z and R_X rotations with an angle = scaling_factors[l] * π * feature.
          - A compounded permutation operator is applied via SWAP gates using the layer-specific permutation pattern.
          - In layers 4 and 8 (0-indexed l == 3 or l == 7), a non-local entanglement module is applied.
          - Finally, the hybrid entanglement stage is executed: sequential CNOT chain for odd (1-indexed) layers
            and circular ControlledPhaseShift network for even (1-indexed) layers.
        
        Args:
            x (np.ndarray): Input data array. Its length must be at least {required}.
        """.format(required=self.required_dim)
        
        if x.shape[0] < self.required_dim:
            raise ValueError(f"Input dimension must be at least {self.required_dim} (got {x.shape[0]}).")
        
        # Use only the first 'required_dim' features from x
        x_used = x[:self.required_dim]
        
        # Process each layer
        for l in range(self.layers):
            # Calculate the base index for the sliding window for layer l
            base_idx = sum(self.strides[:l]) if l > 0 else 0
            
            # Step 1: Encoding - apply R_Z and R_X rotations on each qubit
            for j in range(self.window_size):
                feature_index = base_idx + j
                angle = self.scaling_factors[l] * np.pi * x_used[feature_index]
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])
            
            # Step 2: Apply compounded permutation operator U_perm^(l)
            permutation = self.layer_permutations[l]
            self._apply_permutation(permutation)
            
            # Step 3: In layers 4 and 8 (0-indexed l==3 and l==7), apply non-local entanglement U_NL^(l)
            if l in [3, 7]:
                self._apply_non_local_entanglement()
            
            # Step 4: Hybrid Entanglement stage U_ent^(l)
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
        """Apply a compounded permutation to the qubit register via SWAP gates.
        
        The permutation is decomposed into cycles, and for each cycle a series of SWAP gates is applied to rearrange the qubits
        according to the given permutation pattern.
        
        Args:
            permutation (List[int]): A list of length n_qubits representing the permutation.
                                       For each index i, permutation[i] specifies the target position for the qubit originally at i.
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
        
        For layers 4 and 8, this module introduces long-range controlled-phase connections among predetermined qubit pairs.
        The default set of qubit pairs is defined as E = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)].
        Each pair receives a ControlledPhaseShift gate with phase = non_local_phase.
        """
        E = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        for (u, v) in E:
            qml.ControlledPhaseShift(phi=self.non_local_phase, wires=[u, v])
