import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

from typing import Optional, List

class EnhancedGlobalConnectivityFeatureMap(BaseFeatureMap):
    """Enhanced Global Connectivity Feature Map.

    This feature map segments an 80-dimensional normalized input into 8 layers using an adaptive overlapping
    sliding window with variable strides. For each layer l (1-indexed), 10 features are selected according to
    the assignment function

        h(l, j) = 1 + \sum_{k=1}^{l-1} s_k + (j-1)

    (implemented here with 0-indexed adjustments as h(l, j) = sum(strides[0:l]) + j), where s_k are variable strides
    (of length layers-1) chosen offline. Each selected feature is encoded using fixed R_Z and R_X rotations with
    angles computed as (α_l * π * x), where α_l is an offline-calibrated, layer-specific scaling factor.

    Immediately after encoding, a hierarchical compounded permutation operator U_perm^(l) is applied which
    combines cyclic shifts, interleaving, and optional reversals in selected layers to remix the qubit ordering.
    Local entanglement is then introduced via a hybrid mechanism: odd-numbered layers (1, 3, 5, 7) implement a
    sequential CNOT chain, while even-numbered layers (2, 4, 6, 8) employ a circular ControlledPhaseShift
    network. In addition, selective non-local entanglement modules U_NL^(l) (implemented via fixed long-range
    CPHASE gates) are applied in layers 2, 5, and 7 to capture global correlations. These long-range connections
    are optimized offline based on separability metrics and hardware connectivity.

    The overall transformation is given by:

      Φ(x) = \prod_{l=1}^{8} \Big[ U_{NL}^{(l)} \; U_{ent}^{(l)} \; U_{perm}^{(l)} \; \bigotimes_{j=1}^{10} R_Z(α_l π x_{h(l,j)})\, R_X(α_l π x_{h(l,j)}) \Big]

    with default parameter choices that yield a required input dimension of 80 features.

    Hyperparameters:
      - n_qubits (int): Number of qubits in the circuit. Default is 10.
      - layers (int): Number of layers. Default is 8.
      - scaling_factors (np.ndarray): Array of layer-specific scaling factors α_l (length must equal layers).
                                      If None, defaults to an array of ones.
      - strides (List[int]): List of stride values s_k (for k = 1,...,layers-1) that determine the sliding window offset.
                              The required input dimension is window_size + sum(strides) with a fixed window_size of 10.
                              For 8 layers and 80-dimensional input, a default is [10, 10, 10, 10, 10, 10, 10].
      - layer_permutations (List[List[int]]): List of compounded permutation patterns for each layer (each a list of length n_qubits).
                                               If None and n_qubits==10 and layers==8, a default set is used.
      - entangler_phase (float): Phase angle for ControlledPhaseShift gates in the local (hybrid) entanglement stage.
                                 Default is π/4.
      - non_local_phase (float): Phase angle for non-local entanglement applied in selected layers.
                                 Default is π/4.
      - non_local_pairs (dict): Dictionary mapping layer numbers (1-indexed) to a list of qubit pairs for long-range
                                entanglement. For layers not in the dictionary, the identity is applied.
                                Default for a 10-qubit system with 8 layers is provided for layers 2, 5, and 7.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 layers: int = 8,
                 scaling_factors: Optional[np.ndarray] = None,
                 strides: Optional[List[int]] = None,
                 layer_permutations: Optional[List[List[int]]] = None,
                 entangler_phase: float = np.pi/4,
                 non_local_phase: float = np.pi/4,
                 non_local_pairs: Optional[dict] = None) -> None:
        """Initialize the Enhanced Global Connectivity Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            layers (int, optional): Number of layers. Default is 8.
            scaling_factors (np.ndarray, optional): Array of scaling factors α_l for each layer (length must equal layers).
                                                    If None, defaults to ones.
            strides (List[int], optional): List of stride values (length must equal layers-1).
                                           Defaults to [10] * (layers - 1), resulting in a required input dimension of 80.
            layer_permutations (List[List[int]], optional): Compounded permutation patterns for each layer.
                                                              Each permutation must be a list of length n_qubits.
                                                              If None and n_qubits==10 and layers==8, a default set is used.
            entangler_phase (float, optional): Phase angle for local entanglement in even layers. Default is π/4.
            non_local_phase (float, optional): Phase angle for non-local entanglement in selected layers. Default is π/4.
            non_local_pairs (dict, optional): Dictionary mapping layer numbers (1-indexed) to lists of qubit pairs for
                                              non-local entanglement. If None and n_qubits==10 and layers==8,
                                              defaults are provided for layers 2, 5, and 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.entangler_phase = entangler_phase
        self.non_local_phase = non_local_phase
        self.window_size = 10  # Each layer encodes 10 features

        # Set scaling factors α_l
        if scaling_factors is None:
            self.scaling_factors = np.ones(layers)
        else:
            if len(scaling_factors) != layers:
                raise ValueError(f"scaling_factors must have length {layers} (got {len(scaling_factors)}).")
            self.scaling_factors = scaling_factors

        # Set strides for adaptive overlapping segmentation
        if layers > 1:
            if strides is None:
                self.strides = [10] * (layers - 1)  # Default: non-overlapping segments (10+70=80)
            else:
                if len(strides) != layers - 1:
                    raise ValueError(f"strides must have length {layers - 1} (got {len(strides)}).")
                if self.window_size + sum(strides) != 80:
                    raise ValueError(f"The sum of strides plus window size must equal 80 (got {self.window_size + sum(strides)}).")
                self.strides = strides
        else:
            self.strides = []

        # Compute the required input dimension
        self.required_dim = self.window_size + sum(self.strides)  # Should be 80 by default

        # Set layer-specific compounded permutation patterns
        if layer_permutations is None:
            if n_qubits == 10 and layers == 8:
                self.layer_permutations = [
                    [1, 2, 3, 4, 5, 6, 7, 8, 9, 0],            # Layer 1: cyclic shift by 1
                    [0, 2, 4, 6, 8, 1, 3, 5, 7, 9],            # Layer 2: interleaving
                    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],            # Layer 3: reversal
                    [3, 4, 5, 6, 7, 8, 9, 0, 1, 2],            # Layer 4: cyclic shift by 3
                    [2, 5, 8, 1, 4, 7, 0, 3, 6, 9],            # Layer 5: compounded permutation
                    [8, 6, 4, 2, 0, 1, 3, 5, 7, 9],            # Layer 6: cyclic shift by 6
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],            # Layer 7: identity
                    [5, 7, 9, 0, 2, 4, 6, 8, 1, 3]             # Layer 8: mixed permutation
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

        # Set non-local entanglement pairs for selected layers (layers 2, 5, and 7, 1-indexed)
        if non_local_pairs is None:
            if n_qubits == 10 and layers == 8:
                self.non_local_pairs = {
                    2: [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)],
                    5: [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)],
                    7: [(0, 4), (1, 5), (2, 6), (3, 7), (8, 9)]
                }
            else:
                self.non_local_pairs = {}
        else:
            self.non_local_pairs = non_local_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum feature map circuit.
        
        The input x is a 1D numpy array representing the pre-ordered feature vector. Only the first
        {req} features are used. An error is raised if x has fewer features than required.
        
        For each layer l (0-indexed):
          - A sliding window of 10 features is extracted starting at index sum(strides[0:l]).
          - Each feature is encoded using R_Z and R_X rotations with angle = scaling_factors[l] * π * x[f].
          - A hierarchical compounded permutation operator U_perm^(l) is applied via SWAP gates using the layer-specific
            permutation pattern.
          - Local entanglement is applied: sequential CNOT chain for odd-numbered layers (1-indexed) and circular
            ControlledPhaseShift network for even-numbered layers.
          - Additionally, if (l+1) is in {2, 5, 7}, non-local entanglement U_NL^(l) is applied using fixed long-range
            CPHASE gates on predetermined qubit pairs.
        
        Args:
            x (np.ndarray): Input data array with length at least {req}.
        """.format(req=self.required_dim)
        
        if x.shape[0] < self.required_dim:
            raise ValueError(f"Input dimension must be at least {self.required_dim} (got {x.shape[0]}).")
        
        # Use only the first 'required_dim' features of x
        x_used = x[:self.required_dim]
        
        # Process each layer
        for l in range(self.layers):
            # Determine the starting index for layer l via the adaptive sliding window
            base_idx = sum(self.strides[:l]) if l > 0 else 0
            
            # Step 1: Data encoding using fixed rotations
            for j in range(self.window_size):
                feature_index = base_idx + j
                angle = self.scaling_factors[l] * np.pi * x_used[feature_index]
                # Apply R_Z then R_X rotations
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])
            
            # Step 2: Apply hierarchical compounded permutation operator U_perm^(l)
            permutation = self.layer_permutations[l]
            self._apply_permutation(permutation)
            
            # Step 3: Apply local entanglement U_ent^(l)
            if (l + 1) % 2 == 1:  # odd-numbered layers (1,3,5,7): sequential CNOT chain
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
            else:  # even-numbered layers (2,4,6,8): circular ControlledPhaseShift network
                for q in range(self.n_qubits):
                    target = (q + 1) % self.n_qubits
                    qml.ControlledPhaseShift(phi=self.entangler_phase, wires=[q, target])
            
            # Step 4: Apply non-local entanglement U_NL^(l) if layer (l+1) is in {2, 5, 7}
            if (l + 1) in self.non_local_pairs:
                for (u, v) in self.non_local_pairs[l + 1]:
                    qml.ControlledPhaseShift(phi=self.non_local_phase, wires=[u, v])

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