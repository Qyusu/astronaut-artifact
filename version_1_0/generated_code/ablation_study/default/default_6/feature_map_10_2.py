import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class TunedGlobalConnectivityFeatureMap(BaseFeatureMap):
    """Tuned Global Connectivity Feature Map.

    This feature map implements a strictly linear, non-trainable embedding of an 80-dimensional normalized
    input into a 10-qubit circuit using 8 adaptive layers. The input is segmented using an adaptive overlapping
    strategy with a fixed assignment function

        f(l, j) = sum(strides[:l]) + j

    (with 0-indexing) that selects 10 features per layer. Each layer applies fixed R_Z and R_X rotations with
    angles computed as (αₗ * π * x), where αₗ is a layer-specific scaling factor determined offline to mitigate
    noise effects and match input distribution. Following the rotations, a hierarchical compounded permutation
    operator U_perm^(l) (combining cyclic shift and interleaving) is applied to remix qubit assignments in a
    hardware-aware fashion.

    Local entanglement is then introduced: odd-numbered layers (1, 3, 5, 7) use sequential CNOT chains, while
    even-numbered layers (2, 4, 6, 8) implement circular ControlledPhaseShift networks. Additionally, a tuned
    non-local entanglement module U_NL^(l) is applied in layers 4 and 5 (1-indexed) using a reduced set of fixed
    long-range CPHASE gates connecting predetermined qubit pairs, capturing global correlations without over-
    homogenizing the quantum kernel.

    The overall unitary operation is given by:

        Φ(x) = ∏ₗ₌₁⁸ [ U_{NL}^{(l)} · U_{ent}^{(l)} · U_{perm}^{(l)} · ( ⨂₍ⱼ₌₁¹⁰ R_Z(αₗ π x_{f(l,j)}) R_X(αₗ π x_{f(l,j)}) ) ],

    where by convention U_{NL}^{(l)} = I for layers other than 4 and 5.

    Hyperparameters:
      - n_qubits (int): Number of qubits in the circuit. Default is 10.
      - layers (int): Number of layers. Default is 8.
      - scaling_factors (np.ndarray): Array of layer-specific scaling factors (αₗ) with length equal to layers.
                                      If None, defaults to ones.
      - strides (List[int]): List of stride values (s_k for k = 1,...,layers-1) determining the sliding window offset.
                              The required input dimension is window_size + sum(strides), with a fixed window_size of 10.
                              For 8 layers and an 80-dimensional input, a default is [10, 10, 10, 10, 10, 10, 10].
      - layer_permutations (List[List[int]]): List of compounded permutation patterns for each layer, each of length n_qubits.
                                              If None and n_qubits==10 and layers==8, a default set is used.
      - entangler_phase (float): Phase angle for local ControlledPhaseShift gates in even layers. Default is π/4.
      - non_local_phase (float): Phase angle for non-local entanglement in selected layers. Default is π/4.
      - non_local_pairs (dict): Dictionary mapping layer numbers (1-indexed) to lists of qubit pairs for
                                non-local entanglement. By default, layers 4 and 5 are assigned fixed pair sets.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 layers: int = 8,
                 scaling_factors: Optional[np.ndarray] = None,
                 strides: Optional[List[int]] = None,
                 layer_permutations: Optional[List[List[int]]] = None,
                 entangler_phase: float = np.pi / 4,
                 non_local_phase: float = np.pi / 4,
                 non_local_pairs: Optional[dict] = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.entangler_phase = entangler_phase
        self.non_local_phase = non_local_phase
        self.window_size = 10  # Each layer processes 10 features

        # Set scaling factors αₗ; default to ones if not provided
        if scaling_factors is None:
            self.scaling_factors = np.ones(layers)
        else:
            if len(scaling_factors) != layers:
                raise ValueError(f"scaling_factors must have length {layers} (got {len(scaling_factors)}).")
            self.scaling_factors = scaling_factors

        # Set strides for the adaptive overlapping segmentation
        if layers > 1:
            if strides is None:
                self.strides = [10] * (layers - 1)  # Default: non-overlapping segmentation (10+70=80)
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
                    [1, 2, 3, 4, 5, 6, 7, 8, 9, 0],   # Layer 1: cyclic shift by 1
                    [0, 2, 4, 6, 8, 1, 3, 5, 7, 9],   # Layer 2: interleaving
                    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],   # Layer 3: reversal
                    [3, 4, 5, 6, 7, 8, 9, 0, 1, 2],   # Layer 4: cyclic shift by 3
                    [2, 5, 8, 1, 4, 7, 0, 3, 6, 9],   # Layer 5: compounded permutation
                    [8, 6, 4, 2, 0, 1, 3, 5, 7, 9],   # Layer 6: cyclic shift by 6
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],   # Layer 7: identity
                    [5, 7, 9, 0, 2, 4, 6, 8, 1, 3]    # Layer 8: mixed permutation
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

        # Set non-local entanglement pairs for layers 4 and 5 (1-indexed)
        if non_local_pairs is None:
            if n_qubits == 10 and layers == 8:
                self.non_local_pairs = {
                    4: [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)],
                    5: [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]
                }
            else:
                self.non_local_pairs = {}
        else:
            self.non_local_pairs = non_local_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.

        This function expects a 1D numpy array x with at least {req} features (default: 80).
        For each layer l (0-indexed):
          1. A sliding window of 10 features is extracted starting at index sum(strides[:l]).
          2. Each feature in the window is encoded using fixed R_Z and R_X rotations with angle = scaling_factors[l] * π * x[f].
          3. The hierarchical compounded permutation operator U_perm^(l) is applied via SWAP gates to remix qubit order.
          4. Local entanglement is applied: sequential CNOT chains for odd-numbered layers and a circular CPHASE network for even-numbered layers.
          5. If the layer (1-indexed) is 4 or 5, a non-local entanglement module applies fixed long-range CPHASE gates on predetermined pairs.
        
        Args:
            x (np.ndarray): Input data array with shape at least (required_dim,).
        """.format(req=self.required_dim)
        
        if x.shape[0] < self.required_dim:
            raise ValueError(f"Input dimension must be at least {self.required_dim} (got {x.shape[0]}).")
        
        # Use only the first 'required_dim' features
        x_used = x[:self.required_dim]
        
        for l in range(self.layers):
            # Compute the starting index for the current layer using the adaptive sliding window
            base_idx = sum(self.strides[:l]) if l > 0 else 0
            
            # Step 1: Data Encoding: apply R_Z and R_X rotations for each of the 10 features in the window
            for j in range(self.window_size):
                feature_index = base_idx + j
                angle = self.scaling_factors[l] * np.pi * x_used[feature_index]
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])
            
            # Step 2: Apply hierarchical compounded permutation operator U_perm^(l)
            permutation = self.layer_permutations[l]
            self._apply_permutation(permutation)
            
            # Step 3: Apply local entanglement U_ent^(l):
            # Odd-numbered layers (1-indexed odd) use sequential CNOT chains, even-numbered layers use circular CPHASE networks
            if (l + 1) % 2 == 1:
                for j in range(self.n_qubits - 1):
                    qml.CNOT(wires=[j, j + 1])
            else:
                for j in range(self.n_qubits):
                    target = (j + 1) % self.n_qubits
                    qml.ControlledPhaseShift(phi=self.entangler_phase, wires=[j, target])
            
            # Step 4: Apply selective non-local entanglement U_NL^(l) for layers 4 and 5 (1-indexed)
            if (l + 1) in self.non_local_pairs:
                for (u, v) in self.non_local_pairs[l + 1]:
                    qml.ControlledPhaseShift(phi=self.non_local_phase, wires=[u, v])

    def _apply_permutation(self, permutation: List[int]) -> None:
        """Apply the compounded permutation to the qubit register using SWAP gates.
        
        This method decomposes the given permutation into cycles and applies a sequence of SWAP gates for each cycle
        to reorder the qubits according to the specified permutation pattern.
        
        Args:
            permutation (List[int]): A list of length n_qubits representing the permutation; permutation[i] indicates
                                       the target position for the qubit originally at i.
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
