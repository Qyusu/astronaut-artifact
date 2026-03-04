import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

from typing import Optional, List


class FourierAugmentedAdaptiveFeatureMap(BaseFeatureMap):
    """Fourier-Augmented Adaptive Feature Map.

    This feature map divides an 80-dimensional normalized input into 8 layers using an adaptive overlapping
    segmentation strategy. A fixed assignment function

        f(l, j) = sum(strides[:l]) + j

    (with 0-indexing) selects 10 features per layer, where the layer‐dependent strides (s_k) define the
    sliding window offset. Each layer encodes its 10 features via fixed R_Z and R_X rotations with angles
    computed as (α_l * π * x), where α_l is an offline‐calibrated scaling factor. Following the rotation
    stage, a hierarchical compounded permutation operator (combining cyclic shift and interleaving) is applied
    to remix the qubit ordering. This operator is augmented by applying a fixed Quantum Fourier Transform (QFT)
    on the entire 10-qubit register, followed by a fixed Hadamard transformation on each qubit, to robustly
    aggregate phase information.

    Local entanglement is introduced via sequential CNOT chains in odd layers and circular ControlledPhaseShift
    networks in even layers. In addition, a selective non-local entanglement module is applied solely in layer 5
    that connects predetermined long-range qubit pairs via fixed CPHASE gates.

    The overall transformation is given by:

        Φ(x) = ∏_(l=1)^8 [ U_NL^(l) · U_ent^(l) · U_perm^(l) · U_QFT · U_HT · (⊗_(j=1)^10 R_Z(α_l π x_{f(l,j)}) R_X(α_l π x_{f(l,j)})) ]

    where:
      - f(l, j) = sum(strides[:l]) + j, with default strides = [10, 10, 10, 10, 10, 10, 10], so that the required
        input dimension is 10 + 70 = 80.
      - U_perm^(l) is a hierarchical compounded permutation operator (cyclic shift combined with interleaving).
      - U_QFT = QFT_{10} is the fixed Quantum Fourier Transform applied to all 10 qubits.
      - U_HT = ⊗_{j=1}^{10} H applies a Hadamard gate on each qubit.
      - U_ent^(l) = { sequential CNOT chain if l is odd, circular ControlledPhaseShift network if l is even }.
      - U_NL^(l) = I for l ≠ 5; for l = 5, a set E of fixed long-range qubit pairs gets a CPHASE gate with a fixed phase.

    All parameters (scaling factors, strides, permutation patterns, and entanglement phases) are set by default for
    a 10-qubit, 8-layer configuration but can be overridden at initialization.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 layers: int = 8,
                 scaling_factors: Optional[np.ndarray] = None,
                 strides: Optional[List[int]] = None,
                 layer_permutations: Optional[List[List[int]]] = None,
                 entangler_phase: float = np.pi/4,
                 non_local_phase: float = np.pi/4) -> None:
        """Initialize the Fourier-Augmented Adaptive Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            layers (int): Number of layers. Default is 8.
            scaling_factors (np.ndarray, optional): Array of layer-specific scaling factors α_l (length must equal layers).
                                                    If None, defaults to an array of ones.
            strides (List[int], optional): List of stride values (length = layers - 1) defining the sliding window offset.
                                           Default is [10] * (layers - 1), so that required_dim = 10 + 70 = 80.
            layer_permutations (List[List[int]], optional): List of compounded permutation patterns for each layer.
                                                            Each permutation is a list of length n_qubits.
                                                            If None and n_qubits==10 and layers==8, a default set is used.
            entangler_phase (float): Phase angle for ControlledPhaseShift gates in the local entanglement stage.
                                     Default is π/4.
            non_local_phase (float): Phase angle for non-local entanglement in layer 5.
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

        # Set strides; default is non-overlapping segmentation with [10]*(layers-1)
        if layers > 1:
            if strides is None:
                self.strides = [10] * (layers - 1)
            else:
                if len(strides) != layers - 1:
                    raise ValueError(f"strides must have length {layers - 1} (got {len(strides)}).")
                if self.window_size + sum(strides) != 80:
                    raise ValueError(f"The sum of strides plus window size must equal 80 (got {self.window_size + sum(strides)}).")
                self.strides = strides
        else:
            self.strides = []

        # Compute required input dimension
        self.required_dim: int = self.window_size + sum(self.strides)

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

        # Set non-local entanglement pairs for layer 5 (1-indexed)
        self.non_local_pairs = {5: [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]}

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.

        This function expects a 1D numpy array x with at least {req} features (default: 80).
        For each layer l (0-indexed):
          1. Extract a sliding window of 10 features starting at index sum(strides[:l]).
          2. For each feature, apply fixed R_Z and R_X rotations with angle = scaling_factors[l] * π * x[base + j].
          3. Apply a fixed QFT on the 10-qubit register.
          4. Apply a fixed Hadamard transformation on each qubit.
          5. Apply the hierarchical compounded permutation operator U_perm^(l) via SWAP gates.
          6. Apply local entanglement: sequential CNOT chain for odd-numbered layers (1-indexed odd) and
             circular ControlledPhaseShift network for even-numbered layers (1-indexed even).
          7. If the layer (1-indexed) is 5, apply non-local entanglement using fixed long-range CPHASE gates on
             predetermined qubit pairs.

        Args:
            x (np.ndarray): Input data array of shape at least (required_dim,).
        """.format(req=self.required_dim)
        
        if x.shape[0] < self.required_dim:
            raise ValueError(f"Input dimension must be at least {self.required_dim} (got {x.shape[0]}).")
        
        # Use the first 'required_dim' features of x
        x_used = x[:self.required_dim]
        
        for l in range(self.layers):
            # Determine the starting index for layer l using the adaptive sliding window
            base_idx = sum(self.strides[:l]) if l > 0 else 0
            
            # Step 1: Data encoding via fixed rotations (R_Z then R_X) for each of the 10 features
            for j in range(self.window_size):
                feature_index = base_idx + j
                angle = self.scaling_factors[l] * np.pi * x_used[feature_index]
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])
            
            # Step 2: Apply fixed QFT on the 10-qubit register
            qml.QFT(wires=list(range(self.n_qubits)))
            
            # Step 3: Apply fixed Hadamard transformation (U_HT) on each qubit
            for j in range(self.n_qubits):
                qml.Hadamard(wires=[j])
            
            # Step 4: Apply hierarchical compounded permutation operator U_perm^(l)
            permutation = self.layer_permutations[l]
            self._apply_permutation(permutation)
            
            # Step 5: Apply local entanglement U_ent^(l)
            # Odd-numbered layers (1-indexed odd: l+1 odd) use sequential CNOT chain
            # Even-numbered layers use circular ControlledPhaseShift network
            if (l + 1) % 2 == 1:
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
            else:
                for q in range(self.n_qubits):
                    target = (q + 1) % self.n_qubits
                    qml.ControlledPhaseShift(phi=self.entangler_phase, wires=[q, target])
            
            # Step 6: Apply selective non-local entanglement U_NL^(l) if layer (1-indexed) is 5
            if (l + 1) == 5:
                for (u, v) in self.non_local_pairs[5]:
                    qml.ControlledPhaseShift(phi=self.non_local_phase, wires=[u, v])

    def _apply_permutation(self, permutation: List[int]) -> None:
        """Apply a compounded permutation to the qubit register using SWAP gates.
        
        Decompose the given permutation into cycles and apply SWAP gates for each cycle to reorder the qubits.

        Args:
            permutation (List[int]): A list of length n_qubits representing the permutation; permutation[i]
                                       indicates the target position for the qubit originally at i.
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
