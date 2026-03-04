import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlockWiseOptimizedPermutationMapWithHybridCrossEntanglement(BaseFeatureMap):
    """
    Block-Wise Optimized Permutation Map with Hybrid Cross Entanglement feature map.

    This feature map divides an 80-dimensional PCA-reduced input into 4 blocks of 20 features each.
    An optional linear normalization step standardizes the inputs before encoding.
    For each block:
      - The first 10 features are encoded via RY rotations with angles equal to 0.9π times the normalized features.
      - The next 10 features are encoded via RZ rotations with angles equal to 0.6π times the normalized features.
    A cyclic local entanglement layer is then applied using CZ gates in a ring topology to capture intra-block correlations.
    Next, a fixed permutation layer (implemented with SWAP gates) reorders the qubits to enhance connectivity.
    A hybrid cross-block entanglement strategy follows by applying a consistent pairing (qubits 0–4 with 5–9)
    and an additional entanglement at block boundaries (linking the last qubit of a block with the first qubit of the next block).
    Finally, a global controlled-phase (CP) entanglement layer pairs complementary qubits (i with i+5) to consolidate
    higher-order correlations. Optionally, an error mitigation operator is applied after the global entanglement stage.
    All operations are fixed and non‐trainable, making the circuit shallow and noise‐resilient on NISQ devices.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 blocks: int = 4,
                 ry_multiplier: float = None,
                 rz_multiplier: float = None,
                 cp_phase: float = np.pi/4,
                 normalize: bool = True,
                 norm_min: float = 0.0,
                 norm_max: float = 1.0,
                 error_mitigation: bool = False) -> None:
        """
        Initialize the Block-Wise Optimized Permutation Map with Hybrid Cross Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            blocks (int, optional): Number of blocks, each encoding 20 features. Defaults to 4 (total 80 features).
            ry_multiplier (float, optional): Multiplier for RY rotations. Defaults to 0.9π.
            rz_multiplier (float, optional): Multiplier for RZ rotations. Defaults to 0.6π.
            cp_phase (float, optional): Phase angle for global CP gates. Defaults to π/4.
            normalize (bool, optional): Whether to linearly normalize the input features. Defaults to True.
            norm_min (float, optional): Minimum value for normalization. Defaults to 0.0.
            norm_max (float, optional): Maximum value for normalization. Defaults to 1.0.
            error_mitigation (bool, optional): Whether to apply a fixed error mitigation operator. Defaults to False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.blocks = blocks
        self.ry_multiplier = ry_multiplier if ry_multiplier is not None else 0.9 * np.pi
        self.rz_multiplier = rz_multiplier if rz_multiplier is not None else 0.6 * np.pi
        self.cp_phase = cp_phase
        self.normalize = normalize
        self.norm_min = norm_min
        self.norm_max = norm_max
        self.error_mitigation = error_mitigation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Block-Wise Optimized Permutation Map with Hybrid Cross Entanglement.

        The input x should be a one-dimensional NumPy array of length (blocks * 20), typically 80 elements.
        For each block l (l = 0, 1, 2, 3):
          1. Optionally normalize the features using a fixed linear scaling.
          2. For each qubit i in the block (i = 0, …, 9):
                 - Apply RY(0.9π * x[20*l + i]).
                 - Apply RZ(0.6π * x[20*l + 10 + i]).
          3. Apply a cyclic entanglement layer with CZ gates connecting qubit i to qubit (i+1) mod 10.
          4. Apply consistent cross-block entanglement by pairing qubits 0–4 with 5–9.
          5. Apply a fixed permutation layer P to reorder the qubits via SWAP gates.
          6. If not the last block, apply additional entanglement linking the last qubit of the block with the first qubit
             of the subsequent block.
        After all blocks are processed, a global CP entanglement layer pairs qubits i with i+5 for i = 0,…,4.
        Optionally, a fixed error mitigation operator M is applied across all qubits.
        """
        expected_length = self.blocks * 20
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")

        # Optional linear normalization of input features
        if self.normalize:
            if self.norm_max == self.norm_min:
                raise ValueError("norm_max and norm_min cannot be equal for normalization.")
            x = (x - self.norm_min) / (self.norm_max - self.norm_min)

        # Process each block sequentially
        for l in range(self.blocks):
            # Dual-axis encoding: first 10 features via RY and next 10 via RZ
            for i in range(self.n_qubits):
                ry_index = l * 20 + i
                rz_index = l * 20 + 10 + i
                qml.RY(phi=self.ry_multiplier * x[ry_index], wires=[i])
                qml.RZ(phi=self.rz_multiplier * x[rz_index], wires=[i])

            # Local cyclic entanglement: ring topology
            for i in range(self.n_qubits):
                next_q = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_q])

            # Consistent cross-block entanglement within block: pair qubits 0–4 with qubits 5–9
            for i in range(self.n_qubits // 2):
                qml.CZ(wires=[i, i + self.n_qubits // 2])

            # Apply fixed, hardware-aware permutation operator for the block
            self._apply_permutation()

            # Additional entanglement at block boundaries (if not the last block)
            if l < self.blocks - 1:
                qml.CZ(wires=[self.n_qubits - 1, 0])

        # Global CP entanglement: pair complementary qubits (0 with 5, 1 with 6, etc.)
        for i in range(self.n_qubits // 2):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + self.n_qubits // 2])

        # Optional error mitigation operator
        if self.error_mitigation:
            self._apply_error_mitigation()

    def _apply_permutation(self) -> None:
        """
        Apply the fixed permutation operator P using a sequence of SWAP gates.

        This permutation reorders the qubits from (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
        to (0, 2, 4, 6, 8, 1, 3, 5, 7, 9), thereby enhancing inter-qubit connectivity under hardware constraints.
        """
        qml.SWAP(wires=[1, 2])
        qml.SWAP(wires=[2, 4])
        qml.SWAP(wires=[3, 6])
        qml.SWAP(wires=[4, 8])
        qml.SWAP(wires=[5, 8])
        qml.SWAP(wires=[7, 8])

    def _apply_error_mitigation(self) -> None:
        """
        Apply a fixed error mitigation operator M.

        In this implementation, M is realized by applying the Identity gate on each qubit,
        serving as a placeholder for external error mitigation protocols like Bit Flip Tolerance (BFT).
        """
        for i in range(self.n_qubits):
            qml.Identity(wires=[i])
