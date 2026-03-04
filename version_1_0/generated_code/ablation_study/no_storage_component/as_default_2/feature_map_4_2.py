import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlockPermutedStagedMixedEntanglementFeatureMap(BaseFeatureMap):
    """Block Permuted Staged Mixed Entanglement Feature Map.

    This feature map partitions an 80-dimensional input into 10 equal segments (8 features per qubit).
    The circuit is organized into blocks, where each block comprises two processing stages:

      Stage 1:
        - A predetermined permutation P₁ is applied to rearrange the input features.
        - Each qubit applies dual-axis rotations in the order R_y followed by R_z, with rotation angles set to 2π·x.
        - A fully-connected entanglement layer is applied via CZ gates connecting every pair of qubits.

      Stage 2:
        - A different predetermined permutation P₂ is applied to further shuffle the features.
        - Each qubit applies an augmented rotation sequence: R_y, then R_x, then R_z, with angles 2π·x.
        - A hybrid entanglement layer is applied that consists of a cyclic ring of CNOT gates and additional hub connections
          from a designated hub qubit to all others.

    The hub qubit for the second entanglement stage can either be fixed or dynamically assigned per block.

    Mathematically, the circuit is defined as:

      Φ(x) = ∏₍b=1₎ᴮ [ Uₑₙₜ^(b,2) · ( ⨂₍j=1₎¹⁰ ∏₍r=1₎⁸ χ₂(2π·x[P₂(8(j-1)+r)]) ) ·
                   Uₑₙₜ^(b,1) · ( ⨂₍j=1₎¹⁰ ∏₍r=1₎⁸ χ₁(2π·x[P₁(8(j-1)+r)]) ) ] |0⟩,

    where
      χ₁(x) = R_y(x) R_z(x),
      χ₂(x) = R_y(x) R_x(x) R_z(x),
      Uₑₙₜ^(b,1) = ∏₍1 ≤ i < j ≤ 10₎ CZ(i, j), and
      Uₑₙₜ^(b,2) = [ ∏₍j=1₎¹⁰ CNOT(j, (j+1) mod 10) ] · [ ∏₍j=1, j ≠ H(b)₎ CNOT(H(b), j) ].

    In this implementation, 0-indexing is used. The parameters include:
      - n_qubits: Number of qubits (default 10).
      - blocks: Number of blocks (each block contains 2 stages) to apply (default 2).
      - input_dim: Dimensionality of the input (default 80, must be divisible by n_qubits).
      - hub_fixed: If True, a fixed hub qubit is used in the second entanglement stage; if False, a dynamic hub is assigned per block.
      - fixed_hub: The fixed hub qubit (0-indexed) to use when hub_fixed is True (default 3).
    """

    def __init__(self, n_qubits: int = 10, blocks: int = 2, input_dim: int = 80, hub_fixed: bool = True, fixed_hub: int = 3) -> None:
        """Initialize the Block Permuted Staged Mixed Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            blocks (int, optional): Number of blocks (each with two stages). Default is 2.
            input_dim (int, optional): Dimensionality of the input data. Default is 80. Must be divisible by n_qubits.
            hub_fixed (bool, optional): Whether to use a fixed hub qubit for the second entanglement stage. Default is True.
            fixed_hub (int, optional): The fixed hub qubit (0-indexed) to use if hub_fixed is True. Default is 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = blocks
        self.input_dim: int = input_dim
        self.hub_fixed: bool = hub_fixed
        self.fixed_hub: int = fixed_hub

        if self.input_dim % self.n_qubits != 0:
            raise ValueError(f"input_dim ({self.input_dim}) must be divisible by n_qubits ({self.n_qubits}).")

        # Each qubit encodes an equal portion of the input features
        self.group_size: int = self.input_dim // self.n_qubits

        # Generate predetermined permutations for each block and for each stage
        # self.P1[b] is the permutation for Stage 1 in block b
        # self.P2[b] is the permutation for Stage 2 in block b
        rng = np.random.default_rng(seed=42)
        self.P1 = [rng.permutation(self.input_dim) for _ in range(self.blocks)]
        self.P2 = [rng.permutation(self.input_dim) for _ in range(self.blocks)]

    def _apply_entanglement_layer1(self) -> None:
        """Apply the fully-connected entanglement layer using CZ gates (Stage 1 entanglement).
        This layer applies a CZ gate between every unique pair of qubits.
        """
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def _apply_entanglement_layer2(self, block: int) -> None:
        """Apply the hybrid entanglement layer (Stage 2 entanglement).

        This layer is composed of two parts:
          1. A cyclic ring of CNOT gates connecting each qubit to its adjacent neighbor (with periodic boundary conditions).
          2. Additional hub connections: a designated hub qubit connects via CNOT to all other qubits.

        Args:
            block (int): The block index (used for dynamic hub assignment if applicable).
        """
        # Part 1: Cyclic ring of CNOT gates
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])

        # Part 2: Hub connections
        if self.hub_fixed:
            hub = self.fixed_hub
        else:
            # Dynamic assignment: hub is determined by the block index (0-indexed)
            hub = block % self.n_qubits

        for j in range(self.n_qubits):
            if j != hub:
                qml.CNOT(wires=[hub, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Block Permuted Staged Mixed Entanglement Feature Map.

        The circuit is constructed block by block. In each block:
          - Stage 1:
              * Apply permutation P₁ to the input features.
              * For each qubit, apply R_y followed by R_z on its assigned features (angle = 2π·x).
              * Apply a fully-connected entanglement layer using CZ gates.
          - Stage 2:
              * Apply permutation P₂ to the input features.
              * For each qubit, apply R_y, then R_x, then R_z on its assigned features (angle = 2π·x).
              * Apply a hybrid entanglement layer: cyclic CNOT ring and hub connections.

        Args:
            x (np.ndarray): Input data as a 1D numpy array of shape (input_dim,).
                            The values are expected to be normalized to [0, 1].
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: Expected {self.input_dim}, got {x.shape[0]}.")

        for block in range(self.blocks):
            # Stage 1: Dual-axis rotations (R_y then R_z) with permutation P₁
            perm1 = self.P1[block]
            for qubit in range(self.n_qubits):
                for r in range(self.group_size):
                    idx = perm1[qubit * self.group_size + r]
                    angle: float = 2 * np.pi * x[idx]
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
            
            # Apply fully-connected global entanglement (Stage 1 entanglement)
            self._apply_entanglement_layer1()
            
            # Stage 2: Augmented rotations (R_y, then R_x, then R_z) with permutation P₂
            perm2 = self.P2[block]
            for qubit in range(self.n_qubits):
                for r in range(self.group_size):
                    idx = perm2[qubit * self.group_size + r]
                    angle: float = 2 * np.pi * x[idx]
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
            
            # Apply hybrid entanglement (Stage 2 entanglement)
            self._apply_entanglement_layer2(block)
