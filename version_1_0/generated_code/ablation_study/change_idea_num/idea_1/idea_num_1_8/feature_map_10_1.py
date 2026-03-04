import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class DualParameterScaledDistributedEntanglementFeatureMap(BaseFeatureMap):
    """Dual-Parameter Scaled Distributed Entanglement Feature Map.

    This feature map partitions an 80-dimensional normalized input into eight non-overlapping blocks of 10 features each.
    For each block, a dual-parameter scaling factor is computed using the formula:

        αₗ = Var(x_block) / (Var(x_block) + εₗ · μ(x_block) + δₗ · Range(x_block))

    where μ(x_block) is the mean and Range(x_block) is the peak-to-peak range of the block, and εₗ and δₗ are
    regularization constants (tuned per block). Each qubit in the block is then encoded with a single Ry rotation
    with angle given by:

        θ = 2π · αₗ · x

    After the rotations, local (intra-block) correlations are captured via a ring entanglement using CZ gates between
    adjacent qubits (with wrap-around connectivity). To further capture global correlations across blocks, distributed
    controlled-phase (CP) gates are applied at the interfaces between consecutive blocks. Specifically, for each block
    (except the final one), two CP gates are inserted: one connecting the first qubit of the current block to the
    last qubit of the subsequent block, and another linking the midpoint qubits (approximated here by connecting
    qubit 5 of the current block to qubit 5 of the next block, adjusted for zero-indexing as detailed below).

    In this implementation, since the circuit is executed on a 10-qubit simulator, the same set of wires is reused across
    layers. The inter-block entanglement is mimicked by applying the CP gates after each block except the last.

    Args:
        n_qubits (int): Number of qubits in the circuit. Default is 10.
        n_layers (int): Number of blocks (layers) in the feature map. Each block encodes n_qubits features. Default is 8.
        epsilon_list (Optional[List[float]]): List of regularization constants εₗ for each block. If not provided, defaults
                                              to [1e-6] * n_layers.
        delta_list (Optional[List[float]]): List of regularization constants δₗ for each block. If not provided, defaults
                                            to [1e-6] * n_layers.
        cp_phase (float): Fixed phase angle for the controlled-phase gates applied between blocks. Default is π/4.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8,
                 epsilon_list: Optional[List[float]] = None,
                 delta_list: Optional[List[float]] = None,
                 cp_phase: float = np.pi/4) -> None:
        """Initialize the Dual-Parameter Scaled Distributed Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of blocks (layers) in the feature map. Default is 8.
            epsilon_list (Optional[List[float]]): List of εₗ values for each block; defaults to [1e-6] * n_layers if not provided.
            delta_list (Optional[List[float]]): List of δₗ values for each block; defaults to [1e-6] * n_layers if not provided.
            cp_phase (float): Phase angle for the controlled-phase gates. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

        if epsilon_list is None:
            self.epsilon_list: List[float] = [1e-6] * n_layers
        else:
            if len(epsilon_list) != n_layers:
                raise ValueError(f"epsilon_list must have length equal to n_layers ({n_layers}).")
            self.epsilon_list = epsilon_list

        if delta_list is None:
            self.delta_list: List[float] = [1e-6] * n_layers
        else:
            if len(delta_list) != n_layers:
                raise ValueError(f"delta_list must have length equal to n_layers ({n_layers}).")
            self.delta_list = delta_list

        self.cp_phase: float = cp_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Parameter Scaled Distributed Entanglement Feature Map.
        
        The circuit is constructed in n_layers blocks. For each block:
          1. Partition the input into a block of n_qubits features.
          2. Compute the scaling factor:
                 αₗ = Var(x_block) / (Var(x_block) + εₗ · μ(x_block) + δₗ · Range(x_block))
          3. Apply Ry rotations to each qubit with angle:
                 θ = 2π · αₗ · x_feature
          4. Apply ring entanglement with CZ gates between adjacent qubits (using wrap-around connectivity).
          5. For all blocks except the final one, apply distributed inter-layer entanglement via two CP gates:
             - One connecting the first qubit of the current block to the last qubit of the next block (simulated as wires [0, n_qubits-1]).
             - One connecting the midpoint qubits (approximated by using wires [4, 5]).
        
        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,). For a default circuit, x should have 80 features.
        """
        expected_length: int = self.n_layers * self.n_qubits
        if x.size != expected_length:
            raise ValueError(f"Input data must have {expected_length} features, but got {x.size}.")
        
        # Process each block (layer) sequentially
        for layer in range(self.n_layers):
            start_index: int = layer * self.n_qubits
            end_index: int = start_index + self.n_qubits
            x_block: np.ndarray = x[start_index:end_index]
            
            # Compute statistical measures for the block
            block_variance: float = np.var(x_block)
            block_mean: float = np.mean(x_block)
            block_range: float = np.ptp(x_block)
            
            # Compute the dual-parameter scaling factor
            alpha: float = block_variance / (block_variance + self.epsilon_list[layer] * block_mean + self.delta_list[layer] * block_range)
            
            # Apply Ry rotations for each qubit in the block
            for qubit in range(self.n_qubits):
                angle: float = 2 * np.pi * alpha * x_block[qubit]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply ring entanglement within the block using CZ gates (with wrap-around)
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Apply distributed inter-layer entanglement for all but the final block
            if layer < self.n_layers - 1:
                # CP gate connecting the first qubit of current block to the last qubit of the next block
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[0, self.n_qubits - 1])
                # CP gate connecting the midpoint qubits (approximated using wires 4 and 5)
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[4, 5])
