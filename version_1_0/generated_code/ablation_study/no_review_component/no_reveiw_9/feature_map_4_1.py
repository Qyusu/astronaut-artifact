import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Enhanced Dual-Scale Global Reuploading with Mesh Entanglement Feature Map.
    
    This feature map partitions an 80-dimensional input vector into n_qubits blocks of 8 features each.
    For each qubit, the encoding is performed in three stages:
      1. Fine-scale local encoding: For each of the 8 features in the block, apply RZ and RY rotations with angles c1 * x
      2. Coarse-scale local encoding: For the same block, apply another round of RZ and RY rotations with angles c2 * x
      3. Global reuploading: A rotation angle is computed by a fixed weight matrix W_global acting on the full input, and
         then additional RY and RZ rotations with angles c3 * φ are applied.
    After these local operations on each qubit, a mesh entanglement is applied comprising three layers:
      - Ring entanglement: CNOT gates connect each qubit to its neighbor (with wrap-around).
      - Swap entanglement: SWAP gates connect qubit i with qubit (i + n_qubits/2) for i from 0 to n_qubits/2 - 1.
      - Star entanglement: A central qubit (selected as n_qubits//2) is connected via CNOT gates to all other qubits.
    These operations are repeated for a fixed number of layers (reps).
    
    Formula (for each layer l):
      |Φ(x)⟩ = ∏_(l=1)^L [ U_star · U_swap · U_ring · ⨂_(i=1)^(n_qubits) ( ∏_(j=1)^8 R_z(c1*x_{8(i-1)+j}) R_y(c1*x_{8(i-1)+j}) ·
                        ∏_(j=1)^8 R_z(c2*x_{8(i-1)+j}) R_y(c2*x_{8(i-1)+j}) · R_y(c3*φ_i) R_z(c3*φ_i) ) ] |0⟩^(⊗n_qubits)
    where φ_i = Σ_(j=1)^80 W_global[i,j] * x_j.
    
    Note: The parameters c1, c2, c3 and the weight matrix W_global are non-trainable fixed constants.
    """

    def __init__(self, n_qubits: int, reps: int = 1, c1: float = 0.5, c2: float = 1.0, c3: float = 1.0, 
                 W_global: np.ndarray = None) -> None:
        """
        Initialize the Enhanced Dual-Scale Global Reuploading with Mesh Entanglement feature map.
        
        Args:
            n_qubits (int): Number of qubits. With an 80-dimensional input, each qubit will be assigned 8 features.
            reps (int, optional): Number of repetitions (layers) of the encoding and entanglement operations. Defaults to 1.
            c1 (float, optional): Scaling constant for fine-scale local rotations. Defaults to 0.5.
            c2 (float, optional): Scaling constant for coarse-scale local rotations. Defaults to 1.0.
            c3 (float, optional): Scaling constant for global reuploading rotations. Defaults to 1.0.
            W_global (np.ndarray, optional): Fixed weight matrix of shape (n_qubits, n_qubits*8) for global encoding.
                                              If None, defaults to a matrix of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.c1: float = c1
        self.c2: float = c2
        self.c3: float = c3

        # Expected input dimension is n_qubits * 8
        self.input_dim: int = self.n_qubits * 8

        # Set default global weight matrix if not provided
        if W_global is None:
            # Default to a matrix of ones with shape (n_qubits, input_dim)
            self.W_global: np.ndarray = np.ones((self.n_qubits, self.input_dim))
        else:
            if W_global.shape != (self.n_qubits, self.input_dim):
                raise ValueError(f"W_global must have shape ({self.n_qubits}, {self.input_dim}).")
            self.W_global: np.ndarray = W_global

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Enhanced Dual-Scale Global Reuploading with Mesh Entanglement feature map.
        
        The 80-dimensional vector x is divided into n_qubits blocks of 8 features each. For each qubit:
          - Fine-scale encoding: For each of the 8 features, apply RZ and RY rotations with angle = c1 * feature_value.
          - Coarse-scale encoding: Repeat with angle = c2 * feature_value.
          - Global reuploading: Compute φ = dot(W_global_row, x) and apply RY and RZ rotations with angle = c3 * φ.
        After processing all qubits, apply a mesh entanglement which sequentially consists of:
          1. Ring entanglement: CNOT from qubit i to (i+1) mod n_qubits.
          2. Swap entanglement: SWAP between qubit i and qubit (i + n_qubits/2) for i in [0, n_qubits/2 - 1].
          3. Star entanglement: CNOTs from a central qubit (n_qubits//2) to all other qubits.
        This entire procedure is repeated for the specified number of layers (reps).
        
        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        # Ensure input dimension is as expected
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input data must be {self.input_dim}-dimensional, but got {x.shape[0]}.")

        block_size: int = 8  # Each qubit is assigned 8 features
        
        for layer in range(self.reps):
            # Local rotations for each qubit
            for i in range(self.n_qubits):
                # Extract the block of 8 features for qubit i
                start_idx: int = i * block_size
                end_idx: int = (i + 1) * block_size
                x_block: np.ndarray = x[start_idx:end_idx]

                # Fine-scale local encoding using scaling constant c1
                for val in x_block:
                    qml.RZ(phi=self.c1 * float(val), wires=[i])
                    qml.RY(phi=self.c1 * float(val), wires=[i])

                # Coarse-scale local encoding using scaling constant c2
                for val in x_block:
                    qml.RZ(phi=self.c2 * float(val), wires=[i])
                    qml.RY(phi=self.c2 * float(val), wires=[i])

                # Global reuploading: compute φ_i using the entire input vector x
                phi_global: float = float(np.dot(self.W_global[i], x))
                qml.RY(phi=self.c3 * phi_global, wires=[i])
                qml.RZ(phi=self.c3 * phi_global, wires=[i])
            
            # Mesh entanglement strategy
            
            # 1. Ring entanglement: Connect each qubit to its neighboring qubit in a ring (with wrap-around)
            for i in range(self.n_qubits):
                target: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])
            
            # 2. Swap entanglement: Connect qubit i with qubit (i + n_qubits/2) for i in [0, n_qubits/2 - 1]
            half: int = self.n_qubits // 2
            for i in range(half):
                qml.SWAP(wires=[i, i + half])
            
            # 3. Star entanglement: Connect a central qubit to all others via CNOT gates
            central_qubit: int = self.n_qubits // 2
            for i in range(self.n_qubits):
                if i != central_qubit:
                    qml.CNOT(wires=[central_qubit, i])
