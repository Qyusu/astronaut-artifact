import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Enhanced Dynamic Sequential Permutation Map with Intermediate Phase Layer feature map.

    This feature map encodes an 80-dimensional (PCA-reduced) MNIST image by dividing it into blocks,
    each mapped onto an n_qubits register (expected to be 10 qubits). For each block l, the following
    operations are applied in sequence:

      S1   = ⊗[ R_Z(π*x)  R_Y(π*x) ]           (first encoding stage)
      E1   = circular chain of CNOT gates         (local entanglement)
      H    = Hadamard on all qubits                (basis transformation)
      P1   = fixed cyclic permutation (shift by 3)  (re-ordering qubits)
      S2   = ⊗[ R_X(π*x)  R_Z(π*x) ]           (second encoding stage)
      Phase= ⊗ PhaseShift(π/4)                    (intermediate phase layer)
      Pool = optional pooling operator           (aggregates qubit states)
      E2   = reversed circular chain of CNOTs       (reversed local entanglement)
      H    = Hadamard on all qubits                (second basis transform)
      U_global = all-to-all ControlledPhaseShift    (global entanglement)

    The full unitary is given by:
      Φ(x) = ∏_{l=1}^{8} [ U_global^(l) · H^(⊗10) · E2^(l) · (Phase ⊗ I) · S2^(l) · P1^(l) · H^(⊗10) · E1^(l) · S1^(l) ]

    Hyperparameters:
      - include_pooling: Whether to include a fixed pooling operator (default False).
      - phase_angle    : Fixed phase shift angle for the intermediate phase layer (default π/4).
      - global_angle   : Fixed angle for all-to-all controlled phase entanglement (default π/4).
      - perm_shift     : Cyclic permutation shift (default 3, for a cyclic shift by 3).
    """

    def __init__(self, n_qubits: int, include_pooling: bool = False,
                 phase_angle: float = np.pi/4, global_angle: float = np.pi/4,
                 perm_shift: int = 3) -> None:
        """Initialize the Enhanced Dynamic Sequential Permutation Map with Intermediate Phase Layer feature map.

        Args:
            n_qubits (int): Number of qubits per block (should divide the input dimension, e.g., 10 for an 80-dim input).
            include_pooling (bool): Whether to include an optional pooling operator (default False).
            phase_angle (float): Fixed phase angle for the intermediate phase layer (default π/4).
            global_angle (float): Fixed angle for global entanglement via ControlledPhaseShift (default π/4).
            perm_shift (int): Shift value for the cyclic permutation P1 (default 3).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.include_pooling: bool = include_pooling
        self.phase_angle: float = phase_angle
        self.global_angle: float = global_angle
        self.perm_shift: int = perm_shift

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Enhanced Dynamic Sequential Permutation Map with Intermediate Phase Layer.
        
        The input x (shape (80,)) is split into blocks of size n_qubits. For each block, the circuit applies:
          
          1. S1   : For each qubit j, R_Z and R_Y rotations with angle π * x_feature.
          2. E1   : A circular chain of nearest-neighbor CNOT gates (local entanglement).
          3. H    : Hadamard transform on all qubits.
          4. P1   : A fixed cyclic permutation implemented as a cyclic shift by perm_shift using SWAP gates.
          5. S2   : For each qubit j, R_X and R_Z rotations with angle π * x_feature.
          6. Phase: An intermediate phase layer applying PhaseShift(phase_angle) on each qubit.
          7. Pool : (Optional) A pooling operator that aggregates qubit states via CNOT gates to qubit 0.
          8. E2   : A reversed circular chain of CNOT gates
                  using the mapping: for j=1,...,n_qubits, control = n_qubits - j and target = ((11 - j) mod n_qubits).
          9. H    : A second Hadamard transform on all qubits.
         10. U_global: Global all-to-all entanglement using ControlledPhaseShift gates over all qubit pairs.
        
        Args:
            x (np.ndarray): Input data of shape (80,) with values in [0, 1].
        """
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of n_qubits.")

        n_blocks: int = x.shape[0] // self.n_qubits

        for block in range(n_blocks):
            # Extract block features
            block_features: np.ndarray = x[block * self.n_qubits:(block + 1) * self.n_qubits]
            
            # S1: First encoding stage using R_Z and R_Y rotations
            for j in range(self.n_qubits):
                angle: float = np.pi * float(block_features[j])
                qml.RZ(phi=angle, wires=[j])
                qml.RY(phi=angle, wires=[j])
            
            # E1: Local entanglement layer via a circular chain of CNOT gates
            for j in range(self.n_qubits):
                next_qubit: int = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, next_qubit])
            
            # Hadamard layer: apply H to all qubits
            for j in range(self.n_qubits):
                qml.Hadamard(wires=[j])
            
            # P1: Fixed cyclic permutation (cyclic shift by perm_shift)
            # Implemented as perm_shift successive cyclic shifts by 1 using SWAP gates
            for _ in range(self.perm_shift):
                for j in range(self.n_qubits - 1):
                    qml.SWAP(wires=[j, j + 1])
            
            # S2: Second encoding stage using R_X and R_Z rotations
            for j in range(self.n_qubits):
                angle: float = np.pi * float(block_features[j])
                qml.RX(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            
            # Intermediate phase layer: apply PhaseShift(phase_angle) to each qubit
            for j in range(self.n_qubits):
                qml.PhaseShift(phi=self.phase_angle, wires=[j])
            
            # Optional pooling operator: aggregate qubit states by applying CNOT from each qubit (1..n_qubits-1) to qubit 0
            if self.include_pooling:
                for j in range(1, self.n_qubits):
                    qml.CNOT(wires=[j, 0])
            
            # E2: Reversed local entanglement layer
            # For j in 1,...,n_qubits: control = n_qubits - j, target = ((11 - j) mod n_qubits)
            for j in range(1, self.n_qubits + 1):
                control: int = self.n_qubits - j
                target: int = ((11 - j) % self.n_qubits)
                qml.CNOT(wires=[control, target])
            
            # Second Hadamard layer
            for j in range(self.n_qubits):
                qml.Hadamard(wires=[j])
            
            # U_global: Global all-to-all entanglement using ControlledPhaseShift gates
            for j in range(self.n_qubits):
                for k in range(j + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.global_angle, wires=[j, k])
