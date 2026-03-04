import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Interleaved Basis Transformation with Adaptive Dual Entanglement Map feature map.

    This feature map encodes an 80-dimensional (often PCA-reduced) input by dividing it into blocks,
    each processed on a register of n_qubits (ideally 10 for an 80-feature input divided into 8 blocks).

    For each block l, the following operations are applied:
      
    1. S1: Data encoding using RY and RZ rotations with angles π*x, where x is the normalized feature value.
    2. T: (Optional) A fixed three-qubit interaction layer using a CCZ gate (implemented via Toffoli and Hadamard),
       to provide additional local entanglement.
    3. P: An even-odd permutation that reorders the qubits. For a 10-qubit register, this is implemented using a
       predefined sequence of SWAP gates.
    4. S2: A second encoding stage using RZ and RX rotations with angles π*x, re-uploading the same data.
    5. U_circ: A circular entanglement layer using a closed loop of ControlledPhaseShift gates linking neighboring qubits.
    6. U_star: A star-pattern entanglement layer that connects a designated central qubit to all others via ControlledPhaseShift gates.
    7. H: A Hadamard layer applied to all qubits to transform the basis.
    8. U_global: A global entanglement layer via an all-to-all network of ControlledPhaseShift gates.

    The overall unitary for one block is given by:

      Φ(x) = U_global · H · (U_star · U_circ) · S2 · P · (S1 ⊕ T)

    where the symbol ⊕ indicates that the optional T layer is applied in conjunction with S1.
    
    Hyperparameters:
      - include_ccz: Whether to include the optional three-qubit CCZ interaction (default True).
      - circ_angle: Fixed angle for the circular entanglement layer (default π/4).
      - star_angle: Fixed angle for the star-pattern entanglement layer (default π/4).
      - global_angle: Fixed angle for the global entanglement layer (default π/4).
      - central_qubit: The designated central qubit for the star-pattern entanglement (default 5).
    """

    def __init__(self, n_qubits: int, include_ccz: bool = True, circ_angle: float = np.pi/4,
                 star_angle: float = np.pi/4, global_angle: float = np.pi/4, central_qubit: int = 5) -> None:
        """Initialize the Interleaved Basis Transformation with Adaptive Dual Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits per block (ideally 10 for 80-dimensional input divided into 8 blocks).
            include_ccz (bool): Whether to include the optional three-qubit CCZ interaction layer (default True).
            circ_angle (float): Rotation angle for the circular entanglement layer (default π/4).
            star_angle (float): Rotation angle for the star-pattern entanglement layer (default π/4).
            global_angle (float): Rotation angle for the global entanglement layer (default π/4).
            central_qubit (int): The designated central qubit for star-pattern entanglement (default 5).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.include_ccz: bool = include_ccz
        self.circ_angle: float = circ_angle
        self.star_angle: float = star_angle
        self.global_angle: float = global_angle
        self.central_qubit: int = central_qubit

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Interleaved Basis Transformation with Adaptive Dual Entanglement Map.
        
        The input x (of shape (80,)) is divided into blocks of size n_qubits. For each block, the circuit applies:

          1. S1  : Apply RY and RZ rotations (encoding stage) with angles π * x using each block's features.
          2. T   : (Optional) Apply a fixed three-qubit interaction (CCZ gate) on qubits [0, 1, 2].
          3. P   : Apply an even-odd permutation via a fixed sequence of SWAP gates (implemented here for 10 qubits).
          4. S2  : Re-upload the data using RZ and RX rotations with angles π * x.
          5. U_circ : Apply a circular entanglement layer with ControlledPhaseShift gates in a closed loop.
          6. U_star : Apply a star-pattern entanglement layer connecting the central qubit to all others.
          7. H   : Apply a Hadamard layer on all qubits.
          8. U_global : Apply a global entanglement layer via an all-to-all network of ControlledPhaseShift gates.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,) with values normalized in [0, 1].
        """
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of n_qubits.")

        n_blocks: int = x.shape[0] // self.n_qubits

        for block in range(n_blocks):
            # Extract features for the current block
            block_features: np.ndarray = x[block * self.n_qubits:(block + 1) * self.n_qubits]
            
            # Stage S1: Data encoding with RY and RZ rotations
            for j in range(self.n_qubits):
                angle: float = np.pi * float(block_features[j])
                qml.RY(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            
            # Optional T layer: Three-qubit interaction via a fixed CCZ gate on qubits [0,1,2]
            if self.include_ccz and self.n_qubits >= 3:
                # Implement CCZ as H on target, Toffoli, then H on target
                qml.Hadamard(wires=[2])
                qml.Toffoli(wires=[0, 1, 2])
                qml.Hadamard(wires=[2])
            
            # Permutation P: Even-Odd Permutation
            # For a 10-qubit register, the desired permutation maps indices [0,1,2,...,9] to [0,2,4,6,8,1,3,5,7,9]
            if self.n_qubits == 10:
                # Swap qubit 1 with qubit 2
                qml.SWAP(wires=[1, 2])
                # Swap qubit 2 with qubit 4
                qml.SWAP(wires=[2, 4])
                # Swap qubit 3 with qubit 6
                qml.SWAP(wires=[3, 6])
                # Swap qubit 4 with qubit 8
                qml.SWAP(wires=[4, 8])
                # Swap qubit 5 with qubit 8
                qml.SWAP(wires=[5, 8])
                # Swap qubit 7 with qubit 8
                qml.SWAP(wires=[7, 8])
            else:
                # For other qubit counts, even-odd permutation is not implemented
                pass
            
            # Stage S2: Re-upload the data using RZ and RX rotations
            for j in range(self.n_qubits):
                angle: float = np.pi * float(block_features[j])
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])
            
            # Adaptive Dual Entanglement Module
            # U_circ: Circular entanglement layer via a closed loop of ControlledPhaseShift gates
            for j in range(self.n_qubits):
                next_qubit: int = (j + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.circ_angle, wires=[j, next_qubit])
            
            # U_star: Star-pattern entanglement connecting central qubit to all others
            for j in range(self.n_qubits):
                if j != self.central_qubit:
                    qml.ControlledPhaseShift(phi=self.star_angle, wires=[self.central_qubit, j])
            
            # Hadamard layer on all qubits
            for j in range(self.n_qubits):
                qml.Hadamard(wires=[j])
            
            # U_global: Global entanglement via an all-to-all network of ControlledPhaseShift gates
            for j in range(self.n_qubits):
                for k in range(j + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.global_angle, wires=[j, k])
