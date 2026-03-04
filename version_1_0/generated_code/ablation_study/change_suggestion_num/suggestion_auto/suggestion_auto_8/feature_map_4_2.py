import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SingleLayerIntegratedOffsetFeatureMap(BaseFeatureMap):
    """Single-Layer Integrated Offset Feature Map with Tuned Scaling.

    This feature map encodes the full set of 80 PCA-reduced features in a single encoding layer
    to minimize circuit depth. For a device with Q qubits (assumed even for balanced offset assignment),
    each qubit performs 8 rotations. The first 4 rotations use a simple modulo assignment:
      feature indices = q + 1 + r·Q (with r = 0, …, 3), which translates to index q + r·Q in 0-indexed arrays.
    The next 4 rotations employ a shifted modulo assignment with offset O = Q/2 (or floor(Q/2) for odd Q):
      feature indices = ((q + O) mod Q) + 1 + 40 + r·Q, which becomes ((q + O) mod Q) + 40 + r·Q in 0-indexing.
    Every rotation uses a cyclic gate order: Rz, Rx, Ry, Rz, ... (cycle determined by r mod 3) and the rotation angles
    are computed as θ = 0.8π · x, where x is the input feature, with features normalized to [0, 1].
    After all rotations are applied, a uniform ring entanglement stage is implemented via
    nearest-neighbor CNOT gates arranged in a closed loop.

    The overall unitary applied to each qubit is given by:
      U₍q₎(x) = U₍q₎^(2)(x) · U₍q₎^(1)(x),
    and the full state preparation is
      U(x) = U₍ent₎ [ ⊗₍q₌0₎^(Q-1) U₍q₎(x) ], with U₍ent₎ being a ring of CNOT gates.
    """

    def __init__(self, n_qubits: int, total_features: int = 80) -> None:
        """Initialize the Single-Layer Integrated Offset Feature Map.

        Args:
            n_qubits (int): Number of qubits (Q). 
            total_features (int, optional): Total number of features. Must be 80. Defaults to 80.

        Raises:
            ValueError: If total_features is not even or if half of total_features is not evenly divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features
        
        if total_features % 2 != 0:
            raise ValueError("Total features must be even.")

        half_features: int = total_features // 2  # 40 features per group
        if half_features % n_qubits != 0:
            raise ValueError("Half of the total features must be evenly divisible by the number of qubits.")

        # Each qubit will perform n_group_rotations rotations for each group
        self.n_group_rotations: int = half_features // n_qubits  # should be 4 for 10 qubits
        
        # Define the offset O = Q/2 (for even Q; for odd Q, integer division gives floor(Q/2))
        self.offset: int = n_qubits // 2
        
        # Tuned scaling factor for rotation angles
        self.scaling: float = 0.8 * np.pi

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Single-Layer Integrated Offset Feature Map with Tuned Scaling.

        This method encodes the full 80-dimensional input into a single layer.
        For each qubit q:
            - Group 1 (first 4 rotations): uses features indexed by (q + r*Q) for r=0..3.
            - Group 2 (next 4 rotations with offset): uses features indexed by ((q + offset) mod Q + r*Q + 40) for r=0..3.
        Each rotation employs a cyclic order of rotation gates: Rz if r mod 3 == 0, Rx if r mod 3 == 1, and Ry if r mod 3 == 2.
        Finally, a ring of CNOT gates is added to entangle all qubits.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # --- Group 1 Rotations ---
        # These use the first 40 features (indices 0 to 39 in 0-indexing)
        for qubit in range(self.n_qubits):
            for r in range(self.n_group_rotations):
                # Compute feature index: mathematically q+1+r·Q becomes q + r·Q in 0-index
                feature_index: int = qubit + r * self.n_qubits
                angle: float = self.scaling * x[feature_index]
                # Apply rotation in cyclic order: Rz if r mod 3 == 0, Rx if r mod 3 == 1, Ry if r mod 3 == 2
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # --- Group 2 Rotations (with offset) ---
        # These use the remaining 40 features (indices 40 to 79 in 0-indexing)
        base_index: int = self.total_features // 2  # 40
        for qubit in range(self.n_qubits):
            # Determine shifted qubit index for feature assignment using the offset
            shifted_qubit: int = (qubit + self.offset) % self.n_qubits
            for r in range(self.n_group_rotations):
                # Compute feature index: ((q+O) mod Q)+1+40+r·Q becomes ((q+O) mod Q)+40+r·Q in 0-indexing
                feature_index: int = base_index + shifted_qubit + r * self.n_qubits
                angle: float = self.scaling * x[feature_index]
                # Apply rotation in cyclic order
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # --- Ring Entanglement ---
        # Apply a ring of CNOT gates to entangle the qubits in a closed loop
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
