import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedDoubleCycleScaledRingFeatureMap(BaseFeatureMap):
    """
    Enhanced Double Cycle Scaled Ring Feature Map

    This feature map uses an 80-dimensional normalized input vector (with values in [0, 1]) and a modulo-based cyclic assignment
    to distribute the features evenly among the available qubits. For each qubit, the assigned features are encoded via two cycles
    of rotations. In each cycle, the rotation angle is given by θ = scaling_factor * π * x, and the rotations occur in a fixed order:
      - For the 1st feature (position 1 mod 3): RZ gate
      - For the 2nd feature (position 2 mod 3): RX gate
      - For the 3rd feature (position 3 mod 3): RY gate
    (Here, the position is determined by the order of appearance of features assigned to the given qubit.)

    After the first cycle of single-qubit rotations, a nearest-neighbor forward ring entanglement is applied using CNOT gates
    (each qubit controls the next qubit, with the last qubit controlling the first).
    In the second cycle, the same local rotations are applied again, followed by a reversed-order ring entanglement layer:
      - First, a CNOT between qubit 0 and qubit (n_qubits-1) 
      - Then, for each qubit from 1 to n_qubits-1, a CNOT is applied with qubit acting as control and its predecessor as target.

    Full unitary: U(x) = U_ring^(2) ( ⊗_{q} U_q^(2)(x) ) U_ring^(1) ( ⊗_{q} U_q^(1)(x) )
    The quantum kernel is defined as: K(x,x') = |<0| U†(x) U(x') |0>|².

    Note:
      - The input x is assumed to be 80-dimensional and normalized to [0, 1].
      - The assignment of features is done in a modulo-based way: the i-th feature (0-indexed) is assigned to qubit (i mod n_qubits).
      - The order of the feature for a given qubit is determined by the integer division floor(i / n_qubits).
    """
    
    def __init__(self, n_qubits: int, scaling_factor: float = 1.0) -> None:
        """
        Initialize the Enhanced Double Cycle Scaled Ring Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit.
            scaling_factor (float, optional): Constant scaling factor k used in the rotation angles (default is 1.0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling_factor: float = scaling_factor

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Enhanced Double Cycle Scaled Ring Feature Map.

        The 80-dimensional input vector x (with values normalized in [0, 1]) is assigned to the qubits by a modulo rule:
          - Each feature at index i (0-indexed) is assigned to qubit (i mod n_qubits).
          - The ordering for a given qubit is determined by floor(i / n_qubits).

        For each qubit, two cycles of local rotations are applied. In each cycle, the gate to apply is chosen based on the
        (1-indexed) position p among the features assigned to that qubit as follows:
          * If (p mod 3) == 1: apply an RZ rotation
          * If (p mod 3) == 2: apply an RX rotation
          * If (p mod 3) == 0: apply an RY rotation
        The rotation angle is computed as: angle = scaling_factor * π * feature_value.

        After the first cycle of rotations, a forward ring-entanglement is applied with CNOT gates connecting each qubit
        to its successive neighbor in a ring (i.e., qubit q controls qubit (q+1 mod n_qubits)).

        Then, the second cycle of rotations is applied (using the same feature assignment and rules),
        followed by a reversed ring-entanglement layer defined as:
          - First, a CNOT from qubit 0 (control) to qubit n_qubits-1 (target),
          - Then, for each qubit from 1 to n_qubits-1, a CNOT from the qubit (control) to qubit-1 (target).

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        num_features: int = x.shape[0]  # Expected to be 80
        
        # ---------------------- Cycle 1: Local Rotations ----------------------
        # For each qubit, gather features assigned via modulo assignment and apply rotations
        for qubit in range(self.n_qubits):
            # Features assigned to this qubit are those indices i with i mod n_qubits == qubit
            feature_indices = list(range(qubit, num_features, self.n_qubits))
            
            for pos, idx in enumerate(feature_indices):
                angle: float = self.scaling_factor * np.pi * x[idx]
                # Determine which rotation to apply based on (pos+1) mod 3 (using 1-indexing for the cycle)
                cycle_position: int = (pos + 1) % 3
                if cycle_position == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif cycle_position == 2:
                    qml.RX(phi=angle, wires=[qubit])
                elif cycle_position == 0:
                    qml.RY(phi=angle, wires=[qubit])
        
        # ------------------ Cycle 1: Forward Ring Entanglement ------------------
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
        
        # ---------------------- Cycle 2: Local Rotations ----------------------
        # Repeat the same local rotations for the second cycle
        for qubit in range(self.n_qubits):
            feature_indices = list(range(qubit, num_features, self.n_qubits))
            
            for pos, idx in enumerate(feature_indices):
                angle: float = self.scaling_factor * np.pi * x[idx]
                cycle_position: int = (pos + 1) % 3
                if cycle_position == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif cycle_position == 2:
                    qml.RX(phi=angle, wires=[qubit])
                elif cycle_position == 0:
                    qml.RY(phi=angle, wires=[qubit])
        
        # ----------------- Cycle 2: Reversed Ring Entanglement -----------------
        # First, apply CNOT from qubit 0 (control) to qubit n_qubits-1 (target)
        qml.CNOT(wires=[0, self.n_qubits - 1])
        # Then, for qubits 1 to n_qubits-1, apply CNOT with control qubit and target qubit-1
        for qubit in range(1, self.n_qubits):
            qml.CNOT(wires=[qubit, qubit - 1])
