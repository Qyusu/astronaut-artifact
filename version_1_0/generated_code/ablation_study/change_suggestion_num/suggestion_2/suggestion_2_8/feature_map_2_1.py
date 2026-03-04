import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports if needed can be added here


class RankedStarCyclicFeatureMap(BaseFeatureMap):
    """
    Ranked Star-Cyclic Feature Map

    This feature map encodes an 80-dimensional input vector into a quantum circuit.
    It assumes the features are pre-sorted in descending order based on their offline PCA variance.
    The sorted features are distributed cyclically over the available qubits (using modulo assignment).
    Each qubit is then subjected to a fixed sequence of rotation gates (RZ, RX, RY) with rotation angles
    given by θ = π * x, where the order of rotations is determined cyclically.
    After encoding the features, a two-layer entanglement is applied: 
      1) A ring of nearest-neighbor CNOT gates (local entanglement).
      2) A star entanglement where the qubit holding the block with the highest cumulative variance
         (i.e. most informative) is used as a central hub controlling CNOT gates to all other qubits.

    The final unitary is given by U(x) = U_star U_ring (⊗_q U_q(x)), which forms the basis of the kernel
    K(x,x') = |⟨0| U†(x) U(x') |0⟩|^2.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = np.pi) -> None:
        """
        Initialize the Ranked Star-Cyclic Feature Map.

        Args:
            n_qubits (int): Number of qubits to be used in the circuit.
            rotation_scale (float, optional): Scale for the rotation angles. Defaults to np.pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Ranked Star-Cyclic Feature Map.

        The input x is an 80-dimensional vector (sorted by offline PCA variance).
        Its features are distributed cyclically over the available qubits and encoded using a fixed
        sequence of rotation gates. After this local encoding, a ring of CNOT gates and a star entanglement
        (using the qubit with highest cumulative feature value) are applied.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        num_features: int = x.shape[0]  # should be 80

        # ---------------------------------------------------------------------
        # 1. Single-qubit feature encoding
        # ---------------------------------------------------------------------
        # Each qubit gets a set of features assigned in a cyclic (modulo) fashion.
        # Then, for each assigned feature, a rotation gate is applied in a fixed cyclic order:
        # For j (starting from 0) the gate is:
        #    if j % 3 == 0: RZ (since j+1 mod 3 == 1),
        #    if j % 3 == 1: RX (since j+1 mod 3 == 2),
        #    if j % 3 == 2: RY (since j+1 mod 3 == 0).
        for qubit in range(self.n_qubits):
            # Collect indices of features for this qubit (cyclic distribution)
            feature_indices = [i for i in range(num_features) if (i % self.n_qubits) == qubit]
            
            # Apply the sequence of rotation gates on the qubit
            for j, feature_index in enumerate(feature_indices):
                theta = self.rotation_scale * x[feature_index]  # Rotation angle π*x
                if j % 3 == 0:
                    qml.RZ(phi=theta, wires=[qubit])
                elif j % 3 == 1:
                    qml.RX(phi=theta, wires=[qubit])
                elif j % 3 == 2:
                    qml.RY(phi=theta, wires=[qubit])

        # ---------------------------------------------------------------------
        # 2. Ring Entanglement
        # ---------------------------------------------------------------------
        # Create a ring of nearest-neighbor CNOT gates to mix local information.
        for qubit in range(self.n_qubits):
            target_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target_qubit])

        # ---------------------------------------------------------------------
        # 3. Star Entanglement
        # ---------------------------------------------------------------------
        # Identify the qubit with the highest cumulative feature value (informative block)
        qubit_sums = []
        for qubit in range(self.n_qubits):
            # Sum feature values for features assigned to this qubit
            assigned_values = [x[i] for i in range(num_features) if (i % self.n_qubits) == qubit]
            qubit_sums.append(sum(assigned_values))
        
        # Determine the star (central) qubit
        star_qubit = int(np.argmax(qubit_sums))
        
        # Entangle the central qubit with all other qubits using CNOT gates
        for qubit in range(self.n_qubits):
            if qubit != star_qubit:
                qml.CNOT(wires=[star_qubit, qubit])
