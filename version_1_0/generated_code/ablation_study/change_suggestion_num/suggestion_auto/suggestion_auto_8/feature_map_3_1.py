import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SingleLayerUniformCyclicFeatureMap(BaseFeatureMap):
    """Single-Layer Uniform Cyclic Feature Map.

    This feature map distributes the 80 PCA-reduced features uniformly among the qubits
    by assigning each feature x_i to qubit q where q = (i mod Q), with Q being the number of qubits.
    Each qubit applies a sequence of single-qubit rotation gates in a fixed cyclic order:
      - The first rotation is Rz
      - The second is Rx
      - The third is Ry
    and this pattern repeats until all assigned features are encoded. The rotation angles 
    are computed as θ = π · x_i. Finally, a ring of CNOT gates is applied to entangle all qubits
    with their immediate neighbors under periodic boundary conditions.

    The overall unitary is constructed as follows:
      For each qubit q:
          U_q(x) = ∏_(r=0)^(n-1) R_{f(r)}(π·x[q + r*Q]) 
      where f(r) is determined by the cyclic rule: f(0)=Rz, f(1)=Rx, f(2)=Ry, etc.

      Then, the entanglement layer is given by applying CNOT gates in a ring:
          U_ent = ∏_(q=0)^(Q-1) CNOT(q, (q+1) mod Q).

    The quantum kernel is computed as K(x,x') = |⟨0|U†(x) U(x')|0⟩|².
    """

    def __init__(self, n_qubits: int, total_features: int = 80) -> None:
        """Initialize the Single-Layer Uniform Cyclic Feature Map.

        Args:
            n_qubits (int): Number of qubits. Although the design is independent of qubit count,
                            it will be executed on a 10-qubit simulator.
            total_features (int, optional): Total number of features. Default is 80.

        Raises:
            ValueError: If total_features is not evenly divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        if total_features % n_qubits != 0:
            raise ValueError("Total number of features must be evenly divisible by the number of qubits.")

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Single-Layer Uniform Cyclic Feature Map.

        Each feature x_i is assigned to qubit q where q = i mod n_qubits. For each qubit,
        the assigned features are encoded via a sequence of rotations in a fixed cyclic order:
        Rz, Rx, Ry, Rz, Rx, Ry, ... where the rotation angles are computed as θ = π · x_i.
        After applying all single-qubit rotations, a ring of CNOT gates is applied to create
        entanglement among the qubits. Periodic boundary conditions are maintained.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # For each qubit, encode the features assigned to it via cyclic single-qubit rotations.
        for qubit in range(self.n_qubits):
            rotation_index: int = 0
            # Features assigned to qubit 'qubit' are at indices: qubit, qubit+n_qubits, qubit+2*n_qubits, ...
            for feature_index in range(qubit, self.total_features, self.n_qubits):
                angle: float = np.pi * x[feature_index]
                # Apply rotations in fixed cyclic order: Rz, Rx, Ry, ...
                if rotation_index % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif rotation_index % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
                rotation_index += 1

        # Apply a ring of CNOT gates to entangle the qubits under periodic boundary conditions.
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
