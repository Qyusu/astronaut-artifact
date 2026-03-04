import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class MultiCycleCyclicFeatureMapWithRotatingStarEntanglement(BaseFeatureMap):
    """
    Multi-Cycle Cyclic Feature Map with Rotating Star Entanglement

    In this feature map, an 80-dimensional input vector (obtained via PCA) is distributed
    over a quantum register using a modulo-based round-robin assignment across qubits.
    Initially, a global Rz rotation (with angle π/4) is applied to all qubits as a pre-encoding step.
    For a number of cycles (default 8, which perfectly encodes 80 features on 10 qubits),
    each cycle applies a single-qubit rotation on every qubit. The rotation angle for qubit q in cycle j
    is computed as:

        theta = alpha_j * x[(j * n_qubits + q) mod 80]

    where alpha_j is a cycle-specific constant chosen cyclically from the set {π, π/2, 3π/4} and the 
    rotation axis is chosen cyclically from {Rz, Rx, Ry}. After the rotations, a star entanglement
    layer is applied: a rotating central qubit (determined by h(j) = j mod n_qubits) is entangled with all
    other qubits using CNOT gates. 

    The overall unitary is constructed as:

        U(x) = [∏₍j=0₎^(n_cycles-1) ( U_ent^(j) · U_j(x) )] · U_init

    with U_init = ⨂₍q=0₎^(n_qubits-1) Rz(π/4).
    """

    def __init__(self, n_qubits: int, n_cycles: int = 8) -> None:
        """
        Initialize the Multi-Cycle Cyclic Feature Map with Rotating Star Entanglement.

        Args:
            n_qubits (int): Number of qubits in the quantum register (e.g., 10 for our simulator).
            n_cycles (int, optional): Number of rotation-entanglement cycles. Default is 8 for encoding 80 features.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_cycles: int = n_cycles

        # Define cycle-specific rotation scaling factors (alpha_j) cycling through these values
        self.alpha_list = [np.pi, np.pi/2, 3*np.pi/4]

        # Define the rotation gates to be applied (cyclically chosen among Rz, Rx, Ry)
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Multi-Cycle Cyclic Feature Map with Rotating Star Entanglement.
        The 80-dimensional input data is distributed over the qubits in a round-robin fashion.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        # Global pre-encoding: apply a fixed Rz rotation (π/4) on all qubits
        for wire in range(self.n_qubits):
            qml.RZ(phi=np.pi/4, wires=[wire])

        # Loop over each cycle
        for cycle in range(self.n_cycles):
            # Select the rotation gate for this cycle in a cyclic manner
            gate_index = cycle % len(self.rotation_gates)
            rotation_gate = self.rotation_gates[gate_index]

            # Select the cycle-specific scaling factor alpha
            alpha = self.alpha_list[cycle % len(self.alpha_list)]

            # Apply single-qubit rotations on each qubit with angle based on assigned feature
            for q in range(self.n_qubits):
                feature_idx = (cycle * self.n_qubits + q) % 80
                angle = alpha * x[feature_idx]
                # Apply the selected rotation gate (either RZ, RX, or RY) with the computed angle
                rotation_gate(phi=angle, wires=[q])

            # Determine the rotating central qubit for the star entanglement in this cycle
            central_qubit = cycle % self.n_qubits
            # Entangle the central qubit with all other qubits using CNOT gates
            for target in range(self.n_qubits):
                if target != central_qubit:
                    qml.CNOT(wires=[central_qubit, target])
