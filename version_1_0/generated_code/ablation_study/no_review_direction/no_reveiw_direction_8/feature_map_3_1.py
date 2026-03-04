import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class HybridAlternatingEntanglementFeatureMap(BaseFeatureMap):
    """
    Hybrid Alternating Entanglement Feature Map

    This feature map encodes an 80-dimensional PCA-reduced MNIST sample into a quantum state on a
    10-qubit register using 8 encoding cycles. In each cycle j, a block of 10 features is embedded
    into the qubits using a rotation gate with an angle computed as:

        θ = λ · α_j · x + δ_j

    where the rotation axis a(j) cycles sequentially through {RZ, RX, RY}, α_j is chosen cyclically from
    {π, π/2, 3π/4, π/3}, and δ_j is a fixed phase offset from a predetermined set. After applying the
    rotation layer for each cycle, an entanglement block is applied:
      - For odd cycles (j odd), a fully connected entanglement layer is used (CNOT between every pair of qubits).
      - For even cycles (j even), a star-type entanglement layer is applied (using qubit 0 as a hub).

    The overall unitary is given by:

        U(x) = Π ( E_j · U_rot^(j)(x) )

    where U_rot^(j)(x) is the rotation layer in cycle j and E_j is the corresponding entanglement layer.
    """

    def __init__(self, n_qubits: int, n_cycles: int = 8, global_scaling: float = 1.0) -> None:
        """
        Initialize the Hybrid Alternating Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the simulator).
            n_cycles (int, optional): Number of encoding cycles. Each cycle encodes n_qubits features. Default is 8.
            global_scaling (float, optional): A fixed global scaling parameter (λ) applied to the rotation angles. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_cycles: int = n_cycles
        self.global_scaling: float = global_scaling

        # Define the constant multipliers (α_j) drawn cyclically from the set
        self.alpha_list = [np.pi, np.pi/2, 3 * np.pi/4, np.pi/3]

        # Define a fixed set of phase offsets (δ_j) for each cycle j
        # Here we choose 8 predetermined offsets for the 8 cycles
        self.delta_list = [0, np.pi/8, np.pi/4, 3 * np.pi/8, np.pi/2, 5 * np.pi/8, 3 * np.pi/4, 7 * np.pi/8]
        if len(self.delta_list) != self.n_cycles:
            raise ValueError(f"Length of delta_list ({len(self.delta_list)}) must equal n_cycles ({self.n_cycles}).")

        # The rotation gate cycles sequentially through RZ, RX, and RY
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hybrid Alternating Entanglement Feature Map.

        The 80-dimensional input vector is divided into 8 cycles of 10 features each. In cycle j,
        qubit q is rotated with an angle computed as:

            angle = global_scaling * alpha_j * x[index] + delta_j

        where index = 10 * j + q, with j in [0, n_cycles-1] and q in [0, n_qubits-1].
        Following each rotation layer, an entanglement layer is applied:
          - For odd-numbered cycles (j+1 odd): fully connected, i.e., CNOTs between all pairs of qubits.
          - For even-numbered cycles (j+1 even): star-type, i.e., CNOTs from qubit 0 to all other qubits.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        # Optional: adaptive reordering of features based on importance metrics could be applied here.

        for cycle in range(self.n_cycles):
            # Select rotation gate, scaling factor, and phase offset for this cycle
            rotation_gate = self.rotation_gates[cycle % len(self.rotation_gates)]
            alpha = self.alpha_list[cycle % len(self.alpha_list)]
            delta = self.delta_list[cycle]

            # Apply the rotation layer for this cycle
            for q in range(self.n_qubits):
                # Compute the corresponding feature index in x (using block assignment)
                feature_index = cycle * self.n_qubits + q
                # Calculate the rotation angle
                angle = self.global_scaling * alpha * x[feature_index] + delta
                # Apply the rotation gate (parameter name 'phi' is used for the angle)
                rotation_gate(phi=angle, wires=[q])

            # Apply the entanglement layer based on the cycle number (1-indexed for odd/even decision)
            if (cycle + 1) % 2 == 1:
                # Odd cycle (e.g., cycle 1, 3, ...): fully connected entanglement
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
            else:
                # Even cycle (e.g., cycle 2, 4, ...): star-type entanglement with qubit 0 as hub
                for target in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, target])
