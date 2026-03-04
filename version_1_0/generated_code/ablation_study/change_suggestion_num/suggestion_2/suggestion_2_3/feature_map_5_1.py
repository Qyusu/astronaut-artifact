import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PhaseShiftedDoubleLayerWithIntermediateEntanglement(BaseFeatureMap):
    """Phase-Shifted Double-Layer with Intermediate Entanglement feature map.

    This quantum feature map encodes an 80-dimensional PCA-reduced input by first dividing it into segments assigned to each qubit.
    For the first encoding layer, each qubit applies an RY rotation (with angle π * x) followed by an RZ rotation (with angle (π/2) * x) for each feature
    in its assigned segment. An intermediate entanglement layer is then applied, where each qubit is entangled with its next-nearest neighbor via a CZ gate.
    In the second encoding layer, a fixed phase shift (RZ rotation by a constant δ) is first introduced on each qubit, after which the same
    local encoding (RY followed by RZ rotations based on the feature values) is applied. Finally, a conventional ring entanglement layer
    (CZ between adjacent qubits) consolidates global connectivity.

    The circuit implements the following transformation:
        Φ(x) = U_ent^(final) { [⊗_{j=1}^{n} ∏_{k=1}^{group_size} (RY(πx) then RZ((π/2)x))]
                      · U_ent^(inter) · [ for each qubit: RZ(δ) then ∏_{k=1}^{group_size} (RY(πx) then RZ((π/2)x))] } |0⟩^⊗n
    where n (typically 10) is the number of qubits and group_size = 80/n.
    """

    def __init__(self, n_qubits: int, delta: float = 0.1) -> None:
        """Initialize the Phase-Shifted Double-Layer with Intermediate Entanglement feature map.
        
        Args:
            n_qubits (int): Number of qubits. The 80-dimensional input vector will be divided equally among these qubits.
            delta (float, optional): Fixed phase shift (δ) applied in the second encoding block. Default is 0.1.

        Raises:
            ValueError: If 80 is not divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Ensure that the 80-dimensional input can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")
        self.group_size: int = 80 // self.n_qubits

        # Fixed phase shift for the second encoding block
        self.delta: float = delta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Phase-Shifted Double-Layer with Intermediate Entanglement feature map.
        
        The circuit proceeds as follows:
          1. First encoding block (local encoding):
             For each qubit, for every feature in its assigned segment, apply RY(π*x) followed by RZ((π/2)*x).
          2. Intermediate entanglement layer:
             Entangle each qubit with its next-nearest neighbor using CZ gates (qubit i with qubit (i+2) mod n_qubits).
          3. Second encoding block (local encoding with phase shift):
             For each qubit, first apply a fixed phase shift RZ(δ), then for every feature in its assigned segment,
             apply RY(π*x) followed by RZ((π/2)*x).
          4. Final entanglement layer:
             Apply a ring entanglement by connecting each qubit with its nearest neighbor using CZ gates.
        
        Args:
            x (np.ndarray): Input data array of shape (80,).
        
        Raises:
            ValueError: If the input data does not have 80 features.
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # ------------------- First Encoding Block: Local Encoding -------------------
        # For each qubit, encode its assigned segment with RY then RZ rotations
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply RY rotation with angle π * x[idx]
                angle_ry = np.pi * x[idx]
                qml.RY(phi=angle_ry, wires=j)
                # Apply RZ rotation with angle (π/2) * x[idx]
                angle_rz = (np.pi / 2) * x[idx]
                qml.RZ(phi=angle_rz, wires=j)

        # ------------------- Intermediate Entanglement Layer -------------------
        # Entangle each qubit with its next-nearest neighbor (cyclic: (j+2) mod n_qubits)
        for j in range(self.n_qubits):
            target = (j + 2) % self.n_qubits
            qml.CZ(wires=[j, target])

        # ------------------- Second Encoding Block: Local Encoding with Fixed Phase Shift -------------------
        # For each qubit, first apply a fixed phase shift RZ(delta)
        for j in range(self.n_qubits):
            qml.RZ(phi=self.delta, wires=j)
            # Then encode the assigned segment with the same rotations as before: RY then RZ
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply RY rotation with angle π * x[idx]
                angle_ry = np.pi * x[idx]
                qml.RY(phi=angle_ry, wires=j)
                # Apply RZ rotation with angle (π/2) * x[idx]
                angle_rz = (np.pi / 2) * x[idx]
                qml.RZ(phi=angle_rz, wires=j)

        # ------------------- Final Entanglement Layer: Ring Entanglement -------------------
        # Connect each qubit with its nearest neighbor in a cyclic (ring) topology
        for j in range(self.n_qubits):
            neighbor = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, neighbor])
