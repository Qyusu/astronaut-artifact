import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class UniformDenseProjectionWithAlternatingRotationOrderFeatureMap(BaseFeatureMap):
    """
    Uniform Dense Projection with Alternating Rotation Order Feature Map.

    This feature map partitions an 80-dimensional normalized input into 10 segments of 8 features each, with each segment
    assigned to a dedicated qubit. A fixed, non-trainable dense mapping represented by an 8×8 matrix W linearly
    transforms each feature block. W is ideally chosen as an orthogonal matrix to uniformly scale the contributions
    and preserve geometric relationships in the data. The transformed outputs, when multiplied by π, yield rotation
    angles that are injected into the circuit via rotation gates.

    The rotation gate sequence alternates based on the layer parity:
      - Even layers use the sequence: RZ, RX, RZ, RY, RZ, RX, RY, RZ
      - Odd layers use the sequence:  RZ, RY, RX, RZ, RY, RX, RZ, RX

    After the rotations, an all-to-all controlled-phase (CP) entanglement layer is applied to couple every pair of qubits.
    Additionally, a cyclic permutation of feature assignments across layers ensures that each qubit eventually processes
    information from the entire 80-dimensional feature space.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 reps: int = 3,
                 cp_angle: float = np.pi/2,
                 W: Optional[np.ndarray] = None,
                 normalize: bool = False) -> None:
        """
        Initialize the Uniform Dense Projection with Alternating Rotation Order feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 3.
            cp_angle (float, optional): Phase angle for the all-to-all controlled-phase entanglement layer. Defaults to π/2.
            W (np.ndarray, optional): Fixed 8×8 dense projection matrix. If None, a default orthogonal matrix is generated.
            normalize (bool, optional): If True, input features are normalized from [0, 1] to [-1, 1].
                                        Defaults to False (assuming inputs are already normalized).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.cp_angle = cp_angle
        self.normalize = normalize

        # Set the dense projection matrix W; it should be 8x8.
        if W is None:
            rng = np.random.RandomState(123)
            # Generate an orthogonal matrix using QR decomposition
            Q, _ = np.linalg.qr(rng.randn(8, 8))
            self.W = Q
        else:
            self.W = np.array(W, dtype=float)
            if self.W.shape != (8, 8):
                raise ValueError(f"Projection matrix W must be of shape (8,8), got {self.W.shape}.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Uniform Dense Projection with Alternating Rotation Order feature map.

        The 80-dimensional input vector is split into 10 segments of 8 features each. For each layer l and for each qubit j,
        a cyclic permutation assigns the feature segment from index ((j + l) mod 10). The segment is transformed via the
        fixed matrix W to yield an 8-dimensional vector y. The rotation angles are computed as π * y[i] for each component and
        are applied using one of two predetermined rotation sequences:
          - Even layers: RZ, RX, RZ, RY, RZ, RX, RY, RZ
          - Odd layers:  RZ, RY, RX, RZ, RY, RX, RZ, RX

        After encoding, an all-to-all controlled-phase entanglement layer is applied using ControlledPhaseShift gates
        with phase cp_angle between every pair of qubits.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must have {expected_features} features, but got {x.shape[0]}.")

        # Optionally normalize input features from [0, 1] to [-1, 1]
        if self.normalize:
            x_proc = 2 * x - 1
        else:
            x_proc = x

        # Define the rotation sequences for even and odd layers
        even_sequence = ["RZ", "RX", "RZ", "RY", "RZ", "RX", "RY", "RZ"]
        odd_sequence = ["RZ", "RY", "RX", "RZ", "RY", "RX", "RZ", "RX"]

        # Loop over each encoding layer
        for l in range(self.reps):
            # Select rotation sequence based on layer parity
            rotation_sequence = even_sequence if (l % 2 == 0) else odd_sequence

            # For each qubit, process the assigned feature segment
            for j in range(self.n_qubits):
                # Compute the segment index via cyclic permutation: (j + l) mod n_qubits
                segment_index = (j + l) % self.n_qubits
                start_idx = segment_index * 8
                end_idx = start_idx + 8
                feature_block = x_proc[start_idx:end_idx]  # 8-dimensional block

                # Apply the dense projection: y = W * feature_block
                y = np.dot(self.W, feature_block)

                # Apply the rotation gates on qubit j using the selected rotation sequence
                for m, gate in enumerate(rotation_sequence):
                    angle = np.pi * y[m]
                    if gate == "RZ":
                        qml.RZ(phi=angle, wires=j)
                    elif gate == "RX":
                        qml.RX(phi=angle, wires=j)
                    elif gate == "RY":
                        qml.RY(phi=angle, wires=j)
                    else:
                        raise ValueError(f"Unsupported gate {gate} in rotation sequence.")

            # Apply an all-to-all controlled-phase entanglement layer
            for i in range(self.n_qubits):
                for k in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_angle, wires=[i, k])
