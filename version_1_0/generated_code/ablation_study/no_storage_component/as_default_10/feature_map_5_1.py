import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class EvenOddLayerSpecificDenseProjectionWithAlternatingRotationalSequencesFeatureMap(BaseFeatureMap):
    """
    Even-Odd Layer-Specific Dense Projection with Alternating Rotational Sequences Feature Map.

    This feature map divides an 80-dimensional normalized input into 10 segments of 8 features each, with each segment
    assigned to a distinct qubit. For each encoding layer l, a cyclic permutation reassigns the feature segments such that
    qubit j receives the segment from index ((j + l) mod 10). Then, based on the parity of the layer l, a fixed
    8×8 dense projection is applied to the segment:
      - For even layers (l even), the projection matrix W_even is used.
      - For odd layers (l odd), the projection matrix W_odd is used.
    These matrices are fixed and ideally chosen from structured orthogonal families to preserve input norms.

    The projected features (an 8-dimensional vector) are scaled by π and encoded as rotation angles via a fixed sequence
    of rotational gates. The rotation sequences are defined as follows:
      - Even layers: RZ, RX, RZ, RY, RZ, RX, RY, RZ
      - Odd layers:  RX, RZ, RX, RY, RZ, RY, RZ, RX

    After encoding the features on all qubits, an all-to-all controlled-phase (CP) entanglement layer is applied to couple
    every pair of qubits. This design ensures that over multiple layers each qubit is exposed to a balanced mixture of the
    complete feature set, thereby enhancing the kernel’s expressive capacity while mitigating issues like barren plateaus.
    """
    def __init__(
        self,
        n_qubits: int = 10,
        reps: int = 3,
        cp_angle: float = np.pi / 2,
        W_even: Optional[np.ndarray] = None,
        W_odd: Optional[np.ndarray] = None,
        normalize: bool = False
    ) -> None:
        """
        Initialize the Even-Odd Layer-Specific Dense Projection with Alternating Rotational Sequences feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 3.
            cp_angle (float, optional): Phase angle for the all-to-all controlled-phase entanglement. Defaults to π/2.
            W_even (np.ndarray, optional): Fixed 8×8 dense projection matrix for even layers. If None, a default orthogonal
                                             matrix is generated.
            W_odd (np.ndarray, optional): Fixed 8×8 dense projection matrix for odd layers. If None, a different default
                                            orthogonal matrix is generated.
            normalize (bool, optional): If True, input features are normalized from [0, 1] to [-1, 1].
                                        Defaults to False, assuming inputs are already normalized.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.cp_angle = cp_angle
        self.normalize = normalize

        # Initialize W_even
        if W_even is None:
            rng_even = np.random.RandomState(42)
            Q_even, _ = np.linalg.qr(rng_even.randn(8, 8))
            self.W_even = Q_even
        else:
            W_even = np.array(W_even, dtype=float)
            if W_even.shape != (8, 8):
                raise ValueError(f"W_even must be of shape (8,8), got {W_even.shape}.")
            self.W_even = W_even

        # Initialize W_odd
        if W_odd is None:
            rng_odd = np.random.RandomState(43)
            Q_odd, _ = np.linalg.qr(rng_odd.randn(8, 8))
            self.W_odd = Q_odd
        else:
            W_odd = np.array(W_odd, dtype=float)
            if W_odd.shape != (8, 8):
                raise ValueError(f"W_odd must be of shape (8,8), got {W_odd.shape}.")
            self.W_odd = W_odd

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Even-Odd Layer-Specific Dense Projection with Alternating Rotational Sequences.

        The 80-dimensional input vector is split into 10 segments of 8 features each. For each layer l and each qubit j, a cyclic
        permutation assigns the feature segment from index ((j + l) mod 10). Depending on whether l is even or odd, the
        corresponding projection matrix (W_even or W_odd) is applied to transform the segment. The resulting 8-dimensional
        vector is then scaled by π and encoded into rotation angles using a fixed rotation sequence:
          - Even layers: RZ, RX, RZ, RY, RZ, RX, RY, RZ
          - Odd layers:  RX, RZ, RX, RY, RZ, RY, RZ, RX
        After processing all qubits, an all-to-all controlled-phase entanglement layer is applied via ControlledPhaseShift gates
        with phase cp_angle between every pair of qubits.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must have {expected_features} features, but got {x.shape[0]}.")

        # Optionally normalize the input from [0, 1] to [-1, 1]
        if self.normalize:
            x_proc = 2 * x - 1
        else:
            x_proc = x

        # Define rotation sequences for even and odd layers
        even_sequence = ["RZ", "RX", "RZ", "RY", "RZ", "RX", "RY", "RZ"]
        odd_sequence = ["RX", "RZ", "RX", "RY", "RZ", "RY", "RZ", "RX"]

        # Loop over each encoding layer
        for l in range(self.reps):
            if l % 2 == 0:
                current_projection = self.W_even
                rotation_sequence = even_sequence
            else:
                current_projection = self.W_odd
                rotation_sequence = odd_sequence
            
            # For each qubit, apply the projection and rotations
            for j in range(self.n_qubits):
                # Determine feature segment via cyclic permutation: segment index = (j + l) mod n_qubits
                segment_index = (j + l) % self.n_qubits
                start_idx = segment_index * 8
                end_idx = start_idx + 8
                segment = x_proc[start_idx:end_idx]
                
                # Apply the dense projection: transform the 8-dimensional segment
                z = np.dot(current_projection, segment)
                
                # Apply the rotation gates on qubit j
                for m in range(8):
                    angle = np.pi * z[m]
                    rot_gate = rotation_sequence[m]
                    if rot_gate == "RZ":
                        qml.RZ(phi=angle, wires=j)
                    elif rot_gate == "RX":
                        qml.RX(phi=angle, wires=j)
                    elif rot_gate == "RY":
                        qml.RY(phi=angle, wires=j)
                    else:
                        raise ValueError(f"Unsupported rotation gate: {rot_gate}")
            
            # Apply all-to-all controlled-phase entanglement
            for i in range(self.n_qubits):
                for k in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_angle, wires=[i, k])
