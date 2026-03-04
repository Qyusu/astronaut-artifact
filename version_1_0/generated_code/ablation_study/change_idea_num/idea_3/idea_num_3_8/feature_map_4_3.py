import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridTwoTripleAxisRotationWithStaticPairingFeatureMap(BaseFeatureMap):
    """Hybrid Two/Triple-Axis Rotation with Static Pairing feature map.
    
    This feature map encodes an 80-dimensional normalized input vector by partitioning it into 40 static pairs.
    In odd layers, for each pair (x₍₂ᵢ₋₁₎, x₍₂ᵢ₎) the encoding consists of: a controlled-Rz rotation with an angle of
    2π · x₍₂ᵢ₋₁₎ followed by an Ry rotation with an angle of 2π · x₍₂ᵢ₎.
    In even layers, the same controlled-Rz and Ry rotations are applied, and in addition an Rx rotation
    is applied with an angle determined by 2π multiplied by a shifted feature. The shift is defined such that
    for the i-th pair the Rx rotation uses the feature at index ((2i-1+2) mod 80) in one-indexed notation, i.e.,
    using 0-indexing: x[((2*i + 1) mod 80)].
    After encoding all 40 pairs in a layer, a uniform nearest-neighbor entanglement layer is applied using CZ gates
    with periodic boundary conditions. This alternating two-/triple-axis design enriches the quantum state
    representation while ensuring that the transformation remains linear and non-trainable.
    
    Hyperparameters:
        n_qubits (int): Number of qubits available in the simulator. Default is 10.
        reps (int): Number of re-uploading layers (encoding layers). Default is 2.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2) -> None:
        """Initialize the Hybrid Two/Triple-Axis Rotation with Static Pairing feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits available in the simulator. Default is 10.
            reps (int, optional): Number of re-uploading layers (encoding layers). Default is 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Two/Triple-Axis Rotation with Static Pairing feature map.
        
        The input 80-dimensional vector is divided into 40 static pairs:
            Pair i (with i in 1-indexed notation): (x[2*i-1], x[2*i])
        For each re-uploading layer l (l = 1,...,L):
          - If l is odd:
                Apply a controlled-Rz rotation with angle = 2π * x[2*i-1] followed by an Ry rotation with angle = 2π * x[2*i].
          - If l is even:
                Apply the same controlled-Rz and Ry rotations, then apply an additional Rx rotation with angle =
                2π multiplied by x[((2*i-1+2) mod 80) + 1] in one-indexed notation. Converting to 0-indexed notation,
                the Rx rotation uses x[((2*i + 1) mod 80)].
        Each pair is mapped onto available qubits in a cyclic manner, where for pair index i (1-indexed):
            target_wire = (i-1) mod n_qubits
            control_wire = i mod n_qubits
        After processing all pairs in the layer, a uniform nearest-neighbor entanglement layer is applied using CZ
        gates connecting qubit j and qubit (j+1) mod n_qubits.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element normalized to [0.0, 1.0].
        """
        # Check that the input vector has the correct dimension
        if x.shape[0] != 80:
            raise ValueError("Input vector must have 80 features.")

        # Loop over the re-uploading layers
        for rep in range(self.reps):
            layer = rep + 1  # layer numbering starting at 1

            # Process each of the 40 pairs (using 1-indexing for clarity)
            for i in range(1, 41):
                # Map pair i onto a pair of qubits cyclically
                target_wire: int = (i - 1) % self.n_qubits
                control_wire: int = i % self.n_qubits

                # Convert one-index notation to zero-index: 
                # For the pair (x_{2i-1}, x_{2i}):
                angle_crz: float = 2 * np.pi * float(x[2 * i - 2])  # x[2i-1] in one-index becomes x[2*i-2]
                angle_ry: float = 2 * np.pi * float(x[2 * i - 1])     # x[2i] in one-index becomes x[2*i-1]

                # Apply the controlled-Rz rotation with control_wire controlling target_wire
                qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])

                # Apply the Ry rotation on the target qubit
                qml.RY(phi=angle_ry, wires=[target_wire])

                # In even layers, apply an additional Rx rotation
                if layer % 2 == 0:
                    # Compute the index for the extra Rx rotation: ((2i-1+2) mod 80) in one-indexed notation
                    # Convert to zero-indexed: extra_index = (2*i + 1) mod 80
                    extra_index: int = (2 * i + 1) % 80
                    angle_rx: float = 2 * np.pi * float(x[extra_index])

                    qml.RX(phi=angle_rx, wires=[target_wire])

            # Apply uniform nearest-neighbor entanglement with periodic boundary conditions
            for j in range(self.n_qubits):
                next_qubit: int = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_qubit])
