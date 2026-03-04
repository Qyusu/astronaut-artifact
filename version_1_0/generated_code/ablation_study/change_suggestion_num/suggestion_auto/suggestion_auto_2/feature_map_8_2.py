import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridContiguousInterleavedFeatureMap(BaseFeatureMap):
    """Hybrid Contiguous-Interleaved Feature Map with Intermediate Local Mixer and Global Entanglement.
    
    This feature map encodes 80 input features into a quantum state on n_qubits qubits (assumed to be 10 for an 80-feature
    input). The encoding is done in two parts:
      1. The first 40 features are assigned contiguously, so that each qubit q receives 4 sequential features (i.e. 
         features 4*q to 4*q+3).
      2. The remaining 40 features are allocated via a round-robin interleaving method, where for qubit q, the features
         are chosen as: x[40 + q + 10*j] for j = 0,1,2,3.
    
    Each feature is embedded using a rotation gate with angle π·x, and the rotation axis is chosen cyclically
    using the rule:
        axis(m) = { R_x if (m mod 3 == 1), R_y if (m mod 3 == 2), R_z if (m mod 3 == 0) },
    where m = 1,...,8 for each qubit (first 4 rotations for contiguous encoding and the next 4 for interleaved encoding).
    
    After the data encoding, the circuit applies three layers of entanglement:
      1. A ring-based local entanglement layer implemented with a series of CNOT gates connecting adjacent qubits
         (with wrap-around from the last qubit back to the first).
      2. An intermediate mixing layer that applies additional fixed entanglement operations between next-nearest
         neighbors. In this implementation, qubits with even indices are entangled via CZ gates with the qubit two
         ahead, and qubits with odd indices via CNOT gates.
      3. A global entanglement layer achieved by applying CZ gates on every pair of qubits (complete graph).
    
    The overall state preparation is given by:
      |Φ(x)⟩ = U_global^(CZ) · U_local^(IM) · U_local^(ring) · [⊗_(q=0)^(n_qubits-1)
                { (∏_(j=1)^(4) R_axis(j)(π x_{4*q+j-3}) ) · (∏_(j=1)^(4) R_axis(j+4)(π x_{40+q+10*(j-1)}) ) } ] |0⟩^(⊗n_qubits).
    
    Note:
      - It is assumed that the input feature vector x (of length 80) has been pre-normalized for robust rotation encoding.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Hybrid Contiguous-Interleaved Feature Map.
        
        Args:
            n_qubits (int): Number of qubits. For 80 input features, n_qubits should be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = 80
        self.contiguous_features: int = 40  # First half
        self.interleaved_features: int = 40  # Second half
        self.contiguous_per_qubit: int = 4
        self.interleaved_per_qubit: int = 4

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Contiguous-Interleaved Feature Map.
        
        The encoding and entanglement operations are as follows:
          1. (Normalization) A normalization step ensures x values lie within [0, 1].
          2. (Encoding) For each qubit q, the first 4 features are taken contiguously from x[0:40],
             and the next 4 features are taken in a round-robin fashion from x[40:80].
             Each feature is encoded using a rotation gate with angle π·x and an axis selected cyclically:
                 - RX if (m mod 3 == 1)
                 - RY if (m mod 3 == 2)
                 - RZ if (m mod 3 == 0)
             where m = 1,...,8 across the two sets per qubit.
          3. (Ring Local Entanglement) A ring of CNOT gates is applied connecting adjacent qubits, with the last qubit
             linked back to the first.
          4. (Intermediate Mixing Layer) Additional entanglement is applied between next-nearest neighbors:
             for qubit i, a gate is applied between i and (i+2) mod n_qubits (using CZ for even i and CNOT for odd i).
          5. (Global Entanglement) Finally, CZ gates are applied between every pair of qubits to fully entangle the system.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,). Expected to be normalized for optimal encoding.
        """
        # Verify input dimensionality
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input feature vector must have {self.total_features} features, but got {x.shape[0]}")

        # Normalization Step: Ensure features are within [0, 1]
        x = np.clip(x, 0.0, 1.0)

        def apply_rotation(angle: float, rot_index: int, wire: int) -> None:
            """Apply a rotation gate on the specified wire using a cyclic axis selection.
            
            Args:
                angle (float): Rotation angle in radians (typically π·x_value).
                rot_index (int): Determines which rotation gate to use based on (rot_index mod 3):
                                 1 -> RX, 2 -> RY, 0 -> RZ.
                wire (int): Qubit on which the rotation is applied.
            """
            if rot_index % 3 == 1:
                qml.RX(phi=angle, wires=[wire])
            elif rot_index % 3 == 2:
                qml.RY(phi=angle, wires=[wire])
            else:
                qml.RZ(phi=angle, wires=[wire])

        # Step 1: Data Encoding per Qubit
        for qubit in range(self.n_qubits):
            # Contiguous encoding: each qubit gets 4 sequential features from the first 40 features
            for j in range(self.contiguous_per_qubit):
                feature_index = 4 * qubit + j  # indices 0 to 39
                angle = np.pi * x[feature_index]
                # Rotation index m = j+1 (ranging from 1 to 4 for contiguous block)
                apply_rotation(angle, rot_index=j + 1, wire=qubit)
            
            # Interleaved encoding: each qubit gets 4 features from the remaining 40 in round-robin fashion
            for j in range(self.interleaved_per_qubit):
                # For qubit q, features are selected from indices: 40 + (q + 10*j)
                feature_index = 40 + qubit + 10 * j  
                angle = np.pi * x[feature_index]
                # Rotation index m = j+5 (ranging from 5 to 8 for the interleaved block)
                apply_rotation(angle, rot_index=j + 5, wire=qubit)

        # Step 2: Ring Local Entanglement via CNOT gates
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # Step 3: Intermediate Mixing Layer
        # Apply entanglement between next-nearest neighbors, alternating gate types based on qubit index
        for i in range(self.n_qubits):
            target = (i + 2) % self.n_qubits
            if i % 2 == 0:
                qml.CZ(wires=[i, target])
            else:
                qml.CNOT(wires=[i, target])

        # Step 4: Global Entanglement using a complete graph of CZ gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
