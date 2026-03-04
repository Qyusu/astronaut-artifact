import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PermutationEnhancedHybridEntanglementTwoLayerFeatureMap(BaseFeatureMap):
    """Permutation-Enhanced Hybrid Entanglement Two-Layer Feature Map with 1.2π Scaling and Uniform Rotation Order.
    
    This feature map applies an offline computed fixed permutation to an 80-dimensional input (obtained via PCA),
    which rearranges features such that highly correlated and high-variance features are distributed evenly across
    the qubits. The permuted data is split into two groups (40 features each).
    
    In Layer 1 each qubit q is assigned features indexed by P(q + 1 + r·Q) (with r ranging over the number
    of rotations, where n = 40/Q) and applies rotation gates in the fixed order [Rz, Rx, Ry] with rotation angles
    1.2π · x. An intermediate hybrid entanglement is then implemented: first by a distributed-star entanglement
    connecting all hub qubits (even-indexed) via CNOTs to every non-hub qubit, and then by a ring entanglement that
    couples neighboring qubits. Layer 2 encodes the remaining 40 features using an offset modulo mapping (offset O = Q/2),
    with the same rotation order and scaling. Finally, a ring entanglement is applied to consolidate the state.
    
    Overall, the unitary implemented is given by:
        U(x) = U_ent^(ring,final) ( ⨂_q U_q^(2)(x) ) [ U_ring ∘ U_dstar ] ( ⨂_q U_q^(1)(x) )
    where the quantum kernel is defined as K(x,x') = |⟨0| U†(x) U(x') |0⟩|².
    
    Note: This feature map assumes the total number of input features is 80 and that each layer uses 40 features.
          Furthermore, the number of qubits should evenly divide 40 and be even to support the distributed-star entanglement.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, scaling: float = 1.2 * np.pi) -> None:
        """Initialize the feature map.
        
        Args:
            n_qubits (int): Number of qubits for the circuit.
            total_features (int, optional): Total number of features (default 80).
            scaling (float, optional): Scaling factor for rotation angles (default 1.2π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features
        self.scaling: float = scaling

        # Each layer uses 40 features. Ensure 40 is divisible by the number of qubits.
        if 40 % self.n_qubits != 0:
            raise ValueError("40 features per layer must be evenly divisible by the number of qubits.")

        # Ensure even number of qubits for distributed-star entanglement (hub set: even indices)
        if self.n_qubits % 2 != 0:
            raise ValueError("Number of qubits must be even for the distributed-star entanglement stage.")

        # Number of rotations per qubit per layer
        self.n_rotations: int = 40 // self.n_qubits

        # Offset for second layer modulo mapping (O = Q/2)
        self.offset: int = self.n_qubits // 2

        # Define a fixed permutation for the 80 features based on offline classical analysis.
        # Here, for demonstration we use an interleaving of even and odd indices.
        self.permutation: np.ndarray = np.concatenate((np.arange(0, total_features, 2),
                                                         np.arange(1, total_features, 2)))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.
        
        The circuit is constructed in the following steps:
            1. Layer 1:
               - For each qubit q, apply a sequence of rotations (Rz, Rx, Ry) with angles 1.2π · x, using features
                 from the first 40 elements of the permuted input.
            2. Intermediate Hybrid Entanglement:
               a) Distributed-Star Entanglement:
                  - Define hub set H = { q : q mod 2 = 0 }.
                  - For each non-hub qubit, apply CNOTs from every hub qubit to it and a reciprocal CNOT.
               b) Ring Entanglement:
                  - Connect each qubit to its neighbor using CNOT operations (forming a ring).
            3. Layer 2:
               - For each qubit, apply rotations (Rz, Rx, Ry in the same order) using features from the second set of 40
                 (with an offset modulo mapping using O = Q/2).
            4. Final Ring Entanglement:
               - Again, connect each qubit to its neighbor to consolidate the quantum state.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Validate input dimensions
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input feature vector must have {self.total_features} features.")

        # Apply the fixed permutation to spread out key features
        x_permuted = x[self.permutation]

        # ------------------------- Layer 1 Encoding -------------------------
        # Each qubit gets self.n_rotations rotations using features from the first 40 elements
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                # Compute index for Layer 1 (0-indexed) from first 40 features
                feature_index = qubit + r * self.n_qubits
                angle = self.scaling * x_permuted[feature_index]
                
                # Apply rotation in uniform order: Rz, Rx, Ry
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # --------------- Intermediate Hybrid Entanglement Stage ---------------
        # a) Distributed-Star Entanglement: hub set H contains qubits with even indices
        hubs = {q for q in range(self.n_qubits) if q % 2 == 0}
        for qubit in range(self.n_qubits):
            if qubit not in hubs:
                for hub in hubs:
                    # Connect hub to non-hub
                    qml.CNOT(wires=[hub, qubit])
                    # Also connect non-hub to hub to reinforce mixing
                    qml.CNOT(wires=[qubit, hub])

        # b) Ring Entanglement: Connect each qubit to its neighbor in a ring
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # ------------------------- Layer 2 Encoding -------------------------
        # Use the remaining 40 features with an offset modulo mapping
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                # Compute index for Layer 2 (0-indexed) from features 41 to 80
                feature_index = ((qubit + self.offset) % self.n_qubits) + 40 + r * self.n_qubits
                angle = self.scaling * x_permuted[feature_index]

                # Apply rotations in the uniform order: Rz, Rx, Ry
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # ------------------------- Final Ring Entanglement -------------------------
        # Form a final ring to consolidate the quantum state coherence
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
