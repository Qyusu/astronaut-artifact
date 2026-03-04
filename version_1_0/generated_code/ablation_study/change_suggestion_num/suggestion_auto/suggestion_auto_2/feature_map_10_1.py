import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StackedButterflyAlternatingLocalEntanglersQubitScaledRotationsFeatureMap(BaseFeatureMap):
    """
    Stacked Butterfly with Alternating Local Entanglers and Qubit-Scaled Rotations Feature Map.
    
    This feature map processes an 80-dimensional input (assumed preordered via an offline correlation analysis) 
    and encodes it into a quantum state on n_qubits qubits. For a 10-qubit device, the 80 features are 
    distributed in a round-robin fashion so that qubit q receives the features: 
         x_{σ(q)}, x_{σ(q+10)}, x_{σ(q+20)}, …, x_{σ(q+70)}.
    
    For each qubit q, a total of 8 rotations are applied. The rotation angle for each feature is calculated 
    as β * s_q * x, where β is a fixed scaling constant (default π) and s_q is a qubit‐specific scaling 
    factor derived from the variance of the features allocated to that qubit. The rotation axis follows a 
    cyclic pattern (Rx, Ry, Rz) with an offset given by (j + q) mod 3, where j indicates the j-th rotation 
    (with j starting at 0). In particular:
        • if ((j + q) mod 3) == 1: use RX
        • if ((j + q) mod 3) == 2: use RY
        • if ((j + q) mod 3) == 0: use RZ
    
    After data encoding, two alternating layers of local entanglers are applied to reinforce local correlations:
      1. A ring of CNOT gates
      2. A ring of CZ gates
    
    Global entanglement is achieved by stacking two butterfly-pattern layers that provide a hierarchical 
    mixing of long-range correlations. These butterfly layers are generated via a simple round-robin 
    pairing algorithm for even numbers of qubits.
    
    Note:
      - The input feature vector x is assumed to be normalized to [0, 1].
      - For proper operation with 80 features, it is assumed that 8 * n_qubits = 80 (i.e. n_qubits = 10).
    """
    
    def __init__(self, n_qubits: int, beta: float = np.pi) -> None:
        """Initialize the feature map.
        
        Args:
            n_qubits (int): Number of qubits. Typically, for an 80-dimensional input, n_qubits should be 10.
            beta (float): Fixed scaling factor for rotation angles; default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.beta: float = beta
        
        # Total number of features must equal 8 rotations per qubit
        self.total_features: int = 8 * self.n_qubits
        self.rotations_per_qubit: int = 8

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Stacked Butterfly with Alternating Local Entanglers and Qubit-Scaled Rotations feature map.
        
        The circuit proceeds in the following stages:
          1. Data Encoding:
             - The 80 features are assumed to be preordered via offline correlation analysis.
             - Features are assigned in a round-robin fashion: for qubit q, the allocated features are
               x[q], x[q+ n_qubits], x[q+ 2*n_qubits], ..., x[q+7*n_qubits].
             - For each qubit, compute a scaling factor s_q as the variance of its allocated features.
             - For each allocated feature (indexed by j from 0 to 7), apply a rotation gate R with an angle
               computed as beta * s_q * x, where the rotation axis is determined by (j + q) mod 3 as:
                   if (j+q) mod 3 == 1: RX
                   if (j+q) mod 3 == 2: RY
                   if (j+q) mod 3 == 0: RZ
          
          2. Local Entanglement:
             - Apply a ring of CNOT gates connecting adjacent qubits (with the last qubit connected to the first).
             - Follow this with a ring of CZ gates connecting adjacent qubits in a similar fashion.
          
          3. Global Entanglement (Stacked Butterfly Layers):
             - Two butterfly-pattern layers are applied. These layers are generated using a round-robin
               pairing algorithm for even numbers of qubits. In each round, disjoint pairs of qubits are
               entangled via the CZ gate, thereby mixing long-range correlations.
        
        Args:
            x (np.ndarray): Input feature vector of shape (total_features,). Expected to be normalized to [0, 1].
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input feature vector must have {self.total_features} features, but got {x.shape[0]}")
        
        # Ensure feature values are within [0, 1]
        x = np.clip(x, 0.0, 1.0)
        
        # ---- Data Encoding ----
        for qubit in range(self.n_qubits):
            # Gather the 8 features allocated to this qubit in a round-robin fashion
            feature_indices = [qubit + self.n_qubits * k for k in range(self.rotations_per_qubit)]
            features_for_qubit = np.array([x[idx] for idx in feature_indices])
            
            # Compute the qubit-specific scaling factor s_q as the variance of the allocated features
            s_q = np.var(features_for_qubit)
            
            # Apply 8 rotation gates for the allocated features
            for j in range(self.rotations_per_qubit):
                idx = qubit + self.n_qubits * j
                angle = self.beta * s_q * x[idx]
                mod_val = (qubit + j) % 3  # Determine rotation axis using (j+q) mod 3
                if mod_val == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif mod_val == 2:
                    qml.RY(phi=angle, wires=[qubit])
                else:  # mod_val == 0
                    qml.RZ(phi=angle, wires=[qubit])
        
        # ---- Local Entanglement: Alternating Layers ----
        # First local layer: Ring of CNOT gates
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Second local layer: Ring of CZ gates
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])
        
        # ---- Global Entanglement: Stacked Butterfly Layers ----
        # We generate two rounds of disjoint qubit pairings using a round-robin algorithm.
        if self.n_qubits % 2 != 0:
            raise ValueError("Global entanglement via butterfly layers requires an even number of qubits.")
        
        # Initialize team ordering for round-robin pairing
        teams = list(range(self.n_qubits))

        # Butterfly Layer 1 (Round 0)
        pairs_round0 = []
        for i in range(self.n_qubits // 2):
            pairs_round0.append((teams[i], teams[-1 - i]))
        for pair in pairs_round0:
            qml.CZ(wires=[pair[0], pair[1]])
        
        # Rotate teams for next round: keep the first element fixed and rotate the rest
        teams = [teams[0]] + [teams[-1]] + teams[1:-1]

        # Butterfly Layer 2 (Round 1)
        pairs_round1 = []
        for i in range(self.n_qubits // 2):
            pairs_round1.append((teams[i], teams[-1 - i]))
        for pair in pairs_round1:
            qml.CZ(wires=[pair[0], pair[1]])
