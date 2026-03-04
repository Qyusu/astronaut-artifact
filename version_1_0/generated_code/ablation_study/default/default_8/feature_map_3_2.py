import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StandardModularBlockFeatureMap(BaseFeatureMap):
    """Standard Modular Block Feature Map.
    
    This feature map distributes an 80-dimensional input vector among 10 qubits using a simple modulo rule,
    so that each qubit processes 8 features in order. For each qubit q (q = 0,...,9), let I_q be the set of features
    assigned by: i such that i mod 10 = q, ordered as i_{q,1},...,i_{q,8}.
    
    Each qubit applies 8 rotation gates with angles θ = π * x_i (where x_i is the normalized feature value),
    and the rotation axis is chosen cyclically according to the rule:
        v(k) = RZ if (k-1) mod 3 == 0
               RX if (k-1) mod 3 == 1
               RY if (k-1) mod 3 == 2
    for k = 1,...,8.
    
    To balance local encoding and entanglement, the rotations are divided in two sequential groups:
      1. First, each qubit applies the first four rotations (k = 1,...,4).
      2. Then, a global entanglement layer is applied as a ring of CNOT gates connecting qubits cyclically.
      3. Next, the remaining four rotations (k = 5,...,8) are applied on each qubit.
      4. Finally, a second global entanglement layer (again, a ring of CNOT gates) reinforces the correlations.
    
    Overall, the unitary implemented is:
      U(x) = U_ent_final  [ ⨂_{q=0}^{9} ( ∏_{k=5}^{8} R_{v(k)}(π * x_{i_{q,k}}) ) ] U_ent  [ ⨂_{q=0}^{9} ( ∏_{k=1}^{4} R_{v(k)}(π * x_{i_{q,k}}) ) ],
    where U_ent represents the ring of CNOT gates defined by:
      U_ent = ∏_{q=0}^{9} CNOT(q, (q+1) mod 10).
    
    Kernel: K(x,x') = |⟨0| U†(x) U(x') |0⟩|².
    
    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
        theta_scale (float): Scaling factor for the rotation angles. Default is π.
    """

    def __init__(self, n_qubits: int = 10, theta_scale: float = np.pi) -> None:
        """Initialize the Standard Modular Block Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            theta_scale (float, optional): Scaling factor for computing rotation angles (θ = theta_scale * x_i).
                                           Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.theta_scale: float = theta_scale

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Standard Modular Block Feature Map.
        
        The input vector x is expected to have 80 features. Each qubit q (0 ≤ q ≤ 9) is assigned 8 features
        at indices given by: i_{q,k} = q + (k-1)*n_qubits for k = 1,...,8. For each qubit, the first four rotations
        (k = 1,...,4) are applied, then a global entanglement layer is applied, followed by the remaining four rotations
        (k = 5,...,8) and a final entanglement layer.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * 8
        if x.shape[0] != total_features:
            raise ValueError(f"Input data must have {total_features} features, but got {x.shape[0]}")

        # First group: Apply the first four rotations on each qubit
        for q in range(self.n_qubits):
            # For local rotation index k = 1, 2, 3, 4
            for k in range(1, 5):
                # Determine the corresponding global feature index for qubit q
                feature_index = q + self.n_qubits * (k - 1)
                angle = self.theta_scale * x[feature_index]

                # Select rotation axis based on (k-1) mod 3
                mod_val = (k - 1) % 3
                if mod_val == 0:
                    qml.RZ(phi=angle, wires=[q])
                elif mod_val == 1:
                    qml.RX(phi=angle, wires=[q])
                else:  # mod_val == 2
                    qml.RY(phi=angle, wires=[q])

        # First global entanglement layer: ring of CNOT gates
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Second group: Apply the remaining four rotations on each qubit (k = 5 to 8)
        for q in range(self.n_qubits):
            for k in range(5, 9):
                feature_index = q + self.n_qubits * (k - 1)
                angle = self.theta_scale * x[feature_index]

                mod_val = (k - 1) % 3
                if mod_val == 0:
                    qml.RZ(phi=angle, wires=[q])
                elif mod_val == 1:
                    qml.RX(phi=angle, wires=[q])
                else:  # mod_val == 2
                    qml.RY(phi=angle, wires=[q])

        # Final global entanglement layer: ring of CNOT gates
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
