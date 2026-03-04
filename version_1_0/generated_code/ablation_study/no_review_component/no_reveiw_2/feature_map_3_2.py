import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DynamicMultiHubModularBlockFeatureMap(BaseFeatureMap):
    """Dynamic Multi-Hub Modular Block with Mid-Layer Superposition feature map.
    
    This feature map encodes an 80-dimensional classical input by dividing it into 10 blocks (one per qubit for a 10-qubit simulator),
    with each block containing 8 features. For each qubit, the encoding is performed via a predetermined sequence of non-trainable
    rotations that alternate between Rz and Rx gates, where the rotation angle is given by π times the normalized feature value.
    
    After the encoding, a mid-layer Hadamard operation is applied to every qubit to create a balanced superposition. Then, a local
    entanglement layer is applied using a cyclic arrangement of CNOT gates connecting each qubit to its neighbor. Finally, a
    dynamic dual-hub entanglement layer is executed: two fixed hub qubits (selected cyclically) are each entangled with all other
    qubits via CZ gates to promote global feature mixing while keeping the circuit depth low.
    
    The overall circuit implements the operation:
    
        |Φ(x)> = U_dynStar · U_cyclic · U_H · (⊗_{i=1}^{10} [∏_{j=1}^{8} R_{axis(j)}(π · x_{8(i-1)+j})]) |0>^(⊗10)
    
    where:
      - U_H is the mid-layer Hadamard layer on all qubits,
      - U_cyclic is the local entanglement via cyclic CNOT gates,
      - U_dynStar is the dynamic dual-hub entanglement with two hub qubits entangling with all others via CZ gates.
    
    Note:
      - The input vector x is expected to be 80-dimensional (or more generally, have length divisible by n_qubits).
      - For a 10-qubit system, each block has 8 features.
    
    Hyperparameters:
      n_qubits (int): Number of qubits in the circuit.
      hub1 (int): First hub qubit for dynamic entanglement. Defaults to 0.
      hub2 (int): Second hub qubit for dynamic entanglement. Defaults to n_qubits // 2 if not provided.
    """

    def __init__(self, n_qubits: int, hub1: int = 0, hub2: int = None) -> None:
        """Initialize the Dynamic Multi-Hub Modular Block with Mid-Layer Superposition feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. The input length must be divisible by n_qubits.
            hub1 (int, optional): First hub qubit for global entanglement. Defaults to 0.
            hub2 (int, optional): Second hub qubit for global entanglement. If None, defaults to n_qubits // 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.hub1: int = hub1
        if hub2 is None:
            # For a cyclic selection, choose the qubit halfway around the ring
            self.hub2: int = n_qubits // 2
        else:
            self.hub2: int = hub2

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dynamic Multi-Hub Modular Block with Mid-Layer Superposition feature map.
        
        Steps:
          1. Encoding: Divide the input vector x into n_qubits blocks. For each qubit, apply 8 rotations alternating between Rz and Rx.
             The rotation angle for each gate is π multiplied by the corresponding feature value.
          2. Mid-Layer Superposition: Apply a Hadamard gate on each qubit to create a balanced superposition.
          3. Local Entanglement: Implement a cyclic arrangement of CNOT gates, connecting each qubit to its neighbor.
          4. Dynamic Dual-Hub Entanglement: Two hub qubits (hub1 and hub2) are selected. Each hub is then entangled with every other qubit
             (excluding itself) using CZ gates.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,). Its length must be divisible by n_qubits.
        """
        total_features: int = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input feature vector length {total_features} is not divisible by n_qubits {self.n_qubits}.")
        block_size: int = total_features // self.n_qubits
        
        # ----------- Encoding: Apply alternating Rz and Rx rotations for each qubit -----------
        for q in range(self.n_qubits):
            start_idx: int = q * block_size
            end_idx: int = start_idx + block_size
            block_features = x[start_idx:end_idx]
            for j, feature_val in enumerate(block_features):
                angle: float = np.pi * feature_val
                # Alternate gate: even index -> RZ, odd index -> RX
                if j % 2 == 0:
                    qml.RZ(phi=angle, wires=[q])
                else:
                    qml.RX(phi=angle, wires=[q])

        # ----------- Mid-Layer Superposition: Apply Hadamard gate on every qubit -----------
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # ----------- Local Entanglement: Apply cyclic CNOT gates -----------
        for q in range(self.n_qubits):
            target: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # ----------- Dynamic Dual-Hub Entanglement: Entangle hub qubits with all other qubits using CZ gates -----------
        # Entangle using hub1
        for i in range(self.n_qubits):
            if i != self.hub1:
                qml.CZ(wires=[self.hub1, i])
        # Entangle using hub2
        for i in range(self.n_qubits):
            if i != self.hub2:
                qml.CZ(wires=[self.hub2, i])

        # Optional: Post-entanglement symmetry verification could be added here as an error mitigation step (not implemented).
