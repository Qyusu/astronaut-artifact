import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DynamicPCAGroupedSequentialMap(BaseFeatureMap):
    """Dynamic PCA-Grouped Sequential Map feature map.
    
    This feature map encodes an 80-dimensional PCA-reduced input by partitioning it into three groups based on variance ranking:
      - Group A: Top 30 high-variance features
      - Group B: Next 30 medium-variance features
      - Group C: Remaining 20 low-variance features
    
    The encoding is performed in three sequential rounds:
      Round 1 (Group A): The 30 features are distributed evenly over the qubits (e.g. 3 features per qubit for 10 qubits).
          Each qubit is encoded via paired RZ and RX rotations with angles computed as 
              angle = (round1_scale * π) * (average of the assigned features), with round1_scale = 1.0 by default.
          A ring entanglement (using CNOT gates in a cyclic manner) is then applied.
      Round 2 (Group B): Similarly, the 30 features are partitioned (3 features per qubit).
          Rotations are applied with a scaling factor of round2_scale (default 1.5), and then a ladder entanglement
          pattern (pairwise CNOT gates) is used.
      Round 3 (Group C): The 20 features are partitioned (2 features per qubit for 10 qubits).
          Rotations are applied with a scaling factor of round3_scale (default 2.0).
          Finally, a ring entanglement is applied as a concluding entangling layer.
    
    This sequential design aims to separately encode dominant, medium, and subtle features while interleaving
    entanglement operations to mix and preserve inter-feature correlations. It assumes an 80-dimensional input
    and a circuit executed on a 10-qubit simulator (by default), though the design is conceptually independent
    of the number of qubits provided the partitioning is defined accordingly.
    
    Hyperparameters:
      n_qubits (int): Number of qubits (default: 10).
      round1_scale (float): Scaling factor for Group A rotations (default: 1.0).
      round2_scale (float): Scaling factor for Group B rotations (default: 1.5).
      round3_scale (float): Scaling factor for Group C rotations (default: 2.0).
    """

    def __init__(self, n_qubits: int = 10, round1_scale: float = 1.0, round2_scale: float = 1.5, round3_scale: float = 2.0) -> None:
        """Initialize the Dynamic PCA-Grouped Sequential Map feature map.
        
        Args:
            n_qubits (int): Number of qubits. Default is 10.
            round1_scale (float): Scaling factor for Group A rotations (default: 1.0).
            round2_scale (float): Scaling factor for Group B rotations (default: 1.5).
            round3_scale (float): Scaling factor for Group C rotations (default: 2.0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.round1_scale = round1_scale
        self.round2_scale = round2_scale
        self.round3_scale = round3_scale
        
        # Define expected group sizes based on PCA variance ranking
        self.groupA_size = 30  # high variance
        self.groupB_size = 30  # medium variance
        self.groupC_size = 20  # low variance

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dynamic PCA-Grouped Sequential Map feature map.
        
        The 80-dimensional input vector x is partitioned as follows:
          Group A: x[0:30]
          Group B: x[30:60]
          Group C: x[60:80]
        
        For each round, the features in the respective group are evenly divided among the available qubits.
        For each qubit, the average of its assigned features is computed and used to determine the rotation angle:
              angle = (scaling_factor * π) * (aggregated feature value).
        Rotations are applied in the order RZ followed by RX.
        Afterwards, an entanglement layer is applied:
          - After Round 1: ring entanglement (cyclic CNOT gates).
          - After Round 2: ladder entanglement (pairwise CNOT gates).
          - After Round 3: a final ring entanglement is applied.
        
        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        # Partition the input vector into three groups
        group_A = x[:self.groupA_size]   # top 30 features
        group_B = x[self.groupA_size:self.groupA_size + self.groupB_size]  # next 30 features
        group_C = x[self.groupA_size + self.groupB_size:]  # remaining 20 features
        
        # Determine number of features per qubit in each group
        features_per_qubit_A = self.groupA_size // self.n_qubits  # expected to be 3 for n_qubits=10
        features_per_qubit_B = self.groupB_size // self.n_qubits  # expected to be 3
        features_per_qubit_C = self.groupC_size // self.n_qubits  # expected to be 2
        
        # ----- Round 1: Encode Group A with scaling factor round1_scale (default 1.0) -----
        for q in range(self.n_qubits):
            start = q * features_per_qubit_A
            end = (q + 1) * features_per_qubit_A
            # Aggregate features (e.g., average) for qubit q from Group A
            agg_value = np.mean(group_A[start:end])
            angle = self.round1_scale * np.pi * agg_value
            qml.RZ(phi=angle, wires=q)
            qml.RX(phi=angle, wires=q)
        
        # Entanglement after Round 1: Ring topology using CNOT gates
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # ----- Round 2: Encode Group B with scaling factor round2_scale (default 1.5) -----
        for q in range(self.n_qubits):
            start = q * features_per_qubit_B
            end = (q + 1) * features_per_qubit_B
            agg_value = np.mean(group_B[start:end])
            angle = self.round2_scale * np.pi * agg_value
            qml.RZ(phi=angle, wires=q)
            qml.RX(phi=angle, wires=q)
        
        # Entanglement after Round 2: Ladder topology (pairwise CNOT gates)
        for q in range(0, self.n_qubits, 2):
            if q + 1 < self.n_qubits:
                qml.CNOT(wires=[q, q + 1])
        
        # ----- Round 3: Encode Group C with scaling factor round3_scale (default 2.0) -----
        for q in range(self.n_qubits):
            start = q * features_per_qubit_C
            end = (q + 1) * features_per_qubit_C
            agg_value = np.mean(group_C[start:end])
            angle = self.round3_scale * np.pi * agg_value
            qml.RZ(phi=angle, wires=q)
            qml.RX(phi=angle, wires=q)
        
        # Final entanglement: Ring topology using CNOT gates
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
