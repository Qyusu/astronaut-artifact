import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BalancedOverlapDistributedProjectionFeatureMap(BaseFeatureMap):
    """Balanced Overlap Distributed Projection Feature Map.
    
    This feature map projects an 80-dimensional input into 10 distinct linear projections via fixed binary
    weight vectors with a constant Hamming weight. Each qubit is associated with one weight vector w_j ∈ {0,1}^80
    (with sum(w_j) = H for all j). The projection is computed as (w_j · x)/H and is scaled by 2π.
    Each qubit then undergoes an R_z gate followed by an R_y gate parameterized by the computed angle.
    
    After applying the single-qubit rotations, a fully connected entanglement layer is applied using CZ gates.
    The CZ gates are scheduled in optimized rounds (using a round-robin scheduling algorithm) to reduce circuit depth.
    
    Overall, the circuit implements:
    \Phi(x) = U_{ent}(CZ) \cdot \bigotimes_{j=1}^{n_qubits} \Big[ R_z(2\pi\frac{w_j \cdot x}{H}) R_y(2\pi\frac{w_j \cdot x}{H}) \Big] |0\rangle.
    
    Note:
      - The input x is expected to be an 80-dimensional numpy array with values normalized in [0.0, 1.0].
      - By default, n_qubits=10 and input_dim=80. The default hamming_weight H is set to input_dim//n_qubits
        (i.e. 8 when using 10 qubits with an 80-dimensional input) if not provided.
    """

    def __init__(self, n_qubits: int = 10, input_dim: int = 80, hamming_weight: int = None) -> None:
        """Initialize the Balanced Overlap Distributed Projection Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            input_dim (int, optional): Dimensionality of the input data. Default is 80.
            hamming_weight (int, optional): The constant Hamming weight for each binary weight vector.
                                              If None, it is set to input_dim // n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.input_dim: int = input_dim

        if hamming_weight is None:
            # Set default H to input_dim divided by n_qubits (ideally, this divides evenly)
            self.hamming_weight: int = input_dim // n_qubits
        else:
            self.hamming_weight: int = hamming_weight

        # Generate fixed binary weight vectors for each qubit
        # Each weight vector is of dimension 'input_dim' with exactly 'hamming_weight' ones
        self.weight_vectors = np.zeros((self.n_qubits, self.input_dim), dtype=int)

        # If the weight vectors can be chosen as disjoint partitions, do so to ensure zero overlap
        if self.n_qubits * self.hamming_weight == self.input_dim:
            for j in range(self.n_qubits):
                start = j * self.hamming_weight
                end = (j + 1) * self.hamming_weight
                self.weight_vectors[j, start:end] = 1
        else:
            # Otherwise, generate the weight vectors randomly with a fixed seed for reproducibility
            rng = np.random.default_rng(seed=42)
            for j in range(self.n_qubits):
                indices = rng.choice(self.input_dim, size=self.hamming_weight, replace=False)
                self.weight_vectors[j, indices] = 1

    def _apply_fully_connected_cz(self) -> None:
        """Apply a fully connected entanglement layer using CZ gates with an optimized round-robin scheduling.
        
        For an even number of qubits, a round-robin scheduling allows the complete graph of CZ gates to be implemented
        in (n_qubits - 1) rounds, with each round applying disjoint CZ gates in parallel.
        """
        nodes = list(range(self.n_qubits))
        rounds = self.n_qubits - 1  # works for even n_qubits; for odd one, a dummy node would be needed

        for _ in range(rounds):
            # Pair nodes in a round-robin fashion
            for i in range(self.n_qubits // 2):
                wire_a = nodes[i]
                wire_b = nodes[-(i + 1)]
                qml.CZ(wires=[wire_a, wire_b])
            # Rotate the nodes while keeping the first node fixed
            nodes = [nodes[0]] + [nodes[-1]] + nodes[1:-1]

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Balanced Overlap Distributed Projection Feature Map.
        
        Each qubit j encodes the input data by computing a linear projection with its fixed binary weight vector:
            proj_j = (w_j · x) / H
        This projection is then scaled by 2π and used to parameterize an R_z gate followed by an R_y gate on qubit j.
        After applying all single-qubit rotations, a fully connected entanglement layer using CZ gates is applied.
        
        Args:
            x (np.ndarray): Input data, an array of shape (input_dim,). Expected to be a normalized 80-dimensional vector.
        """
        # For each qubit, compute the projection and apply the corresponding rotations
        for j in range(self.n_qubits):
            # Compute dot product between weight vector and input; then normalize by the Hamming weight
            projection = np.dot(self.weight_vectors[j], x) / self.hamming_weight
            # Determine the rotation angle (scale the projection by 2π)
            angle: float = 2 * np.pi * projection

            # Apply R_z gate followed by R_y gate on qubit j using the computed angle
            qml.RZ(phi=angle, wires=[j])
            qml.RY(phi=angle, wires=[j])

        # Apply the fully connected entanglement layer using CZ gates
        self._apply_fully_connected_cz()
