import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlendedOrthogonalTransformationWithIntermittentGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Blended Orthogonal Transformation with Intermittent Global Entanglement feature map.
    
    This feature map first preprocesses the 80-dimensional input vector by applying a blended transformation
    T_blend = βT + (1-β)I, where T is a fixed orthogonal transformation (e.g., derived by PCA) and I is the
    identity. This transformation clusters correlated features while retaining the uniqueness of each feature.
    The transformed vector x' = T_blend · x is then partitioned into B disjoint blocks (default B = 4, so S = 20
    features per block). For each block b, adaptive cyclic shift parameters (δ_b) and scaling factors (λ_b) are
    provided (computed offline via statistical analysis). In each layer l (l = 1, …, L), within block b, the
    features are paired in a cyclically shifted order. In 0-indexed notation, for the i-th pair (i = 1,…, P where
    P = S/2) in block b:

        first_index  = ((2*i - 1 + δ_b*(l-1)) mod S)
        second_index = ((2*i     + δ_b*(l-1)) mod S)

    The corresponding rotation angles are computed as 2π · λ_b times the feature values. Each pair is encoded
    by applying a controlled-Rz rotation (with the first angle) followed by an Ry rotation (with the second angle).
    Qubits are allocated to each block using a cyclic assignment: block b is assigned qubits for which q mod B == b.
    After block-wise encoding, a local nearest-neighbor entanglement layer is applied within each block.
    Additionally, every third layer (i.e., when l mod 3 == 0) a global entanglement layer is introduced to connect
    qubits across blocks, thereby capturing inter-block correlations.
    
    Hyperparameters:
        n_qubits     (int): Number of qubits in the simulator. Default is 10.
        reps         (int): Number of encoding layers L. Default is 3.
        B            (int): Number of disjoint blocks for partitioning the input vector. Default is 4.
        T            (np.ndarray): Fixed 80x80 orthogonal transformation matrix. If None, defaults to identity.
        beta         (float): Blending parameter for T_blend, in [0,1]. Default is 0.5.
        delta_list   (List[int]): List of cyclic shift constants δ_b for each block. Default is [1, 1, 1, 1].
        scaling_list (List[float]): List of scaling factors λ_b for each block. Default is [1.0, 1.0, 1.0, 1.0].
    """

    def __init__(self, n_qubits: int = 10, reps: int = 3, B: int = 4, T: np.ndarray = None, beta: float = 0.5,
                 delta_list: list = None, scaling_list: list = None) -> None:
        """Initialize the Blended Orthogonal Transformation with Intermittent Global Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Number of encoding layers L. Default is 3.
            B (int, optional): Number of disjoint blocks to partition the input vector. Default is 4.
            T (np.ndarray, optional): An 80x80 fixed orthogonal transformation matrix. If not provided, defaults to identity.
            beta (float, optional): Blending parameter for T_blend. Default is 0.5.
            delta_list (List[int], optional): List of cyclic shift constants for each block. Defaults to [1]*B.
            scaling_list (List[float], optional): List of scaling factors for each block. Defaults to [1.0]*B.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.B = B
        self.input_size = 80
        if self.input_size % self.B != 0:
            raise ValueError(f"The number of blocks B must evenly divide {self.input_size}.")
        self.S = self.input_size // self.B  # Block size
        if self.S % 2 != 0:
            raise ValueError("Each block must have an even number of features to form pairs.")
        self.P = self.S // 2  # Number of pairs per block
        self.T = T if T is not None else np.eye(self.input_size)
        self.beta = beta
        self.T_blend = self.beta * self.T + (1 - self.beta) * np.eye(self.input_size)
        self.delta_list = delta_list if delta_list is not None and len(delta_list) == B else [1] * B
        self.scaling_list = scaling_list if scaling_list is not None and len(scaling_list) == B else [1.0] * B

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Blended Orthogonal Transformation with Intermittent Global Entanglement feature map.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each component normalized to [0, 1].
        """
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input vector must have {self.input_size} features.")
        
        # Apply blended orthogonal transformation: x' = T_blend * x
        x_prime = self.T_blend.dot(x)
        
        # Partition the transformed vector into B disjoint blocks
        blocks = [x_prime[i * self.S : (i + 1) * self.S] for i in range(self.B)]
        
        # Helper function: Return list of qubits assigned to block b (those with q mod B == b)
        def get_block_qubits(b: int) -> list:
            return [q for q in range(self.n_qubits) if q % self.B == b]
        
        # Loop over each encoding layer, l = 1, ..., reps
        for l in range(1, self.reps + 1):
            # Process each block b
            for b in range(self.B):
                block = blocks[b]  # Block of S features
                delta_b = self.delta_list[b]
                lambda_b = self.scaling_list[b]
                block_qubits = get_block_qubits(b)
                num_qubits_block = len(block_qubits)
                # For each pair in block b, i = 1,..., P (using 1-indexing)
                for i in range(1, self.P + 1):
                    first_idx = ((2 * i - 1 + delta_b * (l - 1)) % self.S)
                    second_idx = ((2 * i + delta_b * (l - 1)) % self.S)
                    feature1 = float(block[first_idx])
                    feature2 = float(block[second_idx])
                    angle_crz = 2 * np.pi * self.scaling_list[b] * feature1
                    angle_ry = 2 * np.pi * self.scaling_list[b] * feature2
                    # Map the i-th pair onto block-specific qubits in cyclic order
                    r = (i - 1) % num_qubits_block
                    target_wire = block_qubits[r]
                    control_wire = block_qubits[(r + 1) % num_qubits_block]
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    qml.RY(phi=angle_ry, wires=[target_wire])
                
                # Apply block-local nearest-neighbor entanglement using CZ gates in cyclic order
                if num_qubits_block > 1:
                    for j in range(num_qubits_block):
                        qml.CZ(wires=[block_qubits[j], block_qubits[(j + 1) % num_qubits_block]])
            
            # Every third layer (l mod 3 == 0), apply a global entanglement layer connecting all qubits
            if l % 3 == 0:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
