import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class HybridGlobalLocalFeatureMapDynamicEntanglement(BaseFeatureMap):
    """
    Hybrid Global-Local Feature Map with Dynamic Entanglement Scheduling

    This feature map implements a two-stage encoding process for an 80-dimensional input vector using 10 qubits:
      1. Global Pre-encoding: For each qubit q, apply an RZ rotation with angle
         θ₍q₎ = (π/4) * Σ₍i=0₎⁷⁹ w₍q,i₎ xᵢ, where the weights w₍q,i₎ are derived from a fixed circulant matrix
         (for example, based on PCA variances). This stage captures global information from the entire
         input vector.
      2. Encoding Cycles: The remaining 80 features are partitioned into 8 cycles (each cycle having 10 features
         for the 10 qubits) using a round-robin modulo assignment. In each cycle j:
           - A rotation R₍a(j)₎ is applied on each qubit, where a(j) cycles through the set {RZ, RX, RY}.
           - The rotation angle on qubit q is given by αⱼ * xₖ, where αⱼ is selected from the fixed list
             {π, π/2, 3π/4, π/3} (cycling through this list) and k = 10*j + q (with appropriate index adjustment).
           - Immediately after the rotation layer, an entanglement layer Eⱼ is applied. The structure of Eⱼ is
             chosen dynamically: the 10 features used in the cycle are inspected and their variance μⱼ is computed.
             If μⱼ exceeds a threshold τ, a fully connected entanglement layer (CNOTs on every pair of qubits)
             is applied, otherwise a star-type entanglement (with qubit 0 as the hub) is used.

    Overall, the unitary transformation is given by:

         U(x) = [⊗₍q=0₎⁹ RZ(θ₍q₎)] · ∏₍j=1₎⁸ [Eⱼ · (⊗₍q=0₎⁹ R₍a(j)₎(αⱼ · x_{cycle indices}))]
    """

    def __init__(self, n_qubits: int, n_cycles: int = 8, preencoding_factor: float = np.pi/4, tau: float = 0.05) -> None:
        """
        Initialize the Hybrid Global-Local Feature Map with Dynamic Entanglement Scheduling.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, it must hold that n_cycles * n_qubits = 80.
            n_cycles (int, optional): Number of encoding cycles. Default is 8.
            preencoding_factor (float, optional): Factor for the global pre-encoding stage (default π/4).
            tau (float, optional): Threshold for dynamic entanglement scheduling based on feature variance.
                                   If the variance of features in a cycle exceeds tau, a fully connected
                                   entanglement layer is used; otherwise, a star-type layer is applied.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_cycles: int = n_cycles
        self.preencoding_factor: float = preencoding_factor
        self.tau: float = tau

        # Check that the input dimension matches: n_cycles * n_qubits must equal 80
        if self.n_cycles * self.n_qubits != 80:
            raise ValueError(f"Invalid configuration: n_cycles ({self.n_cycles}) * n_qubits ({self.n_qubits}) must equal 80.")

        # Define the fixed scaling factors αⱼ from the set {π, π/2, 3π/4, π/3}
        self.alpha_list = [np.pi, np.pi/2, 3*np.pi/4, np.pi/3]

        # Define the rotation gates to cycle through across encoding cycles: {RZ, RX, RY}
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

        # Generate a fixed circulant weight matrix for the global pre-encoding stage.
        # The matrix shape is (n_qubits, 80) and each row is a cyclic shift of the first row.
        # Here we simulate PCA variance-derived weights with a base row linearly spaced between 0.5 and 1.5.
        base_row = np.linspace(0.5, 1.5, 80)
        self.circulant_matrix = np.zeros((self.n_qubits, 80))
        shift_amount = 80 // self.n_qubits  # For n_qubits=10, shift_amount=8
        for q in range(self.n_qubits):
            self.circulant_matrix[q] = np.roll(base_row, shift=q * shift_amount)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hybrid Global-Local Feature Map with Dynamic Entanglement Scheduling.

        The circuit construction is as follows:
          1. Global Pre-encoding: For each qubit q, apply RZ with angle θ₍q₎ = (π/4) * Σ₍i=0₎⁷⁹ (w₍q,i₎ * xᵢ).
          2. Encoding Cycles: For each cycle j (0-indexed):
               a. Determine the rotation gate for the cycle by cycling through {RZ, RX, RY}.
               b. Select the scaling factor α from {π, π/2, 3π/4, π/3} (cycled accordingly).
               c. For each qubit q, apply the chosen rotation gate with angle = α * x[cycle*n_qubits + q].
               d. Calculate the variance μ of the 10 features used in the current cycle.
               e. If μ > τ, apply a fully connected entanglement layer (CNOT between every pair of qubits);
                  otherwise, apply a star-type entanglement layer (qubit 0 as hub, CNOT(0, q) for q > 0).

        Args:
            x (np.ndarray): 80-dimensional input data sample.
        """
        # Stage 1: Global Pre-encoding
        for q in range(self.n_qubits):
            # Compute weighted sum using the circulant weight matrix for qubit q
            weighted_sum = np.dot(self.circulant_matrix[q], x)
            theta_q = self.preencoding_factor * weighted_sum
            qml.RZ(phi=theta_q, wires=[q])

        # Stage 2: Encoding Cycles with Dynamic Entanglement Scheduling
        for cycle in range(self.n_cycles):
            # Select the rotation gate and scaling factor for this cycle
            rotation_gate = self.rotation_gates[cycle % len(self.rotation_gates)]
            alpha = self.alpha_list[cycle % len(self.alpha_list)]

            # Process the block of features for this cycle
            start_idx = cycle * self.n_qubits
            end_idx = start_idx + self.n_qubits
            cycle_features = x[start_idx:end_idx]

            # Apply the rotation layer: each qubit receives a rotation with angle = alpha * feature
            for q in range(self.n_qubits):
                angle = alpha * x[start_idx + q]
                rotation_gate(phi=angle, wires=[q])

            # Compute the variance of the cycle's features to determine the entanglement strategy
            mu = np.var(cycle_features)

            # Dynamic Entanglement Scheduling based on variance:
            # If the variance exceeds the threshold tau, use fully connected entanglement;
            # otherwise, use a star-type entanglement with qubit 0 as the hub.
            if mu > self.tau:
                # Fully connected entanglement: apply CNOT between every pair of qubits
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
            else:
                # Star-type entanglement: qubit 0 as the hub
                for target in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, target])
