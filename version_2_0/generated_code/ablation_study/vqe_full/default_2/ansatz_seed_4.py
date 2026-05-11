from typing import List, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SEFEA(BaseVQEAnsatz):
    """Symmetry-Embedded Fourier Entangler Ansatz (SEFEA).

    One layer applies per-qubit Z phases and particle-number- and spin-conserving
    exchange gates between pairs (i, i+d) for selected distances d in a fixed set D.
    The exchange parameters for each distance are constrained by Kth-order Fourier
    series over the site index i, dramatically reducing parameter count.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        L (int, optional): number of layers. Default: 3
        distances (Optional[List[int]], optional): list of positive integer distances d to entangle.
            If None, use [1, 2] when N >= 4, else [1] when N >= 2, else []. Default: None
        K (int, optional): Fourier order (nonnegative). Uses modes k=0..K. Default: 2
        share_beta (bool, optional): if True, apply two shared phases per layer (alpha/beta groups);
            if False, apply a single global shared phase per layer. Default: True
        layout (str, optional): spin-wire layout. "interleaved" (alpha, beta, alpha, beta, ...)
            or "grouped" (first half alpha, second half beta). Default: "interleaved"
        conserve_spin (bool, optional): if True, apply exchanges only within same spin group to
            preserve Sz. Default: True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        distances: Optional[List[int]] = None,
        K: int = 2,
        share_beta: bool = True,
        layout: str = "interleaved",
        conserve_spin: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes and HF reference occupancy
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_occ = self.hamiltonian.get_active_electrons()
        if not isinstance(n_occ, int) or n_occ <= 0:
            n_occ = self.hamiltonian.get_electrons()
            if not isinstance(n_occ, int) or n_occ <= 0:
                n_occ = min(self.n_qubits // 2, self.n_qubits)
        self.n_occ: int = max(0, min(n_occ, self.n_qubits))

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.K: int = max(0, int(K))
        self.share_beta: bool = bool(share_beta)
        self.layout: str = (layout or "interleaved").lower()
        if self.layout not in ("interleaved", "grouped"):
            self.layout = "interleaved"
        self.conserve_spin: bool = bool(conserve_spin)

        # Distances set D
        if distances is None:
            if self.n_qubits >= 4:
                D_default = [1, 2]
            elif self.n_qubits >= 2:
                D_default = [1]
            else:
                D_default = []
            self.distances: List[int] = D_default
        else:
            # sanitize distances: keep 1 <= d <= N-1, unique and sorted
            ds = sorted(set(int(d) for d in distances if isinstance(d, int)))
            self.distances = [d for d in ds if 1 <= d < self.n_qubits]

        # Parameter bookkeeping
        # Per distance: for k=0..K, four coefficients (a_k, b_k, c_k, d_k) => 4*(K+1)
        self._per_d_coeffs: int = 4 * (self.K + 1)
        # Phase params per layer
        self._beta_per_layer: int = 2 if self.share_beta else 1
        # Per-layer parameter count
        self._per_layer_params: int = len(self.distances) * self._per_d_coeffs + self._beta_per_layer
        # Total trainable parameters
        self.n_params: int = self.L * self._per_layer_params

    def _prepare_hf(self) -> None:
        if self.n_qubits == 0:
            return
        occ_bits = [1 if i < self.n_occ else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=qml.numpy.array(occ_bits, dtype=int), wires=list(range(self.n_qubits)))

    def _spin_group(self, p: int) -> int:
        if self.layout == "interleaved":
            return p % 2  # 0: alpha, 1: beta
        half = self.n_qubits // 2
        return 0 if p < half else 1

    def _same_spin(self, i: int, j: int) -> bool:
        return self._spin_group(i) == self._spin_group(j)

    def _exchange_gate(self, i: int, j: int, theta: float, phi: float) -> None:
        # Number-conserving exchange with a tunable relative phase via surrounding RZs
        qml.RZ(phi=phi / 2.0, wires=i)
        qml.RZ(phi=-phi / 2.0, wires=j)
        qml.SingleExcitation(phi=2.0 * theta, wires=[i, j])
        qml.RZ(phi=-phi / 2.0, wires=i)
        qml.RZ(phi=phi / 2.0, wires=j)

    def _fourier_series(self, i: int, coeff_cos: list, coeff_sin: list) -> qml.numpy.ndarray:
        # Sum_{k=0..K} A_k cos(2π k i / N) + B_k sin(2π k i / N)
        N = max(1, self.n_qubits)
        x = 2.0 * qml.numpy.pi * (i / N)
        val = 0.0
        for k in range(self.K + 1):
            val = val + coeff_cos[k] * qml.numpy.cos(k * x) + coeff_sin[k] * qml.numpy.sin(k * x)
        return val

    def _apply_distance_layer(self, d: int, a: list, b: list, c: list, e: list) -> None:
        # Two conflict-free sublayers by parity of i to avoid wire overlap
        N = self.n_qubits
        if N < 2 or d <= 0:
            return
        for parity in (0, 1):
            for i in range(0, N - d):
                if (i % 2) != parity:
                    continue
                j = i + d
                if self.conserve_spin and not self._same_spin(i, j):
                    continue
                theta_ij = self._fourier_series(i=i, coeff_cos=a, coeff_sin=b)
                phi_ij = self._fourier_series(i=i, coeff_cos=c, coeff_sin=e)
                self._exchange_gate(i=i, j=j, theta=theta_ij, phi=phi_ij)

    def _apply_phase_layer(self, beta_global: Optional[float], beta_alpha: Optional[float], beta_beta: Optional[float]) -> None:
        if self.share_beta:
            ba = 0.0 if beta_alpha is None else beta_alpha
            bb = 0.0 if beta_beta is None else beta_beta
            for p in range(self.n_qubits):
                qml.RZ(phi=(ba if self._spin_group(p) == 0 else bb), wires=p)
        else:
            bg = 0.0 if beta_global is None else beta_global
            for p in range(self.n_qubits):
                qml.RZ(phi=bg, wires=p)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Construct the SEFEA circuit.

        Parameter layout per layer ℓ = 0..L-1:
            For each distance d in self.distances (in order):
                - a_{0..K,d}^{(ℓ)} (K+1 values)
                - b_{0..K,d}^{(ℓ)} (K+1 values)
                - c_{0..K,d}^{(ℓ)} (K+1 values)
                - d_{0..K,d}^{(ℓ)} (K+1 values)
            Then phases:
                - if share_beta: [beta_alpha^{(ℓ)}, beta_beta^{(ℓ)}]
                - else: [beta_global^{(ℓ)}]
        """
        # Prepare Hartree–Fock reference state
        self._prepare_hf()

        if self.n_params == 0:
            return

        offset = 0
        for _layer in range(self.L):
            # Exchange layers for all distances with Fourier-parameterized angles
            for d in self.distances:
                a = [params[offset + k] for k in range(self.K + 1)]
                offset += self.K + 1
                b = [params[offset + k] for k in range(self.K + 1)]
                offset += self.K + 1
                c = [params[offset + k] for k in range(self.K + 1)]
                offset += self.K + 1
                e = [params[offset + k] for k in range(self.K + 1)]
                offset += self.K + 1
                self._apply_distance_layer(d=d, a=a, b=b, c=c, e=e)

            # Phase layer
            if self.share_beta:
                beta_alpha = params[offset + 0]
                beta_beta = params[offset + 1]
                offset += 2
                self._apply_phase_layer(beta_global=None, beta_alpha=beta_alpha, beta_beta=beta_beta)
            else:
                beta_global = params[offset + 0]
                offset += 1
                self._apply_phase_layer(beta_global=beta_global, beta_alpha=None, beta_beta=None)
        # No measurements here
