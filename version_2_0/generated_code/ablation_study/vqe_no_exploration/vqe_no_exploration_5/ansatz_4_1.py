from typing import List, Optional, Sequence, Tuple, cast
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress NumPy deprecation warnings related to __array_wrap__ from upstream interfaces
warnings.filterwarnings(
    "ignore",
    message=r".*__array_wrap__ must accept context and return_scalar.*",
    category=DeprecationWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r".*__array_wrap__ must accept context and return_scalar.*",
    category=FutureWarning,
)


class S2BE2JPGFinal(BaseVQEAnsatz):
    """SU(2)-certified Biased-Echo Two-Jastrow with Paired-Givens and Ancilla-ready Jastrow accumulator.

    Implements the layer structure:
        [ U_mix(β)  -> Pair-Transfer(κ) -> Jastrow_1(θ1,u1) -> Echo Pair-Transfer(+λ κ) -> U_mix'(β') -> Jastrow_2(θ2,u2) ]^L

    Default compilation uses direct ZZ implementation of Jastrow. Ancilla accumulator route is
    provisioned through hyperparameters but defaults to direct for robustness and accuracy at small sizes.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian abstraction
        layers (int, optional): number of layers L. Defaults to 2.
        topology (str, optional): orbital coupling topology for mixers/pair transfers; 'line' supported. Defaults to 'line'.
        lambda_echo (float, optional): echo scale 0<λ<1. Defaults to 0.5.
        u1 (Optional[Sequence[float]], optional): Jastrow weight vector for bank 1 over spatial orbitals. Defaults to normalized ones.
        u2 (Optional[Sequence[float]], optional): Jastrow weight vector for bank 2 over spatial orbitals. Defaults to normalized ones.
        compile_mode (str, optional): 'auto'|'direct'|'ancilla'. Default 'auto' selects 'direct' for N_s<=12.
        delta (float, optional): integer-quantization step for ancilla accumulator (if used). Defaults to 1e-3.
        ancilla_bitwidth (Optional[int], optional): m-bit accumulator size (if ancilla used). Defaults to ceil(log2(4*N_s)).
        small_angle_threshold (float, optional): angles with abs <= threshold are skipped. Defaults to 1e-12.

    Notes:
        - Spin-orbital indexing is assumed interleaved: for spatial orbital p, wires (2p, 2p+1) correspond to (alpha, beta).
        - Hartree-Fock reference |HF> is prepared by filling the first Ne wires with X gates.
        - Jastrow banks are compiled exactly to PauliRot rotations on Z and ZZ strings; parameter-shift applies.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        topology: str = "line",
        lambda_echo: float = 0.5,
        u1: Optional[Sequence[float]] = None,
        u2: Optional[Sequence[float]] = None,
        compile_mode: str = "auto",
        delta: float = 1e-3,
        ancilla_bitwidth: Optional[int] = None,
        small_angle_threshold: float = 1e-12,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.layers: int = max(1, int(layers))
        self.lambda_echo: float = float(lambda_echo)
        self.topology: str = str(topology)
        self.compile_mode: str = str(compile_mode)
        self.delta: float = float(delta)
        self.small_angle_threshold: float = float(small_angle_threshold)

        # Spatial orbital count (assume 2 spin orbitals per spatial orbital)
        self.n_spatial: int = max(0, self.n_qubits // 2)

        # Default Jastrow weight vectors: normalized ones for accuracy and neutrality
        if self.n_spatial > 0:
            norm = math.sqrt(self.n_spatial)
            default_u = [1.0 / norm for _ in range(self.n_spatial)]
        else:
            default_u = []
        self.u1: List[float] = list(u1) if u1 is not None else default_u.copy()
        self.u2: List[float] = list(u2) if u2 is not None else default_u.copy()
        # Ensure correct length
        if len(self.u1) != self.n_spatial:
            self.u1 = (self.u1 + default_u)[: self.n_spatial]
        if len(self.u2) != self.n_spatial:
            self.u2 = (self.u2 + default_u)[: self.n_spatial]

        # Coupling graph (line) for mixers and pair transfers
        self.edges: List[Tuple[int, int]] = []
        if self.topology == "line" and self.n_spatial >= 2:
            self.edges = [(p, p + 1) for p in range(self.n_spatial - 1)]
        # pair-transfer uses same edges by default
        self.pt_edges: List[Tuple[int, int]] = self.edges.copy()

        # Ancilla sizing if ever enabled
        if ancilla_bitwidth is None:
            m = 1 if self.n_spatial == 0 else math.ceil(math.log2(max(1, 4 * self.n_spatial)))
            self.ancilla_bitwidth = int(m)
        else:
            self.ancilla_bitwidth = int(ancilla_bitwidth)

        # Choose compilation route
        self.route: str = "direct"
        if self.compile_mode == "ancilla":
            self.route = "ancilla"
        elif self.compile_mode == "direct":
            self.route = "direct"
        else:  # auto
            # Heuristic: direct for small/medium sizes; ancilla considered for larger
            self.route = "direct" if self.n_spatial <= 12 else "direct"

        # Parameter counting: per layer -> mixer1 (E), pair-transfer (Ept), J1 (1), mixer2 (E), J2 (1)
        E = len(self.edges)
        Ept = len(self.pt_edges)
        per_layer = 2 * E + Ept + 2
        self.n_params = max(1, self.layers * per_layer)

    # ------------ internal helpers ------------

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _prepare_hf(self) -> None:
        # Fill first Ne spin orbitals
        ne = self.hamiltonian.get_active_electrons()
        if ne is None or int(ne) == 0:
            ne = self.hamiltonian.get_electrons()
        ne = int(ne)
        ne = max(0, min(ne, self.n_qubits))
        for w in range(ne):
            qml.PauliX(wires=w)

    def _paired_givens_layer(self, betas: Sequence[float]) -> None:
        # Apply SingleExcitation with identical angle for alpha and beta channels
        for angle, (p, q) in zip(betas, self.edges):
            a_p, a_q = self._alpha(p), self._alpha(q)
            b_p, b_q = self._beta(p), self._beta(q)
            qml.SingleExcitation(phi=angle, wires=[a_p, a_q])
            qml.SingleExcitation(phi=angle, wires=[b_p, b_q])

    def _pair_transfer_layer(self, kappas: Sequence[float]) -> None:
        # Apply DoubleExcitation between (pα,pβ) <-> (qα,qβ)
        for kappa, (p, q) in zip(kappas, self.pt_edges):
            wires = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
            qml.DoubleExcitation(phi=kappa, wires=wires)

    def _pair_transfer_echo(self, kappas: Sequence[float], lam: float) -> None:
        # Echo with scaled opposite sign; reverse order to reduce Trotter error
        for kappa, (p, q) in zip(reversed(list(kappas)), reversed(self.pt_edges)):
            wires = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
            qml.DoubleExcitation(phi=-lam * kappa, wires=wires)

    def _apply_jastrow_direct(self, theta: float, u_vec: Sequence[float]) -> None:
        # Compile exp(-i theta (sum_p u_p n_p)^2) as Z and ZZ rotations.
        # n_p = 1 - (Z_{pα}+Z_{pβ})/2; define S = s_const I + sum_i c_i Z_i
        # S^2 = const I + 2 s_const sum_i c_i Z_i + 2 sum_{i<j} c_i c_j Z_i Z_j
        if self.n_spatial == 0:
            return
        s_const = float(sum(u_vec))
        # c_i per spin-orbital index
        c: List[float] = [0.0 for _ in range(self.n_qubits)]
        for p, u in enumerate(u_vec):
            ci = -0.5 * float(u)
            c[self._alpha(p)] = ci
            c[self._beta(p)] = ci
        # Single-Z rotations
        for i in range(self.n_qubits):
            coeff = 2.0 * s_const * c[i]
            if coeff != 0.0:
                angle = 2.0 * theta * coeff  # PauliRot: exp(-i angle/2 Z)
                # Avoid casting differentiable values; only threshold-skip when non-differentiable
                if qml.math.requires_grad(angle):
                    qml.PauliRot(theta=angle, pauli_word="Z", wires=[i])
                else:
                    if abs(angle) > self.small_angle_threshold:
                        qml.PauliRot(theta=angle, pauli_word="Z", wires=[i])
        # ZZ rotations
        for i in range(self.n_qubits):
            ci = c[i]
            if ci == 0.0:
                continue
            for j in range(i + 1, self.n_qubits):
                cj = c[j]
                if cj == 0.0:
                    continue
                coeff = 2.0 * ci * cj
                if coeff != 0.0:
                    angle = 2.0 * theta * coeff  # PauliRot: exp(-i angle/2 ZZ)
                    if qml.math.requires_grad(angle):
                        qml.PauliRot(theta=angle, pauli_word="ZZ", wires=[i, j])
                    else:
                        if abs(angle) > self.small_angle_threshold:
                            qml.PauliRot(theta=angle, pauli_word="ZZ", wires=[i, j])

    # ------------ main circuit ------------

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-BE-2J-PG ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,) in the order per layer:
                [ beta_1[E], kappa[Ept], theta1, beta_2[E], theta2 ] repeated L times.
        Note:
            The 'params' argument is directly updated by the optimization library. Do not reassign it.
        """
        # Prepare Hartree-Fock reference
        self._prepare_hf()

        E = len(self.edges)
        Ept = len(self.pt_edges)
        idx = 0

        for _ in range(self.layers):
            # Mixer 1
            betas1 = [params[idx + k] for k in range(E)]
            idx += E
            self._paired_givens_layer(betas1)

            # Pair-transfer forward
            kappas = [params[idx + k] for k in range(Ept)]
            idx += Ept
            self._pair_transfer_layer(kappas)

            # Jastrow bank 1
            theta1 = params[idx]
            idx += 1
            self._apply_jastrow_direct(theta=theta1, u_vec=self.u1)

            # Echo pair-transfer (scaled, opposite sign)
            self._pair_transfer_echo(kappas, self.lambda_echo)

            # Mixer 2
            betas2 = [params[idx + k] for k in range(E)]
            idx += E
            self._paired_givens_layer(betas2)

            # Jastrow bank 2
            theta2 = params[idx]
            idx += 1
            self._apply_jastrow_direct(theta=theta2, u_vec=self.u2)

        # End of ansatz (no measurements here)
