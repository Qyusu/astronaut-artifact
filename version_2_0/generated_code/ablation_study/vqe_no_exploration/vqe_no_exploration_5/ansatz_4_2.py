from typing import List, Optional, Sequence, Tuple, cast
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from pennylane import numpy as qnp


class S2BE2JFSNFinal(BaseVQEAnsatz):
    """S2-BE-2J-FSN (final): automatic Jastrow implementation selection with FSN-style mixers.

    Layer template per layer ℓ:
        U_FSN^(ℓ)(betas1) -> Pair-Transfer(κ) -> Jastrow_1(θ1, u1)
        -> Echo Pair-Transfer(+λ κ) -> U_FSN'^(ℓ)(betas2) -> Jastrow_2(θ2, u2)

    Defaults target high accuracy while remaining size-agnostic.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian abstraction
        layers (int, optional): number of layers L. Defaults to 2.
        lambda_echo (float, optional): echo strength 0<λ<1. Defaults to 0.5.
        u1 (Optional[Sequence[float]], optional): Jastrow weight vector for bank 1 (spatial orbitals). Defaults to normalized uniform.
        u2 (Optional[Sequence[float]], optional): Jastrow weight vector for bank 2 (spatial orbitals). Defaults to normalized uniform.
        jastrow_mode (str, optional): 'auto'|'direct'|'hybrid_threshold'. Defaults to 'auto'.
        hybrid_mass_fraction (float, optional): retained cumulative |u_p u_q| mass (0,1] for hybrid. Defaults to 0.9.
        small_angle_threshold (float, optional): angles with |angle|<=thr are skipped. Defaults to 1e-12.

    Notes:
        - Spin-orbital layout assumed interleaved per spatial orbital p: wires (2p, 2p+1) = (alpha, beta).
        - |HF> is prepared by flipping first Ne wires using X gates.
        - Jastrow banks compiled to commuting Z and ZZ rotations; parameter-shift applies exactly.
        - FSN mixers implemented as paired SingleExcitation on alpha/beta chains (particle-number conserving).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        lambda_echo: float = 0.5,
        u1: Optional[Sequence[float]] = None,
        u2: Optional[Sequence[float]] = None,
        jastrow_mode: str = "auto",
        hybrid_mass_fraction: float = 0.9,
        small_angle_threshold: float = 1e-12,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.layers: int = max(1, int(layers))
        self.lambda_echo: float = float(lambda_echo)
        self.small_angle_threshold: float = float(small_angle_threshold)

        # Spatial orbital count
        self.n_spatial: int = max(0, self.n_qubits // 2)

        # Default Jastrow directions (normalized uniform for stable, accurate start)
        if self.n_spatial > 0:
            norm = math.sqrt(self.n_spatial)
            default_u = [1.0 / norm for _ in range(self.n_spatial)]
        else:
            default_u = []
        self.u1: List[float] = list(u1) if u1 is not None else default_u.copy()
        self.u2: List[float] = list(u2) if u2 is not None else default_u.copy()
        if len(self.u1) != self.n_spatial:
            self.u1 = (self.u1 + default_u)[: self.n_spatial]
        if len(self.u2) != self.n_spatial:
            self.u2 = (self.u2 + default_u)[: self.n_spatial]

        # FSN and Pair-Transfer edge set: linear nearest-neighbor over spatial orbitals
        self.edges_line: List[Tuple[int, int]] = []
        if self.n_spatial >= 2:
            self.edges_line = [(p, p + 1) for p in range(self.n_spatial - 1)]

        # Jastrow mode selection
        self.jastrow_mode: str = jastrow_mode
        self.hybrid_mass_fraction: float = min(1.0, max(0.0, float(hybrid_mass_fraction)))
        if self.jastrow_mode == "auto":
            # Heuristic: direct for small systems/sparse u; hybrid-threshold otherwise
            dense = self._estimate_density(self.u1) or self._estimate_density(self.u2)
            self._chosen_mode: str = "direct" if (self.n_spatial <= 12 or not dense) else "hybrid_threshold"
        else:
            self._chosen_mode = self.jastrow_mode if self.jastrow_mode in {"direct", "hybrid_threshold"} else "direct"

        # Count parameters per layer: FSN1 betas (n_spatial-1) + PT kappas (n_spatial-1) + theta1 + FSN2 betas (n_spatial-1) + theta2
        n_pairs = max(0, self.n_spatial - 1)
        per_layer = (n_pairs) + (n_pairs) + 1 + (n_pairs) + 1
        self.n_params = max(1, self.layers * per_layer)

    # -------------------- helpers --------------------

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _prepare_hf(self) -> None:
        # Fill first Ne spin orbitals
        ne = self.hamiltonian.get_active_electrons()
        if ne is None or int(ne) == 0:
            ne = self.hamiltonian.get_electrons()
        ne_i = int(ne) if ne is not None else 0
        ne_i = max(0, min(ne_i, self.n_qubits))
        for w in range(ne_i):
            qml.PauliX(wires=w)

    def _estimate_density(self, u_vec: Sequence[float]) -> bool:
        # crude density check: fraction of nonzero above small tol
        if len(u_vec) == 0:
            return False
        tol = 1e-10
        nonzero = sum(1 for x in u_vec if abs(x) > tol)
        return nonzero > 0.5 * len(u_vec)

    def _fsn_layer(self, betas: Sequence[float]) -> None:
        # Particle-number conserving nearest-neighbor Givens on alpha and beta chains
        for angle, (p, q) in zip(betas, self.edges_line):
            a_p, a_q = self._alpha(p), self._alpha(q)
            b_p, b_q = self._beta(p), self._beta(q)
            qml.SingleExcitation(angle, wires=[a_p, a_q])
            qml.SingleExcitation(angle, wires=[b_p, b_q])

    def _pair_transfer_layer(self, kappas: Sequence[float]) -> None:
        # Seniority-zero pair transfer between neighboring spatial orbitals
        for kappa, (p, q) in zip(kappas, self.edges_line):
            wires = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
            qml.DoubleExcitation(kappa, wires=wires)

    def _pair_transfer_echo(self, kappas: Sequence[float], lam: float) -> None:
        # Reverse order echo with scaled opposite sign
        for kappa, (p, q) in zip(reversed(list(kappas)), reversed(self.edges_line)):
            wires = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
            qml.DoubleExcitation(-lam * kappa, wires=wires)

    def _compute_jastrow_coeffs(self, u_vec: Sequence[float]) -> Tuple[float, List[float]]:
        # S = s_const I + sum_i c_i Z_i
        s_const = float(sum(u_vec))
        c: List[float] = [0.0 for _ in range(self.n_qubits)]
        for p, u in enumerate(u_vec):
            ci = -0.5 * float(u)
            c[self._alpha(p)] = ci
            c[self._beta(p)] = ci
        return s_const, c

    def _apply_jastrow_direct(self, theta: float, u_vec: Sequence[float]) -> None:
        if self.n_spatial == 0:
            return
        s_const, c = self._compute_jastrow_coeffs(u_vec)
        # Single-Z terms: exp(-i theta * 2*s_const*c_i Z_i) => RZ(phi_i) with phi_i = 2*(theta*2*s_const*c_i) = 4*theta*s_const*c_i
        for i, ci in enumerate(c):
            if ci == 0.0:
                continue
            phi_i = 4.0 * theta * s_const * ci
            # Only skip if non-trainable numeric angle is below threshold
            if not qml.math.requires_grad(phi_i):
                if abs(float(qnp.asarray(phi_i))) <= self.small_angle_threshold:
                    continue
            qml.RZ(phi=phi_i, wires=i)
        # ZZ terms: exp(-i theta * 2*c_i*c_j Z_i Z_j) => IsingZZ(phi_ij) with phi_ij = 2*(theta*2*c_i*c_j) = 4*theta*c_i*c_j
        for i in range(self.n_qubits):
            ci = c[i]
            if ci == 0.0:
                continue
            for j in range(i + 1, self.n_qubits):
                cj = c[j]
                if cj == 0.0:
                    continue
                phi_ij = 4.0 * theta * ci * cj
                if not qml.math.requires_grad(phi_ij):
                    if abs(float(qnp.asarray(phi_ij))) <= self.small_angle_threshold:
                        continue
                qml.IsingZZ(phi=phi_ij, wires=[i, j])

    def _apply_jastrow_hybrid(self, theta: float, u_vec: Sequence[float], mass_fraction: float) -> None:
        # Keep all single-Z terms; select top-|c_i c_j| ZZ terms until cumulative mass reaches target
        if self.n_spatial == 0:
            return
        s_const, c = self._compute_jastrow_coeffs(u_vec)
        # Single-Z
        for i, ci in enumerate(c):
            if ci == 0.0:
                continue
            phi_i = 4.0 * theta * s_const * ci
            if not qml.math.requires_grad(phi_i):
                if abs(float(qnp.asarray(phi_i))) <= self.small_angle_threshold:
                    continue
            qml.RZ(phi=phi_i, wires=i)
        # Collect pair weights
        pairs: List[Tuple[float, int, int]] = []
        total_mass = 0.0
        for i in range(self.n_qubits):
            ci = c[i]
            if ci == 0.0:
                continue
            for j in range(i + 1, self.n_qubits):
                cj = c[j]
                if cj == 0.0:
                    continue
                w = abs(ci * cj)
                if w > 0.0:
                    total_mass += w
                    pairs.append((w, i, j))
        if total_mass <= 0.0:
            return
        pairs.sort(key=lambda x: x[0], reverse=True)
        # Retain until cumulative >= mass_fraction * total_mass
        cum = 0.0
        for w, i, j in pairs:
            if cum / total_mass >= mass_fraction:
                break
            phi_ij = 4.0 * theta * c[i] * c[j]
            if not qml.math.requires_grad(phi_ij):
                if abs(float(qnp.asarray(phi_ij))) <= self.small_angle_threshold:
                    cum += w
                    continue
            qml.IsingZZ(phi=phi_ij, wires=[i, j])
            cum += w

    # -------------------- main circuit --------------------

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Builds the S2-BE-2J-FSN ansatz.

        Params per layer (in order):
            betas1: (n_spatial-1)
            kappas: (n_spatial-1)
            theta1: 1
            betas2: (n_spatial-1)
            theta2: 1
        """
        # Prepare |HF>
        self._prepare_hf()

        n_pairs = max(0, self.n_spatial - 1)
        idx = 0
        mode = self._chosen_mode

        for _ in range(self.layers):
            # FSN mixer 1
            betas1 = [params[idx + k] for k in range(n_pairs)] if n_pairs > 0 else []
            idx += n_pairs
            self._fsn_layer(betas1)

            # Pair transfer forward
            kappas = [params[idx + k] for k in range(n_pairs)] if n_pairs > 0 else []
            idx += n_pairs
            self._pair_transfer_layer(kappas)

            # Jastrow bank 1
            theta1 = params[idx]
            idx += 1
            if mode == "hybrid_threshold":
                self._apply_jastrow_hybrid(theta=theta1, u_vec=self.u1, mass_fraction=self.hybrid_mass_fraction)
            else:
                self._apply_jastrow_direct(theta=theta1, u_vec=self.u1)

            # Echo pair transfer
            self._pair_transfer_echo(kappas, self.lambda_echo)

            # FSN mixer 2
            betas2 = [params[idx + k] for k in range(n_pairs)] if n_pairs > 0 else []
            idx += n_pairs
            self._fsn_layer(betas2)

            # Jastrow bank 2
            theta2 = params[idx]
            idx += 1
            if mode == "hybrid_threshold":
                self._apply_jastrow_hybrid(theta=theta2, u_vec=self.u2, mass_fraction=self.hybrid_mass_fraction)
            else:
                self._apply_jastrow_direct(theta=theta2, u_vec=self.u2)

        # end of circuit (no measurements)
