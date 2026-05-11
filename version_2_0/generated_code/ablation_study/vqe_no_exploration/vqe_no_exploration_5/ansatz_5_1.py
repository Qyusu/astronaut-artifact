from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np
import pennylane.numpy as pnp


class S2BE2JPGpp(BaseVQEAnsatz):
    """S2-BE-2J-PG++ ansatz (SU(2) Biased-Echo Two-Jastrow with Paired-Givens).

    Design summary per layer l:
        U_mix(beta on matching A) -> Kicker K(epsilon) -> U_PT(kappa_A, kappa_B)
        -> exp(-i theta1 J1) -> U_PT(-lambda*kappa_A, -lambda*kappa_B)
        -> U_mix'(beta' on matching B) -> U_twist(s) -> exp(-i theta2 J2) -> U_twist^†(s)
        -> optional U_ddPT(gamma)

    Hyperparameters are given sensible defaults and initialization of the HF reference state is performed.

    Args:
        device (BaseDevice): wrapped device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (active space supported)
        L (int, optional): number of layers. Defaults to 2.
        use_ddpt_fallback (bool, optional): include linear ddPT fallback block U_ddPT(gamma).
            If True, adds one trainable gamma per layer. Defaults to True.
        kappa (float, optional): scaling constant used to set epsilon_default from a commutator surrogate.
            Defaults to 0.7.
        epsilon_bounds (Tuple[float, float], optional): recommended bounds for epsilon. Defaults to (0.01, 0.20).
        gamma_cap (float, optional): cap for default gamma. Defaults to 1e-2.
        seed (int, optional): RNG seed for reproducible internal choices if needed. Defaults to 42.

    Notes:
        - Trainable parameter vector layout (per layer l):
            [ beta_A for each edge in matching A,
              kappa_A, kappa_B,
              theta1,
              lambda,
              beta_B for each edge in matching B,
              s,
              theta2,
              epsilon,
              (gamma if use_ddpt_fallback) ]
        - Total params n_params is computed in __init__ and exposed via self.n_params.
        - Initialization values for epsilon_default and gamma_default are computed and stored as attributes,
          but the actual optimization library should initialize `params` externally.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        use_ddpt_fallback: bool = True,
        kappa: float = 0.7,
        epsilon_bounds: Tuple[float, float] = (0.01, 0.20),
        gamma_cap: float = 1e-2,
        seed: int = 42,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.L = int(L) if L is not None and L > 0 else 1
        self.use_ddpt_fallback = bool(use_ddpt_fallback)
        self.kappa = float(kappa)
        self.epsilon_bounds = (float(epsilon_bounds[0]), float(epsilon_bounds[1]))
        self.gamma_cap = float(gamma_cap)
        self.rng = np.random.default_rng(seed)

        # Derive counts using only allowed MolecularHamiltonian methods
        # Prefer active-space information when available (>0)
        n_spin_orb_active = self.hamiltonian.get_active_spin_orbitals()
        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        if n_spin_orb_active and n_spin_orb_active > 0:
            self.n_spin_orbitals = int(n_spin_orb_active)
        else:
            self.n_spin_orbitals = int(n_spin_orb)

        # Ensure consistency with device register expectation
        # We assume n_qubits == number of spin orbitals required by the Ham.
        self.n_qubits = int(self.n_qubits)
        if self.n_qubits != self.n_spin_orbitals:
            # Fallback to use n_qubits as authoritative
            self.n_spin_orbitals = self.n_qubits

        # Spatial orbitals (pair alpha/beta)
        self.Ns = max(1, self.n_spin_orbitals // 2)

        # Active electrons (if provided)
        n_e_act = self.hamiltonian.get_active_electrons()
        n_e_full = self.hamiltonian.get_electrons()
        if n_e_act and n_e_act > 0:
            self.n_electrons = int(n_e_act)
        else:
            self.n_electrons = int(n_e_full)
        self.n_electrons = max(0, min(self.n_electrons, self.n_spin_orbitals))

        # Define perfect matchings for spatial-orbital graph
        self.edges_A_spatial, self.edges_B_spatial = self._build_perfect_matchings(self.Ns)
        self.n_edges_A = len(self.edges_A_spatial)
        self.n_edges_B = len(self.edges_B_spatial)

        # Build two Jastrow bank directions u^(1) and u^(2) on spatial orbitals, normalized
        self.u1_spatial, self.u2_spatial = self._build_jastrow_banks()
        # Expand to spin-orbital coefficients (replicate per spin) and normalize overall
        self.u1_spin = self._expand_to_spin(self.u1_spatial)
        self.u2_spin = self._expand_to_spin(self.u2_spatial)

        # Compute surrogate commutator diagnostic to set epsilon_default adaptively
        # We approximate r_{pq} ~ (u1_p - u1_q)^2 across PT candidate edges (matching A)
        if self.n_edges_A > 0:
            diffs = [float((self.u1_spatial[p] - self.u1_spatial[q]) ** 2) for (p, q) in self.edges_A_spatial]
            median_r = float(pnp.median(diffs))
        else:
            median_r = 5e-3  # safe fallback
        eps_def = self.kappa * float(pnp.sqrt(max(0.0, median_r)))
        eps_def = float(pnp.clip(eps_def, self.epsilon_bounds[0], self.epsilon_bounds[1]))
        self.epsilon_default = eps_def
        self.gamma_default = float(min(self.epsilon_default ** 2, self.gamma_cap))

        # Compute total number of trainable parameters
        # per layer: beta_A (n_edges_A) + kappa_A + kappa_B + theta1 + lambda + beta_B (n_edges_B) + s + theta2 + epsilon + (gamma if enabled)
        per_layer = self.n_edges_A + 2 + 1 + 1 + self.n_edges_B + 1 + 1 + 1
        if self.use_ddpt_fallback:
            per_layer += 1
        self.n_params = self.L * per_layer

    def _build_perfect_matchings(self, Ns: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Matching A: (0,1), (2,3), ...
        edges_A = [(i, i + 1) for i in range(0, Ns - 1, 2)]
        # Matching B: (1,2), (3,4), ...
        edges_B = [(i, i + 1) for i in range(1, Ns - 1, 2)]
        return edges_A, edges_B

    def _build_jastrow_banks(self) -> Tuple[pnp.ndarray, pnp.ndarray]:
        # u1: occupancy bias (+1 for occupied spatial orbitals, -1 for virtual), normalized
        occ_pairs = max(0, min(self.Ns, self.n_electrons // 2))
        u1 = pnp.zeros(self.Ns, dtype=float)
        if occ_pairs > 0:
            u1[:occ_pairs] = 1.0
        if occ_pairs < self.Ns:
            u1[occ_pairs:] = -1.0
        norm = pnp.linalg.norm(u1) if pnp.linalg.norm(u1) > 0 else 1.0
        u1 = u1 / norm
        # u2: smooth long-range mode (sine profile), normalized
        idx = pnp.arange(self.Ns, dtype=float)
        # avoid all-zero for Ns=1
        if self.Ns > 1:
            u2 = pnp.sin(pnp.pi * (idx + 0.5) / float(self.Ns))
        else:
            u2 = pnp.array([1.0], dtype=float)
        u2 = u2 / (pnp.linalg.norm(u2) if pnp.linalg.norm(u2) > 0 else 1.0)
        return u1, u2

    def _expand_to_spin(self, u_spatial: pnp.ndarray) -> pnp.ndarray:
        # replicate spatial coefficient to alpha/beta spin orbitals, keep overall L2-norm ~ 1
        rep = pnp.repeat(u_spatial, 2)  # [u0,u0,u1,u1,...]
        norm = pnp.linalg.norm(rep)
        if norm == 0.0:
            return rep
        return rep / norm

    def _spatial_pair_to_spin_wires(self, p: int, q: int) -> Tuple[int, int, int, int]:
        # (p_alpha, p_beta, q_alpha, q_beta)
        return 2 * p, 2 * p + 1, 2 * q, 2 * q + 1

    def _apply_paired_givens(self, edges_spatial: List[Tuple[int, int]], thetas: List[float]) -> None:
        # Paired-Givens: same angle on alpha and beta subspaces between spatial orbitals
        for (theta, (p, q)) in zip(thetas, edges_spatial):
            pa, pb, qa, qb = self._spatial_pair_to_spin_wires(p, q)
            qml.SingleExcitation(theta, wires=[pa, qa])
            qml.SingleExcitation(theta, wires=[pb, qb])

    def _apply_pair_transfer(self, edges_spatial: List[Tuple[int, int]], angle: float) -> None:
        # Pair-transfer via DoubleExcitation between |1100> <-> |0011|
        for (p, q) in edges_spatial:
            pa, pb, qa, qb = self._spatial_pair_to_spin_wires(p, q)
            qml.DoubleExcitation(angle, wires=[pa, pb, qa, qb])

    def _apply_twist(self, s: float) -> None:
        # Local alpha<->beta rotations on each spatial orbital
        for p in range(self.Ns):
            a, b = 2 * p, 2 * p + 1
            qml.SingleExcitation(s, wires=[a, b])

    def _apply_twist_dagger(self, s: float) -> None:
        for p in range(self.Ns):
            a, b = 2 * p, 2 * p + 1
            qml.SingleExcitation(-s, wires=[a, b])

    def _apply_rank1_jastrow(self, theta: float, coeffs_spin: pnp.ndarray) -> None:
        # Compile e^{-i theta (sum_i c_i Z_i)^2} up to a global phase by ZZ pair terms
        # (sum c_i Z_i)^2 = sum c_i^2 I + 2 sum_{i<j} c_i c_j Z_i Z_j
        # Implement exp(-i 2*theta*c_i*c_j Z_i Z_j). With IsingZZ(phi) = exp(-i phi/2 Z_i Z_j), set phi = 4*theta*c_i*c_j
        n = self.n_spin_orbitals
        for i in range(n):
            ci = float(coeffs_spin[i])
            if ci == 0.0:
                continue
            for j in range(i + 1, n):
                cj = float(coeffs_spin[j])
                if cj == 0.0:
                    continue
                phi = 4.0 * theta * ci * cj
                qml.IsingZZ(phi=phi, wires=[i, j])

    def _apply_kicker(self, epsilon: float) -> None:
        # Four-pulse biased-echo gadget around J1 using matching-A PT edges as the PT generator set
        self._apply_pair_transfer(self.edges_A_spatial, epsilon)
        self._apply_rank1_jastrow(theta=epsilon, coeffs_spin=self.u1_spin)
        self._apply_pair_transfer(self.edges_A_spatial, -epsilon)
        self._apply_rank1_jastrow(theta=-epsilon, coeffs_spin=self.u1_spin)

    def _prepare_hf(self) -> None:
        # Hartree-Fock reference: fill lowest n_electrons spin orbitals
        occ = pnp.zeros(self.n_spin_orbitals, dtype=int)
        if self.n_electrons > 0:
            occ[: self.n_electrons] = 1
        qml.BasisState(state=occ, wires=list(range(self.n_spin_orbitals)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-BE-2J-PG++ ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,) with the layout described in the class docstring.
                Note:
                    Do not reassign or modify `params`. Use indexed access only.
        """
        # 1) Prepare HF state
        self._prepare_hf()

        # 2) Iterate layers and apply blocks with parameter mapping
        idx = 0
        for _ in range(self.L):
            # beta on matching A
            betaA = [params[idx + k] for k in range(self.n_edges_A)]
            idx += self.n_edges_A
            # kappa_A, kappa_B (PT angles)
            kappa_A = params[idx]
            kappa_B = params[idx + 1]
            idx += 2
            # theta1
            theta1 = params[idx]
            idx += 1
            # lambda
            lam = params[idx]
            idx += 1
            # beta' on matching B
            betaB = [params[idx + k] for k in range(self.n_edges_B)]
            idx += self.n_edges_B
            # twist s
            s = params[idx]
            idx += 1
            # theta2
            theta2 = params[idx]
            idx += 1
            # epsilon (kicker amplitude)
            eps = params[idx]
            idx += 1
            # gamma (optional ddPT fallback)
            if self.use_ddpt_fallback:
                gamma = params[idx]
                idx += 1
            else:
                gamma = 0.0

            # U_mix (paired-Givens) on matching A
            if self.n_edges_A > 0:
                self._apply_paired_givens(self.edges_A_spatial, betaA)

            # Kicker
            self._apply_kicker(eps)

            # U_PT(kappa) with two complementary matchings
            self._apply_pair_transfer(self.edges_A_spatial, kappa_A)
            self._apply_pair_transfer(self.edges_B_spatial, kappa_B)

            # exp(-i theta1 J1)
            self._apply_rank1_jastrow(theta=theta1, coeffs_spin=self.u1_spin)

            # U_PT(-lambda*kappa)
            self._apply_pair_transfer(self.edges_A_spatial, -lam * kappa_A)
            self._apply_pair_transfer(self.edges_B_spatial, -lam * kappa_B)

            # U_mix' on matching B
            if self.n_edges_B > 0:
                self._apply_paired_givens(self.edges_B_spatial, betaB)

            # U_twist(s)
            self._apply_twist(s)

            # exp(-i theta2 J2)
            self._apply_rank1_jastrow(theta=theta2, coeffs_spin=self.u2_spin)

            # U_twist^†(s)
            self._apply_twist_dagger(s)

            # Optional ddPT fallback (small linear pair-transfer)
            if self.use_ddpt_fallback:
                # Use matching A as a representative sparse ddPT set
                self._apply_pair_transfer(self.edges_A_spatial, gamma)

        # end of ansatz; no measurements here
