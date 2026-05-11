from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np
import warnings

# Suppress NumPy 2.0 deprecation warnings related to __array_wrap__
warnings.filterwarnings(
    "ignore",
    message=r".*__array_wrap__ must accept context and return_scalar arguments.*",
    category=DeprecationWarning,
)


class S2BE2JFSNPlusK(BaseVQEAnsatz):
    """S2-BE-2J-FSN+K (v3): Scalable SU(2)-aware Biased-Echo Two-Jastrow with Practical Synthesis & Kicker.

    Layer structure (per layer l):
        U_FSN^A({beta_A}) -> K_kick(epsilon) -> U_PT({kappa}) -> exp(-i theta1 J1)
        -> U_PT(-lambda * {kappa}) -> U_FSN^B({beta_B}) -> exp(-i theta2 J2)

    Mixers (FSN) are SU(2)-aware XY couplings applied identically on alpha and beta spins for each spatial edge.
    Synthesis options:
        - matchgate (default): exact XY via qml.IsingXY
        - trotter (Strang, order-2): XX/YY PauliRot splitting with m steps

    Jastrow is rank-1 diagonal exp(-i theta (sum_p u_p n_p)^2) compiled as commuting ZZ exponentials.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        L (int, optional): number of layers. Defaults to 2.
        synthesis (str, optional): 'matchgate' or 'trotter'. Defaults to 'matchgate'.
        trotter_steps (int, optional): symmetric Strang steps per FSN edge if synthesis='trotter'. Defaults to 2.
        jastrow_groups (int, optional): number of partitions to apply ZZ terms in blocks (commuting reordering). Defaults to 1.
        epsilon_kappa (float, optional): scaling factor to set epsilon_default = epsilon_kappa * sqrt(median((u1_p-u1_q)^2)). Defaults to 0.7.
        epsilon_bounds (Tuple[float, float], optional): recommended bounds for epsilon. Defaults to (0.01, 0.20).
        seed (int, optional): RNG seed for internal deterministic choices. Defaults to 7.

    Notes:
        - Trainable parameters (flattened per layer):
            [ beta_A for each edge in matching A (nA),
              kappa for each PT edge (nPT = nA + nB),
              theta1 (1),
              lambda (1),
              beta_B for each edge in matching B (nB),
              theta2 (1),
              epsilon (1) ]
        - Total n_params = L * (nA + nPT + 1 + 1 + nB + 1 + 1)
        - Suggested initial parameter vector is provided in self.default_params (numpy array).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        synthesis: str = "matchgate",
        trotter_steps: int = 2,
        jastrow_groups: int = 1,
        epsilon_kappa: float = 0.7,
        epsilon_bounds: Tuple[float, float] = (0.01, 0.20),
        seed: int = 7,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = int(self.hamiltonian.get_n_qubits())

        # Hyperparameters
        self.L = int(L) if L is not None and L > 0 else 1
        self.synthesis = synthesis if synthesis in ("matchgate", "trotter") else "matchgate"
        self.trotter_steps = max(1, int(trotter_steps))
        self.jastrow_groups = max(1, int(jastrow_groups))
        self.epsilon_kappa = float(epsilon_kappa)
        self.epsilon_bounds = (float(epsilon_bounds[0]), float(epsilon_bounds[1]))
        self.rng = np.random.default_rng(seed)

        # Derive electron/qubit counts using allowed API
        n_spin_orb_active = self.hamiltonian.get_active_spin_orbitals()
        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        if n_spin_orb_active and n_spin_orb_active > 0:
            self.n_spin_orbitals = int(n_spin_orb_active)
        else:
            self.n_spin_orbitals = int(n_spin_orb)
        if self.n_spin_orbitals != self.n_qubits:
            self.n_spin_orbitals = self.n_qubits

        n_e_act = self.hamiltonian.get_active_electrons()
        n_e_total = self.hamiltonian.get_electrons()
        self.n_electrons = int(n_e_act) if (n_e_act and n_e_act > 0) else int(n_e_total)
        self.n_electrons = max(0, min(self.n_electrons, self.n_spin_orbitals))

        # Spatial orbitals and perfect matchings
        self.Ns = max(1, self.n_spin_orbitals // 2)
        self.edges_A_spatial, self.edges_B_spatial = self._build_perfect_matchings(self.Ns)
        self.n_edges_A = len(self.edges_A_spatial)
        self.n_edges_B = len(self.edges_B_spatial)
        self.n_edges_PT = self.n_edges_A + self.n_edges_B

        # Build two Jastrow bank directions on spatial orbitals
        self.u1_spatial, self.u2_spatial = self._build_jastrow_banks()
        self.u1_spin = self._expand_to_spin(self.u1_spatial)
        self.u2_spin = self._expand_to_spin(self.u2_spatial)

        # Adaptive epsilon default from surrogate commutator metric ~ (u_p - u_q)^2 on PT edges
        if self.n_edges_A > 0:
            diffs = [(self.u1_spatial[p] - self.u1_spatial[q]) ** 2 for (p, q) in self.edges_A_spatial]
            median_r = float(np.median(diffs))
        else:
            median_r = 5e-3
        eps_def = self.epsilon_kappa * float(np.sqrt(max(0.0, median_r)))
        eps_def = float(np.clip(eps_def, self.epsilon_bounds[0], self.epsilon_bounds[1]))
        self.epsilon_default = eps_def

        # Parameter count (per layer then total)
        per_layer = self.n_edges_A + self.n_edges_PT + 1 + 1 + self.n_edges_B + 1 + 1
        self.n_params = self.L * per_layer

        # Provide a suggested default parameter vector for external optimizers
        self.default_params = self._build_default_params()

    def _build_perfect_matchings(self, Ns: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        edges_A = [(i, i + 1) for i in range(0, Ns - 1, 2)]
        edges_B = [(i, i + 1) for i in range(1, Ns - 1, 2)]
        return edges_A, edges_B

    def _build_jastrow_banks(self) -> Tuple[np.ndarray, np.ndarray]:
        occ_pairs = max(0, min(self.Ns, self.n_electrons // 2))
        u1 = np.zeros(self.Ns, dtype=float)
        if occ_pairs > 0:
            u1[:occ_pairs] = 1.0
        if occ_pairs < self.Ns:
            u1[occ_pairs:] = -1.0
        u1 = u1 / (np.linalg.norm(u1) if np.linalg.norm(u1) > 0 else 1.0)
        idx = np.arange(self.Ns, dtype=float)
        if self.Ns > 1:
            u2 = np.sin(np.pi * (idx + 0.5) / float(self.Ns))
        else:
            u2 = np.array([1.0], dtype=float)
        u2 = u2 / (np.linalg.norm(u2) if np.linalg.norm(u2) > 0 else 1.0)
        return u1, u2

    def _expand_to_spin(self, u_spatial: np.ndarray) -> np.ndarray:
        rep = np.repeat(u_spatial, 2)
        norm = np.linalg.norm(rep)
        return rep / norm if norm > 0 else rep

    def _spatial_pair_to_spin(self, p: int, q: int) -> Tuple[int, int, int, int]:
        return 2 * p, 2 * p + 1, 2 * q, 2 * q + 1

    def _apply_fsn_xy(self, p: int, q: int, beta: float) -> None:
        # Exact XY via matchgate primitive
        pa, pb, qa, qb = self._spatial_pair_to_spin(p, q)
        phi = -2.0 * beta  # IsingXY(phi) = exp(i phi/4 (XX+YY)) -> match exp(-i (beta/2)(XX+YY))
        qml.IsingXY(phi=phi, wires=[pa, qa])
        qml.IsingXY(phi=phi, wires=[pb, qb])

    def _apply_fsn_trotter(self, p: int, q: int, beta: float, m: int) -> None:
        # Strang splitting for exp(-i (beta/2)(XX+YY)) using PauliRot
        pa, pb, qa, qb = self._spatial_pair_to_spin(p, q)
        def step(w0: int, w1: int) -> None:
            # Each step: e^{-i (beta/(4m)) XX} e^{-i (beta/(2m)) YY} e^{-i (beta/(4m)) XX}
            a_theta = beta / (2.0 * m)   # PauliRot(theta, 'XX') -> exp(-i theta/2 XX) so theta=beta/(2m) gives a=beta/(4m)
            b_theta = beta / m           # theta=beta/m gives b=beta/(2m)
            qml.PauliRot(theta=a_theta, pauli_word="XX", wires=[w0, w1])
            qml.PauliRot(theta=b_theta, pauli_word="YY", wires=[w0, w1])
            qml.PauliRot(theta=a_theta, pauli_word="XX", wires=[w0, w1])
        for _ in range(m):
            step(0 + pa, 0 + qa)
            step(0 + pb, 0 + qb)

    def _apply_fsn_mixer(self, edges_spatial: List[Tuple[int, int]], betas: List[float]) -> None:
        for (beta, (p, q)) in zip(betas, edges_spatial):
            if self.synthesis == "trotter":
                self._apply_fsn_trotter(p=p, q=q, beta=beta, m=self.trotter_steps)
            else:
                self._apply_fsn_xy(p=p, q=q, beta=beta)

    def _apply_pair_transfer_edges(self, kappas: List[float], edges_spatial: List[Tuple[int, int]]) -> None:
        for (kappa, (p, q)) in zip(kappas, edges_spatial):
            pa, pb, qa, qb = self._spatial_pair_to_spin(p, q)
            qml.DoubleExcitation(phi=kappa, wires=[pa, pb, qa, qb])

    def _apply_rank1_jastrow(self, theta: float, coeffs_spin: np.ndarray) -> None:
        pairs: List[Tuple[int, int]] = []
        n = self.n_spin_orbitals
        for i in range(n):
            ci = float(coeffs_spin[i])
            if ci == 0.0:
                continue
            for j in range(i + 1, n):
                cj = float(coeffs_spin[j])
                if cj == 0.0:
                    continue
                pairs.append((i, j))
        if not pairs:
            return
        # Partition into groups (commuting reordering)
        G = max(1, self.jastrow_groups)
        for g in range(G):
            for idx, (i, j) in enumerate(pairs):
                if idx % G != g:
                    continue
                phi = 4.0 * theta * float(coeffs_spin[i]) * float(coeffs_spin[j])
                qml.IsingZZ(phi=phi, wires=[i, j])

    def _apply_kicker(self, epsilon: float) -> None:
        # PT(+eps) -> J1(+eps) -> PT(-eps) -> J1(-eps)
        k_list = [epsilon] * self.n_edges_A
        self._apply_pair_transfer_edges(kappas=k_list, edges_spatial=self.edges_A_spatial)
        self._apply_rank1_jastrow(theta=epsilon, coeffs_spin=self.u1_spin)
        k_list_m = [-epsilon] * self.n_edges_A
        self._apply_pair_transfer_edges(kappas=k_list_m, edges_spatial=self.edges_A_spatial)
        self._apply_rank1_jastrow(theta=-epsilon, coeffs_spin=self.u1_spin)

    def _prepare_hf(self) -> None:
        occ = np.zeros(self.n_spin_orbitals, dtype=int)
        if self.n_electrons > 0:
            occ[: self.n_electrons] = 1
        qml.BasisState(state=occ, wires=list(range(self.n_spin_orbitals)))

    def _build_default_params(self) -> np.ndarray:
        # High-quality defaults guided by design: modest FSN mixing, small PT, meaningful Jastrow, echo epsilon
        betaA_val = 0.20
        betaB_val = 0.15
        kappa_val = 0.10
        theta1_val = 0.12
        lam_val = 0.50
        theta2_val = 0.08
        eps_val = float(self.epsilon_default)

        layer_vec: List[float] = []
        # per layer layout
        # beta_A (nA)
        layer_vec.extend([betaA_val] * self.n_edges_A)
        # kappa over all PT edges (A then B)
        layer_vec.extend([kappa_val] * self.n_edges_A)
        layer_vec.extend([kappa_val] * self.n_edges_B)
        # theta1
        layer_vec.append(theta1_val)
        # lambda
        layer_vec.append(lam_val)
        # beta_B (nB)
        layer_vec.extend([betaB_val] * self.n_edges_B)
        # theta2
        layer_vec.append(theta2_val)
        # epsilon
        layer_vec.append(eps_val)

        return np.array(layer_vec * self.L, dtype=float)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-BE-2J-FSN+K (v3) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened parameter vector of length self.n_params.
                Note:
                    Do not reassign or modify `params`; access by index only.
        """
        # 1) Prepare HF reference
        self._prepare_hf()

        # 2) Apply L layers
        idx = 0
        for _ in range(self.L):
            # beta_A
            betaA = [params[idx + k] for k in range(self.n_edges_A)]
            idx += self.n_edges_A
            # kappa over PT edges: first A then B
            kappaA = [params[idx + k] for k in range(self.n_edges_A)]
            idx += self.n_edges_A
            kappaB = [params[idx + k] for k in range(self.n_edges_B)]
            idx += self.n_edges_B
            # theta1
            theta1 = params[idx]
            idx += 1
            # lambda
            lam = params[idx]
            idx += 1
            # beta_B
            betaB = [params[idx + k] for k in range(self.n_edges_B)]
            idx += self.n_edges_B
            # theta2
            theta2 = params[idx]
            idx += 1
            # epsilon
            epsilon = params[idx]
            idx += 1

            # U_FSN on matching A
            if self.n_edges_A > 0:
                self._apply_fsn_mixer(self.edges_A_spatial, betaA)

            # Kicker
            self._apply_kicker(epsilon)

            # U_PT(kappa) on both matchings
            if self.n_edges_A > 0:
                self._apply_pair_transfer_edges(kappas=kappaA, edges_spatial=self.edges_A_spatial)
            if self.n_edges_B > 0:
                self._apply_pair_transfer_edges(kappas=kappaB, edges_spatial=self.edges_B_spatial)

            # J1
            self._apply_rank1_jastrow(theta=theta1, coeffs_spin=self.u1_spin)

            # U_PT(-lambda * kappa)
            if self.n_edges_A > 0:
                self._apply_pair_transfer_edges(kappas=[-lam * k for k in kappaA], edges_spatial=self.edges_A_spatial)
            if self.n_edges_B > 0:
                self._apply_pair_transfer_edges(kappas=[-lam * k for k in kappaB], edges_spatial=self.edges_B_spatial)

            # U_FSN' on matching B
            if self.n_edges_B > 0:
                self._apply_fsn_mixer(self.edges_B_spatial, betaB)

            # J2
            self._apply_rank1_jastrow(theta=theta2, coeffs_spin=self.u2_spin)

        # No measurements here; expectation evaluation handled externally
