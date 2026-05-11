from typing import Optional, List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2SigmaPiUG1JAnsatz(BaseVQEAnsatz):
    """S2-σπ-UG1-J with Practical Budgeting, State-Aware S·S (static policy), and Safe Pruning hooks.

    Design goals realized in code:
    - Size-independent parameterization: total number of trainable parameters depends only on
      constants (layers, k_ref), not on the number of qubits.
    - σ/π sectorization by default (even spatial orbitals -> σ, odd -> π), with σσ, ππ, and σπ
      grouped couplings. Parameters are shared within each group.
    - UG1 chains per spin (Givens-style exchanges via SingleExcitation) and global Jastrow ZZ.
    - AB layers with per-layer scalars for exchange, Jastrow, and S·S upgrades.
    - Sparse S·S upgrades: a small number of edges per group with shared strength.

    Hyperparameters (defaults chosen for accuracy and stability):
        layers (int): number of AB-like macro-layers (A,B,...) with per-layer scalars. Default: 2.
        k_ref (int): number of seed occupied->virtual geminal pairs. Default: 2.
        k_ss_per_group (int): number of S·S-upgraded edges per group (σσ, ππ, σπ). Default: 1.
        ss_trotter_steps (int): repeat count for S·S pair upgrades (mimics simple Trotter). Default: 1.

    Parameter layout (size-independent):
        params = [
          seed_theta[k_ref], seed_phi[k_ref],
          theta_chain,                       # UG chain angle (shared)
          theta_sigma, theta_pi, theta_sigpi,# group exchange bases
          s_theta_layer[layers],             # per-layer exchange scalars
          lambda_mag_base, lambda_far_base,  # Jastrow bases
          alpha_sigma, alpha_pi, alpha_sigpi,# S·S group bases
          s_lambda_layer[layers],            # per-layer Jastrow scalars
          s_alpha_layer[layers],             # per-layer S·S scalars
        ]

    Total number of parameters:
        n_params = 2*k_ref + 9 + 3*layers
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        *,
        layers: int = 2,
        k_ref: int = 2,
        k_ss_per_group: int = 1,
        ss_trotter_steps: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Active space introspection (safe getters only)
        so = self.hamiltonian.get_active_spin_orbitals()
        if so is None or so <= 0:
            so = self.n_qubits
        self.n_spin_orb = min(self.n_qubits, so)
        self.n_spatial = max(1, self.n_spin_orb // 2)

        ae = self.hamiltonian.get_active_electrons()
        if ae is None or ae <= 0:
            ae = self.hamiltonian.get_electrons()
        self.n_elec = int(ae) if ae is not None else min(self.n_spin_orb, 2)
        self.n_elec = max(0, min(self.n_elec, self.n_spin_orb))

        # Layer count and S·S step repeat (static policy; no mid-circuit adaptivity)
        self.layers = max(1, int(layers))
        self.k_ref = max(0, int(k_ref))
        self.k_ss_per_group = max(0, int(k_ss_per_group))
        self.ss_trotter_steps = max(1, int(ss_trotter_steps))

        # Precompute spatial index sets and pair lists
        self.sigma_set: List[int] = [p for p in range(self.n_spatial) if p % 2 == 0]
        self.pi_set: List[int] = [p for p in range(self.n_spatial) if p % 2 == 1]
        if len(self.sigma_set) == 0:
            self.sigma_set = list(range(self.n_spatial))
        # Pairs by type
        self.pairs_all: List[Tuple[int, int]] = [(p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)]
        self.pairs_nn: List[Tuple[int, int]] = [(p, p + 1) for p in range(self.n_spatial - 1)]
        self.sigma_sigma_pairs: List[Tuple[int, int]] = [(self.sigma_set[i], self.sigma_set[i + 1]) for i in range(max(0, len(self.sigma_set) - 1))]
        self.pi_pi_pairs: List[Tuple[int, int]] = [(self.pi_set[i], self.pi_set[i + 1]) for i in range(max(0, len(self.pi_set) - 1))]
        # σπ nearest cross pairs, sorted by distance
        cross_candidates: List[Tuple[int, int, int]] = []
        for p in self.sigma_set:
            if len(self.pi_set) == 0:
                break
            q_best = min(self.pi_set, key=lambda q: abs(q - p))
            cross_candidates.append((abs(q_best - p), min(p, q_best), max(p, q_best)))
        cross_candidates = sorted(set(cross_candidates), key=lambda x: (x[0], x[1], x[2]))
        self.sigma_pi_pairs: List[Tuple[int, int]] = [(a, b) for (_, a, b) in cross_candidates]

        # Select sparse S·S edges per group
        def take_k(pairs: List[Tuple[int, int]], k: int) -> List[Tuple[int, int]]:
            return pairs[: max(0, min(k, len(pairs)))]

        self.ss_pairs_sigma = take_k(self.sigma_sigma_pairs, self.k_ss_per_group)
        self.ss_pairs_pi = take_k(self.pi_pi_pairs, self.k_ss_per_group)
        self.ss_pairs_sigpi = take_k(self.sigma_pi_pairs, self.k_ss_per_group)

        # Parameter count (independent of number of qubits)
        # 2*k_ref + 1 (theta_chain) + 3 (group thetas) + L (s_theta)
        # + 2 (lambda bases) + 3 (alpha groups) + L (s_lambda) + L (s_alpha)
        self.n_params = 2 * self.k_ref + 9 + 3 * self.layers

    # ---------------------- helper utilities ----------------------
    def _wire(self, p: int, spin: int) -> Optional[int]:
        w = 2 * p + spin
        return w if 0 <= w < self.n_spin_orb else None

    def _apply_exchange_pair(self, p: int, q: int, phi) -> None:
        pu, qu = self._wire(p, 0), self._wire(q, 0)
        pd, qd = self._wire(p, 1), self._wire(q, 1)
        if pu is not None and qu is not None:
            qml.SingleExcitation(phi=phi, wires=[pu, qu])
        if pd is not None and qd is not None:
            qml.SingleExcitation(phi=phi, wires=[pd, qd])

    def _apply_jastrow_pair(self, p: int, q: int, lam) -> None:
        pu, qu = self._wire(p, 0), self._wire(q, 0)
        pd, qd = self._wire(p, 1), self._wire(q, 1)
        if pu is not None and qu is not None:
            qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[pu, qu])
        if pd is not None and qd is not None:
            qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[pd, qd])

    def _apply_ss_pair(self, p: int, q: int, alpha) -> None:
        # Heisenberg-like per spin: exp(-i (alpha/4)(XX+YY+ZZ)) -> PauliRot with theta=alpha/2 on each axis
        th = 0.5 * alpha
        pu, qu = self._wire(p, 0), self._wire(q, 0)
        pd, qd = self._wire(p, 1), self._wire(q, 1)
        if pu is not None and qu is not None:
            qml.PauliRot(theta=th, pauli_word="XX", wires=[pu, qu])
            qml.PauliRot(theta=th, pauli_word="YY", wires=[pu, qu])
            qml.PauliRot(theta=th, pauli_word="ZZ", wires=[pu, qu])
        if pd is not None and qd is not None:
            qml.PauliRot(theta=th, pauli_word="XX", wires=[pd, qd])
            qml.PauliRot(theta=th, pauli_word="YY", wires=[pd, qd])
            qml.PauliRot(theta=th, pauli_word="ZZ", wires=[pd, qd])

    def _prepare_hf(self) -> None:
        # Fill lowest-energy spin orbitals according to electron count
        for w in range(min(self.n_elec, self.n_spin_orb)):
            qml.PauliX(wires=w)

    # --------------------------- main circuit ---------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-σπ-UG1-J ansatz with shared parameters and AB-layer scalars.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with shape (n_params,).
        """
        # 0) Reference state
        self._prepare_hf()

        # 1) Unpack parameters
        idx = 0
        seed_theta = [params[idx + k] for k in range(self.k_ref)]
        idx += self.k_ref
        seed_phi = [params[idx + k] for k in range(self.k_ref)]
        idx += self.k_ref
        theta_chain = params[idx]; idx += 1
        theta_sigma = params[idx]; idx += 1
        theta_pi = params[idx]; idx += 1
        theta_sigpi = params[idx]; idx += 1
        s_theta_layers = [params[idx + k] for k in range(self.layers)]
        idx += self.layers
        lambda_mag_base = params[idx]; idx += 1
        lambda_far_base = params[idx]; idx += 1
        alpha_sigma = params[idx]; idx += 1
        alpha_pi = params[idx]; idx += 1
        alpha_sigpi = params[idx]; idx += 1
        s_lambda_layers = [params[idx + k] for k in range(self.layers)]
        idx += self.layers
        s_alpha_layers = [params[idx + k] for k in range(self.layers)]
        idx += self.layers
        # idx should equal self.n_params

        # 2) Seed geminal excitations and on-site pair ZZ
        nocc_sp = max(0, min(self.n_spatial, self.n_elec // 2))
        for k in range(self.k_ref):
            if nocc_sp == 0 or self.n_spatial - nocc_sp <= 0:
                break
            i = min(k, max(0, nocc_sp - 1))
            a = nocc_sp + k
            if a >= self.n_spatial:
                a = self.n_spatial - 1
                if a == i:
                    continue
            self._apply_exchange_pair(i, a, seed_theta[k])
            iu, idn = self._wire(i, 0), self._wire(i, 1)
            au, adn = self._wire(a, 0), self._wire(a, 1)
            if iu is not None and idn is not None:
                qml.PauliRot(theta=seed_phi[k], pauli_word="ZZ", wires=[iu, idn])
            if au is not None and adn is not None:
                qml.PauliRot(theta=seed_phi[k], pauli_word="ZZ", wires=[au, adn])

        # 3) UG^up, UG^down nearest-neighbor chains (shared theta)
        for (p, q) in self.pairs_nn:
            self._apply_exchange_pair(p, q, theta_chain)

        # 4) Initial global Jastrow (distance-binned)
        for (p, q) in self.pairs_all:
            if q - p == 1:
                self._apply_jastrow_pair(p, q, lambda_mag_base)
            else:
                self._apply_jastrow_pair(p, q, lambda_far_base)

        # 5) AB-like layers: grouped exchanges, sparse S·S upgrades, per-layer Jastrow
        for l in range(self.layers):
            st = s_theta_layers[l]
            sl = s_lambda_layers[l]
            sa = s_alpha_layers[l]

            # Grouped exchanges (σσ, ππ, σπ). SingleExcitation(phi) = exp(-i phi/2 (XX+YY)).
            phi_sigma = 0.5 * st * theta_sigma
            phi_pi = 0.5 * st * theta_pi
            phi_sigpi = 0.5 * st * theta_sigpi

            for (p, q) in self.sigma_sigma_pairs:
                self._apply_exchange_pair(p, q, phi_sigma)
            for (p, q) in self.pi_pi_pairs:
                self._apply_exchange_pair(p, q, phi_pi)
            for (p, q) in self.sigma_pi_pairs:
                self._apply_exchange_pair(p, q, phi_sigpi)

            # Sparse S·S upgrades (repeat ss_trotter_steps to emulate simple Trotter depth)
            alpha_sigma_eff = sa * alpha_sigma
            alpha_pi_eff = sa * alpha_pi
            alpha_sigpi_eff = sa * alpha_sigpi
            for _ in range(self.ss_trotter_steps):
                for (p, q) in self.ss_pairs_sigma:
                    self._apply_ss_pair(p, q, alpha_sigma_eff)
                for (p, q) in self.ss_pairs_pi:
                    self._apply_ss_pair(p, q, alpha_pi_eff)
                for (p, q) in self.ss_pairs_sigpi:
                    self._apply_ss_pair(p, q, alpha_sigpi_eff)

            # Per-layer Jastrow refresh
            for (p, q) in self.pairs_all:
                if q - p == 1:
                    self._apply_jastrow_pair(p, q, sl * lambda_mag_base)
                else:
                    self._apply_jastrow_pair(p, q, sl * lambda_far_base)

        # End: no measurements here
        return None
