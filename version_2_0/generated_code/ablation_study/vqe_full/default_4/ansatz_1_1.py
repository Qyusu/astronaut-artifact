from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional


class SACASUNJEchoGemV20(BaseVQEAnsatz):
    """SA-CAS-UNJ-EchoGem v2.0 ansatz.

    Spin-adapted, CAS-focused UNJ with echoed micro-layers and optional sparse
    CAS-external bridges. Spin-summed generators commute with S^2 by construction.

    Hyperparameters are chosen to provide strong default accuracy while remaining
    device- and system-size agnostic.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        n_layers (int, optional): number of echoed UNJ layers L. Defaults to 2.
        cas_size (Optional[int], optional): number of spatial orbitals in CAS. If None,
            it is set to min(n_spatial, max(nelec_pairs + 2, 2)). Defaults to None.
        k_ref (Optional[int], optional): number of geminal reference (occupied-virtual)
            pairs in the augmented seed. If None, set to min(nelec_pairs_in_CAS,
            virt_pairs_in_CAS). Defaults to None.
        include_seed (bool, optional): include augmented geminal + Jastrow seed. Defaults to True.
        include_bridges (bool, optional): include sparse CAS-external bridges. Defaults to True.
        bridge_groups (int, optional): number of bridge parameter groups B_br per layer.
            Each group shares parameters across a simple CAS-to-external pairing pattern.
            Defaults to 1.

    Notes:
        - Wires assume interleaved spin ordering per spatial orbital: (p↑, p↓) -> (2p, 2p+1).
        - The ansatz is independent of the absolute number of qubits; it adapts CAS size
          and patterns from the Hamiltonian metadata.
        - No measurements are performed here; the outer workflow defines expectations.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        cas_size: Optional[int] = None,
        k_ref: Optional[int] = None,
        include_seed: bool = True,
        include_bridges: bool = True,
        bridge_groups: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic system info (strictly via allowed getters)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        nelec_total: int = int(self.hamiltonian.get_electrons())

        # Derived structure
        self.n_spatial: int = max(0, self.n_qubits // 2)
        self.nelec_pairs_total: int = max(0, nelec_total // 2)

        # Hyperparameters with robust defaults
        self.n_layers: int = max(0, int(n_layers))
        # Default CAS: expand around doubly occupied pairs with +2 buffer if available
        if cas_size is None:
            default_cas = min(self.n_spatial, max(self.nelec_pairs_total + 2, 2))
            self.cas_size: int = int(default_cas)
        else:
            self.cas_size = int(max(0, min(cas_size, self.n_spatial)))

        self.include_seed: bool = bool(include_seed)
        self.include_bridges: bool = bool(include_bridges)
        self.bridge_groups: int = int(max(0, bridge_groups))

        # CAS partitions and reference-pair count
        occ_pairs_in_cas: int = min(self.nelec_pairs_total, self.cas_size)
        virt_pairs_in_cas: int = max(0, self.cas_size - occ_pairs_in_cas)
        if k_ref is None:
            self.k_ref: int = int(max(0, min(occ_pairs_in_cas, virt_pairs_in_cas)))
        else:
            self.k_ref = int(max(0, min(k_ref, min(occ_pairs_in_cas, virt_pairs_in_cas))))

        # Precompute pairing structures used by the circuit
        # Seed geminal pairs: (i_k, a_k) within CAS, pairing lowest occ with lowest virt
        self.seed_pairs: List[Tuple[int, int]] = [
            (k, occ_pairs_in_cas + k) for k in range(self.k_ref)
        ]

        # Echoed UNJ brickwork matchings per layer within the CAS
        self.matchings: List[List[Tuple[int, int]] ] = []  # M_l
        for l in range(self.n_layers):
            start = l % 2
            pairs_l: List[Tuple[int, int]] = []
            for p in range(start, max(0, self.cas_size - 1), 2):
                q = p + 1
                if q < self.cas_size:
                    pairs_l.append((p, q))
            self.matchings.append(pairs_l)

        # Density-density pairs within CAS; align with matchings (lightweight choice)
        self.cas_dd_pairs: List[List[Tuple[int, int]] ] = [list(pairs) for pairs in self.matchings]

        # Bridge edge groups between CAS and external orbitals (if any)
        self.ext_size: int = max(0, self.n_spatial - self.cas_size)
        self.bridge_edge_groups: List[List[Tuple[int, int]]] = []
        if self.include_bridges and self.ext_size > 0 and self.bridge_groups > 0:
            for b in range(self.bridge_groups):
                edges_b: List[Tuple[int, int]] = []
                for p in range(self.cas_size):
                    q = self.cas_size + ((p + b) % self.ext_size)
                    edges_b.append((p, q))
                self.bridge_edge_groups.append(edges_b)
        else:
            self.bridge_edge_groups = []

        # Count parameters
        seed_param_count = 0
        if self.include_seed:
            # per seed pair: theta_k, phi_k, chi_k
            seed_param_count = 3 * len(self.seed_pairs)

        layer_param_count = 0
        for l in range(self.n_layers):
            m_l = len(self.matchings[l])              # θ per exchange pair
            e_l = len(self.cas_dd_pairs[l])          # λ per density-density pair
            g_l = self.cas_size                       # γ per spatial CAS orbital
            b_l = 2 * len(self.bridge_edge_groups)    # Θ_b and Λ_b, shared per group
            layer_param_count += (m_l + e_l + g_l + b_l)

        self.n_params = seed_param_count + layer_param_count

    # --- Helper wire/resolution utilities ---
    def _w_up(self, p: int) -> int:
        return 2 * p

    def _w_dn(self, p: int) -> int:
        return 2 * p + 1

    def _apply_exchange(self, w1: int, w2: int, angle: qml.numpy.ndarray) -> None:
        # exp(-i angle/2 X⊗X) exp(-i angle/2 Y⊗Y) = exp(-i angle/2 (XX+YY))
        qml.IsingXX(phi=angle, wires=[w1, w2])
        qml.IsingYY(phi=angle, wires=[w1, w2])

    def _apply_spatial_density_density(self, p: int, q: int, lam: qml.numpy.ndarray) -> None:
        # e^{-i lam n̄_p n̄_q} with n̄_p = n_{p↑}+n_{p↓}
        # Implement as product over spin combinations, each e^{-i lam n_pσ n_qτ}
        # For each two-qubit term use: RZ(-lam/2) on each + IsingZZ(lam/2) (global phase ignored)
        for sp in (0, 1):
            for sq in (0, 1):
                wp = self._w_up(p) if sp == 0 else self._w_dn(p)
                wq = self._w_up(q) if sq == 0 else self._w_dn(q)
                qml.RZ(phi=-lam / 2.0, wires=wp)
                qml.RZ(phi=-lam / 2.0, wires=wq)
                qml.IsingZZ(phi=lam / 2.0, wires=[wp, wq])

    def _apply_onsite_spin_phase(self, p: int, gamma: qml.numpy.ndarray) -> None:
        # e^{-i/2 gamma (Z_{p↑}+Z_{p↓})} = RZ(gamma) on each spin
        qml.RZ(phi=gamma, wires=self._w_up(p))
        qml.RZ(phi=gamma, wires=self._w_dn(p))

    def _apply_seed_pair(self, i_p: int, a_p: int, theta: qml.numpy.ndarray, phi: qml.numpy.ndarray, chi: qml.numpy.ndarray) -> None:
        # Spin-summed excitation exchange between (i, a) for both spins
        self._apply_exchange(self._w_up(i_p), self._w_up(a_p), theta)
        self._apply_exchange(self._w_dn(i_p), self._w_dn(a_p), theta)
        # On-site ZZ within each spatial orbital (spin-up/down coupling)
        qml.IsingZZ(phi=phi, wires=[self._w_up(i_p), self._w_dn(i_p)])
        qml.IsingZZ(phi=phi, wires=[self._w_up(a_p), self._w_dn(a_p)])
        # Spatial density-density between orbitals i and a
        self._apply_spatial_density_density(i_p, a_p, chi)

    def _prepare_reference(self) -> None:
        # Default: Hartree-Fock-like determinant (fill lowest spin orbitals)
        occ = min(self.n_qubits, 2 * self.nelec_pairs_total)
        # If odd electron, fill one additional spin-orbital (alpha) by default
        if (self.hamiltonian.get_electrons() % 2) == 1 and occ < self.n_qubits:
            occ += 1
        bits = qml.numpy.zeros(shape=(self.n_qubits,), dtype=int)
        if occ > 0:
            bits[:occ] = 1
        qml.BasisState(state=bits, wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SA-CAS-UNJ-EchoGem v2.0 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened parameter vector of length self.n_params.
                Ordering:
                  - Seed (if enabled): for each (i_k,a_k): [theta_k, phi_k, chi_k]
                  - For layers l=0..L-1:
                      * Exchange θ for each (P,Q) in matching M_l
                      * Density λ for each (P,Q) in E_l (aligned to M_l)
                      * On-site γ for each P in CAS (P=0..cas_size-1)
                      * Bridges (per group b): [Θ_b, Λ_b]
        """
        # 1) Prepare reference state
        self._prepare_reference()

        # 2) Parameter cursor
        idx = 0

        # 3) Augmented geminal + Jastrow seed (optional)
        if self.include_seed and len(self.seed_pairs) > 0:
            for (i_p, a_p) in self.seed_pairs:
                theta_k = params[idx]; idx += 1
                phi_k = params[idx]; idx += 1
                chi_k = params[idx]; idx += 1
                self._apply_seed_pair(i_p=i_p, a_p=a_p, theta=theta_k, phi=phi_k, chi=chi_k)

        # 4) Echoed UNJ layers
        for l in range(self.n_layers):
            # 4.a) Forward half-exchange for each pair (echo prefix)
            thetas_layer: List[qml.numpy.ndarray] = []
            for (p, q) in self.matchings[l]:
                theta_pq = params[idx]; idx += 1
                thetas_layer.append(theta_pq)
                half = theta_pq / 2.0
                # spin-up
                self._apply_exchange(self._w_up(p), self._w_up(q), half)
                # spin-down
                self._apply_exchange(self._w_dn(p), self._w_dn(q), half)

            # 4.b) Density-density within CAS for designated pairs
            for (p, q) in self.cas_dd_pairs[l]:
                lam_pq = params[idx]; idx += 1
                self._apply_spatial_density_density(p, q, lam_pq)

            # 4.c) Reverse half-exchange (echo suffix)
            for (theta_pq, (p, q)) in zip(thetas_layer, self.matchings[l]):
                half = -theta_pq / 2.0
                self._apply_exchange(self._w_up(p), self._w_up(q), half)
                self._apply_exchange(self._w_dn(p), self._w_dn(q), half)

            # 4.d) On-site spin-preserving Z phases across CAS
            for p in range(self.cas_size):
                gamma_p = params[idx]; idx += 1
                self._apply_onsite_spin_phase(p, gamma_p)

            # 4.e) Sparse bridges between CAS and external space (group-shared params)
            if len(self.bridge_edge_groups) > 0:
                for edges_b in self.bridge_edge_groups:
                    theta_b = params[idx]; idx += 1
                    lam_b = params[idx]; idx += 1
                    for (p, q) in edges_b:
                        # exchange (spin-summed)
                        self._apply_exchange(self._w_up(p), self._w_up(q), theta_b)
                        self._apply_exchange(self._w_dn(p), self._w_dn(q), theta_b)
                        # density-density (spin-summed)
                        self._apply_spatial_density_density(p, q, lam_b)

        # End of circuit. No measurements here.
