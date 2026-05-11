from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional


class S2PairedCASHVADoubleEchoV3(BaseVQEAnsatz):
    """S2-Paired-CAS-HVA-DoubleEcho-v3 (mapping- and measurement-aware).

    Spin-adapted paired-CAS HVA with double-echo structure (A/B sublayers),
    augmented geminal seed, and optional sparse CAS–external bridge blocks.
    The ansatz preserves total spin by tying spin-up/down parameters.

    Defaults are chosen for strong accuracy on small-to-medium CAS while remaining
    qubit-count agnostic and hardware-friendly.

    Args:
        device: wrapped quantum device
        hamiltonian: MolecularHamiltonian wrapper (use only allowed getters)
        n_cycles: number of echo cycles; each cycle contains A then B sublayers. Default: 2
        cas_size: number of spatial orbitals in CAS. If None, set to min(n_spatial, max(nelec_pairs+2, 2)).
        include_seed: include augmented geminal + on-site ZZ seed. Default: True
        k_ref: number of seed (occupied, virtual) spatial-orbital pairs. If None, set to
            min(occ_pairs_in_cas, virt_pairs_in_cas). Default: None
        include_onsite_in_layers: include on-site spin-preserving Z phases inside each sublayer. Default: True
        include_bridges: include CAS–external sparse bridge blocks (after cycles). Default: True
        bridge_groups: number of bridge edge groups; each shares a pair of parameters (Theta, Lambda). Default: 1

    Notes:
        - Wires assume interleaved spin ordering per spatial orbital: (p↑, p↓) -> (2p, 2p+1).
        - No measurements appear in this circuit; outer workflow handles expectations.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_cycles: int = 2,
        cas_size: Optional[int] = None,
        include_seed: bool = True,
        k_ref: Optional[int] = None,
        include_onsite_in_layers: bool = True,
        include_bridges: bool = True,
        bridge_groups: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System info (strictly via allowed getters)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        nelec_total: int = int(self.hamiltonian.get_electrons())

        # Derived counts
        self.n_spatial: int = max(0, self.n_qubits // 2)
        self.nelec_pairs_total: int = max(0, nelec_total // 2)

        # Hyperparameters
        self.n_cycles: int = max(0, int(n_cycles))
        self.include_seed: bool = bool(include_seed)
        self.include_onsite_in_layers: bool = bool(include_onsite_in_layers)
        self.include_bridges: bool = bool(include_bridges)
        self.bridge_groups: int = int(max(0, bridge_groups))

        # Default CAS size: expand closed-shell region by +2 if possible
        if cas_size is None:
            default_cas = min(self.n_spatial, max(self.nelec_pairs_total + 2, 2))
            self.cas_size: int = int(default_cas)
        else:
            self.cas_size = int(max(0, min(cas_size, self.n_spatial)))

        # Occ/virt counts within CAS
        occ_pairs_in_cas: int = min(self.nelec_pairs_total, self.cas_size)
        virt_pairs_in_cas: int = max(0, self.cas_size - occ_pairs_in_cas)

        # Seed pair count default
        if k_ref is None:
            self.k_ref: int = int(max(0, min(occ_pairs_in_cas, virt_pairs_in_cas)))
        else:
            self.k_ref = int(max(0, min(k_ref, min(occ_pairs_in_cas, virt_pairs_in_cas))))

        # Build pairing structures
        # Seed pair list: pair kth occupied with kth virtual inside CAS
        self.seed_pairs: List[Tuple[int, int]] = [
            (k, occ_pairs_in_cas + k) for k in range(self.k_ref)
        ]

        # Double-echo HVA matchings (A: even pairs, B: odd pairs)
        self.matching_A: List[Tuple[int, int]] = []
        self.matching_B: List[Tuple[int, int]] = []
        for p in range(0, max(0, self.cas_size - 1), 2):
            self.matching_A.append((p, p + 1))
        for p in range(1, max(0, self.cas_size - 1), 2):
            self.matching_B.append((p, p + 1))

        # CAS density-density pairs aligned to matchings (for echo Jastrow)
        self.dd_pairs_A: List[Tuple[int, int]] = list(self.matching_A)
        self.dd_pairs_B: List[Tuple[int, int]] = list(self.matching_B)

        # Bridge edges (CAS to external) grouped with shared params per group, applied once after cycles
        self.ext_size: int = max(0, self.n_spatial - self.cas_size)
        self.bridge_edge_groups: List[List[Tuple[int, int]]] = []
        if self.include_bridges and self.ext_size > 0 and self.bridge_groups > 0:
            for b in range(self.bridge_groups):
                edges_b: List[Tuple[int, int]] = []
                for p in range(self.cas_size):
                    q = self.cas_size + ((p + b) % self.ext_size)
                    edges_b.append((p, q))
                self.bridge_edge_groups.append(edges_b)

        # Parameter count
        seed_param_count = 0
        if self.include_seed:
            # per seed pair: [theta_seed, phi_seed]
            seed_param_count = 2 * len(self.seed_pairs)

        # Per-cycle counts
        mA = len(self.matching_A)
        mB = len(self.matching_B)
        onsite_block = self.cas_size if self.include_onsite_in_layers else 0
        per_cycle = (mA + mB) + (mA + mB) + (2 * onsite_block)  # exchanges + dd + onsite (A and B)

        bridge_param_count = 0
        if len(self.bridge_edge_groups) > 0:
            bridge_param_count = 2 * len(self.bridge_edge_groups)  # [Theta_b, Lambda_b] shared per group

        self.n_params = seed_param_count + self.n_cycles * per_cycle + bridge_param_count

    # ---------------------- helper wire utilities ----------------------
    def _w_up(self, p: int) -> int:
        return 2 * p

    def _w_dn(self, p: int) -> int:
        return 2 * p + 1

    # ---------------------- primitive unitaries ------------------------
    def _apply_exchange(self, w1: int, w2: int, angle: qml.numpy.ndarray) -> None:
        # exp(-i angle/2 (XX+YY)) via IsingXX, IsingYY with same angle
        qml.IsingXX(phi=angle, wires=[w1, w2])
        qml.IsingYY(phi=angle, wires=[w1, w2])

    def _apply_spatial_density_density(self, p: int, q: int, lam: qml.numpy.ndarray) -> None:
        # Spin-summed e^{-i lam n̄_p n̄_q}; decompose into four spin combinations
        for sp in (0, 1):
            for sq in (0, 1):
                wp = self._w_up(p) if sp == 0 else self._w_dn(p)
                wq = self._w_up(q) if sq == 0 else self._w_dn(q)
                qml.RZ(phi=-lam / 2.0, wires=wp)
                qml.RZ(phi=-lam / 2.0, wires=wq)
                qml.IsingZZ(phi=lam / 2.0, wires=[wp, wq])

    def _apply_onsite_spin_phase(self, p: int, gamma: qml.numpy.ndarray) -> None:
        # e^{-i/2 gamma (Z_up + Z_dn)} equivalent to RZ(gamma) on both spins
        qml.RZ(phi=gamma, wires=self._w_up(p))
        qml.RZ(phi=gamma, wires=self._w_dn(p))

    def _apply_seed_pair(self, i_p: int, a_p: int, theta: qml.numpy.ndarray, phi: qml.numpy.ndarray) -> None:
        # Spin-summed exchange between occupied i and virtual a, plus on-site ZZ within each spatial orbital
        self._apply_exchange(self._w_up(i_p), self._w_up(a_p), theta)
        self._apply_exchange(self._w_dn(i_p), self._w_dn(a_p), theta)
        qml.IsingZZ(phi=phi, wires=[self._w_up(i_p), self._w_dn(i_p)])
        qml.IsingZZ(phi=phi, wires=[self._w_up(a_p), self._w_dn(a_p)])

    # ---------------------- reference preparation ----------------------
    def _prepare_reference(self) -> None:
        # Hartree-Fock-like determinant: fill lowest spin orbitals
        nelec = int(self.hamiltonian.get_electrons())
        occ = min(self.n_qubits, 2 * (nelec // 2))
        if (nelec % 2) == 1 and occ < self.n_qubits:
            occ += 1
        bits = qml.numpy.zeros(shape=(self.n_qubits,), dtype=int)
        if occ > 0:
            bits[:occ] = 1
        qml.BasisState(state=bits, wires=list(range(self.n_qubits)))

    # --------------------------- circuit -------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the S2-Paired-CAS-HVA-DoubleEcho-v3 circuit.

        Parameter ordering (flat vector):
            - Seed (if enabled): for each (i_k, a_k): [theta_seed_k, phi_seed_k]
            - For cycles t = 0..n_cycles-1:
                * A sublayer: exchange θ_A for each (p,q) in matching_A
                * A sublayer: density λ_A for each (p,q) in dd_pairs_A
                * A sublayer: onsite γ_A for each p in CAS (if enabled)
                * B sublayer: exchange θ_B for each (p,q) in matching_B
                * B sublayer: density λ_B for each (p,q) in dd_pairs_B
                * B sublayer: onsite γ_B for each p in CAS (if enabled)
            - Bridges (if any): for each group b: [Theta_b, Lambda_b] (applied once after cycles)
        """
        self._prepare_reference()

        idx = 0

        # Seed block
        if self.include_seed and len(self.seed_pairs) > 0:
            for (i_p, a_p) in self.seed_pairs:
                theta_k = params[idx]; idx += 1
                phi_k = params[idx]; idx += 1
                self._apply_seed_pair(i_p=i_p, a_p=a_p, theta=theta_k, phi=phi_k)

        # Double-echo HVA cycles
        for _ in range(self.n_cycles):
            # A sublayer: echo with matching_A
            thetas_A: List[qml.numpy.ndarray] = []
            for (p, q) in self.matching_A:
                theta = params[idx]; idx += 1
                thetas_A.append(theta)
                half = theta / 2.0
                self._apply_exchange(self._w_up(p), self._w_up(q), half)
                self._apply_exchange(self._w_dn(p), self._w_dn(q), half)
            for (p, q), theta in zip(self.dd_pairs_A, thetas_A):
                lam = params[idx]; idx += 1
                self._apply_spatial_density_density(p, q, lam)
            for (p, q), theta in zip(self.matching_A, thetas_A):
                half = -theta / 2.0
                self._apply_exchange(self._w_up(p), self._w_up(q), half)
                self._apply_exchange(self._w_dn(p), self._w_dn(q), half)
            if self.include_onsite_in_layers:
                for p in range(self.cas_size):
                    gamma = params[idx]; idx += 1
                    self._apply_onsite_spin_phase(p, gamma)

            # B sublayer: echo with matching_B
            thetas_B: List[qml.numpy.ndarray] = []
            for (p, q) in self.matching_B:
                theta = params[idx]; idx += 1
                thetas_B.append(theta)
                half = theta / 2.0
                self._apply_exchange(self._w_up(p), self._w_up(q), half)
                self._apply_exchange(self._w_dn(p), self._w_dn(q), half)
            for (p, q), theta in zip(self.dd_pairs_B, thetas_B):
                lam = params[idx]; idx += 1
                self._apply_spatial_density_density(p, q, lam)
            for (p, q), theta in zip(self.matching_B, thetas_B):
                half = -theta / 2.0
                self._apply_exchange(self._w_up(p), self._w_up(q), half)
                self._apply_exchange(self._w_dn(p), self._w_dn(q), half)
            if self.include_onsite_in_layers:
                for p in range(self.cas_size):
                    gamma = params[idx]; idx += 1
                    self._apply_onsite_spin_phase(p, gamma)

        # Single-shot bridges applied after cycles, shared params per group
        if len(self.bridge_edge_groups) > 0:
            for edges_b in self.bridge_edge_groups:
                theta_b = params[idx]; idx += 1
                lam_b = params[idx]; idx += 1
                for (p, q) in edges_b:
                    self._apply_exchange(self._w_up(p), self._w_up(q), theta_b)
                    self._apply_exchange(self._w_dn(p), self._w_dn(q), theta_b)
                    self._apply_spatial_density_density(p, q, lam_b)

        # End of circuit (no measurements).
