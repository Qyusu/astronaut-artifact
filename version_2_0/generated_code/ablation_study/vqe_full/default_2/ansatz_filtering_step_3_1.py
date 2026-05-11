from typing import cast, List, Tuple, Optional, Dict

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress deprecation warnings from NumPy's __array_wrap__ signature in dependencies
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r".*__array_wrap__ must accept context and return_scalar arguments.*",
)


class SAPBackflow(BaseVQEAnsatz):
    """SAP-Backflow: Spin-Adapted Paired-Exchange Backflow with Spin-Resolved Jastrow

    This ansatz prepares the HF reference and applies B symmetric blocks:
        U_mix(Φ) -> U_pair(Θ, ϕ, Κ) -> U_JZ^spin(Γ) -> U_mix(−Φ)

    It is designed to scale O(N) parameters per block for constant sparsity caps
    and is independent of the total number of qubits.

    Hyperparameters default values aim for high baseline accuracy with modest depth.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        blocks: int = 2,
        k_edge: int = 3,
        c_pair: int = 2,
        c_jz: int = 2,
        jz_distance_cap: Optional[int] = 2,
        use_mp2: bool = True,  # kept for API completeness; not used without integrals
        tau: float = 0.02,     # threshold placeholder; not used without integrals
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes from allowed MolecularHamiltonian methods
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.hamiltonian.get_spin_orbitals()
        # Fall back to n_qubits if active space is used and equals spin orbitals
        if self.n_spin_orbitals != self.n_qubits:
            # Prefer the qubit count used by the Hamiltonian/device
            self.n_spin_orbitals = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orbitals // 2)

        # Electrons and assumed spin distribution (closed-shell default)
        nelec: int = self.hamiltonian.get_electrons()
        n_alpha: int = (nelec + 1) // 2
        n_beta: int = nelec // 2
        # Cap by available spatial orbitals
        n_alpha = min(n_alpha, self.n_spatial)
        n_beta = min(n_beta, self.n_spatial)

        # Store hyperparameters
        self.blocks: int = max(1, int(blocks))
        self.k_edge: int = max(0, int(k_edge))
        self.c_pair: int = max(0, int(c_pair))
        self.c_jz: int = max(0, int(c_jz))
        self.jz_distance_cap: Optional[int] = None if jz_distance_cap is None else max(1, int(jz_distance_cap))
        self.use_mp2: bool = bool(use_mp2)
        self.tau: float = float(tau)

        # Build HF reference bitstring in spin-orbital ordering [alpha | beta]
        self.hf_occ_alpha: int = n_alpha
        self.hf_occ_beta: int = n_beta
        self.hf_state = self._build_hf_state(n_alpha=n_alpha, n_beta=n_beta)

        # Partition occupied/virtual in spatial indices
        self.n_occ_spatial: int = min(n_alpha, n_beta, self.n_spatial)
        self.occ_spatial: List[int] = list(range(self.n_occ_spatial))
        self.vir_spatial: List[int] = list(range(self.n_occ_spatial, self.n_spatial))

        # Edge selections
        self.ov_edges: List[Tuple[int, int]] = self._select_ov_edges()
        self.pair_edges: List[Tuple[int, int]] = self._select_pair_edges()
        self.jz_edges: List[Tuple[int, int]] = self._select_jastrow_edges()

        # Schedules (layers of disjoint spatial pairs) for parallel application
        self.ov_layers: List[List[int]] = self._schedule_layers(self.ov_edges)
        self.pair_layers: List[List[int]] = self._schedule_layers(self.pair_edges)

        # Parameter counts per block
        self.num_ov_edges: int = len(self.ov_edges)
        self.num_pair_edges: int = len(self.pair_edges)
        self.num_jz_edges: int = len(self.jz_edges)

        self.params_per_block: int = 2 * self.num_ov_edges + 3 * self.num_pair_edges + self.num_jz_edges
        self.n_params: int = self.blocks * self.params_per_block

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAP-Backflow ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Layout per block b:
                    [ (theta_e, phi_e) for e in ov_edges ] +
                    [ (theta_p, phi_p, kappa_p) for p in pair_edges ] +
                    [ gamma_j for j in jz_edges ]
        """
        # Prepare Hartree-Fock reference state |HF>
        qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        if self.params_per_block == 0:
            return

        # Helper closures for applying layers
        def apply_ov_mixer(angles):
            # angles length = 2 * num_ov_edges
            for layer in self.ov_layers:
                for e_idx in layer:
                    i, a = self.ov_edges[e_idx]
                    theta = angles[2 * e_idx + 0]
                    phi = angles[2 * e_idx + 1]
                    # alpha wires
                    wa_i = i
                    wa_a = a
                    # beta wires
                    wb_i = i + self.n_spatial
                    wb_a = a + self.n_spatial
                    # Apply oriented exchange on alpha and beta with shared (theta, phi)
                    self._apply_oriented_exchange(theta=theta, phi=phi, w0=wa_i, w1=wa_a)
                    self._apply_oriented_exchange(theta=theta, phi=phi, w0=wb_i, w1=wb_a)

        def apply_pair_exchange(angles):
            # angles length = 3 * num_pair_edges
            for layer in self.pair_layers:
                for p_idx in layer:
                    i, a = self.pair_edges[p_idx]
                    theta = angles[3 * p_idx + 0]
                    phi = angles[3 * p_idx + 1]
                    kappa = angles[3 * p_idx + 2]
                    wa_i = i
                    wa_a = a
                    wb_i = i + self.n_spatial
                    wb_a = a + self.n_spatial
                    # Synchronized exchanges with opposite external phases for spins
                    self._apply_oriented_exchange(theta=theta, phi=phi, w0=wa_i, w1=wa_a)
                    self._apply_oriented_exchange(theta=theta, phi=-phi, w0=wb_i, w1=wb_a)
                    # Four-Z pair correlator exp{-i kappa/4 (Z_iαZ_iβ + Z_aαZ_aβ - Z_iαZ_aβ - Z_iβZ_aα)}
                    qml.IsingZZ(phi=kappa / 2.0, wires=[wa_i, wb_i])
                    qml.IsingZZ(phi=kappa / 2.0, wires=[wa_a, wb_a])
                    qml.IsingZZ(phi=-kappa / 2.0, wires=[wa_i, wb_a])
                    qml.IsingZZ(phi=-kappa / 2.0, wires=[wb_i, wa_a])

        def apply_spin_jastrow(angles):
            # angles length = num_jz_edges
            for j_idx, (p, q) in enumerate(self.jz_edges):
                gamma = angles[j_idx]
                qml.IsingZZ(phi=gamma, wires=[p, q])

        # Iterate over blocks with symmetric conjugation
        offset = 0
        for _ in range(self.blocks):
            # OV mixer
            if self.num_ov_edges > 0:
                ov_slice = params[offset : offset + 2 * self.num_ov_edges]
                apply_ov_mixer(angles=ov_slice)
                offset += 2 * self.num_ov_edges
            # Paired-exchange layer
            if self.num_pair_edges > 0:
                pair_slice = params[offset : offset + 3 * self.num_pair_edges]
                apply_pair_exchange(angles=pair_slice)
                offset += 3 * self.num_pair_edges
            # Spin-resolved Jastrow
            if self.num_jz_edges > 0:
                jz_slice = params[offset : offset + self.num_jz_edges]
                apply_spin_jastrow(angles=jz_slice)
                offset += self.num_jz_edges
            # Symmetric conjugation by OV mixer adjoint
            if self.num_ov_edges > 0:
                # Reuse the same angles; adjoint correctly inverts each gate
                qml.adjoint(apply_ov_mixer)(angles=ov_slice)

    # -------------------------
    # Helper methods
    # -------------------------

    def _build_hf_state(self, n_alpha: int, n_beta: int):
        # Spin-orbital ordering: [0..S-1]=alpha, [S..2S-1]=beta
        occ = [0] * self.n_qubits
        for p in range(n_alpha):
            occ[p] = 1
        for p in range(n_beta):
            occ[self.n_spatial + p] = 1
        return qml.numpy.array(occ, dtype=int)

    def _select_ov_edges(self) -> List[Tuple[int, int]]:
        # Choose up to k_edge virtual targets per occupied spatial orbital
        edges: List[Tuple[int, int]] = []
        if self.k_edge <= 0 or not self.occ_spatial or not self.vir_spatial:
            return edges
        V = len(self.vir_spatial)
        for idx_i, i in enumerate(self.occ_spatial):
            k = min(self.k_edge, V)
            for j in range(k):
                a = self.vir_spatial[(idx_i + j) % V]
                edges.append((i, a))
        return edges

    def _select_pair_edges(self) -> List[Tuple[int, int]]:
        # Select up to c_pair per occupied orbital (subset of OV edges for stability)
        edges: List[Tuple[int, int]] = []
        if self.c_pair <= 0 or not self.occ_spatial or not self.vir_spatial:
            return edges
        V = len(self.vir_spatial)
        for idx_i, i in enumerate(self.occ_spatial):
            cap = min(self.c_pair, V)
            for j in range(cap):
                a = self.vir_spatial[(idx_i + j) % V]
                edges.append((i, a))
        return edges

    def _schedule_layers(self, edges: List[Tuple[int, int]]) -> List[List[int]]:
        # Greedy edge-coloring into matchings w.r.t. spatial-vertex conflicts
        layers: List[List[int]] = []
        used_per_layer: List[set] = []
        for idx, (i, a) in enumerate(edges):
            placed = False
            for L, used in zip(layers, used_per_layer):
                if (i not in used) and (a not in used):
                    L.append(idx)
                    used.add(i)
                    used.add(a)
                    placed = True
                    break
            if not placed:
                layers.append([idx])
                used_per_layer.append({i, a})
        return layers

    def _select_jastrow_edges(self) -> List[Tuple[int, int]]:
        # Greedy construction with per-qubit degree cap c_jz and distance cap
        if self.c_jz <= 0 or self.n_qubits < 2:
            return []

        S = self.n_spatial
        deg: Dict[int, int] = {w: 0 for w in range(self.n_qubits)}
        edges: List[Tuple[int, int]] = []
        added: set = set()

        def try_add(p: int, q: int):
            if p == q:
                return
            a, b = (p, q) if p < q else (q, p)
            if (a, b) in added:
                return
            if deg[a] >= self.c_jz or deg[b] >= self.c_jz:
                return
            edges.append((a, b))
            added.add((a, b))
            deg[a] += 1
            deg[b] += 1

        # Candidate priority rounds
        # 1) On-site alpha-beta (strong static correlation)
        for s in range(S):
            try_add(s, s + S)

        # Distance range for neighbors
        max_d = self.jz_distance_cap if self.jz_distance_cap is not None else max(1, S - 1)

        # 2) Intra-spin nearest neighbors up to distance cap
        for d in range(1, max_d + 1):
            # alpha-alpha
            for p in range(0, S - d):
                try_add(p, p + d)
            # beta-beta
            for p in range(0, S - d):
                try_add(p + S, p + d + S)

        # 3) Cross-spin near neighbors (alpha with neighboring beta)
        for d in range(1, max_d + 1):
            for p in range(S):
                q = p + d
                if q < S:
                    try_add(p, q + S)
                q2 = p - d
                if q2 >= 0:
                    try_add(p, q2 + S)

        return edges

    def _apply_oriented_exchange(self, theta, phi, w0: int, w1: int) -> None:
        # Implements U_exch(theta, phi) via local RZ phase skew and SingleExcitation
        qml.RZ(phi=phi / 2.0, wires=w0)
        qml.RZ(phi=-phi / 2.0, wires=w1)
        qml.SingleExcitation(theta, wires=[w0, w1])
