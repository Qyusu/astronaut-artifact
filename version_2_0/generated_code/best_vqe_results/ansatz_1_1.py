from typing import cast, Dict, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class SABREXv12Ansatz(BaseVQEAnsatz):
    """SABRE-X v1.2: Scalable Spin-Adapted Backbone with Compile-Time SU(4) Blocks
    and Resource-Aware Execution (circuit core).

    This implementation uses exact, spin-adapted two-site blocks built from
    fermionic single-excitation generators applied identically to both spins.
    The resulting blocks commute with total spin S^2 by construction.

    Circuit structure per layer (spin-adapted):
      - Per-qubit RZ phases
      - Occupied-ring hopping with a shared angle (gamma_occ)
      - Backbone O(V) hopping from each occupied orbital to k selected virtual targets (theta_{p,i})
      - Mixer over spatial ring edges with shared angle (gamma_mix) and per-edge normalized weights
        (uniform by default). Optional per-edge offsets can be enabled.
      - Virtual-ring hopping with a shared angle (gamma_vir)
      - Density-density ZZ couplings across ring edges with a shared angle (zeta)

    The ansatz gate counts and parameters scale O(N) per layer for fixed k.

    Args:
        device: Execution device (unused here but required by the base class)
        hamiltonian: Molecular Hamiltonian (only get_* methods are used)
        n_layers: Number of layers L in the ansatz (default 3)
        k: Number of backbone virtual partners per occupied orbital (default 1)
        enable_offsets: If True, include per-edge mixer offsets δ_{pq} as trainable params (default False)
        edge_topology: Spatial-edge topology for E/T (default "ring")
        spin_ordering: Mapping from spatial to spin-orbital wires. Options:
            - "alpha_beta_block": wires = [alpha(0..N_sp-1), beta(0..N_sp-1)]
            - "interleaved": wires = [alpha0, beta0, alpha1, beta1, ...]
            Default "alpha_beta_block".
        density_coeff: Constant c_hat used in density-density term (default 1.0)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 3,
        k: int = 1,
        enable_offsets: bool = False,
        edge_topology: str = "ring",
        spin_ordering: str = "alpha_beta_block",
        density_coeff: float = 1.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (use ONLY allowed getters)
        self.n_spin_orbitals: int = int(self.hamiltonian.get_spin_orbitals())
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Basic consistency: assume spin-balanced closed-shell and 2 spin-orbitals per spatial orbital
        self.N_sp: int = self.n_qubits // 2
        self.n_occ_spatial: int = max(0, min(self.N_sp, self.n_electrons // 2))
        self.n_virt_spatial: int = max(0, self.N_sp - self.n_occ_spatial)

        # Hyperparameters
        self.n_layers: int = int(max(1, n_layers))
        self.k: int = int(max(1, k))
        self.enable_offsets: bool = bool(enable_offsets)
        self.edge_topology: str = edge_topology
        self.spin_ordering: str = spin_ordering
        self.density_coeff: float = float(density_coeff)

        # Spatial index sets
        self.occ_orbs: List[int] = list(range(self.n_occ_spatial))
        self.virt_orbs: List[int] = list(range(self.n_occ_spatial, self.N_sp))

        # Build spatial edge sets
        self.E_edges: List[Tuple[int, int]] = self._build_spatial_edges(self.N_sp, topology=self.edge_topology)
        self.R_occ_edges: List[Tuple[int, int]] = self._build_spatial_edges(len(self.occ_orbs), base_offset=0)
        self.R_vir_edges: List[Tuple[int, int]] = (
            self._build_spatial_edges(len(self.virt_orbs), base_offset=self.n_occ_spatial) if self.n_virt_spatial > 0 else []
        )
        self.T_edges: List[Tuple[int, int]] = list(self.E_edges)

        # Backbone targets: choose k virtual partners per occupied (cyclic assignment)
        self.backbone_targets: Dict[int, List[int]] = {}
        for p in self.occ_orbs:
            targets: List[int] = []
            if self.n_virt_spatial > 0:
                for i in range(self.k):
                    q = self.n_occ_spatial + ((p + i) % max(1, self.n_virt_spatial))
                    targets.append(q)
            self.backbone_targets[p] = targets

        # Mixer weights (uniform per-vertex, then symmetrized per edge)
        self.edge_weights: Dict[Tuple[int, int], float] = self._build_uniform_edge_weights(self.E_edges, self.N_sp)

        # Parameter count per layer
        self._num_edges_E: int = len(self.E_edges)
        per_layer = (
            self.n_qubits  # RZ phases
            + 1            # gamma_occ
            + self.n_occ_spatial * self.k  # backbone thetas
            + 1            # gamma_mix
            + (self._num_edges_E if self.enable_offsets else 0)  # optional offsets
            + 1            # gamma_vir
            + 1            # zeta
        )
        self.n_params = self.n_layers * per_layer

    def _wire_index(self, p: int, spin: str) -> int:
        """Map spatial orbital p and spin ('alpha'|'beta') to wire index."""
        if self.spin_ordering == "interleaved":
            return 2 * p + (0 if spin == "alpha" else 1)
        # default: alpha-beta blocks
        if spin == "alpha":
            return p
        return self.N_sp + p

    def _jw_path(self, i: int, j: int) -> List[int]:
        """JW parity chain path between two wire indices inclusive."""
        if i <= j:
            return list(range(i, j + 1))
        return list(range(j, i + 1))

    def _spin_adapted_excitation(self, theta: float, p: int, q: int) -> None:
        """Apply e^{-i theta sum_sigma (X_pσ X_qσ + Y_pσ Y_qσ)/2} via two FermionicSingleExcitations."""
        # alpha channel
        ia = self._wire_index(p, "alpha")
        ja = self._wire_index(q, "alpha")
        path_a = self._jw_path(ia, ja)
        if len(path_a) >= 2:
            qml.FermionicSingleExcitation(weight=theta, wires=path_a)
        # beta channel
        ib = self._wire_index(p, "beta")
        jb = self._wire_index(q, "beta")
        path_b = self._jw_path(ib, jb)
        if len(path_b) >= 2:
            qml.FermionicSingleExcitation(weight=theta, wires=path_b)

    def _build_spatial_edges(self, n_nodes: int, topology: str = "ring", base_offset: int = 0) -> List[Tuple[int, int]]:
        """Build undirected spatial edges over indices [base_offset, base_offset+n_nodes)."""
        edges: List[Tuple[int, int]] = []
        if n_nodes <= 1:
            return edges
        if topology == "ring":
            for i in range(n_nodes):
                p = base_offset + i
                q = base_offset + ((i + 1) % n_nodes)
                if p != q:
                    edges.append((p, q))
        else:  # fallback: linear chain
            for i in range(n_nodes - 1):
                p = base_offset + i
                q = base_offset + i + 1
                edges.append((p, q))
        # store edges with p<q for consistency
        edges_sorted = [(min(p, q), max(p, q)) for (p, q) in edges]
        # remove duplicates
        uniq = list(dict.fromkeys(edges_sorted))
        return uniq

    def _build_uniform_edge_weights(self, edges: List[Tuple[int, int]], n_nodes: int) -> Dict[Tuple[int, int], float]:
        """Uniform per-vertex normalized weights, symmetrized per undirected edge."""
        # build neighbor lists
        nbrs: Dict[int, List[int]] = {i: [] for i in range(n_nodes)}
        for (p, q) in edges:
            nbrs[p].append(q)
            nbrs[q].append(p)
        weights: Dict[Tuple[int, int], float] = {}
        for (p, q) in edges:
            wp = 1.0 / max(1, len(nbrs[p]))
            wq = 1.0 / max(1, len(nbrs[q]))
            weights[(min(p, q), max(p, q))] = 0.5 * (wp + wq)
        return weights

    def _apply_density_coupling(self, zeta: float, p: int, q: int) -> None:
        """Apply exp(-i zeta * c_hat * (Zpα+Zpβ)(Zqα+Zqβ)/4) as product of four ZZ evolutions."""
        ia = self._wire_index(p, "alpha")
        ib = self._wire_index(p, "beta")
        ja = self._wire_index(q, "alpha")
        jb = self._wire_index(q, "beta")
        coef = self.density_coeff
        # qml.IsingZZ(phi, wires) implements exp(i phi/2 Z ⊗ Z)
        phi = - (zeta * coef) / 2.0  # to realize exp(-i (zeta*coef)/4 Z⊗Z) per pair
        qml.IsingZZ(phi=phi, wires=[ia, ja])
        qml.IsingZZ(phi=phi, wires=[ia, jb])
        qml.IsingZZ(phi=phi, wires=[ib, ja])
        qml.IsingZZ(phi=phi, wires=[ib, jb])

    def _prepare_hf(self) -> None:
        """Prepare restricted HF reference |HF> with n_occ spatial orbitals doubly occupied."""
        bitstring = np.zeros(self.n_qubits, dtype=int)
        for p in range(self.n_occ_spatial):
            bitstring[self._wire_index(p, "alpha")] = 1
            bitstring[self._wire_index(p, "beta")] = 1
        qml.BasisState(state=bitstring, wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define SABRE-X v1.2 spin-adapted ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        # Initialize reference state
        self._prepare_hf()

        idx = 0
        for _ in range(self.n_layers):
            # 1) Per-qubit RZ phases
            phis = params[idx : idx + self.n_qubits]
            idx += self.n_qubits
            for w in range(self.n_qubits):
                qml.RZ(phi=phis[w], wires=w)

            # 2) Occupied-ring hopping with shared angle
            gamma_occ = params[idx]
            idx += 1
            for (p, q) in self.R_occ_edges:
                self._spin_adapted_excitation(theta=gamma_occ, p=p, q=q)

            # 3) Backbone: occupied -> k virtual partners
            for p in self.occ_orbs:
                targets = self.backbone_targets.get(p, [])
                for _ in targets:
                    theta_p = params[idx]
                    idx += 1
                    q = _
                    self._spin_adapted_excitation(theta=theta_p, p=p, q=q)

            # 4) Mixer over spatial edges with shared angle and optional offsets
            gamma_mix = params[idx]
            idx += 1
            offsets_layer: Optional[List[float]] = None
            if self.enable_offsets and self._num_edges_E > 0:
                offsets_layer = params[idx : idx + self._num_edges_E]
                idx += self._num_edges_E
            # apply mixer
            for e_i, (p, q) in enumerate(self.E_edges):
                weight = self.edge_weights[(min(p, q), max(p, q))]
                delta = offsets_layer[e_i] if offsets_layer is not None else 0.0
                angle = gamma_mix * weight + delta
                self._spin_adapted_excitation(theta=angle, p=p, q=q)

            # 5) Virtual-ring hopping with shared angle
            gamma_vir = params[idx]
            idx += 1
            for (p, q) in self.R_vir_edges:
                self._spin_adapted_excitation(theta=gamma_vir, p=p, q=q)

            # 6) Density-density ZZ couplings
            zeta = params[idx]
            idx += 1
            for (p, q) in self.T_edges:
                self._apply_density_coupling(zeta=zeta, p=p, q=q)

        # No measurements here; the VQE wrapper handles expectation evaluation.
