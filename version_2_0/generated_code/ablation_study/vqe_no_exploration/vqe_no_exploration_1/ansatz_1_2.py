from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class NPGATEV12(BaseVQEAnsatz):
    """NPGATE v1.2: Number-Preserving Graph Alternating Two-qubit Entangler.

    U = prod_{ell=1..L} [ U_phase^{(ell)}(phi^{(ell)}) · U_ex^{(ell)}(Theta^{(ell)}) ]
    - U_phase: per-qubit RZ on all qubits.
    - U_ex: number-preserving exchange operations (implemented via SingleExcitation) on a matching of a
      k-nearest-neighbour spatial graph, applied for both spins (alpha,beta). Optional cross-spin (paired) motif.

    Mapping: interleaved spin-orbitals (for spatial s: alpha=2*s, beta=2*s+1).

    Defaults are chosen for strong accuracy while keeping resources practical:
      - k_neighbors=3 (captures near-local correlations),
      - L equals the number of greedy edge-coloring matchings (covers each edge once),
      - per-layer Z phases enabled,
      - spins tied (alpha/beta share the same angle) by default,
      - small paired cross-spin motif fraction (paired_fraction=0.05).

    Args:
        device: quantum device wrapper
        hamiltonian: molecular Hamiltonian (access via provided getters only)
        k_neighbors (int, optional): Per-spatial-orbital neighbourhood radius (>=1). Default: 3.
        L (Optional[int], optional): Number of alternating layers. If None, equals number of matchings
            produced by greedy edge-coloring of the k-NN graph (recommended). Default: None.
        separate_spins (bool, optional): If True, alpha/beta angles are independent per edge.
            If False, they are tied (shared angle). Default: False.
        paired_fraction (float, optional): Fraction (0..1] of edges per layer to equip with paired cross-spin motif.
            Default: 0.05.
        include_phases (bool, optional): Include per-qubit RZ phases each layer. Default: True.
        seed (int, optional): RNG seed for deterministic ordering/ties. Default: 123.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        k_neighbors: int = 3,
        L: Optional[int] = None,
        separate_spins: bool = False,
        paired_fraction: float = 0.05,
        include_phases: bool = True,
        seed: int = 123,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes strictly via allowed getters
        n_qubits = int(self.hamiltonian.get_n_qubits())
        n_so = self.hamiltonian.get_active_spin_orbitals()
        if not n_so:
            n_so = self.hamiltonian.get_spin_orbitals()
        if not n_so:
            n_so = n_qubits
        self.n_qubits: int = n_qubits
        self.n_spin_orbitals: int = int(n_so)
        self.n_spatial: int = self.n_spin_orbitals // 2

        n_e = self.hamiltonian.get_active_electrons()
        if not n_e:
            n_e = self.hamiltonian.get_electrons()
        self.n_electrons: int = int(n_e) if n_e is not None else max(0, self.n_spin_orbitals // 2)

        # Hyperparameters
        self.k_neighbors: int = max(1, int(k_neighbors))
        self.separate_spins: bool = bool(separate_spins)
        self.paired_fraction: float = float(max(0.0, min(1.0, paired_fraction)))
        self.include_phases: bool = bool(include_phases)
        self.seed: int = int(seed)

        # HF reference bitstring on the first n_qubits
        n_fill = min(self.n_electrons, self.n_qubits)
        self.hf_occ = [1 if i < n_fill else 0 for i in range(self.n_qubits)]

        # Build k-NN edge set on spatial chain (distance up to k_neighbors)
        self._spatial_edges: List[Tuple[int, int]] = []
        if self.n_spatial >= 2:
            k_eff = min(self.k_neighbors, max(1, self.n_spatial - 1))
            for d in range(1, k_eff + 1):
                for s in range(0, self.n_spatial - d):
                    self._spatial_edges.append((s, s + d))

        # Edge-color into disjoint matchings (greedy)
        base_edges = list(self._spatial_edges)
        self._matchings: List[List[Tuple[int, int]]] = []
        while base_edges:
            used: set = set()
            matching: List[Tuple[int, int]] = []
            for (u, v) in base_edges:
                if u not in used and v not in used:
                    matching.append((u, v))
                    used.add(u)
                    used.add(v)
            self._matchings.append(matching)
            # remove chosen edges
            left: List[Tuple[int, int]] = []
            chosen = set(matching)
            for e in base_edges:
                if e not in chosen:
                    left.append(e)
            base_edges = left

        # Determine layer count L
        K = max(1, len(self._matchings)) if self._spatial_edges else 1
        self.L: int = int(L) if L is not None and int(L) > 0 else K

        # Build per-layer structures and parameter layout
        self._layers: List[Dict[str, any]] = []
        self._slices_per_layer: List[Dict[str, slice]] = []
        cursor = 0
        for ell in range(self.L):
            layer: Dict[str, any] = {}
            # Matching for this layer (cycle if L > K)
            match_edges = self._matchings[ell % K] if self._matchings else []
            layer["spin_edges_spatial"] = match_edges
            # Paired motif selection (take first fraction of edges)
            m_count = int(self.paired_fraction * len(match_edges)) if match_edges else 0
            if m_count > 0:
                layer["paired_edges_spatial"] = match_edges[:m_count]
            else:
                layer["paired_edges_spatial"] = []

            # Phase params per qubit (optional)
            phase_len = self.n_qubits if self.include_phases else 0
            s_phase = slice(cursor, cursor + phase_len)
            cursor += phase_len

            # Spin edges params
            e_len = len(match_edges)
            spin_param_len = (2 * e_len) if self.separate_spins else e_len
            s_spin = slice(cursor, cursor + spin_param_len)
            cursor += spin_param_len

            # Paired motif params (one per selected edge)
            paired_len = len(layer["paired_edges_spatial"])
            s_pair = slice(cursor, cursor + paired_len)
            cursor += paired_len

            self._layers.append(layer)
            self._slices_per_layer.append({"phase": s_phase, "spin": s_spin, "paired": s_pair})

        self.n_params = cursor

    def _alpha_beta(self, s: int) -> Tuple[int, int]:
        """Map spatial orbital index to (alpha, beta) spin-orbital wires."""
        return 2 * s, 2 * s + 1

    def _prepare_hf(self) -> None:
        """Prepare Hartree-Fock reference configuration on first n_qubits wires."""
        qml.BasisState(state=self.hf_occ, wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the NPGATE v1.2 ansatz.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of length n_params.
                Do not modify or reassign `params` inside this method.
        """
        # HF reference
        self._prepare_hf()

        # Layers
        for ell in range(self.L):
            sl = self._slices_per_layer[ell]
            layer = self._layers[ell]

            # Phase block
            if self.include_phases and sl["phase"].stop > sl["phase"].start:
                phi_l = params[sl["phase"]]
                for q in range(self.n_qubits):
                    qml.RZ(phi=phi_l[q], wires=q)

            # Within-spin exchange block (SingleExcitation on alpha and beta independently)
            spin_edges = layer["spin_edges_spatial"]
            if spin_edges:
                theta_block = params[sl["spin"]]
                for idx_e, (p, q) in enumerate(spin_edges):
                    pa, pb = self._alpha_beta(p)
                    qa, qb = self._alpha_beta(q)
                    if self.separate_spins:
                        th_a = theta_block[2 * idx_e]
                        th_b = theta_block[2 * idx_e + 1]
                    else:
                        th = theta_block[idx_e]
                        th_a, th_b = th, th
                    # alpha
                    if pa < self.n_qubits and qa < self.n_qubits:
                        qml.SingleExcitation(phi=th_a, wires=[pa, qa])
                    # beta
                    if pb < self.n_qubits and qb < self.n_qubits:
                        qml.SingleExcitation(phi=th_b, wires=[pb, qb])

            # Cross-spin paired motif (optional): (p_alpha,q_beta) and (p_beta,q_alpha)
            paired_edges = layer["paired_edges_spatial"]
            if paired_edges:
                theta_paired = params[sl["paired"]]
                for idx_m, (p, q) in enumerate(paired_edges):
                    pa, pb = self._alpha_beta(p)
                    qa, qb = self._alpha_beta(q)
                    ang = theta_paired[idx_m]
                    if pa < self.n_qubits and qb < self.n_qubits:
                        qml.SingleExcitation(phi=ang, wires=[pa, qb])
                    if pb < self.n_qubits and qa < self.n_qubits:
                        qml.SingleExcitation(phi=ang, wires=[pb, qa])
