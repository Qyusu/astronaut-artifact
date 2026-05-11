from typing import List, Tuple, Optional, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class PDSAGJv2Ansatz(BaseVQEAnsatz):
    """PD-SAGJ v2.0 Ansatz: Front Pair-Doubles -> Spin-Adapted Gaussian Exchange -> Graph Jastrow.

    Structure
    |Psi(theta)> = U_PD(eta) * [prod_{c=1..C} U_G^SA(kappa^c, lambda^c)] * U_J^{graph}(u) |HF>

    Notes
    - Independent of number of qubits; adapts to Hamiltonian's qubit count.
    - Uses only MolecularHamiltonian.get_* methods as required.
    - No measurements included in circuit; only state preparation and parametrized unitaries.

    Hyperparameters (with robust defaults)
    - C: number of spin-adapted G-exchange cycles.
    - pair_range: occupied-virtual pair separation range used in front pair-doubles.
    - g_range: spatial edge range for exchange layers.
    - j_range: spatial edge range for Jastrow graph.
    - topology: 'line' or 'ring' spatial connectivity.
    - apply_hf_prep: prepare a Hartree-Fock-like reference (first Ne active spin-orbitals occupied).
    - assume_closed_shell: determines how occupied pairs are counted from electrons.
    - degenerate_blocks: optional list of lists of spatial orbital indices forming degenerate clusters; if provided and enable_mode_pretransform=True, a fixed orthogonal mixer is applied before/after U_PD to emulate mode mixing within blocks.
    - enable_mode_pretransform: whether to apply the block mixers around U_PD when degenerate_blocks provided.
    - scales (eta_scale, kappa_scale, u_scale): used for recommended parameter initialization outside of this class.

    Args:
        device (BaseDevice): Execution device wrapper
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian wrapper
        C (int, optional): Number of U_G cycles. Defaults to 3.
        pair_range (int, optional): Max |a - i| for pair-doubles modes. Defaults to 2.
        g_range (int, optional): Exchange layer spatial range. Defaults to 2.
        j_range (int, optional): Jastrow graph spatial range. Defaults to 3.
        topology (str, optional): 'line' or 'ring' connectivity. Defaults to 'line'.
        apply_hf_prep (bool, optional): Prepare HF-like Slater reference. Defaults to True.
        assume_closed_shell (bool, optional): Use Ne//2 occupied pairs. Defaults to True.
        degenerate_blocks (Optional[List[List[int]]], optional): Degenerate spatial orbital blocks. Defaults to None.
        enable_mode_pretransform (bool, optional): Apply fixed mixing within degenerate blocks for U_PD. Defaults to True.
        eta_scale (float, optional): Recommended scale for eta init (external). Defaults to 0.08.
        kappa_scale (float, optional): Recommended scale for kappa init (external). Defaults to 0.10.
        u_scale (float, optional): Recommended scale for Jastrow init (external). Defaults to 0.02.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        C: int = 3,
        pair_range: int = 2,
        g_range: int = 2,
        j_range: int = 3,
        topology: str = "line",
        apply_hf_prep: bool = True,
        assume_closed_shell: bool = True,
        degenerate_blocks: Optional[List[List[int]]] = None,
        enable_mode_pretransform: bool = True,
        eta_scale: float = 0.08,
        kappa_scale: float = 0.10,
        u_scale: float = 0.02,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Qubit and electron counts
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # Electrons: prefer active electrons if available (>0), else total electrons
        ne_act = self.hamiltonian.get_active_electrons()
        ne_tot = self.hamiltonian.get_electrons()
        self.n_electrons: int = ne_act if isinstance(ne_act, int) and ne_act > 0 else int(ne_tot)
        if not isinstance(self.n_electrons, int) or self.n_electrons < 0:
            self.n_electrons = min(self.n_qubits, 0)

        # Hyperparameters
        self.C: int = max(0, int(C))
        self.pair_range: int = max(0, int(pair_range))
        self.g_range: int = max(0, int(g_range))
        self.j_range: int = max(0, int(j_range))
        self.topology: str = topology if topology in ("line", "ring") else "line"
        self.apply_hf_prep: bool = bool(apply_hf_prep)
        self.assume_closed_shell: bool = bool(assume_closed_shell)
        self.degenerate_blocks: Optional[List[List[int]]] = degenerate_blocks
        self.enable_mode_pretransform: bool = bool(enable_mode_pretransform)

        # Suggested init scales (not used inside circuit; provided for external initializers)
        self.eta_scale: float = float(eta_scale)
        self.kappa_scale: float = float(kappa_scale)
        self.u_scale: float = float(u_scale)

        # Derived quantities and static layout
        self.n_occ_pairs: int = self._infer_n_occ_pairs(self.n_electrons)

        # Graphs/lists defining parameter slots (frozen layout)
        self.g_edges: List[Tuple[int, int]] = self._build_graph_edges(
            n_spatial=self.n_spatial, max_range=self.g_range, topology=self.topology
        )
        self.j_edges: List[Tuple[int, int]] = self._build_graph_edges(
            n_spatial=self.n_spatial, max_range=self.j_range, topology=self.topology
        )
        self.pd_pairs: List[Tuple[int, int]] = self._build_pd_pairs(
            n_spatial=self.n_spatial, n_occ_pairs=self.n_occ_pairs, pair_range=self.pair_range
        )

        # Precompute parameter accounting
        self.pd_count: int = len(self.pd_pairs)
        self.g_kappa_count_per_cycle: int = len(self.g_edges)
        self.g_lambda_count_per_cycle: int = self.n_spatial
        self.j_count: int = len(self.j_edges)

        self.n_params: int = (
            self.pd_count
            + self.C * (self.g_kappa_count_per_cycle + self.g_lambda_count_per_cycle)
            + self.j_count
        )

        # Build index slices for clarity in circuit
        # Order: [eta | kappa^(1) | lambda^(1) | ... | kappa^(C) | lambda^(C) | u]
        idx = 0
        self.slice_eta: slice = slice(idx, idx + self.pd_count)
        idx += self.pd_count
        self.slices_kappa: List[slice] = []
        self.slices_lambda: List[slice] = []
        for _ in range(self.C):
            s_k = slice(idx, idx + self.g_kappa_count_per_cycle)
            idx += self.g_kappa_count_per_cycle
            s_l = slice(idx, idx + self.g_lambda_count_per_cycle)
            idx += self.g_lambda_count_per_cycle
            self.slices_kappa.append(s_k)
            self.slices_lambda.append(s_l)
        self.slice_u: slice = slice(idx, idx + self.j_count)
        # idx should equal n_params now

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PD-SAGJ v2.0 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Trainable parameters with shape (n_params,).
                Access by index only; do not reassign params.
        """
        # 1) Reference state |HF>
        if self.apply_hf_prep:
            self._prepare_hf_state(n_electrons=self.n_electrons)

        # Optional fixed unitary mixing within degenerate blocks (before PD only)
        if self.degenerate_blocks and self.enable_mode_pretransform:
            self._apply_block_mixing(blocks=self.degenerate_blocks, dagger=False)

        # 2) Front Pair-Doubles U_PD(eta)
        # Each mode is realized by DoubleExcitation on [i_alpha, i_beta, a_alpha, a_beta]
        for k, (i_occ, a_vir) in enumerate(self.pd_pairs):
            theta = params[self.slice_eta][k]
            wa = 2 * i_occ
            wb = 2 * i_occ + 1
            wc = 2 * a_vir
            wd = 2 * a_vir + 1
            if max(wa, wb, wc, wd) < self.n_qubits:
                qml.DoubleExcitation(phi=theta, wires=[wa, wb, wc, wd])

        # Undo the block mixing after PD so later layers work in original orbital basis
        if self.degenerate_blocks and self.enable_mode_pretransform:
            self._apply_block_mixing(blocks=self.degenerate_blocks, dagger=True)

        # 3) C cycles of spin-adapted exchange + on-site Z phases
        for c in range(self.C):
            # Spin-adapted orbital exchanges (two SingleExcitations with tied angle)
            kappas = params[self.slices_kappa[c]] if self.g_kappa_count_per_cycle > 0 else []
            for e_idx, (p, q) in enumerate(self.g_edges):
                if e_idx < len(kappas):
                    angle = kappas[e_idx]
                    self._apply_spin_adapted_exchange(p=p, q=q, theta=angle)
            # Tied Z phases per spatial orbital (apply to both spins)
            lambdas = params[self.slices_lambda[c]] if self.g_lambda_count_per_cycle > 0 else []
            for p in range(min(self.n_spatial, len(lambdas))):
                lam = lambdas[p]
                wa = 2 * p
                wb = 2 * p + 1
                if wa < self.n_qubits:
                    qml.RZ(phi=lam, wires=wa)
                if wb < self.n_qubits:
                    qml.RZ(phi=lam, wires=wb)

        # 4) Commuting Graph-Jastrow U_J^{graph}(u)
        us = params[self.slice_u] if self.j_count > 0 else []
        for e_idx, (p, q) in enumerate(self.j_edges):
            if e_idx < len(us):
                u = us[e_idx]
                self._apply_jastrow_edge(p=p, q=q, u=u)

    # --------------------- Helper methods ---------------------

    def _infer_n_occ_pairs(self, n_electrons: int) -> int:
        if self.assume_closed_shell:
            return max(0, min(self.n_spatial, n_electrons // 2))
        # Fallback: fill roughly half
        return max(0, min(self.n_spatial, math.floor(n_electrons / 2)))

    def _prepare_hf_state(self, n_electrons: int) -> None:
        # Prepare a reference with first n_electrons spin-orbitals occupied.
        ne = max(0, min(self.n_qubits, int(n_electrons)))
        for w in range(ne):
            qml.PauliX(wires=w)

    def _build_graph_edges(
        self, n_spatial: int, max_range: int, topology: str
    ) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if n_spatial <= 1 or max_range <= 0:
            return edges
        for d in range(1, max_range + 1):
            for p in range(n_spatial):
                q = p + d
                if topology == "ring":
                    q = (p + d) % n_spatial
                    if p == q:
                        continue
                    a, b = (p, q) if p < q else (q, p)
                    if (a, b) not in edges:
                        edges.append((a, b))
                else:  # line
                    if q < n_spatial:
                        edges.append((p, q))
        return edges

    def _build_pd_pairs(
        self, n_spatial: int, n_occ_pairs: int, pair_range: int
    ) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if n_spatial <= 1 or n_occ_pairs <= 0 or pair_range <= 0:
            return pairs
        for i in range(n_occ_pairs):
            for a in range(n_occ_pairs, n_spatial):
                if (a - i) <= pair_range:
                    pairs.append((i, a))
        return pairs

    def _apply_spin_adapted_exchange(self, p: int, q: int, theta: float) -> None:
        wa = 2 * p
        wb = 2 * q
        wc = 2 * p + 1
        wd = 2 * q + 1
        if max(wa, wb) < self.n_qubits:
            qml.SingleExcitation(phi=theta, wires=[wa, wb])
        if max(wc, wd) < self.n_qubits:
            qml.SingleExcitation(phi=theta, wires=[wc, wd])

    def _apply_jastrow_edge(self, p: int, q: int, u: float) -> None:
        # Implements exp(-i u (n_pα+n_pβ)(n_qα+n_qβ)) up to a global phase.
        p_a = 2 * p
        p_b = 2 * p + 1
        q_a = 2 * q
        q_b = 2 * q + 1
        wires_ok = [w for w in (p_a, p_b, q_a, q_b) if w < self.n_qubits]
        if len(wires_ok) < 4:
            return
        # Single-Z contributions: exp(+i u/2 Z) -> RZ(-u)
        qml.RZ(phi=-u, wires=p_a)
        qml.RZ(phi=-u, wires=p_b)
        qml.RZ(phi=-u, wires=q_a)
        qml.RZ(phi=-u, wires=q_b)
        # ZZ contributions: exp(-i (u/4) Z Z) -> IsingZZ(phi=u/2)
        half = u / 2.0
        qml.IsingZZ(phi=half, wires=[p_a, q_a])
        qml.IsingZZ(phi=half, wires=[p_a, q_b])
        qml.IsingZZ(phi=half, wires=[p_b, q_a])
        qml.IsingZZ(phi=half, wires=[p_b, q_b])

    def _apply_block_mixing(self, blocks: List[List[int]], dagger: bool) -> None:
        # Apply a fixed, spin-adapted orthogonal mixer within each provided block.
        # We use nearest-neighbor 50/50 Givens rotations (theta=pi/4) along the block chain.
        theta = math.pi / 4.0
        seq = range(len(blocks)) if not dagger else reversed(range(len(blocks)))
        for bi in seq:
            block = blocks[bi]
            if not block:
                continue
            # One sweep of neighbor mixers
            for i in range(len(block) - 1):
                p = block[i]
                q = block[i + 1]
                ang = (-theta) if dagger else theta
                self._apply_spin_adapted_exchange(p=p, q=q, theta=ang)
