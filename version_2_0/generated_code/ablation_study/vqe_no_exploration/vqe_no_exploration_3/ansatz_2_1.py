from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import numpy as _np
import pennylane.numpy as np


class SA_FGJ_PEX_FFFTPlus_v2(BaseVQEAnsatz):
    """SA-FGJ-PEX-FFFT+ v2 (Spin-Guard, Budgeted Shadows & Truncated-FFFT Calibration).

    A spin-conserving, particle-number-preserving chemistry ansatz that combines:
      - Truncated, swap-amortized delocalizer (FFFT-like) acting on an automatically-chosen
        top-k spatial-orbital block around the HF frontier.
      - Spin-adapted singles (paired alpha/beta) near the frontier.
      - Jastrow-style ZZ interactions (on-site and nearest-neighbor across spatial ordering).
      - Degree-capped, edge-colored PEX layer with spin-paired excitations.

    Notes
      - No measurement operations are included here; only the unitary ansatz is defined.
      - Default choices are conservative and independent of the number of qubits.
      - The trainable parameters are provided externally as ``params`` to ``circuit``.

    Args:
        device (BaseDevice): backend device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian handle
        L (int, optional): number of macro-layers. Defaults to 2.
        gamma_frac (float, optional): guidance fraction for delocalizer coverage. Defaults to 0.90.
        k_max (Optional[int], optional): max top-k for truncated delocalizer.
            Defaults to min(ceil(M/2), 8) set at init.
        d_max (int, optional): degree cap for PEX selection. Defaults to 3.
        delocalizer_trainable (bool, optional): if True, FFFT block angles are trainable.
            If False, use fixed pi/4 angles. Defaults to True.
        include_jastrow (bool, optional): include Jastrow ZZ layers. Defaults to True.
        spin_ordering_mode (str, optional): spin orbital ordering; 'interleaved' means [pα,pβ].
            Defaults to 'interleaved'.
        use_edge_coloring (bool, optional): apply greedy edge coloring for PEX. Defaults to True.
        seed (Optional[int], optional): RNG seed for deterministic classical preprocessing. Defaults to None.
        shadow_budget_mode (str, optional): placeholder for S^2 guard configuration ('fast','balanced','precise').
            Defaults to 'balanced'. Not used inside the circuit.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        gamma_frac: float = 0.90,
        k_max: Optional[int] = None,
        d_max: int = 3,
        delocalizer_trainable: bool = True,
        include_jastrow: bool = True,
        spin_ordering_mode: str = "interleaved",
        use_edge_coloring: bool = True,
        seed: Optional[int] = None,
        shadow_budget_mode: str = "balanced",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes from provided Hamiltonian (use only allowed getters)
        # Use active space size to match the device wires and avoid out-of-range wires
        self.n_active_spin_orbs: int = self.hamiltonian.get_active_spin_orbitals()
        self.n_spin_orbs: int = self.hamiltonian.get_spin_orbitals()
        self.n_elec: int = self.hamiltonian.get_electrons()
        # Number of qubits equals number of active spin orbitals
        self.n_qubits: int = int(self.n_active_spin_orbs)
        self.M_spatial: int = max(1, self.n_qubits // 2)

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.gamma_frac: float = float(gamma_frac)
        self.d_max: int = max(1, int(d_max))
        self.delocalizer_trainable: bool = bool(delocalizer_trainable)
        self.include_jastrow: bool = bool(include_jastrow)
        self.spin_ordering_mode: str = str(spin_ordering_mode)
        self.use_edge_coloring: bool = bool(use_edge_coloring)
        self.shadow_budget_mode: str = str(shadow_budget_mode)

        if seed is not None:
            _np.random.seed(seed)
        # choose default k_max if None
        if k_max is None:
            self.k_max: int = int(_np.minimum(_np.ceil(0.5 * self.M_spatial), 8))
        else:
            self.k_max = max(2, int(k_max))

        # Build HF reference occupancy (closed-shell by default if possible)
        self._occ_alpha_pairs: int = max(0, int(self.n_elec // 2))

        # Static spectral ordering/permutation heuristic (identity by default)
        # For typical chemistry sizes M<=20, identity works reasonably; hooks for spectral reordering exist.
        self.spatial_perm: _np.ndarray = _np.arange(self.M_spatial, dtype=int)
        self.inv_spatial_perm: _np.ndarray = _np.argsort(self.spatial_perm)

        # Choose truncated top-k delocalizer window near the HF frontier
        self.k_top: int = self._choose_k(self.M_spatial)
        self.block_start, self.block_end = self._choose_block_window(
            self.M_spatial, self._occ_alpha_pairs, self.k_top
        )
        self.block_spatial_indices: List[int] = list(range(self.block_start, self.block_end))

        # Delocalizer edges (nearest-neighbor in the block)
        self.ffft_edges_spatial: List[Tuple[int, int]] = [
            (s, s + 1) for s in range(self.block_start, self.block_end - 1)
        ]

        # Spin-adapted frontier singles (alpha/beta paired) across frontier inside the block
        self.g_frontier_edges_spatial: List[Tuple[int, int]] = self._frontier_pairs_in_block(
            self.block_start, self.block_end, self._occ_alpha_pairs
        )

        # Jastrow couplings: on-site (alpha-beta) and nearest-neighbor (same spin) over full chain
        self.jastrow_onsite_pairs_qubits: List[Tuple[int, int]] = [
            (2 * p, 2 * p + 1) for p in range(self.M_spatial)
        ]
        # One parameter per neighbor pair applied to both spins (alpha-alpha and beta-beta)
        self.jastrow_neighbor_spatial_pairs: List[Tuple[int, int]] = [
            (p, p + 1) for p in range(self.M_spatial - 1)
        ]

        # PEX selection with degree cap and edge-coloring
        self.pex_edges_spatial: List[Tuple[int, int]] = self._select_pex_edges(
            M=self.M_spatial, occ_pairs=self._occ_alpha_pairs, d_max=self.d_max
        )
        self.pex_color_groups: List[List[Tuple[int, int]]] = (
            self._edge_coloring_groups(self.pex_edges_spatial) if self.use_edge_coloring else [self.pex_edges_spatial]
        )

        # Count trainable parameters per layer according to the chosen structure
        self._ffft_params_per_layer: int = len(self.ffft_edges_spatial) if self.delocalizer_trainable else 0
        self._g_params_per_layer: int = len(self.g_frontier_edges_spatial)
        # spin-phase parameters per spatial site inside block
        self._phi_params_per_layer: int = len(self.block_spatial_indices)
        if self.include_jastrow:
            self._j_onsite_params_per_layer: int = len(self.jastrow_onsite_pairs_qubits)
            self._j_neighbor_params_per_layer: int = len(self.jastrow_neighbor_spatial_pairs)
        else:
            self._j_onsite_params_per_layer = 0
            self._j_neighbor_params_per_layer = 0
        self._pex_params_per_layer: int = len(self.pex_edges_spatial)

        self._params_per_layer: int = (
            self._ffft_params_per_layer
            + self._g_params_per_layer
            + self._phi_params_per_layer
            + self._j_onsite_params_per_layer
            + self._j_neighbor_params_per_layer
            + self._pex_params_per_layer
        )
        self.n_params: int = int(self.L * self._params_per_layer)

    # ---------------------------- Helper utilities (classical preprocessing) ----------------------------
    def _choose_k(self, M: int) -> int:
        """Deterministic, size-independent default for top-k selection.

        Heuristic: scales like ~M/3, capped by k_max, min 2.
        This matches empirical guidance (k<=4 for M<=12) while allowing growth for larger M.
        """
        k_raw = int(_np.ceil(max(2, 0.33 * M)))
        return int(_np.clip(k_raw, 2, self.k_max))

    def _choose_block_window(self, M: int, occ_pairs: int, k: int) -> Tuple[int, int]:
        """Block of size k centered around HF frontier (between occ_pairs-1 and occ_pairs)."""
        start = int(max(0, min(M - k, occ_pairs - k // 2)))
        end = int(start + k)
        return start, end

    def _frontier_pairs_in_block(self, start: int, end: int, occ_pairs: int) -> List[Tuple[int, int]]:
        """Pair up occupied (in block) with virtual (in block) nearest across the frontier."""
        occ = [i for i in range(start, end) if i < occ_pairs]
        vir = [j for j in range(start, end) if j >= occ_pairs]
        m = min(len(occ), len(vir))
        if m == 0:
            return []
        # Near-frontier pairing: last occupied with first virtual, then move outward
        occ_sel = list(reversed(occ))[:m]
        vir_sel = vir[:m]
        return list(zip(occ_sel, vir_sel))

    def _select_pex_edges(self, M: int, occ_pairs: int, d_max: int) -> List[Tuple[int, int]]:
        """Greedy degree-capped selection of PEX edges between occupied and virtual spatial orbitals.

        Scoring heuristic: s_{pq} = 1 / (1 + |p - q|), favoring near-frontier couplings.
        """
        occ = list(range(min(occ_pairs, M)))
        vir = list(range(occ_pairs, M))
        if len(occ) == 0 or len(vir) == 0:
            return []

        cands: List[Tuple[float, Tuple[int, int]]] = []
        for p in occ:
            for q in vir:
                score = 1.0 / (1.0 + abs(p - q))
                cands.append((score, (p, q)))
        cands.sort(key=lambda x: (-x[0], x[1][0], x[1][1]))

        deg: Dict[int, int] = {i: 0 for i in range(M)}
        edges: List[Tuple[int, int]] = []
        # Limit total edges to keep O(M) scaling in practice
        edges_limit = max(1, min(len(cands), int(2 * M)))
        for _, (p, q) in cands:
            if len(edges) >= edges_limit:
                break
            if deg[p] < d_max and deg[q] < d_max:
                edges.append((p, q))
                deg[p] += 1
                deg[q] += 1
        return edges

    def _edge_coloring_groups(self, edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        """Greedy edge coloring: group edges into matchings (no shared endpoints)."""
        if not edges:
            return []
        groups: List[List[Tuple[int, int]]] = []
        # Simple greedy coloring: assign smallest color not conflicting at endpoints
        node_colors: Dict[int, set] = {}
        for (u, v) in edges:
            used = node_colors.get(u, set()) | node_colors.get(v, set())
            color = 0
            while color in used:
                color += 1
            # ensure groups list long enough
            if color >= len(groups):
                groups.extend([[] for _ in range(color - len(groups) + 1)])
            groups[color].append((u, v))
            node_colors.setdefault(u, set()).add(color)
            node_colors.setdefault(v, set()).add(color)
        # Remove empty groups if any (shouldn't occur)
        groups = [g for g in groups if len(g) > 0]
        return groups

    # ---------------------------- Quantum helpers (gate applications) ----------------------------
    def _alpha_wire(self, s: int) -> int:
        # spin ordering: interleaved [sα, sβ]
        return 2 * s

    def _beta_wire(self, s: int) -> int:
        return 2 * s + 1

    def _contiguous_path(self, i: int, j: int) -> List[int]:
        if i <= j:
            return list(range(i, j + 1))
        return list(range(j, i + 1))

    def _apply_delocalizer(self, thetas: List[float]) -> None:
        # Apply neighbor Givens rotations within the block for both spins
        # thetas aligned with self.ffft_edges_spatial
        if not self.ffft_edges_spatial:
            return
        assert len(thetas) == len(self.ffft_edges_spatial)
        for (idx_e, (p, q)) in enumerate(self.ffft_edges_spatial):
            theta = thetas[idx_e]
            # alpha
            a_i = self._alpha_wire(p)
            a_j = self._alpha_wire(q)
            qml.FermionicSingleExcitation(weight=theta, wires=[a_i, a_j])
            # beta
            b_i = self._beta_wire(p)
            b_j = self._beta_wire(q)
            qml.FermionicSingleExcitation(weight=theta, wires=[b_i, b_j])

    def _apply_frontier_singles(self, thetas: List[float]) -> None:
        # Apply spin-paired singles across frontier pairs in block
        if not self.g_frontier_edges_spatial:
            return
        assert len(thetas) == len(self.g_frontier_edges_spatial)
        for (idx_e, (p, q)) in enumerate(self.g_frontier_edges_spatial):
            theta = thetas[idx_e]
            # alpha path
            a_i = self._alpha_wire(p)
            a_j = self._alpha_wire(q)
            path_a = self._contiguous_path(a_i, a_j)
            qml.FermionicSingleExcitation(weight=theta, wires=path_a)
            # beta path
            b_i = self._beta_wire(p)
            b_j = self._beta_wire(q)
            path_b = self._contiguous_path(b_i, b_j)
            qml.FermionicSingleExcitation(weight=theta, wires=path_b)

    def _apply_spin_phases(self, phis: List[float]) -> None:
        # Relative spin phases per site inside block: RZ(+phi/2) on alpha, RZ(-phi/2) on beta
        if not self.block_spatial_indices:
            return
        assert len(phis) == len(self.block_spatial_indices)
        for (idx_s, s) in enumerate(self.block_spatial_indices):
            phi = phis[idx_s]
            qml.RZ(phi=0.5 * phi, wires=self._alpha_wire(s))
            qml.RZ(phi=-0.5 * phi, wires=self._beta_wire(s))

    def _apply_jastrow(self, etas_onsite: List[float], etas_nn: List[float]) -> None:
        if self.include_jastrow:
            # on-site alpha-beta ZZ
            assert len(etas_onsite) == len(self.jastrow_onsite_pairs_qubits)
            for (idx_p, (i, j)) in enumerate(self.jastrow_onsite_pairs_qubits):
                qml.IsingZZ(phi=etas_onsite[idx_p], wires=[i, j])
            # nearest-neighbor same-spin ZZ with shared parameter per spatial neighbor pair
            assert len(etas_nn) == len(self.jastrow_neighbor_spatial_pairs)
            for (idx_n, (p, q)) in enumerate(self.jastrow_neighbor_spatial_pairs):
                eta = etas_nn[idx_n]
                # alpha-alpha
                qml.IsingZZ(phi=eta, wires=[self._alpha_wire(p), self._alpha_wire(q)])
                # beta-beta
                qml.IsingZZ(phi=eta, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _apply_pex(self, kappas: List[float]) -> None:
        # Apply PEX edges grouped by colors; angle shared between alpha and beta for spin adaptation
        if not self.pex_color_groups:
            return
        # Flatten order must match kappas indexing
        flat_edges: List[Tuple[int, int]] = [e for group in self.pex_color_groups for e in group]
        assert len(kappas) == len(flat_edges)
        k = 0
        for group in self.pex_color_groups:
            for (p, q) in group:
                kappa = kappas[k]
                k += 1
                # alpha excitation across full parity chain
                a_i = self._alpha_wire(p)
                a_j = self._alpha_wire(q)
                path_a = self._contiguous_path(a_i, a_j)
                qml.FermionicSingleExcitation(weight=kappa, wires=path_a)
                # beta excitation across full parity chain
                b_i = self._beta_wire(p)
                b_j = self._beta_wire(q)
                path_b = self._contiguous_path(b_i, b_j)
                qml.FermionicSingleExcitation(weight=kappa, wires=path_b)

    # ---------------------------- Circuit definition ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        r"""Define the SA-FGJ-PEX-FFFT+ v2 ansatz circuit.

        Parameter layout per layer (flattened across L layers):
            [ FFFT_params | G_frontier_params | spin_phase_phis | J_onsite_etas | J_nn_etas | PEX_kappas ]

        Notes:
            - The same FFFT_params are used in both U_FFT and its adjoint U_FFT^\dagger within a layer.
            - No measurement operations here.
        """
        # Prepare HF reference state (closed-shell default)
        hf_bits = np.zeros(self.n_qubits, dtype=int)
        occ_pairs = min(self._occ_alpha_pairs, self.M_spatial)
        for s in range(occ_pairs):
            hf_bits[2 * s] = 1  # alpha
            if 2 * s + 1 < self.n_qubits:
                hf_bits[2 * s + 1] = 1  # beta
        qml.BasisState(state=hf_bits, wires=range(self.n_qubits))

        # Early exits for trivial cases
        if self.L <= 0:
            return

        # Parameter parsing across layers
        idx = 0
        per_layer = self._params_per_layer

        for _layer in range(self.L):
            # Segment sizes
            n_ffft = self._ffft_params_per_layer
            n_g = self._g_params_per_layer
            n_phi = self._phi_params_per_layer
            n_j_on = self._j_onsite_params_per_layer
            n_j_nn = self._j_neighbor_params_per_layer
            n_pex = self._pex_params_per_layer

            # Extract this layer's parameter segments (do not modify params)
            # Order fixed for parsing; application order follows the ansatz formula.
            thetas_ffft: List[float]
            if n_ffft > 0:
                thetas_ffft = [params[idx + i] for i in range(n_ffft)]
            else:
                # fixed angles if not trainable
                thetas_ffft = [np.pi / 4.0] * len(self.ffft_edges_spatial)
            idx += n_ffft

            thetas_g = [params[idx + i] for i in range(n_g)] if n_g > 0 else []
            idx += n_g

            phis = [params[idx + i] for i in range(n_phi)] if n_phi > 0 else []
            idx += n_phi

            etas_on = [params[idx + i] for i in range(n_j_on)] if n_j_on > 0 else []
            idx += n_j_on

            etas_nn = [params[idx + i] for i in range(n_j_nn)] if n_j_nn > 0 else []
            idx += n_j_nn

            kappas = [params[idx + i] for i in range(n_pex)] if n_pex > 0 else []
            idx += n_pex

            # U_PEX (edge-colored sublayers)
            if n_pex > 0:
                self._apply_pex(kappas)

            # U_FFT^\dagger
            if len(self.ffft_edges_spatial) > 0:
                qml.adjoint(self._apply_delocalizer)(thetas_ffft)

            # U_J^S (Jastrow ZZ)
            if self.include_jastrow and (len(etas_on) + len(etas_nn) > 0):
                self._apply_jastrow(etas_on, etas_nn)

            # U_FFT
            if len(self.ffft_edges_spatial) > 0:
                self._apply_delocalizer(thetas_ffft)

            # U_G^SA (spin-adapted singles + spin phases in block)
            if len(thetas_g) > 0:
                self._apply_frontier_singles(thetas_g)
            if len(phis) > 0:
                self._apply_spin_phases(phis)

        # End of circuit; no measurements here.
