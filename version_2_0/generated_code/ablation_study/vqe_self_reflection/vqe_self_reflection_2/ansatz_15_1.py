from typing import List, Tuple, Optional, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class T12R_APSJ0_PRC(BaseVQEAnsatz):
    """Trial-12 Core Restored with Per-Occupied Star-J Preamble and Per-Layer Pair-Ring Coupler (T12R-APSJ0-PRC).

    A symmetry-preserving, number-conserving ansatz that follows the Trial-12 block ordering
    with spin-tying and HalfUp ordering assumptions. The mapping/compilation choices
    (e.g., JW/BK, ancilla parity) are external and not handled here.

    The circuit layout:
    - Prepare |HF> with HalfUp ordering (alpha block then beta block), closed-shell assumption.
    - Preamble: per-spin HF-kick (spin-adapted XY) with a single shared angle per spin, then
      per-occupied spatial-orbital Jastrow phases (applied to both spins).
    - L layers (default scales with system size):
        * Backbone singles (3-cycle M1/M2/M3): spin-tied XY on selected occ-vir pairs.
        * Immediate seniority-zero pair-doubles for the same pairs.
        * Independent square-plaquettes A/B/C in a 3-cycle.
        * One-sided in-layer occupied Jastrow (spin-tied phases on occupied orbitals).
        * Sparse chemistry-weighted mixer surrogate: spin-tied XY on a deterministic subset of occ-vir edges.
        * Pair-forest Givens bridges across virtual chains (alpha/beta) using XY.
        * Per-layer per-spin pair-ring coupler via ZZ ring on virtual chains.
        * Two complementary pFSWAP schedules that cancel net (routing placeholders).

    Notes:
    - All operations conserve particle number; spin-tying enforces S^2 symmetry heuristically.
    - Irrep partitioning and chemistry weights are approximated deterministically from indices
      to remain Hamiltonian-API agnostic while preserving O(N) parameter scaling.

    Args:
        device: quantum device wrapper (unused here; handled by framework)
        hamiltonian: MolecularHamiltonian
        L (int | None): number of layers. Default: max(3, ceil(min(N_occ, N_vir)/8)).
        rho_m (float): sparse mixer fraction in [0,1]. Default 0.5.
        k_top (int): per-occupied top-k virtual connections for mixer candidate set. Default 2.
        mu (float): placeholder weight knob (not directly used in this index-based surrogate). Default 0.5.
        nu (float): placeholder weight knob (not directly used in this index-based surrogate). Default 0.3.
        ancilla_parity (bool): compilation hint (not used inside the circuit). Default False.
        mapping (str): 'JW' or 'BK' suggestion (not used inside the circuit). Default 'JW'.
        warm_start (bool): flag retained for scheduler integration (not used inside the circuit). Default False.
        seed (int | None): random seed placeholder (not used; circuit deterministic). Default None.

    Example:
        ansatz = T12R_APSJ0_PRC(device, hamiltonian)
        # params shape is (ansatz.n_params,)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        rho_m: float = 0.5,
        k_top: int = 2,
        mu: float = 0.5,
        nu: float = 0.3,
        ancilla_parity: bool = False,
        mapping: str = "JW",
        warm_start: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Extract counts using ONLY allowed API
        n_qubits_min = self.hamiltonian.get_n_qubits()
        n_so = self.hamiltonian.get_active_spin_orbitals()
        if n_so <= 0:
            n_so = self.hamiltonian.get_spin_orbitals()
        if n_so <= 0:
            n_so = n_qubits_min
        ne = self.hamiltonian.get_active_electrons()
        if ne <= 0:
            ne = self.hamiltonian.get_electrons()

        # HalfUp ordering assumption: first n_spatial = n_so//2 are alpha, then beta
        self.n_qubits = n_so
        self.n_spatial = n_so // 2
        # Closed-shell assumption for default HF: N_occ spatial = floor(ne/2), capped by n_spatial
        self.n_occ_spatial = min(self.n_spatial, max(0, ne // 2))
        self.n_vir_spatial = max(0, self.n_spatial - self.n_occ_spatial)

        # Hyperparameters with defaults based on idea
        if L is None:
            L = max(3, math.ceil(max(1, min(self.n_occ_spatial, self.n_vir_spatial)) / 8))
        self.L = int(L)
        self.rho_m = float(rho_m)
        self.k_top = int(max(1, k_top))
        self.mu = float(mu)
        self.nu = float(nu)
        self.ancilla_parity = bool(ancilla_parity)
        self.mapping = str(mapping)
        self.warm_start = bool(warm_start)
        self.seed = seed

        # Precompute index structures for all blocks
        self.M_sets: List[List[Tuple[int, int]]] = self._build_backbone_sets()
        self.plaquette_sets: Dict[str, List[Tuple[int, int, int, int]]] = self._build_plaquettes()
        self.mixer_edges_all: List[Tuple[int, int]] = self._build_mixer_edges_all()
        self.mixer_edges_layers: List[List[Tuple[int, int]]] = self._select_mixer_edges_per_layer()
        self.virtual_chain_alpha: List[Tuple[int, int]] = self._build_virtual_chain_edges()
        # Ring edges include wrap-around
        self.virtual_ring_alpha: List[Tuple[int, int]] = self._build_virtual_ring_edges()

        # Parameter count accounting
        pre_kick_params = 2  # delta for alpha and beta
        pre_jocc_params = self.n_occ_spatial  # zeta_i^0 (spin-tied)

        n_params_layers = 0
        for ell in range(self.L):
            s_idx = ell % 3
            u_key = "ABC"[ell % 3]
            n_M = len(self.M_sets[s_idx])
            n_plaq = len(self.plaquette_sets[u_key])
            n_jocc = self.n_occ_spatial
            n_mixer = len(self.mixer_edges_layers[ell]) if ell < len(self.mixer_edges_layers) else 0
            n_pair_forest = len(self.virtual_chain_alpha)  # spin-tied per edge
            n_pair_ring = 2  # alpha/beta
            # Singles + Pair-doubles + Plaquette(3 per) + J_occ + Mixer + Pair-forest + Pair-ring
            n_params_layers += (n_M + n_M + 3 * n_plaq + n_jocc + n_mixer + n_pair_forest + n_pair_ring)

        self.n_params = pre_kick_params + pre_jocc_params + n_params_layers

    # ---------------------------- Helpers to build structures ----------------------------

    def _alpha_wire(self, i_spatial: int) -> int:
        return i_spatial

    def _beta_wire(self, i_spatial: int) -> int:
        return self.n_spatial + i_spatial

    def _apply_xy(self, theta: float, w1: int, w2: int) -> None:
        # XY(theta) = exp(-i theta/2 (XX+YY)) implemented by commuting factors
        qml.IsingXX(phi=theta, wires=[w1, w2])
        qml.IsingYY(phi=theta, wires=[w1, w2])

    def _fswap(self, w1: int, w2: int) -> None:
        # Use FermionicSWAP if available; fall back to SWAP
        if hasattr(qml, "FermionicSWAP"):
            qml.FermionicSWAP(phi=math.pi, wires=[w1, w2])
        else:
            qml.SWAP(wires=[w1, w2])

    def _build_backbone_sets(self) -> List[List[Tuple[int, int]]]:
        # Three M-sets with cyclic shifts in virtual index; pairs are (i_spatial, a_spatial)
        M_sets: List[List[Tuple[int, int]]] = [[], [], []]
        if self.n_occ_spatial <= 0 or self.n_vir_spatial <= 0:
            return M_sets
        for shift in range(3):
            pairs: List[Tuple[int, int]] = []
            for i in range(self.n_occ_spatial):
                a_sp = self.n_occ_spatial + ((i + shift) % self.n_vir_spatial)
                pairs.append((i, a_sp))
            M_sets[shift] = pairs
        return M_sets

    def _build_plaquettes(self) -> Dict[str, List[Tuple[int, int, int, int]]]:
        # Build disjoint square plaquettes cycling by i mod 3: (i, j=i+1, a, b=a+1)
        sets = {"A": [], "B": [], "C": []}
        if self.n_occ_spatial < 2 or self.n_vir_spatial < 2:
            return sets
        for i in range(self.n_occ_spatial):
            j = (i + 1) % self.n_occ_spatial
            a = self.n_occ_spatial + (i % self.n_vir_spatial)
            b = self.n_occ_spatial + ((i + 1) % self.n_vir_spatial)
            key = "ABC"[i % 3]
            sets[key].append((i, j, a, b))
        return sets

    def _build_mixer_edges_all(self) -> List[Tuple[int, int]]:
        # Top-k virtuals per occupied, deterministic by cyclic proximity
        edges: List[Tuple[int, int]] = []
        if self.n_vir_spatial <= 0 or self.n_occ_spatial <= 0:
            return edges
        for i in range(self.n_occ_spatial):
            max_k = min(self.k_top, self.n_vir_spatial)
            for t in range(max_k):
                a = self.n_occ_spatial + ((i + t) % self.n_vir_spatial)
                edge = (i, a)
                if edge not in edges:
                    edges.append(edge)
        return edges

    def _select_mixer_edges_per_layer(self) -> List[List[Tuple[int, int]]]:
        layers: List[List[Tuple[int, int]]] = []
        total = len(self.mixer_edges_all)
        if total == 0:
            return [[] for _ in range(self.L)]
        m_select = max(0, int(round(self.rho_m * total)))
        m_select = min(m_select, total)
        if m_select == 0:
            return [[] for _ in range(self.L)]
        # Layer-wise rotation of the base list
        step = max(1, m_select // 2)
        for ell in range(self.L):
            start = (ell * step) % total
            sel = [self.mixer_edges_all[(start + k) % total] for k in range(m_select)]
            layers.append(sel)
        return layers

    def _build_virtual_chain_edges(self) -> List[Tuple[int, int]]:
        # Linear chain across virtual spatial indices (alpha block). Spin-tied angles per edge.
        edges: List[Tuple[int, int]] = []
        if self.n_vir_spatial <= 1:
            return edges
        a0 = self.n_occ_spatial
        for d in range(self.n_vir_spatial - 1):
            edges.append((a0 + d, a0 + d + 1))
        return edges

    def _build_virtual_ring_edges(self) -> List[Tuple[int, int]]:
        # Ring over virtual spatial indices (wrap-around included) for ZZ coupler
        edges: List[Tuple[int, int]] = []
        if self.n_vir_spatial <= 1:
            return edges
        a0 = self.n_occ_spatial
        for d in range(self.n_vir_spatial - 1):
            edges.append((a0 + d, a0 + d + 1))
        edges.append((a0 + self.n_vir_spatial - 1, a0))
        return edges

    # ---------------------------- Circuit definition ----------------------------

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the T12R-APSJ0-PRC ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with shape (n_params,).
                Note: 'params' is updated externally by the optimizer. Do not reassign it.
        """
        idx = 0

        # Prepare closed-shell HF state in HalfUp ordering: fill first n_occ_spatial spatial orbitals doubly
        for i in range(self.n_occ_spatial):
            qml.PauliX(wires=self._alpha_wire(i))
            qml.PauliX(wires=self._beta_wire(i))

        # Preamble: per-spin HF kick (spin-adapted XY) with shared angle per spin
        delta_alpha = params[idx]; idx += 1
        delta_beta = params[idx]; idx += 1
        if self.n_vir_spatial > 0:
            for i in range(self.n_occ_spatial):
                a_sp = self.n_occ_spatial + (i % self.n_vir_spatial)
                # alpha
                self._apply_xy(theta=delta_alpha, w1=self._alpha_wire(i), w2=self._alpha_wire(a_sp))
                # beta
                self._apply_xy(theta=delta_beta, w1=self._beta_wire(i), w2=self._beta_wire(a_sp))

        # Preamble: per-occupied Jastrow phases (spin-tied)
        for i in range(self.n_occ_spatial):
            zeta0_i = params[idx]; idx += 1
            qml.PhaseShift(phi=-zeta0_i, wires=self._alpha_wire(i))
            qml.PhaseShift(phi=-zeta0_i, wires=self._beta_wire(i))

        # Layers
        for ell in range(self.L):
            # 3-cycle selector
            s_idx = ell % 3
            u_key = "ABC"[ell % 3]

            # Backbone singles on M(s_idx)
            for (i, a) in self.M_sets[s_idx]:
                theta_ia = params[idx]; idx += 1
                self._apply_xy(theta=theta_ia, w1=self._alpha_wire(i), w2=self._alpha_wire(a))
                self._apply_xy(theta=theta_ia, w1=self._beta_wire(i), w2=self._beta_wire(a))

            # Immediate seniority-zero pair-doubles for same pairs
            for (i, a) in self.M_sets[s_idx]:
                kappa_ia = params[idx]; idx += 1
                # spin-tied pair XY
                self._apply_xy(theta=kappa_ia, w1=self._alpha_wire(i), w2=self._alpha_wire(a))
                self._apply_xy(theta=kappa_ia, w1=self._beta_wire(i), w2=self._beta_wire(a))
                # JZZ couplings
                qml.IsingZZ(phi=0.5 * kappa_ia, wires=[self._alpha_wire(i), self._beta_wire(i)])
                qml.IsingZZ(phi=-0.5 * kappa_ia, wires=[self._alpha_wire(a), self._beta_wire(a)])

            # Independent square-plaquettes for set u_key
            for (i, j, a, b) in self.plaquette_sets[u_key]:
                eta_p = params[idx]; idx += 1
                zeta_p = params[idx]; idx += 1
                chi_p = params[idx]; idx += 1
                # Same-spin parallel XY
                self._apply_xy(theta=eta_p, w1=self._alpha_wire(i), w2=self._alpha_wire(a))
                self._apply_xy(theta=eta_p, w1=self._alpha_wire(j), w2=self._alpha_wire(b))
                self._apply_xy(theta=eta_p, w1=self._beta_wire(i), w2=self._beta_wire(a))
                self._apply_xy(theta=eta_p, w1=self._beta_wire(j), w2=self._beta_wire(b))
                # Diagonal JZZ phases (approximation of number-operator combination)
                qml.IsingZZ(phi=0.25 * zeta_p, wires=[self._alpha_wire(i), self._alpha_wire(j)])
                qml.IsingZZ(phi=-0.25 * zeta_p, wires=[self._alpha_wire(a), self._alpha_wire(b)])
                qml.IsingZZ(phi=0.25 * zeta_p, wires=[self._beta_wire(i), self._beta_wire(j)])
                qml.IsingZZ(phi=-0.25 * zeta_p, wires=[self._beta_wire(a), self._beta_wire(b)])
                # Cross XY
                self._apply_xy(theta=chi_p, w1=self._alpha_wire(i), w2=self._alpha_wire(b))
                self._apply_xy(theta=chi_p, w1=self._alpha_wire(j), w2=self._alpha_wire(a))
                self._apply_xy(theta=chi_p, w1=self._beta_wire(i), w2=self._beta_wire(b))
                self._apply_xy(theta=chi_p, w1=self._beta_wire(j), w2=self._beta_wire(a))

            # One-sided in-layer occupied Jastrow (spin-tied)
            for i in range(self.n_occ_spatial):
                zstar_i = params[idx]; idx += 1
                qml.PhaseShift(phi=-zstar_i, wires=self._alpha_wire(i))
                qml.PhaseShift(phi=-zstar_i, wires=self._beta_wire(i))

            # Chemistry-weighted sparse mixer surrogate (spin-tied XY on selected edges)
            if ell < len(self.mixer_edges_layers):
                for (i, a) in self.mixer_edges_layers[ell]:
                    phi_ia = params[idx]; idx += 1
                    self._apply_xy(theta=phi_ia, w1=self._alpha_wire(i), w2=self._alpha_wire(a))
                    self._apply_xy(theta=phi_ia, w1=self._beta_wire(i), w2=self._beta_wire(a))

            # Pair-forest Givens bridges (virtual chains), spin-tied per edge
            for (u, v) in self.virtual_chain_alpha:
                omega_e = params[idx]; idx += 1
                self._apply_xy(theta=omega_e, w1=self._alpha_wire(u), w2=self._alpha_wire(v))
                self._apply_xy(theta=omega_e, w1=self._beta_wire(u), w2=self._beta_wire(v))

            # Per-layer per-spin pair-ring ZZ coupler on virtual rings
            psi_up = params[idx]; idx += 1
            psi_dn = params[idx]; idx += 1
            for (u, v) in self.virtual_ring_alpha:
                qml.IsingZZ(phi=psi_up, wires=[self._alpha_wire(u), self._alpha_wire(v)])
            for (u, v) in self.virtual_ring_alpha:
                qml.IsingZZ(phi=psi_dn, wires=[self._beta_wire(u), self._beta_wire(v)])

            # Two complementary pFSWAP schedules that net-cancel (routing placeholders)
            if self.n_vir_spatial > 0:
                # schedule 1: swap all (i, a_i)
                for i in range(self.n_occ_spatial):
                    a_sp = self.n_occ_spatial + (i % self.n_vir_spatial)
                    self._fswap(self._alpha_wire(i), self._alpha_wire(a_sp))
                    self._fswap(self._beta_wire(i), self._beta_wire(a_sp))
                # schedule 2: swap them back to restore canonical ordering
                for i in range(self.n_occ_spatial):
                    a_sp = self.n_occ_spatial + (i % self.n_vir_spatial)
                    self._fswap(self._alpha_wire(i), self._alpha_wire(a_sp))
                    self._fswap(self._beta_wire(i), self._beta_wire(a_sp))

        # End of ansatz; no measurements here
        return None
