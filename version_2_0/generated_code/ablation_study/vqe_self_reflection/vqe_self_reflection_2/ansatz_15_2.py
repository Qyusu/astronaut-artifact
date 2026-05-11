from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class T12R_ZGroup_CAT_PRC(BaseVQEAnsatz):
    """Trial-12 with Strict Z-Diagonal Grouping and Conflict-Aware Tiling (T12R-ZGroup-CAT-PRC).

    Particle-number and spin-symmetry preserving variant that follows the Trial-12 ordering,
    with grouped Z-diagonal (IsingZZ) passes and two-color tiling for disjoint XY batches.

    Defaults are chosen to yield high accuracy and stable optimization on typical active spaces.

    Args:
        device: base device wrapper.
        hamiltonian: MolecularHamiltonian (only allowed get_* methods are used).
        L: number of layers. Default 4.
        rho_m: fraction of mixer edges used per layer (0..1). Default 0.5.
        k_APSJ: number of APSJ star links per occupied orbital. Default 2.
        rho_forest: density of pair-forest edges (fraction of the virtual-chain edges used). Default 0.6.
        mapping: mapping hint string ('JW' or 'BK'), informational only. Default 'JW'.
        ancilla_parity: compilation hint, not used in circuit. Default False.
        warm_start: flag for external scheduling, not used in circuit. Default False.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = 4,
        rho_m: float = 0.5,
        k_APSJ: int = 2,
        rho_forest: float = 0.6,
        mapping: str = "JW",
        ancilla_parity: bool = False,
        warm_start: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Extract system sizes using ONLY allowed API
        n_qubits_min = self.hamiltonian.get_n_qubits()
        n_so = self.hamiltonian.get_active_spin_orbitals()
        if n_so <= 0:
            n_so = self.hamiltonian.get_spin_orbitals()
        if n_so <= 0:
            n_so = n_qubits_min
        ne = self.hamiltonian.get_active_electrons()
        if ne <= 0:
            ne = self.hamiltonian.get_electrons()

        # HalfUp ordering: [alpha spatial block | beta spatial block]
        self.n_qubits = n_so
        self.n_spatial = n_so // 2
        self.n_occ_spatial = min(self.n_spatial, max(0, ne // 2))
        self.n_vir_spatial = max(0, self.n_spatial - self.n_occ_spatial)

        # Hyperparameters (validated and clamped)
        if L is None:
            L = 4
        self.L = max(1, int(L))
        self.rho_m = float(max(0.0, min(1.0, rho_m)))
        self.k_APSJ = max(1, int(k_APSJ))
        self.rho_forest = float(max(0.0, min(1.0, rho_forest)))
        self.mapping = str(mapping)
        self.ancilla_parity = bool(ancilla_parity)
        self.warm_start = bool(warm_start)

        # Precompute structures
        self.M_sets: List[List[Tuple[int, int]]] = self._build_backbone_sets()
        self.plaq_sets: Dict[str, List[Tuple[int, int, int, int]]] = self._build_plaquettes_ABC()
        self.plaq_colors: Dict[str, Dict[str, List[Tuple[int, int, int, int]]]] = self._color_plaquettes_2color(self.plaq_sets)
        self.APSJ_edges_by_color: Dict[str, List[Tuple[int, int]]] = self._build_APSJ_edges_2color()
        self.mixer_edges_all: List[Tuple[int, int]] = self._build_mixer_edges_all()
        self.mixer_edges_layers: List[List[Tuple[int, int]]] = self._select_mixer_edges_per_layer()
        self.virtual_chain_edges: List[Tuple[int, int]] = self._build_virtual_chain_edges()
        self.forest_edges_by_color: Dict[str, List[Tuple[int, int]]] = self._select_forest_edges_2color()
        self.virtual_ring_edges: List[Tuple[int, int]] = self._build_virtual_ring_edges()
        self.pfswap_edges: List[Tuple[int, int]] = self._build_pfswap_edges()

        # Parameter counting
        pre_kick = 2  # delta_up, delta_dn
        pre_jocc = self.n_occ_spatial  # zeta0_i per occupied

        per_layer = 0
        for ell in range(self.L):
            s_idx = ell % 3
            layer_key = "ABC"[ell % 3]
            n_M = len(self.M_sets[s_idx])
            n_plaq = len(self.plaq_sets[layer_key])
            n_APSJ_xy = len(self.APSJ_edges_by_color["A"]) + len(self.APSJ_edges_by_color["B"])
            n_APSJ_z = self.n_occ_spatial
            n_mixer = len(self.mixer_edges_layers[ell]) if ell < len(self.mixer_edges_layers) else 0
            n_forest = len(self.forest_edges_by_color["A"]) + len(self.forest_edges_by_color["B"])
            n_ring = 2  # psi_up, psi_dn
            n_pfs = len(self.pfswap_edges)

            # Backbone singles (n_M)
            # Pair-doubles (n_M)
            # Plaquette XY (eta per plaquette) + grouped Z (zeta_P, chi_P) => 3*n_plaq
            # In-layer APSJ: XY per edge + grouped Z per occupied => n_APSJ_xy + n_APSJ_z
            # Mixer: one per selected edge
            # Forest: one per forest edge
            # Ring: 2
            # pFSWAP two-level: 2 per selected pfswap edge
            per_layer += (
                n_M + n_M + 3 * n_plaq + n_APSJ_xy + n_APSJ_z + n_mixer + n_forest + n_ring + 2 * n_pfs
            )

        self.n_params = pre_kick + pre_jocc + per_layer

    # ----------------------- index/wire helpers -----------------------

    def _alpha(self, i_spatial: int) -> int:
        return i_spatial

    def _beta(self, i_spatial: int) -> int:
        return self.n_spatial + i_spatial

    def _apply_rxy(self, theta: float, w1: int, w2: int) -> None:
        # RXY(theta) = exp(-i theta/2 (XX + YY)) using commuting XX and YY factors
        qml.IsingXX(phi=theta, wires=[w1, w2])
        qml.IsingYY(phi=theta, wires=[w1, w2])

    # ----------------------- structure builders -----------------------

    def _build_backbone_sets(self) -> List[List[Tuple[int, int]]]:
        sets: List[List[Tuple[int, int]]] = [[], [], []]
        if self.n_occ_spatial <= 0 or self.n_vir_spatial <= 0:
            return sets
        for shift in range(3):
            cur: List[Tuple[int, int]] = []
            for i in range(self.n_occ_spatial):
                a = self.n_occ_spatial + ((i + shift) % self.n_vir_spatial)
                cur.append((i, a))
            sets[shift] = cur
        return sets

    def _build_plaquettes_ABC(self) -> Dict[str, List[Tuple[int, int, int, int]]]:
        # Plaquettes as (i, j=i+1, a, b=a+1) cycling by i mod 3 -> A/B/C
        plaq: Dict[str, List[Tuple[int, int, int, int]]] = {"A": [], "B": [], "C": []}
        if self.n_occ_spatial < 2 or self.n_vir_spatial < 2:
            return plaq
        for i in range(self.n_occ_spatial - 1):
            j = i + 1
            a = self.n_occ_spatial + (i % self.n_vir_spatial)
            b = self.n_occ_spatial + ((i + 1) % self.n_vir_spatial)
            key = "ABC"[i % 3]
            plaq[key].append((i, j, a, b))
        return plaq

    def _color_plaquettes_2color(
        self, plaq_sets: Dict[str, List[Tuple[int, int, int, int]]]
    ) -> Dict[str, Dict[str, List[Tuple[int, int, int, int]]]]:
        # Simple 2-coloring by parity of i to avoid conflicts
        colored: Dict[str, Dict[str, List[Tuple[int, int, int, int]]]] = {}
        for key, lst in plaq_sets.items():
            A, B = [], []
            for (i, j, a, b) in lst:
                if i % 2 == 0:
                    A.append((i, j, a, b))
                else:
                    B.append((i, j, a, b))
            colored[key] = {"A": A, "B": B}
        return colored

    def _build_APSJ_edges_2color(self) -> Dict[str, List[Tuple[int, int]]]:
        edges_A: List[Tuple[int, int]] = []
        edges_B: List[Tuple[int, int]] = []
        if self.n_occ_spatial <= 0 or self.n_vir_spatial <= 0:
            return {"A": [], "B": []}
        for i in range(self.n_occ_spatial):
            take = min(self.k_APSJ, self.n_vir_spatial)
            for t in range(take):
                a = self.n_occ_spatial + ((i + t) % self.n_vir_spatial)
                if t % 2 == 0:
                    edges_A.append((i, a))
                else:
                    edges_B.append((i, a))
        return {"A": edges_A, "B": edges_B}

    def _build_mixer_edges_all(self) -> List[Tuple[int, int]]:
        # Use APSJ edges superset as mixer candidates
        all_edges = self._build_APSJ_edges_2color()
        edges = list(dict.fromkeys(all_edges["A"] + all_edges["B"]))  # unique order
        return edges

    def _select_mixer_edges_per_layer(self) -> List[List[Tuple[int, int]]]:
        layers: List[List[Tuple[int, int]]] = []
        total = len(self.mixer_edges_all)
        if total == 0:
            return [[] for _ in range(self.L)]
        m_pick = max(0, min(total, int(round(self.rho_m * total))))
        if m_pick == 0:
            return [[] for _ in range(self.L)]
        step = max(1, m_pick // 2)
        for ell in range(self.L):
            start = (ell * step) % total
            sel = [self.mixer_edges_all[(start + k) % total] for k in range(m_pick)]
            layers.append(sel)
        return layers

    def _build_virtual_chain_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_vir_spatial <= 1:
            return edges
        a0 = self.n_occ_spatial
        for d in range(self.n_vir_spatial - 1):
            edges.append((a0 + d, a0 + d + 1))
        return edges

    def _select_forest_edges_2color(self) -> Dict[str, List[Tuple[int, int]]]:
        chain = self._build_virtual_chain_edges()
        if not chain:
            return {"A": [], "B": []}
        # Select a fraction of edges according to rho_forest from both parity classes
        A_all = [e for k, e in enumerate(chain) if k % 2 == 0]
        B_all = [e for k, e in enumerate(chain) if k % 2 == 1]
        take_A = int(round(self.rho_forest * len(A_all)))
        take_B = int(round(self.rho_forest * len(B_all)))
        return {"A": A_all[:take_A], "B": B_all[:take_B]}

    def _build_virtual_ring_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_vir_spatial <= 1:
            return edges
        a0 = self.n_occ_spatial
        for d in range(self.n_vir_spatial - 1):
            edges.append((a0 + d, a0 + d + 1))
        edges.append((a0 + self.n_vir_spatial - 1, a0))
        return edges

    def _build_pfswap_edges(self) -> List[Tuple[int, int]]:
        # Use (i, a_i) as routing edges
        edges: List[Tuple[int, int]] = []
        if self.n_occ_spatial <= 0 or self.n_vir_spatial <= 0:
            return edges
        for i in range(self.n_occ_spatial):
            a = self.n_occ_spatial + (i % self.n_vir_spatial)
            edges.append((i, a))
        return edges

    # ------------------------------ circuit ------------------------------

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the T12R-ZGroup-CAT-PRC ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Pass angles by indexing; do not reassign.
        """
        idx = 0

        # Prepare |HF> in HalfUp ordering (doubly occupy first n_occ_spatial spatial orbitals)
        for i in range(self.n_occ_spatial):
            qml.PauliX(wires=self._alpha(i))
            qml.PauliX(wires=self._beta(i))

        # Preamble: XY HF-kick (shared per spin), then grouped J_occ,pre (ZZ on alpha-beta pairs)
        delta_up = params[idx]; idx += 1
        delta_dn = params[idx]; idx += 1
        if self.n_vir_spatial > 0:
            for i in range(self.n_occ_spatial):
                a = self.n_occ_spatial + (i % self.n_vir_spatial)
                self._apply_rxy(theta=delta_up, w1=self._alpha(i), w2=self._alpha(a))
                self._apply_rxy(theta=delta_dn, w1=self._beta(i), w2=self._beta(a))
        # Grouped Z-diagonal: per-occupied alpha-beta ZZ phases
        for i in range(self.n_occ_spatial):
            z0 = params[idx]; idx += 1
            qml.IsingZZ(phi=z0, wires=[self._alpha(i), self._beta(i)])

        # Layers
        for ell in range(self.L):
            s_idx = ell % 3
            key = "ABC"[ell % 3]

            # 1) Backbone singles (spin-tied XY on M-set)
            for (i, a) in self.M_sets[s_idx]:
                th = params[idx]; idx += 1
                self._apply_rxy(theta=th, w1=self._alpha(i), w2=self._alpha(a))
                self._apply_rxy(theta=th, w1=self._beta(i), w2=self._beta(a))

            # 2) Immediate seniority-zero pair-doubles for same pairs
            for (i, a) in self.M_sets[s_idx]:
                kap = params[idx]; idx += 1
                self._apply_rxy(theta=kap, w1=self._alpha(i), w2=self._alpha(a))
                self._apply_rxy(theta=kap, w1=self._beta(i), w2=self._beta(a))
                # grouped-like local ZZ components for pair channel
                qml.IsingZZ(phi=0.5 * kap, wires=[self._alpha(i), self._beta(i)])
                qml.IsingZZ(phi=-0.5 * kap, wires=[self._alpha(a), self._beta(a)])

            # 3) Independent ABC plaquettes with two-color XY and grouped Zdiag
            # XY batches: color A then color B (disjoint within each color)
            for (i, j, a, b) in self.plaq_colors[key]["A"]:
                eta = params[idx]; idx += 1
                self._apply_rxy(theta=eta, w1=self._alpha(i), w2=self._alpha(a))
                self._apply_rxy(theta=eta, w1=self._alpha(j), w2=self._alpha(b))
                self._apply_rxy(theta=eta, w1=self._beta(i), w2=self._beta(a))
                self._apply_rxy(theta=eta, w1=self._beta(j), w2=self._beta(b))
            for (i, j, a, b) in self.plaq_colors[key]["B"]:
                eta = params[idx]; idx += 1
                self._apply_rxy(theta=eta, w1=self._alpha(i), w2=self._alpha(a))
                self._apply_rxy(theta=eta, w1=self._alpha(j), w2=self._alpha(b))
                self._apply_rxy(theta=eta, w1=self._beta(i), w2=self._beta(a))
                self._apply_rxy(theta=eta, w1=self._beta(j), w2=self._beta(b))
            # Grouped Z-diagonal for all plaquettes in this set
            for (i, j, a, b) in self.plaq_sets[key]:
                z_plaq = params[idx]; idx += 1
                chi_plaq = params[idx]; idx += 1
                qml.IsingZZ(phi=+0.25 * z_plaq, wires=[self._alpha(i), self._alpha(j)])
                qml.IsingZZ(phi=-0.25 * z_plaq, wires=[self._alpha(a), self._alpha(b)])
                qml.IsingZZ(phi=+0.25 * z_plaq, wires=[self._beta(i), self._beta(j)])
                qml.IsingZZ(phi=-0.25 * z_plaq, wires=[self._beta(a), self._beta(b)])
                # Cross-number diagonal couplings (conflict-aware grouped)
                qml.IsingZZ(phi=+0.25 * chi_plaq, wires=[self._alpha(i), self._alpha(b)])
                qml.IsingZZ(phi=+0.25 * chi_plaq, wires=[self._alpha(j), self._alpha(a)])
                qml.IsingZZ(phi=+0.25 * chi_plaq, wires=[self._beta(i), self._beta(b)])
                qml.IsingZZ(phi=+0.25 * chi_plaq, wires=[self._beta(j), self._beta(a)])

            # 4) In-layer APSJ: XY in two colors, then grouped J_occ ZZ
            for (i, a) in self.APSJ_edges_by_color["A"]:
                alp = params[idx]; idx += 1
                self._apply_rxy(theta=alp, w1=self._alpha(i), w2=self._alpha(a))
                self._apply_rxy(theta=alp, w1=self._beta(i), w2=self._beta(a))
            for (i, a) in self.APSJ_edges_by_color["B"]:
                alp = params[idx]; idx += 1
                self._apply_rxy(theta=alp, w1=self._alpha(i), w2=self._alpha(a))
                self._apply_rxy(theta=alp, w1=self._beta(i), w2=self._beta(a))
            # Grouped ZZ per occupied orbital
            for i in range(self.n_occ_spatial):
                zstar = params[idx]; idx += 1
                qml.IsingZZ(phi=zstar, wires=[self._alpha(i), self._beta(i)])

            # 5) Sparse mixer (spin-tied XY on selected occ-vir edges)
            if ell < len(self.mixer_edges_layers):
                for (i, a) in self.mixer_edges_layers[ell]:
                    phi = params[idx]; idx += 1
                    self._apply_rxy(theta=phi, w1=self._alpha(i), w2=self._alpha(a))
                    self._apply_rxy(theta=phi, w1=self._beta(i), w2=self._beta(a))

            # 6) Pair-forest (two-color) across virtual chains
            for (u, v) in self.forest_edges_by_color["A"]:
                omg = params[idx]; idx += 1
                self._apply_rxy(theta=omg, w1=self._alpha(u), w2=self._alpha(v))
                self._apply_rxy(theta=omg, w1=self._beta(u), w2=self._beta(v))
            for (u, v) in self.forest_edges_by_color["B"]:
                omg = params[idx]; idx += 1
                self._apply_rxy(theta=omg, w1=self._alpha(u), w2=self._alpha(v))
                self._apply_rxy(theta=omg, w1=self._beta(u), w2=self._beta(v))

            # 7) Per-layer pair-ring coupler (shared per spin)
            psi_up = params[idx]; idx += 1
            psi_dn = params[idx]; idx += 1
            for (u, v) in self.virtual_ring_edges:
                self._apply_rxy(theta=psi_up, w1=self._alpha(u), w2=self._alpha(v))
            for (u, v) in self.virtual_ring_edges:
                self._apply_rxy(theta=psi_dn, w1=self._beta(u), w2=self._beta(v))

            # 8) Two-level pFSWAP on selected routing edges (spin-tied, cancels net when optimized)
            for (i, a) in self.pfswap_edges:
                t1 = params[idx]; idx += 1
                t2 = params[idx]; idx += 1
                self._apply_rxy(theta=t1, w1=self._alpha(i), w2=self._alpha(a))
                self._apply_rxy(theta=t1, w1=self._beta(i), w2=self._beta(a))
                self._apply_rxy(theta=t2, w1=self._alpha(i), w2=self._alpha(a))
                self._apply_rxy(theta=t2, w1=self._beta(i), w2=self._beta(a))

        return None
