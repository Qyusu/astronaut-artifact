from typing import cast, Dict, List, Optional, Tuple

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HKAPDSJDRAnsatz(BaseVQEAnsatz):
    """HF‑Kicked Alternating Pair‑Doubles with Star‑Jastrow and Dimer Rescue (HK‑APD‑SJ‑DR).

    This ansatz is number-conserving and spin-adapted (alpha/beta tied), with O(N) parameters per layer.

    Hyperparameters use physics-motivated defaults and are automatically sized from the
    provided MolecularHamiltonian active space where possible.

    Args:
        device: QXMT device wrapper.
        hamiltonian: MolecularHamiltonian (only get_* methods are used).
        L: number of alternating layers (default 3).
        k_top: Top-k virtual partners per occupied orbital used in Star-Jastrow (default 2).
        rho_m: Sparse mixer density in [0,1] w.r.t. min(n_occ, n_vir) per layer (default 0.5).
        include_trees: Enable intra-space orbital-relaxation Givens trees via qml.OrbitalRotation (default False).
        share_star_zeta: Share a single Star-Jastrow angle across all layers (default False).
        use_pfswap: Include two complementary FermionicSWAP networks per layer (default True).
        init_method: Initialization hint string (not used to set params here; kept for interface completeness).
        dimer_rescue: Enable dimer rescue block when 2e in 2 spatial orbitals (default True).
        mu: Mixer weight blend scalar (placeholder; kept for interface completeness).
        nu: Pair weight blend scalar (placeholder; kept for interface completeness).
        lam: Tree weight blend scalar (placeholder; kept for interface completeness).

    Notes:
        - The ansatz assumes interleaved spin-wire ordering per spatial orbital: [alpha_0, beta_0, alpha_1, beta_1, ...].
        - Only the allowed MolecularHamiltonian methods are used to size the active space.
        - The order of parameters in the flat params vector is deterministic and summarized by internal slices.
          External optimizers only need the total count n_params.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        k_top: int = 2,
        rho_m: float = 0.5,
        include_trees: bool = False,
        share_star_zeta: bool = False,
        use_pfswap: bool = True,
        init_method: str = "perturbative_seed",
        dimer_rescue: bool = True,
        mu: float = 0.5,
        nu: float = 0.3,
        lam: float = 0.2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Size the active space using only allowed getters
        n_qubits = int(self.hamiltonian.get_n_qubits())
        n_spin_active = int(self.hamiltonian.get_active_spin_orbitals())
        if n_spin_active <= 0:
            n_spin_active = int(self.hamiltonian.get_spin_orbitals())
        if n_spin_active <= 0:
            n_spin_active = n_qubits
        self.n_qubits = min(n_qubits, n_spin_active)
        # enforce even number of spin orbitals
        if self.n_qubits % 2 == 1:
            self.n_qubits -= 1
        self.n_spatial = self.n_qubits // 2

        n_elec = int(self.hamiltonian.get_active_electrons())
        if n_elec <= 0:
            n_elec = int(self.hamiltonian.get_electrons())
        # closed-shell assumption for spin-tied blocks
        self.n_occ = max(0, min(self.n_spatial, n_elec // 2))
        self.n_vir = max(0, self.n_spatial - self.n_occ)

        # Store hyperparameters
        self.L = max(1, int(L))
        self.k_top = max(1, int(k_top))
        self.rho_m = float(rho_m)
        self.include_trees = bool(include_trees)
        self.share_star_zeta = bool(share_star_zeta)
        self.use_pfswap = bool(use_pfswap)
        self.init_method = str(init_method)
        self.dimer_rescue = bool(dimer_rescue)
        self.mu = float(mu)
        self.nu = float(nu)
        self.lam = float(lam)

        # Index sets
        self.occ_orbs: List[int] = list(range(self.n_occ))
        self.vir_orbs: List[int] = list(range(self.n_occ, self.n_spatial))
        self.K = min(self.n_occ, self.n_vir)

        # Precompute pairings for backbones M(1) and M(2)
        self.backbone_pairs_per_layer: List[List[Tuple[int, int]]] = []
        base_pairs = [(self.occ_orbs[i], self.vir_orbs[i]) for i in range(self.K)] if self.K > 0 else []
        alt_pairs = []
        if self.K > 0 and self.n_vir > 0:
            for i in range(self.K):
                a_idx = (i + 1) % self.n_vir
                alt_pairs.append((self.occ_orbs[i], self.vir_orbs[a_idx]))
        for ell in range(self.L):
            self.backbone_pairs_per_layer.append(base_pairs if ell % 2 == 0 else alt_pairs)

        # Pair-doubles disjoint sets P_A and P_B from base_pairs indices
        self.pairs_A: List[Tuple[int, int]] = [p for j, p in enumerate(base_pairs) if j % 2 == 0]
        self.pairs_B: List[Tuple[int, int]] = [p for j, p in enumerate(base_pairs) if j % 2 == 1]

        # Mixer edges per layer (sparse based on rho_m) with simple distance-based proxy weights
        self.mixer_edges_per_layer: List[List[Tuple[int, int]]] = []
        m_count = int(round(self.rho_m * self.K)) if self.K > 0 else 0
        if self.K > 0:
            m_count = max(0, min(self.K, m_count))
        for ell in range(self.L):
            edges: List[Tuple[int, int]] = []
            if self.K > 0 and m_count > 0:
                shift = (ell + 2) % max(1, self.n_vir)
                cand = []
                for i in range(self.K):
                    a_idx = (i + shift) % self.n_vir
                    i_orb, a_orb = self.occ_orbs[i], self.vir_orbs[a_idx]
                    w = 1.0 / (1.0 + abs(a_orb - i_orb))
                    cand.append(((i_orb, a_orb), w))
                cand.sort(key=lambda x: x[1], reverse=True)
                edges = [pa for (pa, _w) in cand[:m_count]]
            self.mixer_edges_per_layer.append(edges)

        # Star-Jastrow Top-k map (distance-based top-k)
        self.star_topk: Dict[int, List[Tuple[int, float]]] = {}
        for i in self.occ_orbs:
            if self.n_vir == 0:
                self.star_topk[i] = []
                continue
            cand = []
            for a in self.vir_orbs:
                w = 1.0 / (1.0 + abs(a - i))
                cand.append((a, w))
            cand.sort(key=lambda x: x[1], reverse=True)
            self.star_topk[i] = cand[: min(self.k_top, len(cand))]

        # Intra-space tree edges (linear chain as a simple max-weight spanning tree proxy)
        self.tree_edges_occ: List[Tuple[int, int]] = []
        self.tree_edges_vir: List[Tuple[int, int]] = []
        if self.include_trees:
            if self.n_occ >= 2:
                self.tree_edges_occ = [(o, o + 1) for o in range(self.n_occ - 1)]
            if self.n_vir >= 2:
                vir0 = self.n_occ
                self.tree_edges_vir = [(vir0 + v, vir0 + v + 1) for v in range(self.n_vir - 1)]

        # pFSWAP networks: complementary pairings on spin orbital chain
        self.pfswap_pairs_1: List[Tuple[int, int]] = []
        self.pfswap_pairs_2: List[Tuple[int, int]] = []
        if self.use_pfswap:
            # disjoint pairs (0,1), (2,3), ... and shifted (1,2), (3,4), ...
            for w in range(0, self.n_qubits - 1, 2):
                self.pfswap_pairs_1.append((w, w + 1))
            for w in range(1, self.n_qubits - 1, 2):
                self.pfswap_pairs_2.append((w, w + 1))

        # Fixed tiny phase to break residual commuting symmetries
        self.delta_sym_break = 0.01

        # Parameter layout and total count
        self.slices = {
            "kick": None,
            "dimer": None,
            "backbone": [],  # per layer
            "pair": [],  # per layer
            "phases": [],  # per layer
            "star": [],  # per layer unless shared
            "mixer": [],  # per layer
            "trees": [],  # per layer if enabled
            "pfs1": [],  # per layer if enabled
            "pfs2": [],  # per layer if enabled
        }

        idx = 0
        # 0) HF kick: 1 angle
        self.slices["kick"] = slice(idx, idx + 1)
        idx += 1

        # 0.5) Dimer rescue: if exactly 1 occ and 1 vir orbital
        self.apply_dimer = self.dimer_rescue and (self.n_occ == 1 and self.n_vir == 1)
        if self.apply_dimer:
            self.slices["dimer"] = slice(idx, idx + 2)  # (alpha, beta)
            idx += 2

        # Optional shared star-jastrow angle
        self.shared_star_index: Optional[int] = None
        if self.share_star_zeta:
            self.shared_star_index = idx
            self.slices["star"].append(slice(idx, idx + 1))
            idx += 1

        # Per-layer parameters
        for ell in range(self.L):
            # 1) Backbone
            bcount = len(self.backbone_pairs_per_layer[ell])
            self.slices["backbone"].append(slice(idx, idx + bcount))
            idx += bcount

            # 2) Pair-doubles: alternate P_A and P_B across layers
            pair_set = self.pairs_A if (ell % 2 == 0) else self.pairs_B
            pcount = len(pair_set)
            self.slices["pair"].append(slice(idx, idx + pcount))
            idx += pcount

            # 3) Content phases: one per spatial orbital (spin-tied)
            self.slices["phases"].append(slice(idx, idx + self.n_spatial))
            idx += self.n_spatial

            # 4) Star-Jastrow: 1 per layer unless shared
            if not self.share_star_zeta:
                self.slices["star"].append(slice(idx, idx + 1))
                idx += 1
            else:
                # reuse the shared index; keep slice bookkeeping uniform
                self.slices["star"].append(slice(self.shared_star_index, self.shared_star_index + 1))

            # 5) Sparse mixer
            mcount_layer = len(self.mixer_edges_per_layer[ell])
            self.slices["mixer"].append(slice(idx, idx + mcount_layer))
            idx += mcount_layer

            # 6) Intra-space trees
            if self.include_trees:
                tcount = len(self.tree_edges_occ) + len(self.tree_edges_vir)
                self.slices["trees"].append(slice(idx, idx + tcount))
                idx += tcount
            else:
                self.slices["trees"].append(slice(idx, idx))

            # 7) pFSWAP networks
            if self.use_pfswap:
                c1 = len(self.pfswap_pairs_1)
                c2 = len(self.pfswap_pairs_2)
                self.slices["pfs1"].append(slice(idx, idx + c1))
                idx += c1
                self.slices["pfs2"].append(slice(idx, idx + c2))
                idx += c2
            else:
                self.slices["pfs1"].append(slice(idx, idx))
                self.slices["pfs2"].append(slice(idx, idx))

        self.n_params = idx

    # -------------------- helper mappers --------------------
    def _alpha_wire(self, spatial: int) -> int:
        return 2 * spatial

    def _beta_wire(self, spatial: int) -> int:
        return 2 * spatial + 1

    def _apply_spin_tied_single_excitation(self, theta: float, i: int, a: int) -> None:
        wa = [self._alpha_wire(i), self._alpha_wire(a)]
        wb = [self._beta_wire(i), self._beta_wire(a)]
        # Fermionic single-excitation (Givens rotation) per spin
        qml.FermionicSingleExcitation(weight=theta, wires=wa)
        qml.FermionicSingleExcitation(weight=theta, wires=wb)

    def _apply_pair_doubles(self, kappa: float, i: int, a: int) -> None:
        w1 = [self._alpha_wire(i), self._beta_wire(i)]
        w2 = [self._alpha_wire(a), self._beta_wire(a)]
        qml.FermionicDoubleExcitation(weight=kappa, wires1=w1, wires2=w2)

    def _apply_content_phase(self, phi: float, r: int) -> None:
        qml.RZ(phi=phi, wires=self._alpha_wire(r))
        qml.RZ(phi=phi, wires=self._beta_wire(r))

    def _apply_star_jastrow(self, zeta: float) -> None:
        # Implement chemistry-weighted Jastrow using ZZ couplings on alpha-alpha and beta-beta channels
        for i in self.occ_orbs:
            for a, w in self.star_topk.get(i, []):
                if zeta == 0.0 or w == 0.0:
                    continue
                qml.IsingZZ(phi=zeta * w, wires=[self._alpha_wire(i), self._alpha_wire(a)])
                qml.IsingZZ(phi=zeta * w, wires=[self._beta_wire(i), self._beta_wire(a)])

    def _hf_bitstring(self) -> np.ndarray:
        # Closed-shell HF reference: fill first n_occ spatial orbitals with alpha/beta
        bits = np.zeros(self.n_qubits, dtype=int)
        for p in range(self.n_occ):
            bits[self._alpha_wire(p)] = 1
            bits[self._beta_wire(p)] = 1
        return bits

    # -------------------- circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HK‑APD‑SJ‑DR ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape is (n_params,).
        """
        # Prepare HF determinant via basis occupation
        hf_bits = self._hf_bitstring()
        if self.n_qubits > 0:
            qml.BasisState(state=hf_bits, wires=list(range(self.n_qubits)))

        # Tiny fixed symmetry-breaking phase on the first alpha wire if exists
        if self.n_spatial > 0:
            qml.RZ(phi=self.delta_sym_break, wires=self._alpha_wire(0))

        # 0) HF kick: single shared angle across occ->nearest vir pairs (if any virtuals)
        kick_angle = params[self.slices["kick"]][0]
        if self.n_vir > 0:
            for i in self.occ_orbs:
                a_star = self.vir_orbs[i % self.n_vir]
                self._apply_spin_tied_single_excitation(theta=kick_angle, i=i, a=a_star)

        # 0.5) Dimer rescue for 2e/2o sector
        if self.apply_dimer:
            dimer_alpha, dimer_beta = params[self.slices["dimer"]]
            i0 = self.occ_orbs[0]
            a0 = self.vir_orbs[0]
            # XY-like (single excitation) then ZZ content phase to span the 2-det manifold
            self._apply_spin_tied_single_excitation(theta=dimer_alpha, i=i0, a=a0)
            qml.IsingZZ(phi=dimer_beta, wires=[self._alpha_wire(i0), self._alpha_wire(a0)])
            qml.IsingZZ(phi=dimer_beta, wires=[self._beta_wire(i0), self._beta_wire(a0)])

        # Layers
        for ell in range(self.L):
            # 1) Backbone alternating matching
            b_slice = self.slices["backbone"][ell]
            b_pairs = self.backbone_pairs_per_layer[ell]
            for k, (i, a) in enumerate(b_pairs):
                theta = params[b_slice][k]
                self._apply_spin_tied_single_excitation(theta=theta, i=i, a=a)

            # 2) Pair-doubles on disjoint set (A/B)
            p_slice = self.slices["pair"][ell]
            pair_set = self.pairs_A if (ell % 2 == 0) else self.pairs_B
            for k, (i, a) in enumerate(pair_set):
                kappa = params[p_slice][k]
                self._apply_pair_doubles(kappa=kappa, i=i, a=a)

            # 3) Content phases per spatial orbital
            ph_slice = self.slices["phases"][ell]
            for r in range(self.n_spatial):
                phi = params[ph_slice][r]
                self._apply_content_phase(phi=phi, r=r)

            # 4) Star-Jastrow (per layer or shared)
            z_slice = self.slices["star"][ell]
            zeta = params[z_slice][0]
            self._apply_star_jastrow(zeta=zeta)

            # 5) Sparse chemistry-weighted mixer (spin-tied single excitations)
            m_slice = self.slices["mixer"][ell]
            m_edges = self.mixer_edges_per_layer[ell]
            for k, (i, a) in enumerate(m_edges):
                angle = params[m_slice][k]
                self._apply_spin_tied_single_excitation(theta=angle, i=i, a=a)

            # 6) Optional intra-space orbital-relaxation trees via OrbitalRotation
            t_slice = self.slices["trees"][ell]
            if self.include_trees:
                t_idx = 0
                for (u, v) in self.tree_edges_occ:
                    qml.OrbitalRotation(phi=params[t_slice][t_idx], wires=[self._alpha_wire(u), self._beta_wire(u), self._alpha_wire(v), self._beta_wire(v)])
                    t_idx += 1
                for (u, v) in self.tree_edges_vir:
                    qml.OrbitalRotation(phi=params[t_slice][t_idx], wires=[self._alpha_wire(u), self._beta_wire(u), self._alpha_wire(v), self._beta_wire(v)])
                    t_idx += 1

            # 7) Two-level pFSWAP networks for delocalization / routing
            if self.use_pfswap:
                s1 = self.slices["pfs1"][ell]
                s2 = self.slices["pfs2"][ell]
                for k, (w0, w1) in enumerate(self.pfswap_pairs_1):
                    qml.FermionicSWAP(phi=params[s1][k], wires=[w0, w1])
                for k, (w0, w1) in enumerate(self.pfswap_pairs_2):
                    qml.FermionicSWAP(phi=params[s2][k], wires=[w0, w1])
