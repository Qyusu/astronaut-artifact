from typing import cast, Dict, List, Optional, Tuple

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class IBABPDSJpFAnsatz(BaseVQEAnsatz):
    """Interleaved Backbone + A/B Pair‑Doubles with Star‑Jastrow and Per‑Layer Dimer for Tiny Irreps (IB‑ABPD‑SJ‑pF).

    Number-conserving, spin-adapted ansatz with O(N) parameters per layer. Default hyperparameters
    and topology selections are automatically sized from the Hamiltonian active space using only
    allowed getters.

    Args:
        device: QXMT device wrapper.
        hamiltonian: MolecularHamiltonian (only allowed get_* methods are used).
        L: Target number of layers (used if auto_layers=False). Default 3.
        auto_layers: If True, automatically pick L from a correlation proxy and clamp to L_max.
        L_max: Maximum layers when auto_layers=True. Default 6.
        eps_layer: Target energy per-layer (Hartree) used by auto_layers. Default 0.06.
        k_top: Star‑Jastrow Top‑k virtuals per occupied orbital. Default 2.
        rho_m: Sparse mixer density fraction in [0,1] wrt K=min(n_occ,n_vir). Default 0.5.
        include_trees: Enable optional intra‑space OrbitalRotation trees. Default False.
        share_star_zeta: Share a single Star‑Jastrow angle across all layers. Default False.
        use_pfswap: Include two complementary FermionicSWAP networks per layer. Default True.
        per_layer_dimer: If tiny irrep (2e in 2 spin orbitals), include a 2‑param dimer block per layer. Default True.
        routing: Routing heuristic for pFSWAP scheduling ("chain" or "rainbow"). Default "chain".
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        auto_layers: bool = True,
        L_max: int = 6,
        eps_layer: float = 0.06,
        k_top: int = 2,
        rho_m: float = 0.5,
        include_trees: bool = False,
        share_star_zeta: bool = False,
        use_pfswap: bool = True,
        per_layer_dimer: bool = True,
        routing: str = "chain",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Size active space using only allowed getters
        n_qubits = int(self.hamiltonian.get_n_qubits())
        n_spin_active = int(self.hamiltonian.get_active_spin_orbitals())
        if n_spin_active <= 0:
            n_spin_active = int(self.hamiltonian.get_spin_orbitals())
        if n_spin_active <= 0:
            n_spin_active = n_qubits
        self.n_qubits = min(n_qubits, n_spin_active)
        if self.n_qubits % 2 == 1:  # enforce even for spin pairs
            self.n_qubits -= 1
        self.n_spatial = max(0, self.n_qubits // 2)

        n_elec = int(self.hamiltonian.get_active_electrons())
        if n_elec <= 0:
            n_elec = int(self.hamiltonian.get_electrons())
        self.n_occ = max(0, min(self.n_spatial, n_elec // 2))
        self.n_vir = max(0, self.n_spatial - self.n_occ)
        self.K = min(self.n_occ, self.n_vir)  # matching size per layer

        # Store hyperparameters
        self.include_trees = bool(include_trees)
        self.share_star_zeta = bool(share_star_zeta)
        self.use_pfswap = bool(use_pfswap)
        self.per_layer_dimer = bool(per_layer_dimer)
        self.k_top = max(1, int(k_top))
        self.rho_m = float(rho_m)
        self.routing = routing if routing in ("chain", "rainbow") else "chain"

        # Automatic layer selection from a simple correlation proxy if requested
        if auto_layers:
            # Proxy: scale with available occ-vir edges and size; conservative cap
            corr_proxy = 0.03 * float(self.K)  # Hartree proxy
            L_auto = int(np.clip(int(np.ceil(corr_proxy / float(eps_layer))) if eps_layer > 0 else 3, 1, int(L_max)))
            self.L = L_auto
        else:
            self.L = max(1, int(L))

        # Indices for occupied and virtual spatial orbitals
        self.occ_orbs: List[int] = list(range(self.n_occ))
        self.vir_orbs: List[int] = list(range(self.n_occ, self.n_spatial))

        # Backbone alternating matchings M(1), M(2), repeated across layers
        self.backbone_pairs_per_layer: List[List[Tuple[int, int]]] = []
        base_pairs: List[Tuple[int, int]] = []
        alt_pairs: List[Tuple[int, int]] = []
        if self.K > 0:
            base_pairs = [(self.occ_orbs[i], self.vir_orbs[i]) for i in range(self.K)]
            for i in range(self.K):
                a_idx = (i + 1) % max(1, self.n_vir)
                alt_pairs.append((self.occ_orbs[i], self.vir_orbs[a_idx]))
        for ell in range(self.L):
            self.backbone_pairs_per_layer.append(base_pairs if (ell % 2 == 0) else alt_pairs)

        # Pair-doubles disjoint sets P_A, P_B chosen from base_pairs (static across layers)
        self.pairs_A: List[Tuple[int, int]] = [p for j, p in enumerate(base_pairs) if j % 2 == 0]
        self.pairs_B: List[Tuple[int, int]] = [p for j, p in enumerate(base_pairs) if j % 2 == 1]

        # Sparse mixer edges S^A and S^B per layer (split of top candidates)
        self.mixer_edges_A_per_layer: List[List[Tuple[int, int]]] = []
        self.mixer_edges_B_per_layer: List[List[Tuple[int, int]]] = []
        m_count = int(round(self.rho_m * self.K)) if self.K > 0 else 0
        if self.K > 0:
            m_count = max(0, min(self.K, m_count))
        for ell in range(self.L):
            edges: List[Tuple[int, int]] = []
            if self.K > 0 and m_count > 0:
                shift = (2 * ell + 1) % max(1, self.n_vir)
                cand: List[Tuple[Tuple[int, int], float]] = []
                for i in range(self.K):
                    a_idx = (i + shift) % self.n_vir
                    i_orb, a_orb = self.occ_orbs[i], self.vir_orbs[a_idx]
                    w = 1.0 / (1.0 + abs(a_orb - i_orb))  # locality proxy
                    cand.append(((i_orb, a_orb), w))
                cand.sort(key=lambda x: x[1], reverse=True)
                edges = [pa for (pa, _w) in cand[:m_count]]
            # split into A/B interleaved
            self.mixer_edges_A_per_layer.append([e for k, e in enumerate(edges) if k % 2 == 0])
            self.mixer_edges_B_per_layer.append([e for k, e in enumerate(edges) if k % 2 == 1])

        # Star‑Jastrow Top‑k(i) with weights (locality proxy)
        self.star_topk: Dict[int, List[Tuple[int, float]]] = {}
        for i in self.occ_orbs:
            cand_ab: List[Tuple[int, float]] = []
            for a in self.vir_orbs:
                w = 1.0 / (1.0 + abs(a - i))
                cand_ab.append((a, w))
            cand_ab.sort(key=lambda x: x[1], reverse=True)
            self.star_topk[i] = cand_ab[: min(self.k_top, len(cand_ab))]

        # Intra-space tree edges (linear chains as lightweight spanning trees)
        self.tree_edges_occ: List[Tuple[int, int]] = []
        self.tree_edges_vir: List[Tuple[int, int]] = []
        if self.include_trees:
            if self.n_occ >= 2:
                self.tree_edges_occ = [(o, o + 1) for o in range(self.n_occ - 1)]
            if self.n_vir >= 2:
                vir0 = self.n_occ
                self.tree_edges_vir = [(vir0 + v, vir0 + v + 1) for v in range(self.n_vir - 1)]

        # pFSWAP networks: complementary disjoint pairings depending on routing
        self.pfswap_pairs_1: List[Tuple[int, int]] = []
        self.pfswap_pairs_2: List[Tuple[int, int]] = []
        if self.use_pfswap:
            if self.routing == "chain":
                for w in range(0, self.n_qubits - 1, 2):
                    self.pfswap_pairs_1.append((w, w + 1))
                for w in range(1, self.n_qubits - 1, 2):
                    self.pfswap_pairs_2.append((w, w + 1))
            else:  # "rainbow" — still use local pairs but alternate grouping by halves
                mid = self.n_qubits // 2
                for w in range(0, mid, 2):
                    if w + 1 < self.n_qubits:
                        self.pfswap_pairs_1.append((w, w + 1))
                for w in range(mid, self.n_qubits - 1, 2):
                    self.pfswap_pairs_2.append((w, w + 1))

        # Fixed tiny symmetry-breaking phase
        self.delta_sym_break = 0.01

        # Parameter bookkeeping
        self.slices = {
            "kick": None,
            "dimer": [],  # per layer if applied
            "backbone": [],  # per layer
            "star": [],  # per layer unless shared
            "mixA": [],  # per layer
            "pair": [],  # per layer
            "mixB": [],  # per layer
            "phases": [],  # per layer
            "trees": [],  # per layer (optional)
            "pfs1": [],  # per layer (optional)
            "pfs2": [],  # per layer (optional)
        }

        idx = 0
        # Global HF kick (single angle)
        self.slices["kick"] = slice(idx, idx + 1)
        idx += 1

        # Optional shared Star‑Jastrow parameter across layers
        self.shared_star_index: Optional[int] = None
        if self.share_star_zeta:
            self.shared_star_index = idx
            idx += 1

        # Per-layer parameter blocks
        for ell in range(self.L):
            # Backbone M^(ell)
            bcount = len(self.backbone_pairs_per_layer[ell])
            self.slices["backbone"].append(slice(idx, idx + bcount))
            idx += bcount

            # Per-layer dimer block if tiny irrep (n_occ=n_vir=1)
            if self.per_layer_dimer and self.n_occ == 1 and self.n_vir == 1:
                self.slices["dimer"].append(slice(idx, idx + 2))  # (alpha-like XY, beta-like ZZ phase)
                idx += 2
            else:
                self.slices["dimer"].append(slice(idx, idx))

            # Star‑Jastrow (per layer or shared)
            if self.share_star_zeta:
                self.slices["star"].append(slice(self.shared_star_index, self.shared_star_index + 1))
            else:
                self.slices["star"].append(slice(idx, idx + 1))
                idx += 1

            # Mix‑A
            mA = len(self.mixer_edges_A_per_layer[ell])
            self.slices["mixA"].append(slice(idx, idx + mA))
            idx += mA

            # Pair‑doubles on P_A or P_B alternating across layers
            pair_set = self.pairs_A if (ell % 2 == 0) else self.pairs_B
            pcount = len(pair_set)
            self.slices["pair"].append(slice(idx, idx + pcount))
            idx += pcount

            # Mix‑B
            mB = len(self.mixer_edges_B_per_layer[ell])
            self.slices["mixB"].append(slice(idx, idx + mB))
            idx += mB

            # Content phases per spatial orbital
            self.slices["phases"].append(slice(idx, idx + self.n_spatial))
            idx += self.n_spatial

            # Optional intra-space trees
            if self.include_trees:
                tcount = len(self.tree_edges_occ) + len(self.tree_edges_vir)
                self.slices["trees"].append(slice(idx, idx + tcount))
                idx += tcount
            else:
                self.slices["trees"].append(slice(idx, idx))

            # Two-level pFSWAP layers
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

    # -------------------- helpers --------------------
    def _alpha(self, r: int) -> int:
        return 2 * r

    def _beta(self, r: int) -> int:
        return 2 * r + 1

    def _path(self, u: int, v: int) -> List[int]:
        step = 1 if v >= u else -1
        return list(range(u, v + step, step))

    def _single_excitation_spin_tied(self, theta: float, i: int, a: int) -> None:
        wa0, wa1 = self._alpha(i), self._alpha(a)
        wb0, wb1 = self._beta(i), self._beta(a)
        qml.FermionicSingleExcitation(weight=theta, wires=self._path(wa0, wa1))
        qml.FermionicSingleExcitation(weight=theta, wires=self._path(wb0, wb1))

    def _pair_double(self, kappa: float, i: int, a: int) -> None:
        w1 = [self._alpha(i), self._beta(i)]
        w2 = [self._alpha(a), self._beta(a)]
        qml.FermionicDoubleExcitation(weight=kappa, wires1=w1, wires2=w2)

    def _content_phase(self, phi: float, r: int) -> None:
        qml.RZ(phi=phi, wires=self._alpha(r))
        qml.RZ(phi=phi, wires=self._beta(r))

    def _star_jastrow(self, zeta: float) -> None:
        if zeta == 0.0:
            return
        for i in self.occ_orbs:
            for a, w in self.star_topk.get(i, []):
                if w == 0.0:
                    continue
                qml.IsingZZ(phi=zeta * w, wires=[self._alpha(i), self._alpha(a)])
                qml.IsingZZ(phi=zeta * w, wires=[self._beta(i), self._beta(a)])

    def _hf_bitstring(self) -> np.ndarray:
        bits = np.zeros(self.n_qubits, dtype=int)
        for p in range(self.n_occ):
            bits[self._alpha(p)] = 1
            bits[self._beta(p)] = 1
        return bits

    # -------------------- circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the IB‑ABPD‑SJ‑pF ansatz.

        Args:
            params (qml.numpy.ndarray): flat vector of trainable parameters, shape (n_params,).
        """
        # Prepare HF reference
        if self.n_qubits > 0:
            qml.BasisState(state=self._hf_bitstring(), wires=list(range(self.n_qubits)))
        if self.n_spatial > 0:
            qml.RZ(phi=self.delta_sym_break, wires=self._alpha(0))  # tiny symmetry-breaking phase

        # Global HF kick
        kick = params[self.slices["kick"]][0]
        if self.n_vir > 0:
            for i in self.occ_orbs:
                a_star = self.vir_orbs[i % self.n_vir]
                self._single_excitation_spin_tied(theta=kick, i=i, a=a_star)

        # Layers
        for ell in range(self.L):
            # 1) Backbone
            b_slice = self.slices["backbone"][ell]
            b_pairs = self.backbone_pairs_per_layer[ell]
            for k, (i, a) in enumerate(b_pairs):
                theta = params[b_slice][k]
                self._single_excitation_spin_tied(theta=theta, i=i, a=a)

            # 2) Per-layer dimer (tiny irrep only)
            d_slice = self.slices["dimer"][ell]
            if d_slice.stop - d_slice.start == 2:
                d_alpha, d_beta = params[d_slice]
                i0, a0 = self.occ_orbs[0], self.vir_orbs[0]
                self._single_excitation_spin_tied(theta=d_alpha, i=i0, a=a0)
                qml.IsingZZ(phi=d_beta, wires=[self._alpha(i0), self._alpha(a0)])
                qml.IsingZZ(phi=d_beta, wires=[self._beta(i0), self._beta(a0)])

            # 3) Star‑Jastrow
            z_slice = self.slices["star"][ell]
            zeta = params[z_slice][0]
            self._star_jastrow(zeta=zeta)

            # 4) Mix‑A
            mA_slice = self.slices["mixA"][ell]
            edgesA = self.mixer_edges_A_per_layer[ell]
            for k, (i, a) in enumerate(edgesA):
                phiA = params[mA_slice][k]
                self._single_excitation_spin_tied(theta=phiA, i=i, a=a)

            # 5) Pair‑doubles (alternate A/B sets across layers)
            p_slice = self.slices["pair"][ell]
            pair_set = self.pairs_A if (ell % 2 == 0) else self.pairs_B
            for k, (i, a) in enumerate(pair_set):
                kappa = params[p_slice][k]
                self._pair_double(kappa=kappa, i=i, a=a)

            # 6) Mix‑B
            mB_slice = self.slices["mixB"][ell]
            edgesB = self.mixer_edges_B_per_layer[ell]
            for k, (i, a) in enumerate(edgesB):
                phiB = params[mB_slice][k]
                self._single_excitation_spin_tied(theta=phiB, i=i, a=a)

            # 7) Content phases
            ph_slice = self.slices["phases"][ell]
            for r in range(self.n_spatial):
                self._content_phase(phi=params[ph_slice][r], r=r)

            # Optional intra-space orbital-relaxation trees
            t_slice = self.slices["trees"][ell]
            if t_slice.stop - t_slice.start > 0:
                t_idx = 0
                for (u, v) in self.tree_edges_occ:
                    qml.OrbitalRotation(phi=params[t_slice][t_idx], wires=[self._alpha(u), self._beta(u), self._alpha(v), self._beta(v)])
                    t_idx += 1
                for (u, v) in self.tree_edges_vir:
                    qml.OrbitalRotation(phi=params[t_slice][t_idx], wires=[self._alpha(u), self._beta(u), self._alpha(v), self._beta(v)])
                    t_idx += 1

            # 8) Two-level pFSWAP networks
            if self.use_pfswap:
                s1 = self.slices["pfs1"][ell]
                s2 = self.slices["pfs2"][ell]
                for k, (w0, w1) in enumerate(self.pfswap_pairs_1):
                    qml.FermionicSWAP(phi=params[s1][k], wires=[w0, w1])
                for k, (w0, w1) in enumerate(self.pfswap_pairs_2):
                    qml.FermionicSWAP(phi=params[s2][k], wires=[w0, w1])
