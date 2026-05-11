from typing import cast, List, Tuple, Dict

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PCBRPlusPlusAnsatz(BaseVQEAnsatz):
    """PC-BR++: Parameter-Compressed Banded-Rings with Guarded DAX, Adaptive Sparsification

    Palindromic echoed block per layer:  H(+Θ/2) · F(+Θ) · H(−Θ/2)
    Components with spin-tying / spin-scalar:
      - U_loc: per-orbital Z phase on both spins (shared per spatial orbital)
      - U_J: distance-binned spin-scalar Jastrow ZZ
      - U_EX^{shared}: shared-angle same-spin XY on class-distance bins (OO, OV, VV)
      - U_EX^{free}: sparse additional same-spin XY edges near Fermi with per-edge angles
      - U_BG: banded Givens rotations (OrbitalRotation) with shared angle per band distance
      - U_DAX^{shared}: guarded density-assisted exchange (optional; disabled by default)
      - U_SPB^{ring}: singlet pair-breaking doubles arranged in commuting rings (one angle per ring)

    Defaults target high accuracy for molecular active spaces while keeping O(N)–O(N^2) scaling.

    Two-electron safeguard: if active electrons == 2, SPB and DAX are disabled and band width covers full span.

    Args:
        device: target device wrapper
        hamiltonian: molecular hamiltonian (ONLY uses get_* methods)
        L (int|None): number of echoed layers; if None, set by electrons rule (default None → auto, typically 2)
        jastrow_bins (int): number of Jastrow distance bins (capped by N_orb-1). Default 2.
        ex_bins (int|None): number of distance bins for shared EX; if None, equals jastrow_bins. Default None.
        deg_free (int): per-orbital degree cap for free EX edges. Default 2.
        max_dist_free (int|None): max distance for free EX candidate edges; if None, uses min(2, w or N_orb-1). Default None.
        w (int|None): band width for banded Givens; if None, default 2 (or N_orb-1 under two-electron safeguard). Default None.
        deg_spb (int): occupied-pair ring degree (i,j with j=i+d, d=1..deg_spb). Default 1.
        K (int): number of disjoint virtual (a,b) pairs per SPB ring. Default 2.
        enable_dax (bool): enable guarded DAX (shared groups). Default False.
        dax_groups (int): number of DAX groups if enabled; auto-capped. Default 0.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int | None = None,
        jastrow_bins: int = 2,
        ex_bins: int | None = None,
        deg_free: int = 2,
        max_dist_free: int | None = None,
        w: int | None = None,
        deg_spb: int = 1,
        K: int = 2,
        enable_dax: bool = False,
        dax_groups: int = 0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed API only
        n_qubits_hint = self.hamiltonian.get_n_qubits()
        n_spin_orb_active = self.hamiltonian.get_active_spin_orbitals()
        n_spin_orb_total = self.hamiltonian.get_spin_orbitals()
        self.n_qubits = n_spin_orb_active if n_spin_orb_active else (n_spin_orb_total if n_spin_orb_total else n_qubits_hint)
        self.n_qubits = int(self.n_qubits) if self.n_qubits is not None else 0
        self.n_orb = max(1, self.n_qubits // 2)

        n_e_active = self.hamiltonian.get_active_electrons()
        n_e_total = self.hamiltonian.get_electrons()
        self.n_e = int(n_e_active if n_e_active else (n_e_total if n_e_total else 0))
        self.n_occ = min(self.n_orb, self.n_e // 2)  # closed-shell HF assumption
        two_e_safeguard = (self.n_e == 2)

        # L rule (auto if None), cap in [2, 3] for stability by default
        if L is None:
            if self.n_e > 0:
                L_auto = 1 + round(max(0.0, (self.n_e - 2) / 4.0))
                self.L = min(max(2, L_auto), 3)
            else:
                self.L = 2
        else:
            self.L = max(1, int(L))

        # Hyperparameters
        self.jastrow_bins = max(0, int(jastrow_bins))
        self.ex_bins = self.jastrow_bins if ex_bins is None else max(0, int(ex_bins))
        self.deg_free = max(0, int(deg_free))
        self.deg_spb = max(0, int(deg_spb))
        self.K = max(0, int(K))
        self.enable_dax = bool(enable_dax) and (not two_e_safeguard)
        self.dax_groups = max(0, int(dax_groups)) if self.enable_dax else 0

        # Band width selection
        if two_e_safeguard:
            eff_w_default = max(0, self.n_orb - 1)
        else:
            eff_w_default = 2
        self.w = eff_w_default if (w is None) else max(0, min(int(w), max(0, self.n_orb - 1)))

        # Effective bins
        self.J_bins_eff = min(self.jastrow_bins, max(0, self.n_orb - 1))
        self.EX_bins_eff = min(self.ex_bins, max(0, self.n_orb - 1))

        # Max distance for free EX
        if max_dist_free is None:
            self.max_dist_free = min(2 if self.w == 0 else max(1, self.w), max(1, self.n_orb - 1))
        else:
            self.max_dist_free = max(1, min(int(max_dist_free), max(1, self.n_orb - 1)))

        # Wire maps
        self._alpha = lambda p: 2 * p
        self._beta = lambda p: 2 * p + 1

        # Build structures
        self.jastrow_pairs: List[List[Tuple[int, int]]] = self._build_distance_bins(self.J_bins_eff)
        self.class_order: List[str] = ["OO", "OV", "VV"]
        self.shared_edges: Dict[str, List[List[Tuple[int, int]]]] = self._build_shared_edges(self.EX_bins_eff)
        self.free_edges: List[Tuple[int, int]] = self._build_free_edges(self.deg_free, self.max_dist_free)
        self.band_distances: List[int] = list(range(1, self.w + 1))
        if two_e_safeguard:
            self.spb_rings: List[Dict] = []
        else:
            self.spb_rings = self._build_spb_rings(self.deg_spb, self.K)
        self.dax_groups_data: List[Dict] = []
        if self.enable_dax and self.dax_groups > 0:
            self.dax_groups_data = self._build_dax_groups(self.dax_groups)

        # Parameter counts per block
        P_loc = self.n_orb
        P_J = self.J_bins_eff
        P_EX_shared = len(self.class_order) * self.EX_bins_eff
        P_EX_free = len(self.free_edges)
        P_BG = len(self.band_distances)
        P_DAX = len(self.dax_groups_data)
        P_SPB = len(self.spb_rings)

        self.P_block = P_loc + P_J + P_EX_shared + P_EX_free + P_BG + P_DAX + P_SPB
        self.n_params = self.L * self.P_block if self.P_block > 0 else self.L

        # Parameter index offsets inside a block
        self._offsets: Dict[str, Tuple[int, int]] = {}
        off = 0
        self._offsets["loc"] = (off, off + P_loc)
        off += P_loc
        self._offsets["jastrow"] = (off, off + P_J)
        off += P_J
        self._offsets["ex_shared"] = (off, off + P_EX_shared)
        off += P_EX_shared
        self._offsets["ex_free"] = (off, off + P_EX_free)
        off += P_EX_free
        self._offsets["bg"] = (off, off + P_BG)
        off += P_BG
        self._offsets["dax"] = (off, off + P_DAX)
        off += P_DAX
        self._offsets["spb"] = (off, off + P_SPB)

    # --- Builders ---
    def _build_distance_bins(self, D: int) -> List[List[Tuple[int, int]]]:
        bins: List[List[Tuple[int, int]]] = []
        for d in range(1, D + 1):
            ps: List[Tuple[int, int]] = []
            for p in range(0, self.n_orb - d):
                ps.append((p, p + d))
            bins.append(ps)
        return bins

    def _build_shared_edges(self, D: int) -> Dict[str, List[List[Tuple[int, int]]]]:
        edges: Dict[str, List[List[Tuple[int, int]]]] = {c: [list() for _ in range(D)] for c in self.class_order}
        for d in range(1, D + 1):
            idx = d - 1
            for p in range(0, self.n_orb - d):
                q = p + d
                p_occ = (p < self.n_occ)
                q_occ = (q < self.n_occ)
                if p_occ and q_occ:
                    edges["OO"][idx].append((p, q))
                elif (p_occ and not q_occ) or (not p_occ and q_occ):
                    edges["OV"][idx].append((p, q))
                else:
                    edges["VV"][idx].append((p, q))
        return edges

    def _build_free_edges(self, deg_free: int, max_d: int) -> List[Tuple[int, int]]:
        if deg_free <= 0:
            return []
        candidates: List[Tuple[int, int, int, int]] = []  # (p,q,dist,priority)
        for p in range(self.n_orb):
            for d in range(1, max_d + 1):
                q = p + d
                if q < self.n_orb:
                    cross = 1 if ((p < self.n_occ) != (q < self.n_occ)) else 0
                    # smaller is better in sort for distance and Fermi closeness
                    closeness = min(abs(p - max(0, self.n_occ - 1)), abs(q - self.n_occ))
                    priority = -10 * cross - 2 * d - closeness
                    candidates.append((p, q, d, priority))
        # Sort by decreasing priority
        candidates.sort(key=lambda x: (x[3], x[2]))
        deg_count = [0] * self.n_orb
        picked: List[Tuple[int, int]] = []
        seen = set()
        for p, q, _, _ in candidates:
            if (p, q) in seen:
                continue
            if deg_count[p] < deg_free and deg_count[q] < deg_free:
                picked.append((p, q))
                seen.add((p, q))
                deg_count[p] += 1
                deg_count[q] += 1
        return picked

    def _build_spb_rings(self, deg_spb: int, K: int) -> List[Dict]:
        rings: List[Dict] = []
        if deg_spb <= 0 or self.n_occ < 2 or (self.n_orb - self.n_occ) < 2 or K <= 0:
            return rings
        for d_occ in range(1, deg_spb + 1):
            for i in range(0, self.n_occ - d_occ):
                j = i + d_occ
                virt_start = self.n_occ
                virt_end = self.n_orb
                pairs: List[Tuple[int, int]] = []
                a = virt_start
                while a + 1 < virt_end and len(pairs) < K:
                    pairs.append((a, a + 1))
                    a += 2
                if pairs:
                    rings.append({"occ": (i, j), "virt_pairs": pairs})
        return rings

    def _build_dax_groups(self, G: int) -> List[Dict]:
        groups: List[Dict] = []
        if G <= 0 or self.n_orb < 3:
            return groups
        for g in range(G):
            # Choose a control in occupied if possible, else near middle
            p_ctrl = min(self.n_occ - 1, g) if self.n_occ > 0 else min(g, self.n_orb - 1)
            # Choose a small set of same-spin pairs away from control if possible
            pairs: List[Tuple[int, int]] = []
            q = p_ctrl + 1
            r = p_ctrl + 2
            if r < self.n_orb:
                pairs.append((q, r))
            elif p_ctrl - 2 >= 0:
                pairs.append((p_ctrl - 2, p_ctrl - 1))
            elif p_ctrl - 3 >= 0:
                pairs.append((p_ctrl - 3, p_ctrl - 2))
            if pairs:
                groups.append({"ctrl": p_ctrl, "pairs": pairs})
        return groups

    # --- Blocks ---
    def _apply_block(self, params_block: qml.numpy.ndarray, scale: float) -> None:
        if self.P_block == 0:
            return
        i0, i1 = self._offsets["loc"]
        j0, j1 = self._offsets["jastrow"]
        xs0, xs1 = self._offsets["ex_shared"]
        xf0, xf1 = self._offsets["ex_free"]
        b0, b1 = self._offsets["bg"]
        d0, d1 = self._offsets["dax"]
        s0, s1 = self._offsets["spb"]

        # U_loc
        for p in range(self.n_orb):
            if i0 + p < i1:
                phi_p = scale * params_block[i0 + p]
                qml.RZ(phi=phi_p, wires=self._alpha(p))
                qml.RZ(phi=phi_p, wires=self._beta(p))

        # U_J (spin-scalar via all spin combinations)
        for d_idx, bin_pairs in enumerate(self.jastrow_pairs):
            if j0 + d_idx >= j1:
                break
            chi_d = scale * params_block[j0 + d_idx] / 2.0
            for (p, q) in bin_pairs:
                qml.IsingZZ(phi=chi_d, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingZZ(phi=chi_d, wires=[self._alpha(p), self._beta(q)])
                qml.IsingZZ(phi=chi_d, wires=[self._beta(p), self._alpha(q)])
                qml.IsingZZ(phi=chi_d, wires=[self._beta(p), self._beta(q)])

        # U_EX^{shared}
        k = 0
        for c in self.class_order:
            for d_idx in range(self.EX_bins_eff):
                if xs0 + k >= xs1:
                    break
                theta_cd = scale * params_block[xs0 + k]
                for (p, q) in self.shared_edges[c][d_idx]:
                    qml.SingleExcitation(phi=theta_cd, wires=[self._alpha(p), self._alpha(q)])
                    qml.SingleExcitation(phi=theta_cd, wires=[self._beta(p), self._beta(q)])
                k += 1

        # U_EX^{free}
        for f_idx, (p, q) in enumerate(self.free_edges):
            if xf0 + f_idx >= xf1:
                break
            th = scale * params_block[xf0 + f_idx]
            qml.SingleExcitation(phi=th, wires=[self._alpha(p), self._alpha(q)])
            qml.SingleExcitation(phi=th, wires=[self._beta(p), self._beta(q)])

        # U_BG: banded, shared angle per distance
        for d_idx, dist in enumerate(self.band_distances):
            if b0 + d_idx >= b1:
                break
            gamma_d = scale * params_block[b0 + d_idx]
            for p in range(0, self.n_orb - dist):
                pa = self._alpha(p)
                pb = self._beta(p)
                qa = self._alpha(p + dist)
                qb = self._beta(p + dist)
                qml.OrbitalRotation(phi=gamma_d, wires=[pa, pb, qa, qb])

        # U_DAX^{shared}: guarded two-control SingleExcitation (optional, default disabled)
        if d1 - d0 > 0 and self.dax_groups_data:
            for g_idx, group in enumerate(self.dax_groups_data):
                if d0 + g_idx >= d1:
                    break
                kappa_g = scale * params_block[d0 + g_idx]
                p_ctrl = group["ctrl"]
                ca = self._alpha(p_ctrl)
                cb = self._beta(p_ctrl)
                for (q, r) in group["pairs"]:
                    # Same-spin controlled XY with both alpha and beta as controls
                    ctrl_wires = [ca, cb]
                    # alpha channel
                    qml.ctrl(qml.SingleExcitation, control=ctrl_wires)(phi=kappa_g, wires=[self._alpha(q), self._alpha(r)])
                    # beta channel
                    qml.ctrl(qml.SingleExcitation, control=ctrl_wires)(phi=kappa_g, wires=[self._beta(q), self._beta(r)])

        # U_SPB^{ring}: singlet pair-breaking doubles (two channels with opposite sign)
        for r_idx, ring in enumerate(self.spb_rings):
            if s0 + r_idx >= s1:
                break
            lam = scale * params_block[s0 + r_idx]
            i, j = ring["occ"]
            for (a, b) in ring["virt_pairs"]:
                qml.DoubleExcitation(phi=lam, wires=[self._alpha(i), self._beta(j), self._alpha(a), self._beta(b)])
                qml.DoubleExcitation(phi=-lam, wires=[self._beta(i), self._alpha(j), self._beta(a), self._alpha(b)])

    # --- Reference state ---
    def _prepare_hf_reference(self) -> None:
        for p in range(self.n_occ):
            qml.PauliX(wires=self._alpha(p))
            qml.PauliX(wires=self._beta(p))

    # --- Public circuit ---
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PC-BR++ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        self._prepare_hf_reference()

        # Apply echoed layers with tied parameters and palindromic echo
        for ell in range(self.L):
            base = ell * self.P_block if self.P_block > 0 else 0
            p_block = params[base: base + self.P_block] if self.P_block > 0 else params[base: base + 1]
            # H(+Θ/2)
            self._apply_block(params_block=p_block, scale=0.5)
            # F(+Θ)
            self._apply_block(params_block=p_block, scale=1.0)
            # H(−Θ/2)
            self._apply_block(params_block=p_block, scale=-0.5)
