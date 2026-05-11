from typing import List, Tuple, Optional, Sequence, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OVBrickMEConst(BaseVQEAnsatz):
    """OV-BrickME-Const: Constant-Structure OV Brickwork Echo with shared per-edge geminals.

    This ansatz constructs frozen per-molecule OV matchings and auxiliary edge sets,
    with a constant parameter dimension independent of geometry scans.

    Hyperparameters are fully defaulted and the internal structure is derived from
    electron/orbital counts only (no integrals are accessed).

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian (active space supported)
        n_blocks: number of echoed blocks L
        s_frac_s: star micro-echo scale factor (fixed per molecule)
        seed: integer to break ties deterministically in set construction
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_blocks: int = 2,
        s_frac_s: float = 0.25,
        seed: int = 13,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core counts
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.M: int = self.n_qubits // 2  # spatial orbitals

        # Active electrons/orbitals if available (fallback to full system)
        ne_act = int(self.hamiltonian.get_active_electrons())
        no_act = int(self.hamiltonian.get_active_orbitals())
        ne_tot = int(self.hamiltonian.get_electrons())
        # prefer active space if nonzero, else full
        self.n_elec: int = ne_act if ne_act > 0 else ne_tot
        M_act = no_act if no_act > 0 else self.M
        self.n_occ: int = min(self.n_elec // 2, M_act)
        self.n_virt: int = max(self.M - self.n_occ, 0)

        # Hyperparameters
        self.n_blocks: int = max(int(n_blocks), 1)
        self.s_frac_s: float = float(s_frac_s)
        self.seed: int = int(seed)

        # Build frozen graph structure per molecule
        (
            self.M_A,
            self.M_B,
            self.S_skip_e,
            self.S_skip_o,
            self.h_O,
            self.h_V,
            self.S_cross,
            self.S_pair_long,
            self.E_near,
        ) = self._build_structure()

        # Distance bins for Jastrow (median split based on |p-q| in spatial index)
        self.bin_short, self.bin_long = self._build_jastrow_bins()
        # Four-Z Jastrow nearest-neighbor pairs (spatial index adjacency)
        self.D_pp = self._build_pp_pairs()

        # Shared geminal parameters across blocks: one per edge in E_near (M_A ∪ M_B)
        self.shared_edges: List[Tuple[int, int]] = list(self.E_near)
        self.n_shared_gamma: int = len(self.shared_edges)

        # Per-block parameter counts
        # φ: M; λ:2; χ:1; γ2:2; α:2; δ:1; θ:1; θ_long:1; κ_near:1; κ_cross:1  => M + 12
        self.per_block_params: int = self.M + 12

        # Total parameter count
        self.n_params: int = self.n_shared_gamma + self.n_blocks * self.per_block_params

    # ------------------------ structure builders ------------------------
    def _build_structure(self):
        M = self.M
        n_occ = self.n_occ
        n_virt = self.n_virt
        O = list(range(0, max(min(n_occ, M), 0)))
        V = list(range(n_occ, n_occ + n_virt))

        def greedy_matching(O_subset: Sequence[int], V_all: Sequence[int], start_shift: int) -> List[Tuple[int, int]]:
            used_v = set()
            edges: List[Tuple[int, int]] = []
            if len(V_all) == 0:
                return edges
            for o in O_subset:
                for k in range(len(V_all)):
                    v = V_all[(o + start_shift + k) % len(V_all)]
                    if v not in used_v:
                        used_v.add(v)
                        edges.append((o, v))
                        break
            return edges

        # Two disjoint OV matchings: split O by parity to ensure vertex disjointness
        O_even = [o for o in O if o % 2 == 0]
        O_odd = [o for o in O if o % 2 == 1]
        M_A = greedy_matching(O_even, V, start_shift=0)
        M_B = greedy_matching(O_odd, V, start_shift=1)

        # E_near = M_A ∪ M_B
        E_near = list(dict.fromkeys(M_A + M_B))

        # Skip-brick formation from endpoints across M_A and M_B, alternating into two sets
        def make_skip_sets(MA: Sequence[Tuple[int, int]], MB: Sequence[Tuple[int, int]]):
            used = set(E_near)
            used_O: set = set()
            used_V: set = set()
            for (o, v) in E_near:
                used_O.add(o)
                used_V.add(v)
            S_e: List[Tuple[int, int]] = []
            S_o: List[Tuple[int, int]] = []
            # Candidates: connect O from MA to V from MB, and vice versa
            candidates: List[Tuple[int, int]] = []
            for (o, _) in MA:
                for (_, v) in MB:
                    if o != v and (o, v) not in used:
                        candidates.append((o, v))
            for (o, _) in MB:
                for (_, v) in MA:
                    if o != v and (o, v) not in used:
                        candidates.append((o, v))
            # Greedy with degree cap 1
            taken_O = set()
            taken_V = set()
            idx = 0
            for (o, v) in candidates:
                if (o in taken_O) or (v in taken_V):
                    continue
                if idx % 2 == 0:
                    S_e.append((o, v))
                else:
                    S_o.append((o, v))
                taken_O.add(o)
                taken_V.add(v)
                idx += 1
            return S_e, S_o

        S_skip_e, S_skip_o = make_skip_sets(M_A, M_B)

        # Star hubs: choose centers near middle indices (no integrals accessible)
        h_O = (len(O) - 1) // 2 if len(O) > 0 else 0
        h_V = (len(V) - 1) // 2
        h_V = V[h_V] if len(V) > 0 else n_occ

        # Cross-OV booster: pick up to floor(0.25*M) edges not incident to hubs and not in previous sets
        K_cross = max(int(0.25 * M), 0)
        used_edges = set(E_near) | set(S_skip_e) | set(S_skip_o)
        used_O_all = {o for (o, _) in used_edges}
        used_V_all = {v for (_, v) in used_edges}
        S_cross: List[Tuple[int, int]] = []
        for o in O:
            if o == h_O:
                continue
            if len(S_cross) >= K_cross:
                break
            for v in V:
                if v == h_V:
                    continue
                if (o, v) in used_edges:
                    continue
                if o in used_O_all or v in used_V_all:
                    continue
                S_cross.append((o, v))
                used_O_all.add(o)
                used_V_all.add(v)
                if len(S_cross) >= K_cross:
                    break

        # Long-range pair-doubles: separation >= 2 in spatial index difference, disjoint from used sets
        K_long = max(int(0.25 * M), 0)
        used_edges2 = set(E_near) | set(S_skip_e) | set(S_skip_o) | set(S_cross)
        used_O2 = {o for (o, _) in used_edges2}
        used_V2 = {v for (_, v) in used_edges2}
        S_pair_long: List[Tuple[int, int]] = []
        for o in O:
            if o in used_O2:
                continue
            if len(S_pair_long) >= K_long:
                break
            for v in V:
                if v in used_V2:
                    continue
                if abs((v - o)) < 2:
                    continue
                if (o, v) in used_edges2:
                    continue
                S_pair_long.append((o, v))
                used_O2.add(o)
                used_V2.add(v)
                if len(S_pair_long) >= K_long:
                    break

        return M_A, M_B, S_skip_e, S_skip_o, h_O, h_V, S_cross, S_pair_long, E_near

    def _build_jastrow_bins(self):
        # median split over |p-q| distances in spatial index
        pairs: List[Tuple[int, int]] = []
        dists: List[int] = []
        for p in range(self.M):
            for q in range(p + 1, self.M):
                pairs.append((p, q))
                dists.append(abs(q - p))
        if not pairs:
            return [], []
        sorted_d = sorted(dists)
        med = sorted_d[len(sorted_d) // 2]
        bin_short = [pairs[i] for i, d in enumerate(dists) if d <= med]
        bin_long = [pairs[i] for i, d in enumerate(dists) if d > med]
        return bin_short, bin_long

    def _build_pp_pairs(self):
        # nearest-neighbor spatial pairs (p, p+1)
        return [(p, p + 1) for p in range(0, max(self.M - 1, 0))]

    # ------------------------ wire helpers ------------------------
    @staticmethod
    def _alpha_wire(p: int) -> int:
        return 2 * p

    @staticmethod
    def _beta_wire(p: int) -> int:
        return 2 * p + 1

    @staticmethod
    def _contig_wires(i: int, j: int) -> List[int]:
        a, b = (i, j) if i <= j else (j, i)
        return list(range(a, b + 1))

    # ------------------------ gate builders ------------------------
    def _apply_Dz(self, phis: Sequence[float]) -> None:
        for p in range(self.M):
            wa = self._alpha_wire(p)
            wb = self._beta_wire(p)
            qml.RZ(phi=phis[p], wires=wa)
            qml.RZ(phi=phis[p], wires=wb)

    def _apply_J(self, lam_short: float, lam_long: float) -> None:
        # exp(-i λ_b/4 (Zpα+Zpβ)(Zqα+Zqβ)) = product over 4 IsingZZ with phi=λ_b/2
        def do_bin(bin_pairs: Sequence[Tuple[int, int]], lam: float):
            if not bin_pairs:
                return
            phi = lam / 2.0  # because IsingZZ(phi) = exp(-i phi/2 ZZ)
            for (p, q) in bin_pairs:
                pa, pb = self._alpha_wire(p), self._beta_wire(p)
                qa, qb = self._alpha_wire(q), self._beta_wire(q)
                qml.IsingZZ(phi=phi, wires=[pa, qa])
                qml.IsingZZ(phi=phi, wires=[pa, qb])
                qml.IsingZZ(phi=phi, wires=[pb, qa])
                qml.IsingZZ(phi=phi, wires=[pb, qb])

        do_bin(self.bin_short, lam_short)
        do_bin(self.bin_long, lam_long)

    def _apply_J_pair(self, chi: float) -> None:
        if not self.D_pp:
            return
        # PauliRot(theta, "ZZZZ") = exp(-i theta/2 ZZZZ). We need exp(-i chi ZZZZ) => theta=2*chi
        phi = 2.0 * chi
        for (p, q) in self.D_pp:
            pa, pb = self._alpha_wire(p), self._beta_wire(p)
            qa, qb = self._alpha_wire(q), self._beta_wire(q)
            qml.PauliRot(theta=phi, wires=[pa, pb, qa, qb], pauli_word="ZZZZ")

    def _apply_geminal_edges(self, edges: Sequence[Tuple[int, int]], gamma: Sequence[float], scale: float = 1.0) -> None:
        # U_gem over given edges using spin-conserving single excitations on α and β
        for idx, (p, q) in enumerate(edges):
            if p == q:
                continue
            wa = self._alpha_wire(p)
            qa = self._alpha_wire(q)
            wb = self._beta_wire(p)
            qb = self._beta_wire(q)
            w_alpha = self._contig_wires(wa, qa)
            w_beta = self._contig_wires(wb, qb)
            angle = gamma[idx] * scale
            qml.FermionicSingleExcitation(weight=angle, wires=w_alpha)
            qml.FermionicSingleExcitation(weight=angle, wires=w_beta)

    def _apply_skip_brick(self, gamma2_e: float, gamma2_o: float, scale: float = 1.0) -> None:
        if self.S_skip_e:
            g = gamma2_e * scale
            self._apply_geminal_edges([(p, q) for (p, q) in self.S_skip_e], [g] * len(self.S_skip_e), scale=1.0)
        if self.S_skip_o:
            g = gamma2_o * scale
            self._apply_geminal_edges([(p, q) for (p, q) in self.S_skip_o], [g] * len(self.S_skip_o), scale=1.0)

    def _apply_star(self, alpha_O: float, alpha_V: float) -> None:
        # U_star: hub occupied to all V; hub virtual to all O
        if self.n_virt > 0:
            edges_OV = [(self.h_O, v) for v in range(self.n_occ, self.n_occ + self.n_virt)]
            self._apply_geminal_edges(edges_OV, [alpha_O] * len(edges_OV), scale=1.0)
        if self.n_occ > 0:
            edges_VO = [(o, self.h_V) for o in range(0, self.n_occ)]
            self._apply_geminal_edges(edges_VO, [alpha_V] * len(edges_VO), scale=1.0)

    def _apply_starME(self, alpha_O: float, alpha_V: float, lam_short: float, lam_long: float) -> None:
        # U_starME = U_star(α/2)·J(s_frac_s·λ/2)·U_star(−α)·J(s_frac_s·λ/2)·U_star(α/2)
        self._apply_star(alpha_O * 0.5, alpha_V * 0.5)
        self._apply_J(self.s_frac_s * lam_short * 0.5, self.s_frac_s * lam_long * 0.5)
        self._apply_star(-alpha_O, -alpha_V)
        self._apply_J(self.s_frac_s * lam_short * 0.5, self.s_frac_s * lam_long * 0.5)
        self._apply_star(alpha_O * 0.5, alpha_V * 0.5)

    def _apply_cross(self, delta: float, scale: float = 1.0) -> None:
        if not self.S_cross:
            return
        self._apply_geminal_edges(self.S_cross, [delta * scale] * len(self.S_cross), scale=1.0)

    def _apply_pair_doubles(self, edges: Sequence[Tuple[int, int]], theta: float, scale: float = 1.0) -> None:
        if not edges:
            return
        ang = theta * scale
        for (p, q) in edges:
            pa, pb = self._alpha_wire(p), self._beta_wire(p)
            qa, qb = self._alpha_wire(q), self._beta_wire(q)
            w1 = self._contig_wires(min(pa, qa), max(pa, qa))  # α path
            w2 = self._contig_wires(min(pb, qb), max(pb, qb))  # β path
            qml.FermionicDoubleExcitation(weight=ang, wires1=w1, wires2=w2)

    def _apply_ch(self, edges: Sequence[Tuple[int, int]], kappa: float, scale: float = 1.0) -> None:
        # Correlated hopping (approximate symmetric Trotterization):
        # ZZ on spectator spin, then single-excitation on both spins, then ZZ again.
        if not edges:
            return
        ang = kappa * scale
        for (p, q) in edges:
            # α channel correlated by β-β ZZ, and β channel correlated by α-α ZZ
            pa, pb = self._alpha_wire(p), self._beta_wire(p)
            qa, qb = self._alpha_wire(q), self._beta_wire(q)
            # β-β ZZ pre
            qml.IsingZZ(phi=ang / 2.0, wires=[pb, qb])
            # α hop
            w_alpha = self._contig_wires(pa, qa)
            qml.FermionicSingleExcitation(weight=ang, wires=w_alpha)
            # α-α ZZ pre/post around β hop
            qml.IsingZZ(phi=ang / 2.0, wires=[pa, qa])
            # β hop
            w_beta = self._contig_wires(pb, qb)
            qml.FermionicSingleExcitation(weight=ang, wires=w_beta)
            # post ZZs
            qml.IsingZZ(phi=ang / 2.0, wires=[pa, qa])
            qml.IsingZZ(phi=ang / 2.0, wires=[pb, qb])

    def _apply_block(
        self,
        gamma_shared: Sequence[float],
        phis: Sequence[float],
        lam_short: float,
        lam_long: float,
        chi: float,
        gamma2_e: float,
        gamma2_o: float,
        alpha_O: float,
        alpha_V: float,
        delta: float,
        theta_near: float,
        theta_long: float,
        kappa_near: float,
        kappa_cross: float,
    ) -> None:
        # D_z
        self._apply_Dz(phis)
        # J(λ/4)
        self._apply_J(lam_short / 4.0, lam_long / 4.0)

        # First echoed half-brick (each with 1/2 angles)
        self._apply_pair_doubles(self.E_near, theta_near, scale=0.5)
        self._apply_geminal_edges(self.shared_edges, list(gamma_shared), scale=0.5)
        self._apply_ch(self.E_near, kappa_near, scale=0.5)
        self._apply_ch(self.S_cross, kappa_cross, scale=0.5)
        self._apply_skip_brick(gamma2_e, gamma2_o, scale=0.5)
        self._apply_starME(alpha_O, alpha_V, lam_short, lam_long)
        self._apply_cross(delta, scale=0.5)
        self._apply_pair_doubles(self.S_pair_long, theta_long, scale=0.5)

        # J(λ/2)
        self._apply_J(lam_short / 2.0, lam_long / 2.0)

        # Second echoed half-brick (reverse order)
        self._apply_pair_doubles(self.S_pair_long, theta_long, scale=0.5)
        self._apply_cross(delta, scale=0.5)
        self._apply_starME(alpha_O, alpha_V, lam_short, lam_long)
        self._apply_skip_brick(gamma2_e, gamma2_o, scale=0.5)
        self._apply_ch(self.S_cross, kappa_cross, scale=0.5)
        self._apply_ch(self.E_near, kappa_near, scale=0.5)
        self._apply_geminal_edges(self.shared_edges, list(gamma_shared), scale=0.5)
        self._apply_pair_doubles(self.E_near, theta_near, scale=0.5)

        # J(λ/4) · J_pair(χ)
        self._apply_J(lam_short / 4.0, lam_long / 4.0)
        self._apply_J_pair(chi)

    # ------------------------ circuit ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OV-BrickME-Const ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
                Shared geminal angles first, then per-block parameters.
        """
        # Reference HF state |111..1000..0> filling n_occ spatial orbitals (both spins)
        occ_bits = [1] * (2 * self.n_occ) + [0] * (self.n_qubits - 2 * self.n_occ)
        occ_bits = qml.numpy.array(occ_bits, dtype=int)
        qml.BasisState(state=occ_bits, wires=list(range(self.n_qubits)))

        # Unpack parameters
        idx = 0
        n_gamma = self.n_shared_gamma
        gamma_shared = params[idx : idx + n_gamma]
        idx += n_gamma

        for _ in range(self.n_blocks):
            # φ (M)
            phis = params[idx : idx + self.M]
            idx += self.M
            # λ_short, λ_long (2)
            lam_short = params[idx]
            lam_long = params[idx + 1]
            idx += 2
            # χ (1)
            chi = params[idx]
            idx += 1
            # γ2_e, γ2_o (2)
            gamma2_e = params[idx]
            gamma2_o = params[idx + 1]
            idx += 2
            # α_O, α_V (2)
            alpha_O = params[idx]
            alpha_V = params[idx + 1]
            idx += 2
            # δ (1)
            delta = params[idx]
            idx += 1
            # θ_near (1)
            theta_near = params[idx]
            idx += 1
            # θ_long (1)
            theta_long = params[idx]
            idx += 1
            # κ_near (1)
            kappa_near = params[idx]
            idx += 1
            # κ_cross (1)
            kappa_cross = params[idx]
            idx += 1

            self._apply_block(
                gamma_shared=gamma_shared,
                phis=phis,
                lam_short=lam_short,
                lam_long=lam_long,
                chi=chi,
                gamma2_e=gamma2_e,
                gamma2_o=gamma2_o,
                alpha_O=alpha_O,
                alpha_V=alpha_V,
                delta=delta,
                theta_near=theta_near,
                theta_long=theta_long,
                kappa_near=kappa_near,
                kappa_cross=kappa_cross,
            )
