from typing import cast, List, Tuple, Optional, Set

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress deprecated NumPy __array_wrap__ warnings
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r".*__array_wrap__ must accept context and return_scalar arguments.*",
)


class OVBrickAsymCoreCoverInterleave(BaseVQEAnsatz):
    """OV‑Brick‑AsymCore‑Cover‑Interleave: Coverage‑interleaved brick micro‑echo with minimal movers and global tail four‑Z.

    Build-once/freeze-across-scan construction. O/V partition, brick matchings, mandatory coverage, Jastrow bins, and
    long-range sets are computed once from Hamiltonian size proxies and frozen. Parameter register length is constant.

    Args:
        device: target device wrapper
        hamiltonian: MolecularHamiltonian (use only get_* methods)
        n_blocks: number of blocks L; default chosen by system size (small:2, medium:3, large:4)
        s_frac_r: micro-echo fraction for near Jastrow scale in [0.15, 0.30]; default 0.2
        s_frac_s: micro-echo fraction for cross Jastrow scale in [0.15, 0.30]; default 0.2
        enable_long_range: enable optional long-range movers (still gated by M); default True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_blocks: Optional[int] = None,
        s_frac_r: Optional[float] = None,
        s_frac_s: Optional[float] = None,
        enable_long_range: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Dimensions (via allowed getters only)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        spin_orb = int(self.hamiltonian.get_spin_orbitals())
        M_mo = int(self.hamiltonian.get_molecular_orbitals())
        # Spatial orbital count (robust): prefer spin_orb//2 when consistent
        if spin_orb > 0 and 2 * M_mo != spin_orb:
            self.M: int = max(1, spin_orb // 2)
        else:
            self.M: int = max(1, M_mo)
        self.M = min(self.M, self.n_qubits // 2)  # ensure wire availability

        e_tot = int(self.hamiltonian.get_electrons())
        self.n_occ: int = min(self.M, max(0, e_tot // 2))
        self.n_virt: int = max(0, self.M - self.n_occ)

        # Micro-echo frozen scale fractions
        self.s_frac_r: float = float(0.2 if s_frac_r is None else max(0.15, min(0.30, s_frac_r)))
        self.s_frac_s: float = float(0.2 if s_frac_s is None else max(0.15, min(0.30, s_frac_s)))

        # Blocks (fixed per molecule)
        if n_blocks is None:
            if self.M < 6:
                self.n_blocks = 2
            elif self.M < 12:
                self.n_blocks = 3
            else:
                self.n_blocks = 4
        else:
            self.n_blocks = max(1, int(n_blocks))

        self.enable_long_range: bool = bool(enable_long_range)

        # Build frozen OV graph sets
        (
            self.O,
            self.V,
            self.M_A,
            self.M_B,
            self.C_e,
            self.C_o,
            self.S_skip_e,
            self.S_skip_o,
            self.F_e,
            self.F_o,
            self.P_aux_e,
            self.P_aux_o,
            self.S_cross,
            self.S_pair_long,
            self.h_O,
            self.h_V,
        ) = self._build_frozen_sets()

        # Near and cross bins
        self.E_near: List[Tuple[int, int]] = list(self.M_A) + list(self.M_B)
        self.E_cross: List[Tuple[int, int]] = list({
            *self.S_skip_e,
            *self.S_skip_o,
            *self.F_e,
            *self.F_o,
            *self.P_aux_e,
            *self.P_aux_o,
            *self.S_cross,
        })

        # Parameter register size: per block = M (phi) + 1 (lam_near) + 1 (lam_cross) + |E_near| (gammas) + 13 scalars
        self._per_block_gamma_count: int = len(self.E_near)
        self._per_block_scalar_count: int = 13
        self._per_block_total: int = self.M + 1 + 1 + self._per_block_gamma_count + self._per_block_scalar_count
        # Global tail chi (1)
        self.n_params: int = self.n_blocks * self._per_block_total + 1

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Coverage‑interleaved brick micro‑echo ansatz.

        Args:
            params: flat parameter vector of length n_params
        """
        # RHF reference state: fill first n_occ spatial orbitals with both spins
        occ_bits = [1 if i < 2 * self.n_occ else 0 for i in range(2 * self.M)]
        if self.n_qubits > 2 * self.M:
            occ_bits += [0] * (self.n_qubits - 2 * self.M)
        qml.BasisState(state=qml.numpy.array(occ_bits, dtype=int), wires=range(self.n_qubits))

        ptr = 0
        for _ in range(self.n_blocks):
            # Unpack this block
            phi_block = params[ptr : ptr + self.M]
            ptr += self.M
            lam_near = params[ptr]; ptr += 1
            lam_cross = params[ptr]; ptr += 1
            gamma_block = params[ptr : ptr + self._per_block_gamma_count]
            ptr += self._per_block_gamma_count
            zeta_e = params[ptr]; ptr += 1
            zeta_o = params[ptr]; ptr += 1
            theta_near = params[ptr]; ptr += 1
            alpha_O = params[ptr]; ptr += 1
            alpha_V = params[ptr]; ptr += 1
            gamma2_e = params[ptr]; ptr += 1
            gamma2_o = params[ptr]; ptr += 1
            gamma_F = params[ptr]; ptr += 1
            beta_ring = params[ptr]; ptr += 1
            delta_cross = params[ptr]; ptr += 1
            theta_long = params[ptr]; ptr += 1
            kappa_near = params[ptr]; ptr += 1
            kappa_cross = params[ptr]; ptr += 1

            # Asymmetric interleaved block
            # D_z on both spins per spatial orbital
            for p in range(self.M):
                self._rz_both(phi=phi_block[p], p=p)

            # J_near (quarter)
            self._apply_jastrow_edges(lam=lam_near / 4.0, edges=self.E_near)

            # U_cover (even)
            self._apply_geminal_edges(angle=zeta_e, edges=self.C_e)

            # Brick geminal (gamma/2)
            for idx, (p, q) in enumerate(self.E_near):
                g = 0.5 * (gamma_block[idx] if idx < len(gamma_block) else 0.0)
                if not qml.math.allclose(g, 0.0):
                    self._apply_geminal_edges(angle=g, edges=[(p, q)])

            # J_near (lam_r/2)
            lam_r = self.s_frac_r * lam_near
            if not qml.math.allclose(lam_r, 0.0):
                self._apply_jastrow_edges(lam=lam_r / 2.0, edges=self.E_near)

            # U_cover (odd)
            self._apply_geminal_edges(angle=zeta_o, edges=self.C_o)

            # Brick geminal (-gamma)
            for idx, (p, q) in enumerate(self.E_near):
                g = -(gamma_block[idx] if idx < len(gamma_block) else 0.0)
                if not qml.math.allclose(g, 0.0):
                    self._apply_geminal_edges(angle=g, edges=[(p, q)])

            # J_near (lam_r/2)
            if not qml.math.allclose(lam_r, 0.0):
                self._apply_jastrow_edges(lam=lam_r / 2.0, edges=self.E_near)

            # Near pair-doubles
            self._apply_pair_double(angle=theta_near, edges=self.E_near)

            # Star micro-echo with cross Jastrow scale lambda_s
            lam_s = self.s_frac_s * lam_cross
            self._apply_star_me(alpha_O=alpha_O, alpha_V=alpha_V, lam_s=lam_s)

            # J_cross (half)
            self._apply_jastrow_edges(lam=lam_cross / 2.0, edges=self.E_cross)

            # Optional long-range movers
            if self.enable_long_range and self.M >= 6:
                # skip-brick (even/odd)
                self._apply_geminal_edges(angle=gamma2_e, edges=self.S_skip_e)
                self._apply_geminal_edges(angle=gamma2_o, edges=self.S_skip_o)

                # far-skip (M >= 8)
                if self.M >= 8:
                    self._apply_geminal_edges(angle=gamma_F, edges=self.F_e)
                    self._apply_geminal_edges(angle=gamma_F, edges=self.F_o)

                # cross booster
                self._apply_geminal_edges(angle=delta_cross, edges=self.S_cross)

                # auxiliary ring path
                self._apply_geminal_edges(angle=beta_ring, edges=self.P_aux_e)
                self._apply_geminal_edges(angle=beta_ring, edges=self.P_aux_o)

                # long pair-doubles
                self._apply_pair_double(angle=theta_long, edges=self.S_pair_long)

            # Correlated hopping (near and cross bins)
            self._apply_corr_hop(angle=kappa_near, edges=self.E_near)
            self._apply_corr_hop(angle=kappa_cross, edges=self.S_cross)

            # J_near (quarter)
            self._apply_jastrow_edges(lam=lam_near / 4.0, edges=self.E_near)

        # Global tail: J_pair(chi) as averaged four-Z over near edges
        chi = params[ptr]
        self._apply_J_pair_tail(chi=chi)

    # ----------------------------
    # Wire helpers
    # ----------------------------
    def _wa(self, p: int) -> int:
        return 2 * p

    def _wb(self, p: int) -> int:
        return 2 * p + 1

    def _in_range(self, p: int) -> bool:
        return 0 <= p < self.M and self._wb(p) < self.n_qubits

    # ----------------------------
    # Gate helpers
    # ----------------------------
    def _rz_both(self, phi: float, p: int) -> None:
        if self._in_range(p):
            qml.RZ(phi=phi, wires=self._wa(p))
            qml.RZ(phi=phi, wires=self._wb(p))

    def _apply_geminal_edges(self, angle: float, edges: List[Tuple[int, int]]) -> None:
        if qml.math.allclose(angle, 0.0) or not edges:
            return
        # Spin-tied XY entangler on alpha and beta; sign chosen to match exp(-i angle (XX+YY)/2)
        phi = -2.0 * angle
        for (p, q) in edges:
            if self._in_range(p) and self._in_range(q):
                qml.IsingXY(phi=phi, wires=(self._wa(p), self._wa(q)))
                qml.IsingXY(phi=phi, wires=(self._wb(p), self._wb(q)))

    def _apply_jastrow_edges(self, lam: float, edges: List[Tuple[int, int]]) -> None:
        if qml.math.allclose(lam, 0.0) or not edges:
            return
        # exp(-i lam (Zpα+Zpβ)(Zqα+Zqβ)/4) = product of four ZZ with phi=lam/2
        phi = lam / 2.0
        for (p, q) in edges:
            if self._in_range(p) and self._in_range(q):
                qml.IsingZZ(phi=phi, wires=(self._wa(p), self._wa(q)))
                qml.IsingZZ(phi=phi, wires=(self._wa(p), self._wb(q)))
                qml.IsingZZ(phi=phi, wires=(self._wb(p), self._wa(q)))
                qml.IsingZZ(phi=phi, wires=(self._wb(p), self._wb(q)))

    def _apply_pair_double(self, angle: float, edges: List[Tuple[int, int]]) -> None:
        if qml.math.allclose(angle, 0.0) or not edges:
            return
        # Diagonal 4-body proxy per pair
        phi = -2.0 * angle
        for (p, q) in edges:
            if self._in_range(p) and self._in_range(q):
                qml.MultiRZ(theta=phi, wires=(self._wa(p), self._wb(p), self._wa(q), self._wb(q)))

    def _apply_corr_hop(self, angle: float, edges: List[Tuple[int, int]]) -> None:
        if qml.math.allclose(angle, 0.0) or not edges:
            return
        # Parity-controlled iSWAP proxy: cross-XY plus reduced same-spin assist
        for (p, q) in edges:
            if self._in_range(p) and self._in_range(q):
                qml.IsingXY(phi=-2.0 * angle, wires=(self._wa(p), self._wb(q)))
                qml.IsingXY(phi=-2.0 * angle, wires=(self._wb(p), self._wa(q)))
                qml.IsingXY(phi=-1.0 * angle, wires=(self._wa(p), self._wa(q)))
                qml.IsingXY(phi=-1.0 * angle, wires=(self._wb(p), self._wb(q)))

    def _apply_star_me(self, alpha_O: float, alpha_V: float, lam_s: float) -> None:
        if self.n_occ == 0 or self.n_virt == 0:
            return
        edges_O = [(self.h_O, q) for q in self.V]
        edges_V = [(p, self.h_V) for p in self.O]
        # U(g/2)
        self._apply_geminal_edges(angle=0.5 * alpha_O, edges=edges_O)
        self._apply_geminal_edges(angle=0.5 * alpha_V, edges=edges_V)
        # J_cross(lam_s/2)
        if (not qml.math.allclose(lam_s, 0.0)) and self.E_cross:
            self._apply_jastrow_edges(lam=lam_s / 2.0, edges=self.E_cross)
        # U(-g)
        self._apply_geminal_edges(angle=-alpha_O, edges=edges_O)
        self._apply_geminal_edges(angle=-alpha_V, edges=edges_V)
        # J_cross(lam_s/2)
        if (not qml.math.allclose(lam_s, 0.0)) and self.E_cross:
            self._apply_jastrow_edges(lam=lam_s / 2.0, edges=self.E_cross)
        # U(g/2)
        self._apply_geminal_edges(angle=0.5 * alpha_O, edges=edges_O)
        self._apply_geminal_edges(angle=0.5 * alpha_V, edges=edges_V)

    def _apply_J_pair_tail(self, chi: float) -> None:
        if qml.math.allclose(chi, 0.0) or not self.E_near:
            return
        share = chi / float(len(self.E_near))
        phi = -2.0 * share
        for (p, q) in self.E_near:
            if self._in_range(p) and self._in_range(q):
                qml.MultiRZ(theta=phi, wires=(self._wa(p), self._wb(p), self._wa(q), self._wb(q)))

    # ----------------------------
    # Frozen OV graph construction
    # ----------------------------
    def _build_frozen_sets(
        self,
    ) -> Tuple[
        List[int],
        List[int],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        int,
        int,
    ]:
        O = list(range(self.n_occ))
        V = list(range(self.n_occ, self.n_occ + self.n_virt))

        all_edges = [(p, q) for p in O for q in V]

        def dist(e: Tuple[int, int]) -> int:
            p, q = e
            return abs(p - q)

        def greedy_matching(cands: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
            usedO: Set[int] = set()
            usedV: Set[int] = set()
            out: List[Tuple[int, int]] = []
            for (p, q) in cands:
                if p not in usedO and q not in usedV:
                    usedO.add(p)
                    usedV.add(q)
                    out.append((p, q))
            return out

        # Brick matchings M_A (aligned) and M_B (offset)
        min_pairs = min(len(O), len(V))
        M_A = [(O[k], V[k]) for k in range(min_pairs)]
        offset_list = [(O[k], V[(k + 1) % len(V)]) for k in range(min_pairs)] if len(V) > 0 else []
        M_B = greedy_matching(offset_list)

        # Coverage matchings C_e, C_o disjoint from M_A ∪ M_B, try to touch all vertices
        forbidden = set(M_A) | set(M_B)
        cand_cov = [e for e in sorted(all_edges, key=lambda e: dist(e)) if e not in forbidden]
        C_e = greedy_matching([e for e in cand_cov if (e[0] % 2) == 0])
        C_o = greedy_matching([e for e in cand_cov if (e[0] % 2) == 1])
        # Ensure non-empty when possible
        if not C_e and O and V:
            pick = (O[0], V[0] if V else O[0])
            if pick not in forbidden:
                C_e = [pick]
        if not C_o and len(O) > 1 and V:
            pick = (O[-1], V[0])
            if pick not in forbidden:
                C_o = [pick]

        # Skip-brick edges across A/B endpoints (even/odd split)
        S_skip_list: List[Tuple[int, int]] = []
        if len(V) > 0:
            for i, p in enumerate(O):
                S_skip_list.append((p, V[(i + 2) % len(V)]))
        S_skip_e = greedy_matching([e for e in S_skip_list if (e[0] % 2) == 0])
        S_skip_o = greedy_matching([e for e in S_skip_list if (e[0] % 2) == 1])

        # Far-skip: top quartile distances
        far_th = max(0, int((3 * (self.M - 1) + 3) // 4))
        far_cands = [e for e in all_edges if dist(e) >= far_th]
        far_cands.sort(key=lambda e: dist(e), reverse=True)
        far_all = greedy_matching(far_cands)
        F_e, F_o = [], []
        for i, e in enumerate(far_all):
            (F_e if i % 2 == 0 else F_o).append(e)

        # Auxiliary ring path from residuals
        used_edges = set(M_A) | set(M_B) | set(C_e) | set(C_o) | set(S_skip_e) | set(S_skip_o) | set(F_e) | set(F_o)
        residual = [e for e in sorted(all_edges, key=lambda e: (e[1] - e[0], dist(e))) if e not in used_edges]
        aux_all = greedy_matching(residual)
        P_aux_e, P_aux_o = [], []
        for i, e in enumerate(aux_all):
            (P_aux_e if i % 2 == 0 else P_aux_o).append(e)

        # Hubs: central indices as proxy
        h_O = O[self.n_occ // 2] if O else 0
        h_V = V[self.n_virt // 2] if V else (self.n_occ if self.n_occ < self.M else 0)

        # Cross-OV booster S_cross: top K un-used, non-hub, degree-cap edges
        prior = used_edges | set(aux_all)
        K = max(0, int(self.M * 0.25))
        sc_cands = [e for e in sorted(all_edges, key=lambda e: dist(e), reverse=True) if e not in prior and (e[0] != h_O and e[1] != h_V)]
        S_cross = greedy_matching(sc_cands)[:K]

        # Long pair-doubles: degree-cap-1 with distance >= 3
        long_cands = [e for e in all_edges if dist(e) >= 3]
        S_pair_long = greedy_matching(sorted(long_cands, key=lambda e: dist(e), reverse=True))

        return (
            O,
            V,
            M_A,
            M_B,
            C_e,
            C_o,
            S_skip_e,
            S_skip_o,
            F_e,
            F_o,
            P_aux_e,
            P_aux_o,
            S_cross,
            S_pair_long,
            h_O,
            h_V,
        )
