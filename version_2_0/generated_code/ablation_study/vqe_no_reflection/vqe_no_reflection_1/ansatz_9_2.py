from typing import cast, List, Tuple, Dict, Set, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress external deprecation warnings unrelated to ansatz logic (NumPy 2.0)
warnings.filterwarnings(
    "ignore", message=r"__array_wrap__ must accept context and return_scalar", category=DeprecationWarning
)
warnings.filterwarnings(
    "ignore", message=r"__array_wrap__ must accept context and return_scalar", category=FutureWarning
)


class OVConstFarSkipStarMEXRP2longAOrder(BaseVQEAnsatz):
    """OV-Const-FarSkip-StarME-XR-P2long (A-Order) ansatz.

    Constant-structure OV echo with Far-Skip and long-range pair doubles, using
    alternating off-diagonal ordering inside the echoed block.

    Args:
        device (BaseDevice): backend device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (use get_* methods only)
        L (int, optional): number of echoed blocks. Defaults to 2.
        s_frac_s (float, optional): micro-echo scale used inside star layer. Defaults to 0.25.
        activate_far_min_M (int, optional): activate far-skip if ring size >= this. Defaults to 8.
        cross_fraction (float, optional): fraction of ring size to select for cross edges. Defaults to 0.25.
        long_fraction (float, optional): fraction of ring size to select for long pair-doubles. Defaults to 0.25.

    Notes:
        - Spin-orbital wire order: interleaved [p_alpha=2*p, p_beta=2*p+1].
        - Reference state: closed-shell HF occupation prepared automatically.
        - Parameter vector layout per block (sequential):
            [phi[0..M-1], lambda[2], chi[1], gamma_ring[0..M_ring-1], gamma2_e, gamma2_o,
             (gammaF if activated), alpha_O, alpha_V, delta, theta_near, theta_long, kappa[2]]
        - First half order (A-Order): [½ U_pair2^OV · ½ U_gem^ring_OV · ½ U_cross^OV · ½ U_ch^OV ·
            ½ U_gem^skipOV · ½ U_gem^farOV · ½ U_starME^OV · ½ U_pair2^long]
          Second half: [½ U_pair2^long · ½ U_starME^OV · ½ U_gem^farOV · ½ U_gem^skipOV ·
            ½ U_ch^OV · ½ U_cross^OV · ½ U_gem^ring_OV · ½ U_pair2^OV]
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        s_frac_s: float = 0.25,
        activate_far_min_M: int = 8,
        cross_fraction: float = 0.25,
        long_fraction: float = 0.25,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic system sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = self.hamiltonian.get_molecular_orbitals()
        self.N_elec: int = self.hamiltonian.get_electrons()

        # Ensure spatial orbital count fits available device wires (avoid out-of-range wires)
        if 2 * self.M > self.n_qubits:
            self.M = self.n_qubits // 2

        # Blocks and hyperparameters
        self.L: int = int(L) if L is not None else 2
        self.s_frac_s: float = float(s_frac_s) if s_frac_s is not None else 0.25
        self.activate_far_min_M: int = int(activate_far_min_M) if activate_far_min_M is not None else 8
        self.cross_fraction: float = float(cross_fraction) if cross_fraction is not None else 0.25
        self.long_fraction: float = float(long_fraction) if long_fraction is not None else 0.25

        # Build constant structure per molecule
        (
            self.occ_spatial_list,
            self.virt_spatial_list,
            self.ring_seq,
            self.ring_index,
            self.M_ring,
            self.ring_edges,
            self.match_even_edges,
            self.match_odd_edges,
            self.skip3_even_edges,
            self.skip3_odd_edges,
            self.use_far,
            self.d_far,
            self.far_even_edges,
            self.far_odd_edges,
            self.hub_O,
            self.hub_V,
            self.star_edges_Ohub,
            self.star_edges_Vhub,
            self.cross_edges,
            self.long_pair_edges,
            self.J_pairs_d1,
            self.J_pairs_d2,
            self.Jpp_pairs_d1,
        ) = self._build_structure()

        # Parameter count per block
        # phi: M, lambda:2, chi:1, gamma_ring:M_ring, gamma2:2, gammaF: (1 if use_far else 0),
        # alpha:2, delta:1, theta:1, theta_long:1, kappa:2
        self.n_params_block: int = (
            self.M
            + 2
            + 1
            + self.M_ring
            + 2
            + (1 if self.use_far else 0)
            + 2
            + 1
            + 1
            + 1
            + 2
        )
        self.n_params: int = self.L * self.n_params_block

    # --------------------- structure builders ---------------------

    def _build_structure(
        self,
    ) -> Tuple[
        List[int],
        List[int],
        List[int],
        Dict[int, int],
        int,
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        bool,
        int,
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        int,
        int,
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
    ]:
        # Occupied and virtual spatial orbitals assuming closed-shell RHF
        n_occ_spatial = max(0, min(self.M, self.N_elec // 2))
        occ_spatial = list(range(n_occ_spatial))
        virt_spatial = list(range(n_occ_spatial, self.M))

        # Active OV-balanced set for building OV ring
        n_active = 2 * min(len(occ_spatial), len(virt_spatial))
        if n_active < 2:
            ring_seq: List[int] = occ_spatial[:1] + virt_spatial[:1]
            ring_index: Dict[int, int] = {p: i for i, p in enumerate(ring_seq)}
            M_ring = len(ring_seq)
            return (
                occ_spatial,
                virt_spatial,
                ring_seq,
                ring_index,
                M_ring,
                [],
                [],
                [],
                [],
                [],
                False,
                1,
                [],
                [],
                (occ_spatial[0] if occ_spatial else 0),
                (virt_spatial[0] if virt_spatial else 0),
                [],
                [],
                [],
                [],
                [],
                [],
            )

        O_act = occ_spatial[: n_active // 2]
        V_act = virt_spatial[: n_active // 2]

        # Build OV-alternating ring sequence (start with O)
        ring_seq: List[int] = []
        for k in range(n_active // 2):
            ring_seq.append(O_act[k])
            ring_seq.append(V_act[k])
        M_ring = len(ring_seq)
        ring_index: Dict[int, int] = {p: i for i, p in enumerate(ring_seq)}

        # Helper to compute ring-distance pairs
        def pairs_at_distance(d: int) -> List[Tuple[int, int]]:
            edges: Set[Tuple[int, int]] = set()
            for i in range(M_ring):
                j = (i + d) % M_ring
                a, b = ring_seq[i], ring_seq[j]
                if a == b:
                    continue
                edge = (a, b) if a < b else (b, a)
                edges.add(edge)
            return list(edges)

        # Ring adjacent edges (distance 1)
        ring_edges: List[Tuple[int, int]] = []
        for i in range(M_ring):
            a, b = ring_seq[i], ring_seq[(i + 1) % M_ring]
            ring_edges.append((a, b) if a < b else (b, a))
        ring_edges = list(dict.fromkeys(ring_edges))

        # Two disjoint OV matchings on ring edges (even/odd starts)
        match_even_edges: List[Tuple[int, int]] = []
        match_odd_edges: List[Tuple[int, int]] = []
        for i in range(0, M_ring, 2):
            a, b = ring_seq[i], ring_seq[(i + 1) % M_ring]
            match_even_edges.append((a, b) if a < b else (b, a))
        for i in range(1, M_ring, 2):
            a, b = ring_seq[i], ring_seq[(i + 1) % M_ring]
            match_odd_edges.append((a, b) if a < b else (b, a))

        # Skip-3 OV matchings (distance 3, odd)
        skip3_even_edges: List[Tuple[int, int]] = []
        skip3_odd_edges: List[Tuple[int, int]] = []
        if M_ring >= 4:
            for i in range(0, M_ring, 2):
                a, b = ring_seq[i], ring_seq[(i + 3) % M_ring]
                if ((i + 3) % 2) != (i % 2):
                    skip3_even_edges.append((a, b) if a < b else (b, a))
            for i in range(1, M_ring, 2):
                a, b = ring_seq[i], ring_seq[(i + 3) % M_ring]
                if ((i + 3) % 2) != (i % 2):
                    skip3_odd_edges.append((a, b) if a < b else (b, a))
            skip3_even_edges = list(dict.fromkeys(skip3_even_edges))
            skip3_odd_edges = list(dict.fromkeys(skip3_odd_edges))

        # Far distance selection (largest odd <= floor(M_ring/2))
        d_half = M_ring // 2
        d_far = d_half if (d_half % 2 == 1) else max(1, d_half - 1)
        use_far = M_ring >= self.activate_far_min_M and d_far >= 3
        far_even_edges: List[Tuple[int, int]] = []
        far_odd_edges: List[Tuple[int, int]] = []
        if use_far:
            for i in range(0, M_ring, 2):
                a, b = ring_seq[i], ring_seq[(i + d_far) % M_ring]
                far_even_edges.append((a, b) if a < b else (b, a))
            for i in range(1, M_ring, 2):
                a, b = ring_seq[i], ring_seq[(i + d_far) % M_ring]
                far_odd_edges.append((a, b) if a < b else (b, a))
            far_even_edges = list(dict.fromkeys(far_even_edges))
            far_odd_edges = list(dict.fromkeys(far_odd_edges))

        # Star hubs: choose one O hub and one V hub with maximal separation on ring
        hub_O_idx = 0
        hub_O = ring_seq[hub_O_idx]
        cand = (hub_O_idx + (M_ring // 2)) % M_ring
        if cand % 2 == 0:
            cand = (cand + 1) % M_ring
        hub_V_idx = cand
        hub_V = ring_seq[hub_V_idx]

        # Star edges: hub_O to all V, hub_V to all O
        star_edges_Ohub: List[Tuple[int, int]] = []
        star_edges_Vhub: List[Tuple[int, int]] = []
        for j in range(M_ring):
            p = ring_seq[j]
            if j % 2 == 1:  # V
                edge = (hub_O, p)
                star_edges_Ohub.append(edge if edge[0] < edge[1] else (edge[1], edge[0]))
            else:  # O
                edge = (p, hub_V)
                star_edges_Vhub.append(edge if edge[0] < edge[1] else (edge[1], edge[0]))
        star_edges_Ohub = list(dict.fromkeys(star_edges_Ohub))
        star_edges_Vhub = list(dict.fromkeys(star_edges_Vhub))

        # Build exclusion set to avoid reusing edges
        excluded: Set[Tuple[int, int]] = set(ring_edges)
        excluded.update(skip3_even_edges)
        excluded.update(skip3_odd_edges)
        if use_far:
            excluded.update(far_even_edges)
            excluded.update(far_odd_edges)
        excluded.update(star_edges_Ohub)
        excluded.update(star_edges_Vhub)

        # Cross booster edges: pick K=floor(cross_fraction*M_ring) OV edges, degree cap 1
        K_cross = max(0, int(self.cross_fraction * M_ring))
        cross_edges: List[Tuple[int, int]] = []
        deg: Dict[int, int] = {p: 0 for p in ring_seq}
        odd_dists: List[int] = [d for d in range(5, d_half + 1) if d % 2 == 1]
        for d in odd_dists:
            for i in range(M_ring):
                a, b = ring_seq[i], ring_seq[(i + d) % M_ring]
                if (i + d) % 2 == i % 2:
                    continue
                edge = (a, b) if a < b else (b, a)
                if edge in excluded:
                    continue
                if deg[a] == 0 and deg[b] == 0:
                    cross_edges.append(edge)
                    deg[a] += 1
                    deg[b] += 1
                    excluded.add(edge)
                    if len(cross_edges) >= K_cross:
                        break
            if len(cross_edges) >= K_cross:
                break

        # Long-range pair-doubles: K=floor(long_fraction*M_ring), OV, distance >=3, degree cap 1
        K_long = max(0, int(self.long_fraction * M_ring))
        long_edges: List[Tuple[int, int]] = []
        odd_dists_desc: List[int] = [d for d in range(d_half, 2, -1) if d % 2 == 1]
        for d in odd_dists_desc:
            for i in range(M_ring):
                a, b = ring_seq[i], ring_seq[(i + d) % M_ring]
                if (i + d) % 2 == i % 2:
                    continue
                edge = (a, b) if a < b else (b, a)
                if edge in excluded:
                    continue
                if deg[a] == 0 and deg[b] == 0:
                    long_edges.append(edge)
                    deg[a] += 1
                    deg[b] += 1
                    excluded.add(edge)
                    if len(long_edges) >= K_long:
                        break
            if len(long_edges) >= K_long:
                break

        # J distance bins D={1,2}
        J_pairs_d1 = pairs_at_distance(1)
        J_pairs_d2 = []
        if M_ring >= 3:
            J_pairs_d2 = pairs_at_distance(2)

        # J_pair D_pp={1}
        Jpp_pairs_d1 = ring_edges.copy()

        return (
            occ_spatial,
            virt_spatial,
            ring_seq,
            ring_index,
            M_ring,
            ring_edges,
            match_even_edges,
            match_odd_edges,
            skip3_even_edges,
            skip3_odd_edges,
            use_far,
            d_far,
            far_even_edges,
            far_odd_edges,
            hub_O,
            hub_V,
            star_edges_Ohub,
            star_edges_Vhub,
            cross_edges,
            long_edges,
            J_pairs_d1,
            J_pairs_d2,
            Jpp_pairs_d1,
        )

    # --------------------- utility helpers ---------------------

    @staticmethod
    def _alpha_wire(p: int) -> int:
        return 2 * p

    @staticmethod
    def _beta_wire(p: int) -> int:
        return 2 * p + 1

    def _apply_reference_hf(self) -> None:
        # Prepare closed-shell HF: occupy first n_occ spatial orbitals (both spins)
        n_occ = len(self.occ_spatial_list)
        for p in range(n_occ):
            qml.PauliX(wires=self._alpha_wire(p))
            qml.PauliX(wires=self._beta_wire(p))

    def _apply_Dz(self, phis: List[float]) -> None:
        # D_z: per spatial p apply RZ on both spins
        for p in range(self.M):
            phi = phis[p]
            qml.RZ(phi=phi, wires=self._alpha_wire(p))
            qml.RZ(phi=phi, wires=self._beta_wire(p))

    def _apply_J(self, lambdas: List[float], scale: float = 1.0) -> None:
        # J: for d in {1,2}, exp[-i (lambda_d * scale) (Zsum_p)(Zsum_q)/4] -> four ZZ terms, each with c=(lambda_d*scale)/4
        if len(lambdas) < 2:
            return
        for idx_d, pairs in enumerate([self.J_pairs_d1, self.J_pairs_d2]):
            lam = lambdas[idx_d] * scale
            if abs(lam) < 1e-12:
                continue
            phiZZ = lam / 2.0  # IsingZZ(phi) implements exp(-i phi/2 ZZ)
            for (p, q) in pairs:
                qml.IsingZZ(phi=phiZZ, wires=[self._alpha_wire(p), self._alpha_wire(q)])
                qml.IsingZZ(phi=phiZZ, wires=[self._alpha_wire(p), self._beta_wire(q)])
                qml.IsingZZ(phi=phiZZ, wires=[self._beta_wire(p), self._alpha_wire(q)])
                qml.IsingZZ(phi=phiZZ, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _apply_J_pair_tail(self, chi: float) -> None:
        # J_pair: D_pp={1} over adjacent ring pairs, exp[-i chi Z_pα Z_pβ Z_qα Z_qβ]
        if abs(chi) < 1e-12:
            return
        for (p, q) in self.Jpp_pairs_d1:
            a = self._alpha_wire(p)
            b = self._beta_wire(p)
            c = self._alpha_wire(q)
            d = self._beta_wire(q)
            qml.CNOT(wires=[a, d])
            qml.CNOT(wires=[b, d])
            qml.CNOT(wires=[c, d])
            qml.RZ(phi=2.0 * chi, wires=d)
            qml.CNOT(wires=[c, d])
            qml.CNOT(wires=[b, d])
            qml.CNOT(wires=[a, d])

    def _apply_gem_edges(self, edges: List[Tuple[int, int]], angle: float) -> None:
        if abs(angle) < 1e-12:
            return
        for (p, q) in edges:
            qml.IsingXX(phi=angle, wires=[self._alpha_wire(p), self._alpha_wire(q)])
            qml.IsingYY(phi=angle, wires=[self._alpha_wire(p), self._alpha_wire(q)])
            qml.IsingXX(phi=angle, wires=[self._beta_wire(p), self._beta_wire(q)])
            qml.IsingYY(phi=angle, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _apply_pair_doubles(self, edges: List[Tuple[int, int]], theta: float) -> None:
        if abs(theta) < 1e-12:
            return
        for (p, q) in edges:
            # Determine O/V by ring parity when available
            ip, iq = self.ring_index.get(p, -1), self.ring_index.get(q, -1)
            if ip != -1 and iq != -1 and (ip % 2 == 0) and (iq % 2 == 1):
                o, v = p, q
            elif ip != -1 and iq != -1 and (ip % 2 == 1) and (iq % 2 == 0):
                o, v = q, p
            else:
                o, v = p, q
            qml.DoubleExcitation(phi=theta, wires=[self._alpha_wire(o), self._beta_wire(o), self._alpha_wire(v), self._beta_wire(v)])

    def _apply_star(self, alpha_O: float, alpha_V: float, lambdas_for_J: List[float]) -> None:
        # U_starME^OV: U_star(α/2) · J(s_frac_s λ/2) · U_star(-α) · J(s_frac_s λ/2) · U_star(α/2)
        def U_star(alpha_O_loc: float, alpha_V_loc: float) -> None:
            if abs(alpha_O_loc) > 1e-12:
                self._apply_gem_edges(self.star_edges_Ohub, alpha_O_loc)
            if abs(alpha_V_loc) > 1e-12:
                self._apply_gem_edges(self.star_edges_Vhub, alpha_V_loc)

        U_star(alpha_O / 2.0, alpha_V / 2.0)
        self._apply_J(lambdas_for_J, scale=self.s_frac_s * 0.5)
        U_star(-alpha_O, -alpha_V)
        self._apply_J(lambdas_for_J, scale=self.s_frac_s * 0.5)
        U_star(alpha_O / 2.0, alpha_V / 2.0)

    def _apply_ch_layer(self, kappas: List[float]) -> None:
        # Surrogate implementation: spin-summed XY per distance bin {1,2}
        if len(kappas) < 2:
            return
        k1, k2 = kappas[0], kappas[1]
        if abs(k1) > 1e-12:
            self._apply_gem_edges(self.J_pairs_d1, k1)
        if abs(k2) > 1e-12:
            self._apply_gem_edges(self.J_pairs_d2, k2)

    # --------------------- parameter slicing ---------------------

    def _read_block_params(self, params: qml.numpy.ndarray, block: int) -> Dict[str, object]:
        base = block * self.n_params_block
        idx = base
        # Avoid casting to float to keep differentiability with ArrayBox/Interface tensors
        phi = [params[idx + i] for i in range(self.M)]
        idx += self.M
        lam = [params[idx + i] for i in range(2)]
        idx += 2
        chi = params[idx]
        idx += 1
        gamma_ring = [params[idx + i] for i in range(self.M_ring)] if self.M_ring > 0 else []
        idx += self.M_ring
        gamma2_e = params[idx]
        gamma2_o = params[idx + 1]
        idx += 2
        gammaF = 0.0
        if self.use_far:
            gammaF = params[idx]
            idx += 1
        alpha_O = params[idx]
        alpha_V = params[idx + 1]
        idx += 2
        delta = params[idx]
        idx += 1
        theta_near = params[idx]
        theta_long = params[idx + 1]
        idx += 2
        kappa = [params[idx + i] for i in range(2)]
        idx += 2
        return {
            "phi": phi,
            "lam": lam,
            "chi": chi,
            "gamma_ring": gamma_ring,
            "gamma2_e": gamma2_e,
            "gamma2_o": gamma2_o,
            "gammaF": gammaF,
            "alpha_O": alpha_O,
            "alpha_V": alpha_V,
            "delta": delta,
            "theta_near": theta_near,
            "theta_long": theta_long,
            "kappa": kappa,
        }

    # --------------------- main circuit ---------------------

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OV-Const-FarSkip-StarME-XR-P2long (A-Order) ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Do not reassign or modify 'params'; index into it as needed.
        """
        # Reference HF state
        self._apply_reference_hf()

        # Blocks
        for l in range(self.L):
            block = self._read_block_params(params, l)

            # D_z(φ)
            self._apply_Dz(block["phi"])

            # J(λ/4)
            self._apply_J(block["lam"], scale=0.25)

            # First half-echo (A-Order)
            # 1/2 U_pair2^OV(theta)
            self._apply_pair_doubles(self.ring_edges, 0.5 * block["theta_near"])
            # 1/2 U_gem^ring_OV(gamma_ring)
            if self.M_ring > 0 and block["gamma_ring"]:
                for i in range(self.M_ring):
                    p = self.ring_seq[i]
                    q = self.ring_seq[(i + 1) % self.M_ring]
                    edge = (p, q) if p < q else (q, p)
                    self._apply_gem_edges([edge], 0.5 * block["gamma_ring"][i])
            # 1/2 U_cross^OV(delta)
            self._apply_gem_edges(self.cross_edges, 0.5 * block["delta"])
            # 1/2 U_ch^OV(kappa)
            self._apply_ch_layer([0.5 * block["kappa"][0], 0.5 * block["kappa"][1]])
            # 1/2 U_gem^skipOV(gamma2)
            self._apply_gem_edges(self.skip3_even_edges, 0.5 * block["gamma2_e"])
            self._apply_gem_edges(self.skip3_odd_edges, 0.5 * block["gamma2_o"])
            # 1/2 U_gem^farOV(gammaF)
            if self.use_far:
                self._apply_gem_edges(self.far_even_edges, 0.5 * block["gammaF"])
                self._apply_gem_edges(self.far_odd_edges, 0.5 * block["gammaF"])
            # U_starME^OV(alpha; s_frac_s)
            self._apply_star(block["alpha_O"], block["alpha_V"], block["lam"])
            # 1/2 U_pair2^long(theta_long)
            self._apply_pair_doubles(self.long_pair_edges, 0.5 * block["theta_long"])

            # J(λ/2)
            self._apply_J(block["lam"], scale=0.5)

            # Second half-echo (A-Order)
            self._apply_pair_doubles(self.long_pair_edges, 0.5 * block["theta_long"])
            self._apply_star(block["alpha_O"], block["alpha_V"], block["lam"])
            if self.use_far:
                self._apply_gem_edges(self.far_even_edges, 0.5 * block["gammaF"])
                self._apply_gem_edges(self.far_odd_edges, 0.5 * block["gammaF"])
            self._apply_gem_edges(self.skip3_even_edges, 0.5 * block["gamma2_e"])
            self._apply_gem_edges(self.skip3_odd_edges, 0.5 * block["gamma2_o"])
            self._apply_ch_layer([0.5 * block["kappa"][0], 0.5 * block["kappa"][1]])
            self._apply_gem_edges(self.cross_edges, 0.5 * block["delta"])
            if self.M_ring > 0 and block["gamma_ring"]:
                for i in range(self.M_ring):
                    p = self.ring_seq[i]
                    q = self.ring_seq[(i + 1) % self.M_ring]
                    edge = (p, q) if p < q else (q, p)
                    self._apply_gem_edges([edge], 0.5 * block["gamma_ring"][i])
            self._apply_pair_doubles(self.ring_edges, 0.5 * block["theta_near"])

            # J(λ/4)
            self._apply_J(block["lam"], scale=0.25)

            # Tail J_pair(chi)
            self._apply_J_pair_tail(block["chi"]) 
