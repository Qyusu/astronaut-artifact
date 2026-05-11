from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class GRing_OVRME_S2_FarS_StarME_XR_P2long_SJtail_LeanXR(BaseVQEAnsatz):
    """GRing-OVRME-S2-FarS-StarME-XR-P2long-SJtail (Lean-XR variant).

    OV-only echoed global-ring ansatz with split Jastrow, lean cross set, adaptive micro-echo scales,
    skip and far-skip OV geminals, star micro-echo, correlated hopping (OV), and near/long pair-doubles.

    Args:
        device: device wrapper
        hamiltonian: molecular Hamiltonian (use only get_* methods)
        L (int, optional): number of echo blocks. Defaults to 2.
        use_far_skip (Optional[bool], optional): force-enable/disable far-skip; None enables auto. Defaults to None.
        K_pair_long_frac (float, optional): fraction of M for long pair-doubles selection. Defaults to 0.5.
        extend_pair_bins (bool, optional): include next-OV bin for correlated hopping. Defaults to True.
        sfrac_prefactor (float, optional): prefactor for adaptive micro-echo scale. Defaults to 0.2.
        sfrac_min (float, optional): min clip for adaptive micro-echo scale. Defaults to 0.15.
        sfrac_max (float, optional): max clip for adaptive micro-echo scale. Defaults to 0.30.
        sfrac_eps (float, optional): epsilon to avoid division by zero. Defaults to 1e-8.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        use_far_skip: Optional[bool] = None,
        K_pair_long_frac: float = 0.5,
        extend_pair_bins: bool = True,
        sfrac_prefactor: float = 0.2,
        sfrac_min: float = 0.15,
        sfrac_max: float = 0.30,
        sfrac_eps: float = 1e-8,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.L = max(1, int(L))
        self.extend_pair_bins = bool(extend_pair_bins)
        self.sfrac_prefactor = float(sfrac_prefactor)
        self.sfrac_min = float(sfrac_min)
        self.sfrac_max = float(sfrac_max)
        self.sfrac_eps = float(sfrac_eps)

        # System sizes
        spin_orbs = self.hamiltonian.get_spin_orbitals()
        # Ensure we never exceed the available qubits on the device/hamiltonian
        if spin_orbs is not None and int(spin_orbs) > 0:
            self.spin_orbitals = min(self.n_qubits, int(spin_orbs))
        else:
            self.spin_orbitals = self.n_qubits
        self.M = max(1, self.spin_orbitals // 2)  # spatial orbitals
        self.electrons = max(0, int(self.hamiltonian.get_electrons()))
        self.n_occ_pairs = max(0, self.electrons // 2)

        # OV partition
        self.O: List[int] = list(range(min(self.n_occ_pairs, self.M)))
        self.V: List[int] = list(range(self.n_occ_pairs, self.M))

        # Ring order (interleave OV)
        def interleave_ov(o_list: List[int], v_list: List[int]) -> List[int]:
            ring: List[int] = []
            i, j = 0, 0
            turn_O = True if len(o_list) >= len(v_list) else False
            while i < len(o_list) or j < len(v_list):
                if turn_O and i < len(o_list):
                    ring.append(o_list[i]); i += 1
                elif (not turn_O) and j < len(v_list):
                    ring.append(v_list[j]); j += 1
                elif i < len(o_list):
                    ring.append(o_list[i]); i += 1
                elif j < len(v_list):
                    ring.append(v_list[j]); j += 1
                turn_O = not turn_O
            return ring if ring else [0]

        self.ring: List[int] = interleave_ov(self.O, self.V)
        self.rpos: Dict[int, int] = {p: idx for idx, p in enumerate(self.ring)}

        # Helper predicates
        def is_OV_pair(p: int, q: int) -> bool:
            return (p in self.O) ^ (q in self.O)

        # Ring edges and matchings
        self.ring_edges: List[Tuple[int, int]] = []
        if self.M > 1:
            for i in range(self.M):
                a = self.ring[i]
                b = self.ring[(i + 1) % self.M]
                e = (a, b) if a < b else (b, a)
                self.ring_edges.append(e)
            self.ring_edges = list(dict.fromkeys(self.ring_edges))
        self.ring_even: List[Tuple[int, int]] = [self.ring_edges[i] for i in range(0, len(self.ring_edges), 2)]
        self.ring_odd: List[Tuple[int, int]] = [self.ring_edges[i] for i in range(1, len(self.ring_edges), 2)]

        # Ring distance on spatial ring
        def ring_distance(p: int, q: int) -> int:
            if p == q or self.M <= 1:
                return 0
            i, j = self.rpos[p], self.rpos[q]
            d = abs(i - j)
            return min(d, self.M - d)

        # Jastrow bins D={1,2,(3 if big)} and pairs per bin
        self.lambda_bins: List[int] = [1, 2]
        if self.M >= 10:
            self.lambda_bins.append(3)
        self.jastrow_pairs: Dict[int, List[Tuple[int, int]]] = {d: [] for d in self.lambda_bins}
        for p in range(self.M):
            for q in range(p + 1, self.M):
                d = ring_distance(p, q)
                if d in self.jastrow_pairs:
                    self.jastrow_pairs[d].append((p, q))

        # Skip-OV at distance 3 (even/odd matchings)
        self.skip3_even: List[Tuple[int, int]] = []
        self.skip3_odd: List[Tuple[int, int]] = []
        if self.M >= 4:
            seen3 = set()
            for i in range(self.M):
                p = self.ring[i]
                q = self.ring[(i + 3) % self.M]
                a, b = (p, q) if p < q else (q, p)
                if (a, b) in seen3:
                    continue
                if is_OV_pair(a, b):
                    (self.skip3_even if i % 2 == 0 else self.skip3_odd).append((a, b))
                    seen3.add((a, b))

        # Far-skip OV (antipodal odd distance)
        d_far_nom = self.M // 2
        d_far = d_far_nom - 1 if d_far_nom % 2 == 0 and d_far_nom > 1 else d_far_nom
        self.use_far_skip = bool(use_far_skip) if use_far_skip is not None else (self.M >= 8 and d_far >= 3)
        self.skipF_even: List[Tuple[int, int]] = []
        self.skipF_odd: List[Tuple[int, int]] = []
        if self.use_far_skip and self.M >= 6 and d_far >= 3:
            seenF = set()
            for i in range(self.M):
                p = self.ring[i]
                q = self.ring[(i + d_far) % self.M]
                a, b = (p, q) if p < q else (q, p)
                if (a, b) in seenF:
                    continue
                if is_OV_pair(a, b):
                    (self.skipF_even if i % 2 == 0 else self.skipF_odd).append((a, b))
                    seenF.add((a, b))

        # Star hubs (simple, robust picks)
        self.hub_O: Optional[int] = self.O[0] if len(self.O) > 0 else (self.V[0] if len(self.V) > 0 else None)
        self.hub_V: Optional[int] = self.V[-1] if len(self.V) > 0 else (self.O[-1] if len(self.O) > 0 else None)

        # Exclude edges used by ring/skip/star
        used_edges = set(self.ring_edges) | set(self.skip3_even) | set(self.skip3_odd) | set(self.skipF_even) | set(self.skipF_odd)
        if self.hub_O is not None:
            for v in self.V:
                a, b = (self.hub_O, v) if self.hub_O < v else (v, self.hub_O)
                used_edges.add((a, b))
        if self.hub_V is not None:
            for o in self.O:
                a, b = (self.hub_V, o) if self.hub_V < o else (o, self.hub_V)
                used_edges.add((a, b))

        # Lean cross set: K=floor(0.25M), degree cap 1, select farthest OV edges not in used
        cand_cross: List[Tuple[int, int, int]] = []  # (dist, a, b)
        for a in self.O:
            for b in self.V:
                e = (a, b) if a < b else (b, a)
                if e in used_edges:
                    continue
                d = ring_distance(e[0], e[1])
                if d >= 2 and d % 2 == 1:
                    cand_cross.append((d, e[0], e[1]))
        cand_cross.sort(reverse=True)
        K_cross = max(0, min(len(cand_cross), (self.M // 4)))
        deg1: Dict[int, int] = {i: 0 for i in range(self.M)}
        self.S_cross: List[Tuple[int, int]] = []
        for _, a, b in cand_cross:
            if len(self.S_cross) >= K_cross:
                break
            if deg1[a] == 0 and deg1[b] == 0:
                self.S_cross.append((a, b))
                deg1[a] = 1
                deg1[b] = 1
        for e in self.S_cross:
            used_edges.add(e)

        # Long pair-doubles selection (degree cap 2)
        cand_long: List[Tuple[int, int, int]] = []
        for a in self.O:
            for b in self.V:
                e = (a, b) if a < b else (b, a)
                if e in used_edges:
                    continue
                d = ring_distance(e[0], e[1])
                if d >= 3 and d % 2 == 1:
                    cand_long.append((d, e[0], e[1]))
        cand_long.sort(reverse=True)
        K_long = max(0, min(len(cand_long), int(self.M * float(K_pair_long_frac))))
        deg2: Dict[int, int] = {i: 0 for i in range(self.M)}
        self.S_pair_long: List[Tuple[int, int]] = []
        for _, a, b in cand_long:
            if len(self.S_pair_long) >= K_long:
                break
            if deg2[a] < 2 and deg2[b] < 2:
                self.S_pair_long.append((a, b))
                deg2[a] += 1
                deg2[b] += 1

        # Correlated-hopping bins
        self.bin_adjacent_OV: List[Tuple[int, int]] = list(self.ring_edges)
        self.bin_next_OV: List[Tuple[int, int]] = []
        if self.extend_pair_bins:
            seen_n = set()
            for e in self.skip3_even + self.skip3_odd:
                if e not in seen_n:
                    self.bin_next_OV.append(e)
                    seen_n.add(e)

        # Tail J_pair uses ring OV pairs
        self.Jpair_pairs: List[Tuple[int, int]] = list(self.ring_edges)

        # Parameter count per block
        n_phi = self.M
        n_lambda = len(self.lambda_bins)
        n_gamma_ring = len(self.ring_edges)
        n_kappa = 2
        n_gamma2 = 2
        n_gammaF = 2 if self.use_far_skip else 0
        n_alpha_star = 2
        n_delta_cross = 1
        n_theta_pair = 1
        n_theta_long = 1
        n_chi_tail = 1

        self.n_params_block = (
            n_phi
            + n_lambda
            + n_gamma_ring
            + n_kappa
            + n_gamma2
            + n_gammaF
            + n_alpha_star
            + n_delta_cross
            + n_theta_pair
            + n_theta_long
            + n_chi_tail
        )
        self.n_params = self.L * self.n_params_block

    # ------------------------- index helpers -------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    # ------------------------- gate helpers -------------------------
    def _apply_orbital_rotation(self, angle: float, p: int, q: int) -> None:
        if p == q:
            return
        wires = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
        qml.OrbitalRotation(phi=angle, wires=wires)

    def _apply_geminal_layer(self, edges: List[Tuple[int, int]], angle: float) -> None:
        for (p, q) in edges:
            self._apply_orbital_rotation(angle, p, q)

    def _apply_ring(self, gammas: List[float]) -> None:
        # schedule commuting matchings
        for idx, (p, q) in enumerate(self.ring_even):
            if idx < len(gammas):
                self._apply_orbital_rotation(gammas[idx], p, q)
        odd_start = len(self.ring_even)
        for jdx, (p, q) in enumerate(self.ring_odd):
            gi = odd_start + jdx
            if gi < len(gammas):
                self._apply_orbital_rotation(gammas[gi], p, q)

    def _adaptive_s_frac(self, lambda_vec: List[float]) -> float:
        # s_frac = clip( pref * ||lambda||_2 / ( ||lambda||_1/|D| + eps ), s_min, s_max )
        import math

        if len(lambda_vec) == 0:
            return self.sfrac_min
        l2 = math.sqrt(sum(float(x) * float(x) for x in lambda_vec))
        l1 = sum(abs(float(x)) for x in lambda_vec)
        mean_abs = l1 / max(1, len(lambda_vec))
        base = self.sfrac_prefactor * (l2 / (mean_abs + self.sfrac_eps))
        return max(self.sfrac_min, min(self.sfrac_max, base))

    def _apply_ring_ME(self, gamma_vec: List[float], lambda_vec: List[float]) -> None:
        s_frac = self._adaptive_s_frac(lambda_vec)
        # U_ring(gamma/2)
        self._apply_ring([0.5 * g for g in gamma_vec])
        # J(lambda_r/2)
        self._apply_jastrow(lambda_vec=lambda_vec, scale=s_frac * 0.5)
        # U_ring(-gamma)
        self._apply_ring([-1.0 * g for g in gamma_vec])
        # J(lambda_r/2)
        self._apply_jastrow(lambda_vec=lambda_vec, scale=s_frac * 0.5)
        # U_ring(gamma/2)
        self._apply_ring([0.5 * g for g in gamma_vec])

    def _apply_star(self, alpha_O: float, alpha_V: float) -> None:
        if self.hub_O is not None:
            for v in self.V:
                if v != self.hub_O:
                    self._apply_orbital_rotation(alpha_O, self.hub_O, v)
        if self.hub_V is not None:
            for o in self.O:
                if o != self.hub_V:
                    self._apply_orbital_rotation(alpha_V, self.hub_V, o)

    def _apply_star_ME(self, alpha_O: float, alpha_V: float, lambda_vec: List[float]) -> None:
        s_frac = self._adaptive_s_frac(lambda_vec)
        # U_star(alpha/2)
        self._apply_star(0.5 * alpha_O, 0.5 * alpha_V)
        # J(lambda_s/2)
        self._apply_jastrow(lambda_vec=lambda_vec, scale=s_frac * 0.5)
        # U_star(-alpha)
        self._apply_star(-alpha_O, -alpha_V)
        # J(lambda_s/2)
        self._apply_jastrow(lambda_vec=lambda_vec, scale=s_frac * 0.5)
        # U_star(alpha/2)
        self._apply_star(0.5 * alpha_O, 0.5 * alpha_V)

    def _apply_jastrow(self, lambda_vec: List[float], scale: float) -> None:
        for bi, d in enumerate(self.lambda_bins):
            if bi >= len(lambda_vec):
                break
            angle = scale * float(lambda_vec[bi])
            pairs = self.jastrow_pairs.get(d, [])
            for (p, q) in pairs:
                qml.IsingZZ(phi=angle, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingZZ(phi=angle, wires=[self._beta(p), self._beta(q)])

    def _apply_tail_Jpair(self, chi: float) -> None:
        for (p, q) in self.Jpair_pairs:
            wires = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
            qml.PauliRot(theta=chi, pauli_word="ZZZZ", wires=wires)

    def _apply_pair_doubles(self, edges: List[Tuple[int, int]], theta: float) -> None:
        for (p, q) in edges:
            qml.FermionicDoubleExcitation(
                theta=theta,
                wires1=[self._alpha(p), self._beta(p)],
                wires2=[self._alpha(q), self._beta(q)],
            )

    # --------------------------- circuit ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the Lean-XR GRing-OVRME-S2-FarS-StarME-XR-P2long-SJtail ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with shape (n_params,)
        """
        # RHF reference (fill first `electrons` spin orbitals)
        for i in range(min(self.electrons, self.n_qubits)):
            qml.PauliX(wires=i)

        idx = 0
        for _ in range(self.L):
            # D_z phase rotations, per spatial orbital
            phi_block = [float(params[idx + i]) for i in range(self.M)]
            idx += self.M
            for p in range(self.M):
                qml.RZ(phi=phi_block[p], wires=self._alpha(p))
                qml.RZ(phi=phi_block[p], wires=self._beta(p))

            # Jastrow bin parameters
            n_lambda = len(self.lambda_bins)
            lambda_block = [float(params[idx + i]) for i in range(n_lambda)]
            idx += n_lambda

            # Ring per-edge gammas
            n_ring_edges = len(self.ring_edges)
            gamma_ring = [float(params[idx + i]) for i in range(n_ring_edges)]
            idx += n_ring_edges

            # Correlated hopping bins (adjacent, next_OV)
            kappa_adj = float(params[idx])
            kappa_next = float(params[idx + 1])
            idx += 2

            # Skip-OV (distance 3) angles (even/odd)
            gamma2_even = float(params[idx])
            gamma2_odd = float(params[idx + 1])
            idx += 2

            # Far-skip angles if active
            if self.use_far_skip:
                gammaF_even = float(params[idx])
                gammaF_odd = float(params[idx + 1])
                idx += 2
            else:
                gammaF_even = 0.0
                gammaF_odd = 0.0

            # Star alphas
            alpha_O = float(params[idx])
            alpha_V = float(params[idx + 1])
            idx += 2

            # Cross booster shared angle
            delta_cross = float(params[idx])
            idx += 1

            # Near pair-doubles angle
            theta_near = float(params[idx])
            idx += 1

            # Long pair-doubles angle
            theta_long = float(params[idx])
            idx += 1

            # Tail J_pair angle
            chi_tail = float(params[idx])
            idx += 1

            # J(lambda/4)
            self._apply_jastrow(lambda_vec=lambda_block, scale=0.25)

            # First half bracket
            self._apply_pair_doubles(edges=self.bin_adjacent_OV, theta=0.5 * theta_near)
            self._apply_ring_ME(gamma_vec=gamma_ring, lambda_vec=lambda_block)
            self._apply_geminal_layer(self.bin_adjacent_OV, angle=0.5 * kappa_adj)
            if self.extend_pair_bins and self.bin_next_OV:
                self._apply_geminal_layer(self.bin_next_OV, angle=0.5 * kappa_next)
            self._apply_geminal_layer(self.skip3_even, angle=0.5 * gamma2_even)
            self._apply_geminal_layer(self.skip3_odd, angle=0.5 * gamma2_odd)
            if self.use_far_skip:
                self._apply_geminal_layer(self.skipF_even, angle=0.5 * gammaF_even)
                self._apply_geminal_layer(self.skipF_odd, angle=0.5 * gammaF_odd)
            self._apply_star_ME(alpha_O=alpha_O, alpha_V=alpha_V, lambda_vec=lambda_block)
            self._apply_geminal_layer(self.S_cross, angle=0.5 * delta_cross)
            self._apply_pair_doubles(edges=self.S_pair_long, theta=0.5 * theta_long)

            # J(lambda/2)
            self._apply_jastrow(lambda_vec=lambda_block, scale=0.5)

            # Second half bracket (reverse order)
            self._apply_pair_doubles(edges=self.S_pair_long, theta=0.5 * theta_long)
            self._apply_geminal_layer(self.S_cross, angle=0.5 * delta_cross)
            self._apply_star_ME(alpha_O=alpha_O, alpha_V=alpha_V, lambda_vec=lambda_block)
            if self.use_far_skip:
                self._apply_geminal_layer(self.skipF_even, angle=0.5 * gammaF_even)
                self._apply_geminal_layer(self.skipF_odd, angle=0.5 * gammaF_odd)
            self._apply_geminal_layer(self.skip3_even, angle=0.5 * gamma2_even)
            self._apply_geminal_layer(self.skip3_odd, angle=0.5 * gamma2_odd)
            self._apply_geminal_layer(self.bin_adjacent_OV, angle=0.5 * kappa_adj)
            if self.extend_pair_bins and self.bin_next_OV:
                self._apply_geminal_layer(self.bin_next_OV, angle=0.5 * kappa_next)
            self._apply_ring_ME(gamma_vec=gamma_ring, lambda_vec=lambda_block)
            self._apply_pair_doubles(edges=self.bin_adjacent_OV, theta=0.5 * theta_near)

            # J(lambda/4) and tail J_pair
            self._apply_jastrow(lambda_vec=lambda_block, scale=0.25)
            self._apply_tail_Jpair(chi=chi_tail)
