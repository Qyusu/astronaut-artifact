from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class GRing_OVRME_S2_FarS_StarME_XR_P2long_SJtail(BaseVQEAnsatz):
    """GRing-OVRME-S2-FarS-StarME-XR-P2long-SJtail ansatz.

    OV-only, echoed global-ring with Jastrow splitting and supplemental long-range movers.

    Default hyperparameters are chosen for robust performance across small/medium molecules.

    Args:
        device: quantum device wrapper
        hamiltonian: molecular Hamiltonian (restricted access via get_* methods)
        L (int, optional): number of echo blocks. Defaults to 2.
        s_frac_ring (float, optional): scale fraction for ring micro-echo J (lambda_r = s_frac_ring * lambda). Defaults to 0.25.
        s_frac_star (float, optional): scale fraction for star micro-echo J. Defaults to 0.25.
        use_far_skip (Optional[bool], optional): activate far-skip OV movers. Defaults to None (auto: True if M>=8 and odd distance exists).
        K_cross_frac (float, optional): fraction of M to select for cross edges. Defaults to 0.5.
        K_pair_long_frac (float, optional): fraction of M to select for long pair-doubles edges. Defaults to 0.5.
        extend_pair_bins (bool, optional): include next-OV bin for correlated hopping (distance 3). Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        s_frac_ring: float = 0.25,
        s_frac_star: float = 0.25,
        use_far_skip: Optional[bool] = None,
        K_cross_frac: float = 0.5,
        K_pair_long_frac: float = 0.5,
        extend_pair_bins: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        # Base (from Hamiltonian)
        self.n_qubits = int(self.hamiltonian.get_n_qubits())

        # Try to infer the actual number of wires on the underlying device and clamp
        def _infer_device_num_wires(dev_obj: object) -> Optional[int]:
            candidates = []
            # unwrap potential wrappers
            for attr in ("qml_device", "device", "dev", "_device", "_dev"):
                if hasattr(dev_obj, attr):
                    candidates.append(getattr(dev_obj, attr))
            candidates.append(dev_obj)
            for cand in candidates:
                try:
                    if hasattr(cand, "wires") and cand.wires is not None:
                        return int(len(cand.wires))
                    if hasattr(cand, "num_wires"):
                        return int(getattr(cand, "num_wires"))
                    if hasattr(cand, "n_wires"):
                        return int(getattr(cand, "n_wires"))
                except Exception:
                    pass
            # try wrapper method
            if hasattr(dev_obj, "get_n_qubits"):
                try:
                    return int(dev_obj.get_n_qubits())
                except Exception:
                    pass
            return None

        dev_n_wires = _infer_device_num_wires(self.device)
        if dev_n_wires is not None and dev_n_wires > 0:
            self.n_qubits = min(self.n_qubits, int(dev_n_wires))

        self.L = max(1, int(L))
        self.s_frac_ring = float(s_frac_ring)
        self.s_frac_star = float(s_frac_star)
        self.extend_pair_bins = bool(extend_pair_bins)

        # System sizes
        spin_orbs = self.hamiltonian.get_spin_orbitals()
        self.spin_orbitals = spin_orbs if spin_orbs is not None and spin_orbs > 0 else self.n_qubits
        # Ensure we do not exceed the device wire count
        self.spin_orbitals = min(self.spin_orbitals, self.n_qubits)
        self.M = max(1, self.spin_orbitals // 2)  # number of spatial orbitals
        self.electrons = max(0, int(self.hamiltonian.get_electrons()))
        self.n_occ_pairs = max(0, self.electrons // 2)

        # OV partition (by index): O = occupied spatial orbitals, V = virtual spatial orbitals
        self.O: List[int] = list(range(min(self.n_occ_pairs, self.M)))
        self.V: List[int] = list(range(self.n_occ_pairs, self.M))

        # Ring order: alternate O and V for OV-only adjacency
        def interleave_ov(o_list: List[int], v_list: List[int]) -> List[int]:
            ring: List[int] = []
            li, lj = 0, 0
            # start from O if exists else V
            turn_O = True if len(o_list) >= len(v_list) else False
            while li < len(o_list) or lj < len(v_list):
                if turn_O and li < len(o_list):
                    ring.append(o_list[li])
                    li += 1
                elif (not turn_O) and lj < len(v_list):
                    ring.append(v_list[lj])
                    lj += 1
                elif li < len(o_list):
                    ring.append(o_list[li])
                    li += 1
                elif lj < len(v_list):
                    ring.append(v_list[lj])
                    lj += 1
                turn_O = not turn_O
            return ring

        self.ring: List[int] = interleave_ov(self.O, self.V) if self.M > 1 else [0]
        self.rpos: Dict[int, int] = {p: i for i, p in enumerate(self.ring)}

        # Helper sets
        def is_OV_pair(p: int, q: int) -> bool:
            po = (p in self.O)
            qo = (q in self.O)
            return po != qo

        # Ring edges (OV by construction) and even/odd matchings for commuting schedule
        self.ring_edges: List[Tuple[int, int]] = []
        if self.M == 1:
            self.ring_edges = []
        else:
            for i in range(self.M):
                a = self.ring[i]
                b = self.ring[(i + 1) % self.M]
                if a < b:
                    self.ring_edges.append((a, b))
                else:
                    self.ring_edges.append((b, a))
        # Unique (though constructed unique already)
        self.ring_edges = list(dict.fromkeys(self.ring_edges))
        self.ring_even: List[Tuple[int, int]] = [self.ring_edges[i] for i in range(0, len(self.ring_edges), 2)]
        self.ring_odd: List[Tuple[int, int]] = [self.ring_edges[i] for i in range(1, len(self.ring_edges), 2)]

        # Distance on ring (spatial)
        def ring_distance(p: int, q: int) -> int:
            if p == q or self.M <= 1:
                return 0
            i, j = self.rpos[p], self.rpos[q]
            d = abs(i - j)
            return min(d, self.M - d)

        # Jastrow distance bins {1,2,(3 if M large)}
        self.lambda_bins: List[int] = [1, 2]
        if self.M >= 10:
            self.lambda_bins.append(3)
        # pairs per distance bin (spin-summed ZZ applied to alpha-alpha and beta-beta)
        self.jastrow_pairs: Dict[int, List[Tuple[int, int]]] = {d: [] for d in self.lambda_bins}
        for p in range(self.M):
            for q in range(p + 1, self.M):
                d = ring_distance(p, q)
                if d in self.jastrow_pairs:
                    self.jastrow_pairs[d].append((p, q))

        # Skip-OV (distance 3) even/odd matchings
        self.skip3_even: List[Tuple[int, int]] = []
        self.skip3_odd: List[Tuple[int, int]] = []
        if self.M >= 4:
            seen = set()
            for i in range(self.M):
                p = self.ring[i]
                q = self.ring[(i + 3) % self.M]
                a, b = (p, q) if p < q else (q, p)
                if (a, b) in seen:
                    continue
                if is_OV_pair(a, b):
                    if i % 2 == 0:
                        self.skip3_even.append((a, b))
                    else:
                        self.skip3_odd.append((a, b))
                    seen.add((a, b))

        # Far-skip OV near antipodal with odd distance
        d_far_nom = self.M // 2
        d_far = d_far_nom
        if d_far % 2 == 0:
            d_far = d_far - 1 if d_far > 1 else 1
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
                    if i % 2 == 0:
                        self.skipF_even.append((a, b))
                    else:
                        self.skipF_odd.append((a, b))
                    seenF.add((a, b))

        # Star hubs
        self.hub_O: Optional[int] = self.O[0] if len(self.O) > 0 else (self.V[0] if len(self.V) > 0 else None)
        self.hub_V: Optional[int] = self.V[-1] if len(self.V) > 0 else (self.O[-1] if len(self.O) > 0 else None)

        # Cross edges selection (exclude ring/skip/star edges), degree cap 2 per vertex
        used_edges = set(self.ring_edges) | set(self.skip3_even) | set(self.skip3_odd) | set(self.skipF_even) | set(self.skipF_odd)
        # Star edges are dense; exclude them as well
        if self.hub_O is not None:
            for v in self.V:
                a, b = (self.hub_O, v) if self.hub_O < v else (v, self.hub_O)
                used_edges.add((a, b))
        if self.hub_V is not None:
            for o in self.O:
                a, b = (self.hub_V, o) if self.hub_V < o else (o, self.hub_V)
                used_edges.add((a, b))

        candidates: List[Tuple[int, int, int]] = []  # (dist, p, q)
        for p in self.O:
            for q in self.V:
                a, b = (p, q) if p < q else (q, p)
                if (a, b) in used_edges:
                    continue
                d = ring_distance(a, b)
                if d >= 2 and d % 2 == 1:  # OV and not nearest neighbor ring edge
                    candidates.append((d, a, b))
        # sort by farthest first
        candidates.sort(reverse=True)
        K_cross = max(0, min(len(candidates), int(self.M * float(K_cross_frac))))
        deg: Dict[int, int] = {i: 0 for i in range(self.M)}
        self.S_cross: List[Tuple[int, int]] = []
        for _, a, b in candidates:
            if len(self.S_cross) >= K_cross:
                break
            if deg[a] < 2 and deg[b] < 2:
                self.S_cross.append((a, b))
                deg[a] += 1
                deg[b] += 1
        for e in self.S_cross:
            used_edges.add(e)

        # Long pair-doubles selection among remaining distant OV pairs (degree-capped)
        cand_long: List[Tuple[int, int, int]] = []
        for p in self.O:
            for q in self.V:
                a, b = (p, q) if p < q else (q, p)
                if (a, b) in used_edges:
                    continue
                d = ring_distance(a, b)
                if d >= 3 and d % 2 == 1:
                    cand_long.append((d, a, b))
        cand_long.sort(reverse=True)
        K_long = max(0, min(len(cand_long), int(self.M * float(K_pair_long_frac))))
        degL: Dict[int, int] = {i: 0 for i in range(self.M)}
        self.S_pair_long: List[Tuple[int, int]] = []
        for _, a, b in cand_long:
            if len(self.S_pair_long) >= K_long:
                break
            if degL[a] < 2 and degL[b] < 2:
                self.S_pair_long.append((a, b))
                degL[a] += 1
                degL[b] += 1

        # Bins for correlated hopping (approx OV geminals here)
        self.bin_adjacent_OV: List[Tuple[int, int]] = list(self.ring_edges)
        # next-OV bin as distance 3 OV pairs
        self.bin_next_OV: List[Tuple[int, int]] = []
        if self.extend_pair_bins:
            # Use unique union of skip3 even/odd lists
            seen3 = set()
            for e in self.skip3_even + self.skip3_odd:
                if e not in seen3:
                    self.bin_next_OV.append(e)
                    seen3.add(e)

        # Tail four-Z pairs (use adjacent ring OV pairs once)
        self.Jpair_pairs: List[Tuple[int, int]] = list(self.ring_edges)

        # Parameter counting per block
        n_phi = self.M
        n_lambda = len(self.lambda_bins)
        n_gamma_ring = len(self.ring_edges)  # typically M
        n_kappa = 2  # adjacent + next_OV
        n_gamma2 = 2  # skip3 even/odd
        n_gammaF = 2 if self.use_far_skip else 0
        n_alpha_star = 2  # alpha_O, alpha_V
        n_delta_cross = 1
        n_theta_pair = 1  # adjacent OV only by default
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

    # ------------------------- helper methods -------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _apply_orbital_rotation(self, angle: float, p: int, q: int) -> None:
        if p == q:
            return
        wires = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
        qml.OrbitalRotation(phi=angle, wires=wires)

    def _apply_geminal_layer(self, edges: List[Tuple[int, int]], angle: float) -> None:
        for (p, q) in edges:
            self._apply_orbital_rotation(angle, p, q)

    def _apply_ring(self, gammas: List[float]) -> None:
        # Apply even then odd matchings
        for idx, (p, q) in enumerate(self.ring_even):
            if idx < len(gammas):
                self._apply_orbital_rotation(gammas[idx], p, q)
        # odd uses the remainder of gammas corresponding to odd positions
        odd_start = len(self.ring_even)
        for jdx, (p, q) in enumerate(self.ring_odd):
            gi = odd_start + jdx
            if gi < len(gammas):
                self._apply_orbital_rotation(gammas[gi], p, q)

    def _apply_ring_ME(self, gamma_vec: List[float], lambda_vec: List[float]) -> None:
        # micro-echo with s_frac scaled Jastrow
        # U_ring(gamma/2)
        half_gammas = [0.5 * g for g in gamma_vec]
        self._apply_ring(half_gammas)
        # J(lambda_r/2)
        self._apply_jastrow(lambda_vec=lambda_vec, scale=self.s_frac_ring * 0.5)
        # U_ring(-gamma)
        minus_gammas = [-1.0 * g for g in gamma_vec]
        self._apply_ring(minus_gammas)
        # J(lambda_r/2)
        self._apply_jastrow(lambda_vec=lambda_vec, scale=self.s_frac_ring * 0.5)
        # U_ring(gamma/2)
        self._apply_ring(half_gammas)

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
        # U_star(alpha/2)
        self._apply_star(alpha_O * 0.5, alpha_V * 0.5)
        # J(lambda_s/2)
        self._apply_jastrow(lambda_vec=lambda_vec, scale=self.s_frac_star * 0.5)
        # U_star(-alpha)
        self._apply_star(-alpha_O, -alpha_V)
        # J(lambda_s/2)
        self._apply_jastrow(lambda_vec=lambda_vec, scale=self.s_frac_star * 0.5)
        # U_star(alpha/2)
        self._apply_star(alpha_O * 0.5, alpha_V * 0.5)

    def _apply_jastrow(self, lambda_vec: List[float], scale: float) -> None:
        # spin-summed ZZ per distance bin
        for bi, d in enumerate(self.lambda_bins):
            if bi >= len(lambda_vec):
                break
            angle = scale * float(lambda_vec[bi])
            pairs = self.jastrow_pairs.get(d, [])
            if not pairs:
                continue
            for (p, q) in pairs:
                qml.IsingZZ(phi=angle, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingZZ(phi=angle, wires=[self._beta(p), self._beta(q)])

    def _apply_tail_Jpair(self, chi: float) -> None:
        if not self.Jpair_pairs:
            return
        for (p, q) in self.Jpair_pairs:
            wires = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
            # exp(-i chi/2 ZZZZ)
            qml.PauliRot(theta=chi, wires=wires, pauli_word="ZZZZ")

    def _apply_pair_doubles(self, edges: List[Tuple[int, int]], theta: float) -> None:
        if not edges:
            return
        for (p, q) in edges:
            # PennyLane 0.39 signature uses two wire lists (wires1, wires2)
            qml.FermionicDoubleExcitation(theta, wires1=[self._alpha(p), self._beta(p)], wires2=[self._alpha(q), self._beta(q)])

    # --------------------------- circuit ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the GRing-OVRME-S2-FarS-StarME-XR-P2long-SJtail ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        # Prepare RHF reference: occupy first `electrons` spin orbitals
        for i in range(min(self.electrons, self.n_qubits)):
            qml.PauliX(wires=i)

        # Parameter slicing per block
        idx = 0
        for _ in range(self.L):
            # 1) D_z phi (M)
            phi_block = [float(params[idx + i]) for i in range(self.M)]
            idx += self.M
            for p in range(self.M):
                qml.RZ(phi=phi_block[p], wires=self._alpha(p))
                qml.RZ(phi=phi_block[p], wires=self._beta(p))

            # 2) lambda bins (|D|)
            n_lambda = len(self.lambda_bins)
            lambda_block = [float(params[idx + i]) for i in range(n_lambda)]
            idx += n_lambda

            # Pre-read other parameters in the order used below
            # gamma ring per-edge (|ring_edges|)
            n_ring_edges = len(self.ring_edges)
            gamma_ring = [float(params[idx + i]) for i in range(n_ring_edges)]
            idx += n_ring_edges
            # kappa bins for correlated hopping (2)
            kappa_adj = float(params[idx])
            kappa_next = float(params[idx + 1])
            idx += 2
            # skip-OV (distance 3) two angles
            gamma2_even = float(params[idx])
            gamma2_odd = float(params[idx + 1])
            idx += 2
            # far-skip two angles if active
            if self.use_far_skip:
                gammaF_even = float(params[idx])
                gammaF_odd = float(params[idx + 1])
                idx += 2
            else:
                gammaF_even = 0.0
                gammaF_odd = 0.0
            # star alphas (2)
            alpha_O = float(params[idx])
            alpha_V = float(params[idx + 1])
            idx += 2
            # cross delta (1)
            delta_cross = float(params[idx])
            idx += 1
            # pair-doubles near theta (1)
            theta_near = float(params[idx])
            idx += 1
            # pair-doubles long theta (1)
            theta_long = float(params[idx])
            idx += 1
            # tail chi (1)
            chi_tail = float(params[idx])
            idx += 1

            # J(lambda/4)
            self._apply_jastrow(lambda_vec=lambda_block, scale=0.25)

            # [ first half bracket ]
            # 1/2 U_pair2^OV (adjacent OV)
            self._apply_pair_doubles(edges=self.bin_adjacent_OV, theta=0.5 * theta_near)
            # 1/2 U_ring^ME_OV
            self._apply_ring_ME(gamma_vec=gamma_ring, lambda_vec=lambda_block)
            # 1/2 U_ch^OV (approx as OV geminals on bins)
            self._apply_geminal_layer(self.bin_adjacent_OV, angle=0.5 * kappa_adj)
            if self.extend_pair_bins and self.bin_next_OV:
                self._apply_geminal_layer(self.bin_next_OV, angle=0.5 * kappa_next)
            # 1/2 U_gem^skipOV (distance 3 matchings)
            self._apply_geminal_layer(self.skip3_even, angle=0.5 * gamma2_even)
            self._apply_geminal_layer(self.skip3_odd, angle=0.5 * gamma2_odd)
            # 1/2 U_gem^skipFarOV (conditional)
            if self.use_far_skip:
                self._apply_geminal_layer(self.skipF_even, angle=0.5 * gammaF_even)
                self._apply_geminal_layer(self.skipF_odd, angle=0.5 * gammaF_odd)
            # 1/2 U_starME^OV
            self._apply_star_ME(alpha_O=alpha_O, alpha_V=alpha_V, lambda_vec=lambda_block)
            # 1/2 U_cross^OV
            self._apply_geminal_layer(self.S_cross, angle=0.5 * delta_cross)
            # 1/2 U_pair2^long
            self._apply_pair_doubles(edges=self.S_pair_long, theta=0.5 * theta_long)

            # J(lambda/2)
            self._apply_jastrow(lambda_vec=lambda_block, scale=0.5)

            # [ second half bracket (reverse order) ]
            # 1/2 U_pair2^long
            self._apply_pair_doubles(edges=self.S_pair_long, theta=0.5 * theta_long)
            # 1/2 U_cross^OV
            self._apply_geminal_layer(self.S_cross, angle=0.5 * delta_cross)
            # 1/2 U_starME^OV
            self._apply_star_ME(alpha_O=alpha_O, alpha_V=alpha_V, lambda_vec=lambda_block)
            # 1/2 U_gem^skipFarOV
            if self.use_far_skip:
                self._apply_geminal_layer(self.skipF_even, angle=0.5 * gammaF_even)
                self._apply_geminal_layer(self.skipF_odd, angle=0.5 * gammaF_odd)
            # 1/2 U_gem^skipOV
            self._apply_geminal_layer(self.skip3_even, angle=0.5 * gamma2_even)
            self._apply_geminal_layer(self.skip3_odd, angle=0.5 * gamma2_odd)
            # 1/2 U_ch^OV
            self._apply_geminal_layer(self.bin_adjacent_OV, angle=0.5 * kappa_adj)
            if self.extend_pair_bins and self.bin_next_OV:
                self._apply_geminal_layer(self.bin_next_OV, angle=0.5 * kappa_next)
            # 1/2 U_ring^ME_OV
            self._apply_ring_ME(gamma_vec=gamma_ring, lambda_vec=lambda_block)
            # 1/2 U_pair2^OV (adjacent OV)
            self._apply_pair_doubles(edges=self.bin_adjacent_OV, theta=0.5 * theta_near)

            # J(lambda/4)
            self._apply_jastrow(lambda_vec=lambda_block, scale=0.25)
            # J_pair tail
            self._apply_tail_Jpair(chi=chi_tail)
