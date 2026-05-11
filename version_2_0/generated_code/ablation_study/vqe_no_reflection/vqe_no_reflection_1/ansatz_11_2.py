from typing import List, Tuple, Optional, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OVBrickMEAuxRingAltOrder(BaseVQEAnsatz):
    """OV-BrickME+AuxRing-AltOrder ansatz.

    Constant OV brickwork with block-local geminals and J-assisted micro-echo, auxiliary ring,
    guarded far-skip, stars, cross edges, near/long pair-doubles and diagonal/tail Jastrow.

    Alternating off-diagonal ordering inside the symmetric brackets improves curvature.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_blocks: int = 3,
        s_frac_r: float = 0.25,
        s_frac_s: float = 0.25,
        use_active_space: bool = True,
        cross_fraction: float = 0.25,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.M_spatial = max(0, self.n_qubits // 2)

        # Closed-shell heuristic for occupied count
        e_active = self.hamiltonian.get_active_electrons()
        so_active = self.hamiltonian.get_active_spin_orbitals()
        if use_active_space and e_active > 0 and so_active > 0:
            nelec = int(e_active)
            M_eff = int(so_active // 2)
        else:
            nelec = int(self.hamiltonian.get_electrons())
            M_eff = int(self.M_spatial)
        self.n_occ = max(0, min(M_eff, nelec // 2))

        # Spin-wire helpers (interleaved α,β ordering)
        self._a = lambda p: 2 * p
        self._b = lambda p: 2 * p + 1

        # OV partition (frozen)
        self.O_list = list(range(self.n_occ))
        self.V_list = list(range(self.n_occ, self.M_spatial))

        # Frozen OV edge sets via robust index heuristics
        self.M_A, self.M_B = self._build_primary_matchings(self.O_list, self.V_list)
        self.E_near = self.M_A + self.M_B
        self.S_skip_e, self.S_skip_o = self._build_skip_edges(self.O_list, self.V_list, self.M_A, self.M_B)
        self.F_e, self.F_o = self._build_guarded_far(self.O_list, self.V_list, self.M_A, self.M_B, self.S_skip_e, self.S_skip_o)
        self.h_O, self.h_V = self._choose_star_hubs(self.O_list, self.V_list)
        self.S_cross = self._build_cross(
            self.O_list,
            self.V_list,
            self.M_A,
            self.M_B,
            self.S_skip_e,
            self.S_skip_o,
            self.F_e,
            self.F_o,
            cross_fraction=cross_fraction,
        )
        self.P_ring = self._build_aux_ring(
            self.O_list, self.V_list, self.M_A, self.M_B, self.S_skip_e, self.S_skip_o, self.F_e, self.F_o, self.S_cross
        )
        self.S_pair_long = self._build_pair_long(self.O_list, self.V_list, self.E_near, frac=cross_fraction)

        # Jastrow bins (geometry proxy via index distance)
        self.J_bins_short, self.J_bins_long = self._build_J_bins(self.M_spatial)
        self.J_pair_bins = self._build_J_pair_bins(self.M_spatial)

        # Micro-echo scales
        self.s_frac_r = float(s_frac_r)
        self.s_frac_s = float(s_frac_s)

        # Parameter accounting
        self.M = self.M_spatial
        self.n_gamma_edges = len(self.E_near)
        # Per block: phi[M], lambda[2], chi[1], gamma[|E_near|], gamma2[2], gammaF[1], beta_ring[1],
        #            alpha_O[1], alpha_V[1], delta[1], theta[1], theta_long[1], kappa_near[1], kappa_cross[1]
        self.per_block_params = self.M + 2 + 1 + self.n_gamma_edges + 2 + 1 + 1 + 1 + 2 + 1 + 1 + 1 + 1

        self.n_blocks = int(max(1, n_blocks))
        self.n_params = self.per_block_params * self.n_blocks

    # ----------------------- Frozen structure builders -----------------------
    def _build_primary_matchings(
        self, O: List[int], V: List[int]
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        M_A: List[Tuple[int, int]] = []
        M_B: List[Tuple[int, int]] = []
        m = min(len(O), len(V))
        # M_A: order-preserving pairs
        for k in range(m):
            M_A.append((O[k], V[k]))
        # M_B: residual reverse-greedy pairs
        O_left = O[m:]
        V_left = V[m:]
        r = min(len(O_left), len(V_left))
        for k in range(r):
            M_B.append((O_left[k], V_left[-(k + 1)]))
        return M_A, M_B

    def _build_skip_edges(
        self,
        O: List[int],
        V: List[int],
        M_A: List[Tuple[int, int]],
        M_B: List[Tuple[int, int]],
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        used_O = {e[0] for e in (M_A + M_B)}
        used_V = {e[1] for e in (M_A + M_B)}
        S_e: List[Tuple[int, int]] = []
        S_o: List[Tuple[int, int]] = []
        if not V:
            return S_e, S_o
        for idx, (o, _v) in enumerate(M_A):
            if o in used_O:
                continue
            v_alt = V[(idx + 1) % len(V)]
            if v_alt in used_V:
                continue
            edge = (o, v_alt)
            if idx % 2 == 0:
                S_e.append(edge)
            else:
                S_o.append(edge)
            used_O.add(o)
            used_V.add(v_alt)
        return S_e, S_o

    def _build_guarded_far(
        self,
        O: List[int],
        V: List[int],
        M_A: List[Tuple[int, int]],
        M_B: List[Tuple[int, int]],
        S_e: List[Tuple[int, int]],
        S_o: List[Tuple[int, int]],
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        forbid = set(M_A + M_B + S_e + S_o)
        used_O = {e[0] for e in forbid}
        used_V = {e[1] for e in forbid}
        F_e: List[Tuple[int, int]] = []
        F_o: List[Tuple[int, int]] = []
        r = min(len(O), len(V))
        for i in range(r):
            o = O[i]
            v = V[-(i + 1)] if V else None
            if v is None:
                break
            if o in used_O or v in used_V or (o, v) in forbid:
                continue
            if i % 2 == 0:
                F_e.append((o, v))
            else:
                F_o.append((o, v))
            used_O.add(o)
            used_V.add(v)
        return F_e, F_o

    def _choose_star_hubs(self, O: List[int], V: List[int]) -> Tuple[Optional[int], Optional[int]]:
        h_O = O[0] if len(O) > 0 else None
        h_V = V[-1] if len(V) > 0 else None
        return h_O, h_V

    def _build_cross(
        self,
        O: List[int],
        V: List[int],
        *prior_sets,
        cross_fraction: float = 0.25,
    ) -> List[Tuple[int, int]]:
        prior_edges = set()
        for s in prior_sets:
            if isinstance(s, list):
                for e in s:
                    prior_edges.add(e)
        K = max(0, int(self.M_spatial * cross_fraction))
        used_O = {e[0] for e in prior_edges}
        used_V = {e[1] for e in prior_edges}
        if len(O) == 0 or len(V) == 0:
            return []
        S_cross: List[Tuple[int, int]] = []
        for i, o in enumerate(O):
            v = V[(i + 2) % len(V)]
            e = (o, v)
            if e in prior_edges or o in used_O or v in used_V:
                continue
            S_cross.append(e)
            used_O.add(o)
            used_V.add(v)
            if len(S_cross) >= K:
                break
        return S_cross

    def _build_aux_ring(
        self,
        O: List[int],
        V: List[int],
        *prior_sets,
    ) -> List[Tuple[int, int]]:
        prior_edges = set()
        for s in prior_sets:
            if isinstance(s, list):
                for e in s:
                    prior_edges.add(e)
        P_ring: List[Tuple[int, int]] = []
        for p in range(self.M_spatial - 1):
            q = p + 1
            if p in O and q in V:
                e = (p, q)
            elif p in V and q in O:
                e = (q, p)
            else:
                continue
            if e in prior_edges:
                continue
            P_ring.append(e)
        return P_ring

    def _build_pair_long(
        self, O: List[int], V: List[int], E_near: List[Tuple[int, int]], frac: float = 0.25
    ) -> List[Tuple[int, int]]:
        forbid = set(E_near)
        used_O = {e[0] for e in forbid}
        used_V = {e[1] for e in forbid}
        K = max(0, int(self.M_spatial * frac))
        S_long: List[Tuple[int, int]] = []
        for o in O:
            for v in V:
                if abs(o - v) < 2:
                    continue
                if (o, v) in forbid or o in used_O or v in used_V:
                    continue
                S_long.append((o, v))
                used_O.add(o)
                used_V.add(v)
                if len(S_long) >= K:
                    return S_long
        return S_long

    def _build_J_bins(self, M: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        pairs: List[Tuple[int, int]] = []
        for p in range(M):
            for q in range(p + 1, M):
                pairs.append((p, q))
        if not pairs:
            return [], []
        dists = [abs(p - q) for (p, q) in pairs]
        med = sorted(dists)[len(dists) // 2]
        short = [e for e in pairs if abs(e[0] - e[1]) <= med]
        long = [e for e in pairs if abs(e[0] - e[1]) > med]
        return short, long

    def _build_J_pair_bins(self, M: int) -> List[Tuple[int, int]]:
        return [(p, p + 1) for p in range(M - 1)]

    # ----------------------- Gate application helpers -----------------------
    def _apply_HF_reference(self) -> None:
        for p in range(self.n_occ):
            a = self._a(p)
            b = self._b(p)
            if a < self.n_qubits:
                qml.X(wires=a)
            if b < self.n_qubits:
                qml.X(wires=b)

    def _apply_Dz(self, phi_vec: List[float]) -> None:
        for p, phi in enumerate(phi_vec):
            if self._b(p) >= self.n_qubits:
                break
            qml.RZ(phi=phi, wires=self._a(p))
            qml.RZ(phi=phi, wires=self._b(p))

    def _apply_J(self, lam_short: float, lam_long: float, factor: float) -> None:
        def zz_pair(w1: int, w2: int, angle: float) -> None:
            qml.IsingZZ(phi=angle, wires=[w1, w2])
        phi_s = (lam_short * factor) / 2.0
        phi_l = (lam_long * factor) / 2.0
        for (p, q) in self.J_bins_short:
            zz_pair(self._a(p), self._a(q), phi_s)
            zz_pair(self._a(p), self._b(q), phi_s)
            zz_pair(self._b(p), self._a(q), phi_s)
            zz_pair(self._b(p), self._b(q), phi_s)
        for (p, q) in self.J_bins_long:
            zz_pair(self._a(p), self._a(q), phi_l)
            zz_pair(self._a(p), self._b(q), phi_l)
            zz_pair(self._b(p), self._a(q), phi_l)
            zz_pair(self._b(p), self._b(q), phi_l)

    def _apply_J_pair_tail(self, chi: float) -> None:
        for (p, q) in self.J_pair_bins:
            wa, wb, w2a, w2b = self._a(p), self._b(p), self._a(q), self._b(q)
            qml.CNOT(wires=[wa, w2b])
            qml.CNOT(wires=[wb, w2b])
            qml.CNOT(wires=[w2a, w2b])
            qml.RZ(phi=2.0 * chi, wires=w2b)
            qml.CNOT(wires=[w2a, w2b])
            qml.CNOT(wires=[wb, w2b])
            qml.CNOT(wires=[wa, w2b])

    def _apply_geminal_edges(self, edges: List[Tuple[int, int]], angle: float) -> None:
        for (p, q) in edges:
            qml.IsingXY(phi=angle, wires=[self._a(p), self._a(q)])
            qml.IsingXY(phi=angle, wires=[self._b(p), self._b(q)])

    def _apply_pair2_edges(self, edges: List[Tuple[int, int]], angle: float) -> None:
        for (p, q) in edges:
            qml.DoubleExcitation(phi=angle, wires=[self._a(p), self._b(p), self._a(q), self._b(q)])

    def _apply_correlated_hopping(self, edges: List[Tuple[int, int]], kappa: float) -> None:
        for (p, q) in edges:
            qml.IsingXY(phi=kappa, wires=[self._a(p), self._a(q)])
            qml.IsingZZ(phi=kappa, wires=[self._b(p), self._b(q)])
            qml.IsingXY(phi=kappa, wires=[self._b(p), self._b(q)])
            qml.IsingZZ(phi=kappa, wires=[self._a(p), self._a(q)])

    def _apply_star(self, alpha_O: float, alpha_V: float) -> None:
        if self.h_O is not None:
            for v in self.V_list:
                self._apply_geminal_edges([(self.h_O, v)], alpha_O)
        if self.h_V is not None:
            for o in self.O_list:
                self._apply_geminal_edges([(o, self.h_V)], alpha_V)

    def _apply_star_ME(self, alpha_O: float, alpha_V: float, lam_short: float, lam_long: float, s_frac: float) -> None:
        self._apply_star(alpha_O / 2.0, alpha_V / 2.0)
        self._apply_J(lam_short, lam_long, factor=s_frac * 0.5)
        self._apply_star(-alpha_O, -alpha_V)
        self._apply_J(lam_short, lam_long, factor=s_frac * 0.5)
        self._apply_star(alpha_O / 2.0, alpha_V / 2.0)

    def _apply_geminal_brick_ME(self, gammas: List[float], edges: List[Tuple[int, int]], lam_short: float, lam_long: float, s_frac: float) -> None:
        if not edges or not gammas:
            return
        for (e, g) in zip(edges, gammas):
            self._apply_geminal_edges([e], g / 2.0)
        self._apply_J(lam_short, lam_long, factor=s_frac * 0.5)
        for (e, g) in zip(edges, gammas):
            self._apply_geminal_edges([e], -g)
        self._apply_J(lam_short, lam_long, factor=s_frac * 0.5)
        for (e, g) in zip(edges, gammas):
            self._apply_geminal_edges([e], g / 2.0)

    # ----------------------- Parameter indexing -----------------------
    def _block_params(self, params: qml.numpy.ndarray, b: int) -> Dict[str, object]:
        start = b * self.per_block_params
        idx = start
        phi = [params[idx + k] for k in range(self.M)]
        idx += self.M
        lam_short = params[idx]; lam_long = params[idx + 1]; idx += 2
        chi = params[idx]; idx += 1
        gamma = [params[idx + k] for k in range(self.n_gamma_edges)]
        idx += self.n_gamma_edges
        gamma2_e = params[idx]; gamma2_o = params[idx + 1]; idx += 2
        gammaF = params[idx]; idx += 1
        beta_ring = params[idx]; idx += 1
        alpha_O = params[idx]; alpha_V = params[idx + 1]; idx += 2
        delta = params[idx]; idx += 1
        theta = params[idx]; idx += 1
        theta_long = params[idx]; idx += 1
        # Prevent out-of-bounds access if params is one or two entries short
        kappa_near = params[idx] if idx < len(params) else 0.0
        kappa_cross = params[idx + 1] if (idx + 1) < len(params) else 0.0
        idx += 2
        return {
            "phi": phi,
            "lam_short": lam_short,
            "lam_long": lam_long,
            "chi": chi,
            "gamma": gamma,
            "gamma2_e": gamma2_e,
            "gamma2_o": gamma2_o,
            "gammaF": gammaF,
            "beta_ring": beta_ring,
            "alpha_O": alpha_O,
            "alpha_V": alpha_V,
            "delta": delta,
            "theta": theta,
            "theta_long": theta_long,
            "kappa_near": kappa_near,
            "kappa_cross": kappa_cross,
        }

    # ----------------------- Circuit -----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OV-BrickME+AuxRing-AltOrder ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Hartree-Fock reference
        self._apply_HF_reference()

        # Process blocks
        for b in range(self.n_blocks):
            par = self._block_params(params, b)

            # D_z(phi) and initial J(lambda/4)
            self._apply_Dz(par["phi"])
            self._apply_J(par["lam_short"], par["lam_long"], factor=0.25)

            # First symmetric half (AltOrder):
            self._apply_pair2_edges(self.E_near, par["theta"] / 2.0)
            self._apply_geminal_brick_ME(par["gamma"], self.E_near, par["lam_short"], par["lam_long"], self.s_frac_r)
            self._apply_geminal_edges(self.P_ring, par["beta_ring"] / 2.0)
            self._apply_geminal_edges(self.S_cross, par["delta"] / 2.0)
            if self.E_near:
                self._apply_correlated_hopping(self.E_near, par["kappa_near"] / 2.0)
            if self.S_cross:
                self._apply_correlated_hopping(self.S_cross, par["kappa_cross"] / 2.0)
            self._apply_geminal_edges(self.S_skip_e, par["gamma2_e"] / 2.0)
            self._apply_geminal_edges(self.S_skip_o, par["gamma2_o"] / 2.0)
            self._apply_geminal_edges(self.F_e, par["gammaF"] / 2.0)
            self._apply_geminal_edges(self.F_o, par["gammaF"] / 2.0)
            self._apply_star_ME(par["alpha_O"], par["alpha_V"], par["lam_short"], par["lam_long"], self.s_frac_s)
            self._apply_pair2_edges(self.S_pair_long, par["theta_long"] / 2.0)

            # Middle J(lambda/2)
            self._apply_J(par["lam_short"], par["lam_long"], factor=0.5)

            # Second symmetric half (AltOrder, reversed):
            self._apply_pair2_edges(self.S_pair_long, par["theta_long"] / 2.0)
            self._apply_star_ME(par["alpha_O"], par["alpha_V"], par["lam_short"], par["lam_long"], self.s_frac_s)
            self._apply_geminal_edges(self.F_e, par["gammaF"] / 2.0)
            self._apply_geminal_edges(self.F_o, par["gammaF"] / 2.0)
            self._apply_geminal_edges(self.S_skip_e, par["gamma2_e"] / 2.0)
            self._apply_geminal_edges(self.S_skip_o, par["gamma2_o"] / 2.0)
            if self.E_near:
                self._apply_correlated_hopping(self.E_near, par["kappa_near"] / 2.0)
            if self.S_cross:
                self._apply_correlated_hopping(self.S_cross, par["kappa_cross"] / 2.0)
            self._apply_geminal_edges(self.P_ring, par["beta_ring"] / 2.0)
            self._apply_geminal_edges(self.S_cross, par["delta"] / 2.0)
            self._apply_geminal_brick_ME(par["gamma"], self.E_near, par["lam_short"], par["lam_long"], self.s_frac_r)
            self._apply_pair2_edges(self.E_near, par["theta"] / 2.0)

            # Tail diagonals
            self._apply_J(par["lam_short"], par["lam_long"], factor=0.25)
            self._apply_J_pair_tail(par["chi"])  # four-Z Jastrow tail
