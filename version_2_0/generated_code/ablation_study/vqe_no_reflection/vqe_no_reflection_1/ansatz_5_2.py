from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class GRingS2StarXSJtail(BaseVQEAnsatz):
    """GRing-S2StarX-SJtail ansatz.

    Echoed layout with split two-body Jastrow, per-edge ring XY geminals, skip-2 geminals,
    correlated hopping, seniority-zero pair doubles, and a tail four-Z pair Jastrow. The StarX stage
    alternates hub pairs across blocks and optionally uses distance-binned hub angles (near/far).

    Defaults are chosen for robust accuracy while remaining device-agnostic and O(M) per block.

    Args:
        device: target device
        hamiltonian: molecular Hamiltonian (use only allowed get_* methods)
        depth: number of blocks (L). Default 2.
        include_dist_3: include distance-3 bin for J and correlated hopping if valid. Default False.
        enable_skip2: force enable/disable skip-2 geminals. If None, enabled when M >= 6. Default None.
        use_pair_d2: include distance-2 in pair-doubles and four-Z pair Jastrow. Default False.
        star_binned: use near/far bins for star angles. If None, auto-enable when M >= 8. Default None.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth: int = 2,
        include_dist_3: bool = False,
        enable_skip2: Optional[bool] = None,
        use_pair_d2: bool = False,
        star_binned: Optional[bool] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Qubits and spatial orbitals
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = max(self.n_qubits // 2, 0)

        # Depth
        self.depth: int = max(int(depth), 1)

        # Distance bins for J and correlated hopping
        base_D: List[int] = [1, 2]
        if include_dist_3:
            base_D.append(3)
        self.D: List[int] = sorted(list({d for d in base_D if 1 <= d <= max(self.M // 2, 0)}))

        # Pair distances for pair doubles and four-Z Jastrow tail
        base_D_pair: List[int] = [1]
        if use_pair_d2:
            base_D_pair.append(2)
        self.D_pair: List[int] = sorted(list({d for d in base_D_pair if 1 <= d <= max(self.M // 2, 0)}))
        self.D_pp: List[int] = list(self.D_pair)

        # Skip-2 activation
        if enable_skip2 is None:
            self.enable_skip2: bool = self.M >= 6
        else:
            self.enable_skip2 = bool(enable_skip2)

        # StarX near/far bin activation (heuristic trigger)
        if star_binned is None:
            self.star_binned: bool = self.M >= 8
        else:
            self.star_binned = bool(star_binned)

        # Precompute ring topology
        self.ring_edges: List[Tuple[int, int]] = self._build_ring_edges()
        # Pairs by distance for all needed distances
        all_dists = set(self.D + self.D_pair + self.D_pp)
        self.pairs_by_distance: Dict[int, List[Tuple[int, int]]] = {
            d: self._pairs_at_distance(d) for d in all_dists
        }
        # Skip-2 edges partitioned by parity of source index
        self.skip2_edges_even: List[Tuple[int, int]] = []
        self.skip2_edges_odd: List[Tuple[int, int]] = []
        if self.M >= 3 and self.enable_skip2:
            for p in range(self.M):
                q = (p + 2) % self.M
                if p % 2 == 0:
                    self.skip2_edges_even.append((p, q))
                else:
                    self.skip2_edges_odd.append((p, q))

        # StarX hub pairs per block (alternate across blocks)
        self.hub_pairs: List[Tuple[int, int]] = self._choose_hub_pairs_per_block(self.depth)

        # Parameter counts per block
        n_phi = self.M  # D_z on each spatial orbital
        n_lambda = len(self.D)  # J bins
        n_gamma_ring = len(self.ring_edges)  # per-edge ring gamma (≈M)
        n_gamma2 = 2 if self.enable_skip2 and self.M >= 3 else 0  # even/odd shared angles
        n_theta = len(self.D_pair)  # pair-doubles bins
        n_kappa = len(self.D)  # correlated hopping bins
        n_chi = len(self.D_pp)  # tail four-Z bins
        n_alpha = 4 if self.star_binned else 2  # per block: 2 hubs, each 1 or 2 bins

        self._block_param_shapes = {
            "phi": n_phi,
            "lambda": n_lambda,
            "gamma_ring": n_gamma_ring,
            "gamma2": n_gamma2,
            "alpha": n_alpha,
            "theta": n_theta,
            "kappa": n_kappa,
            "chi": n_chi,
        }

        block_param_total = sum(self._block_param_shapes.values())
        self.n_params: int = self.depth * block_param_total

    # ------------------------- Wire helpers ------------------------- #

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _ring_dist(self, p: int, q: int) -> int:
        if self.M <= 0:
            return 0
        d = abs(p - q)
        return min(d, self.M - d)

    # ------------------------- Topology builders ------------------------- #

    def _build_ring_edges(self) -> List[Tuple[int, int]]:
        if self.M < 2:
            return []
        edges: List[Tuple[int, int]] = []
        for p in range(self.M):
            q = (p + 1) % self.M
            a, b = (p, q) if p < q else (q, p)
            edges.append((a, b))
        # deduplicate
        uniq = sorted(list(set(edges)))
        return uniq

    def _pairs_at_distance(self, d: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.M < 2 or d <= 0:
            return pairs
        for p in range(self.M):
            q = (p + d) % self.M
            a, b = (p, q) if p < q else (q, p)
            if a != b:
                pairs.append((a, b))
        pairs = sorted(list(set(pairs)))
        return pairs

    def _choose_hub_pairs_per_block(self, L: int) -> List[Tuple[int, int]]:
        # Heuristic: pick separated hubs to maximize coverage.
        if self.M == 0:
            base_pairs = [(0, 0)]
        elif self.M == 1:
            base_pairs = [(0, 0)]
        elif self.M == 2:
            base_pairs = [(0, 1)]
        else:
            h1 = 0
            h2 = (self.M // 2) % self.M
            if h2 == h1:
                h2 = (h1 + 1) % self.M
            h3 = (self.M // 4) % self.M
            h4 = (3 * self.M // 4) % self.M
            # Ensure uniqueness and separation
            cand = [h1, h2, h3, h4]
            uniq: List[int] = []
            for v in cand:
                if v not in uniq:
                    uniq.append(v)
            if len(uniq) >= 4:
                base_pairs = [(uniq[0], uniq[1]), (uniq[2], uniq[3])]
            elif len(uniq) == 3:
                base_pairs = [(uniq[0], uniq[1]), (uniq[0], uniq[2])]
            else:
                base_pairs = [(h1, h2)]
        # Assign per block: L=1 -> first; L=2 -> first, second; L>=3 -> cycle [first, second, first, ...]
        if len(base_pairs) == 1:
            pairs = [base_pairs[0] for _ in range(L)]
        else:
            seq: List[Tuple[int, int]] = []
            for i in range(L):
                seq.append(base_pairs[i % len(base_pairs)])
            pairs = seq
        return pairs

    # ------------------------- Parameter slicing ------------------------- #

    def _unpack_block(self, params: qml.numpy.ndarray, start: int) -> Tuple[Dict[str, qml.numpy.ndarray], int]:
        idx = start
        out: Dict[str, qml.numpy.ndarray] = {}
        for key in [
            "phi",
            "lambda",
            "gamma_ring",
            "gamma2",
            "alpha",
            "theta",
            "kappa",
            "chi",
        ]:
            n = self._block_param_shapes[key]
            if n == 0:
                out[key] = qml.numpy.array([])
                continue
            out[key] = params[idx : idx + n]
            idx += n
        return out, idx

    # ------------------------- Layer primitives ------------------------- #

    def _apply_Dz(self, phi: qml.numpy.ndarray) -> None:
        for p in range(self.M):
            a, b = self._alpha(p), self._beta(p)
            qml.RZ(phi=phi[p], wires=a)
            qml.RZ(phi=phi[p], wires=b)

    def _apply_J(self, lambdas: qml.numpy.ndarray, scale: float) -> None:
        for i, d in enumerate(self.D):
            if i >= len(lambdas):
                break
            lam_eff = lambdas[i] * scale
            phi = lam_eff / 2.0  # IsingZZ(phi) = exp(-i phi/2 ZZ)
            for (p, q) in self.pairs_by_distance.get(d, []):
                for sp in (0, 1):
                    for sq in (0, 1):
                        w1 = 2 * p + sp
                        w2 = 2 * q + sq
                        qml.IsingZZ(phi=phi, wires=(w1, w2))

    def _apply_ring_xy(self, gamma_ring: qml.numpy.ndarray, scale: float) -> None:
        if not self.ring_edges:
            return
        # Build ordered edges around the ring for parameter mapping
        ordered_edges: List[Tuple[int, int]] = []
        seen = set()
        for p in range(self.M):
            q = (p + 1) % self.M
            a, b = (p, q) if p < q else (q, p)
            if (a, b) not in seen:
                seen.add((a, b))
                ordered_edges.append((a, b))
        # Two-color schedule (even/odd starts)
        for parity in (0, 1):
            for k, (a, b) in enumerate(ordered_edges):
                # choose edges whose smaller index has parity
                if min(a, b) % 2 != parity:
                    continue
                if k >= len(gamma_ring):
                    continue
                ang = gamma_ring[k] * scale
                phi_xy = -2.0 * ang
                qml.IsingXY(phi=phi_xy, wires=(self._alpha(a), self._alpha(b)))
                qml.IsingXY(phi=phi_xy, wires=(self._beta(a), self._beta(b)))

    def _apply_skip2_xy(self, gamma2: qml.numpy.ndarray, scale: float) -> None:
        if not (self.enable_skip2 and self.M >= 3 and len(gamma2) >= 2):
            return
        ang_e = gamma2[0] * scale
        ang_o = gamma2[1] * scale
        for (p, q) in self.skip2_edges_even:
            phi_xy = -2.0 * ang_e
            qml.IsingXY(phi=phi_xy, wires=(self._alpha(p), self._alpha(q)))
            qml.IsingXY(phi=phi_xy, wires=(self._beta(p), self._beta(q)))
        for (p, q) in self.skip2_edges_odd:
            phi_xy = -2.0 * ang_o
            qml.IsingXY(phi=phi_xy, wires=(self._alpha(p), self._alpha(q)))
            qml.IsingXY(phi=phi_xy, wires=(self._beta(p), self._beta(q)))

    def _apply_starX(self, alpha_vec: qml.numpy.ndarray, hubs: Tuple[int, int], scale: float) -> None:
        if self.M <= 1:
            return
        h1, h2 = hubs
        if self.star_binned:
            # alpha order: [h1_near, h1_far, h2_near, h2_far]
            a1n = alpha_vec[0] * scale if len(alpha_vec) > 0 else 0.0
            a1f = alpha_vec[1] * scale if len(alpha_vec) > 1 else 0.0
            a2n = alpha_vec[2] * scale if len(alpha_vec) > 2 else 0.0
            a2f = alpha_vec[3] * scale if len(alpha_vec) > 3 else 0.0
        else:
            # alpha order: [h1, h2]
            a1n = a1f = alpha_vec[0] * scale if len(alpha_vec) > 0 else 0.0
            a2n = a2f = alpha_vec[1] * scale if len(alpha_vec) > 1 else 0.0

        targets = [p for p in range(self.M) if p not in (h1, h2)]
        if not targets:
            return
        # Interleaved scheduling: per step apply one edge from each hub
        for idx, t in enumerate(targets):
            # hub1 -> t
            d1 = self._ring_dist(h1, t)
            ang1 = a1n if d1 <= 2 else a1f
            phi_xy_1 = -2.0 * ang1
            qml.IsingXY(phi=phi_xy_1, wires=(self._alpha(h1), self._alpha(t)))
            qml.IsingXY(phi=phi_xy_1, wires=(self._beta(h1), self._beta(t)))
            # hub2 -> mapped target (phase-shifted index) to spread load
            t2 = targets[(idx + len(targets) // 2) % len(targets)] if targets else h2
            d2 = self._ring_dist(h2, t2)
            ang2 = a2n if d2 <= 2 else a2f
            phi_xy_2 = -2.0 * ang2
            qml.IsingXY(phi=phi_xy_2, wires=(self._alpha(h2), self._alpha(t2)))
            qml.IsingXY(phi=phi_xy_2, wires=(self._beta(h2), self._beta(t2)))

    def _apply_pair2(self, theta: qml.numpy.ndarray, scale: float) -> None:
        for i, d in enumerate(self.D_pair):
            if i >= len(theta):
                break
            th = theta[i] * scale
            for (p, q) in self.pairs_by_distance.get(d, []):
                wires = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
                qml.DoubleExcitation(phi=th, wires=wires)

    def _apply_correlated_hopping(self, kappa: qml.numpy.ndarray, scale: float) -> None:
        for i, d in enumerate(self.D):
            if i >= len(kappa):
                break
            coeff = -1j * (kappa[i] * scale) / 2.0
            for (p, q) in self.pairs_by_distance.get(d, []):
                op_xx_a = (
                    qml.PauliX(self._alpha(p))
                    @ qml.PauliX(self._alpha(q))
                    @ qml.PauliZ(self._beta(p))
                    @ qml.PauliZ(self._beta(q))
                )
                op_yy_a = (
                    qml.PauliY(self._alpha(p))
                    @ qml.PauliY(self._alpha(q))
                    @ qml.PauliZ(self._beta(p))
                    @ qml.PauliZ(self._beta(q))
                )
                op_xx_b = (
                    qml.PauliZ(self._alpha(p))
                    @ qml.PauliZ(self._alpha(q))
                    @ qml.PauliX(self._beta(p))
                    @ qml.PauliX(self._beta(q))
                )
                op_yy_b = (
                    qml.PauliZ(self._alpha(p))
                    @ qml.PauliZ(self._alpha(q))
                    @ qml.PauliY(self._beta(p))
                    @ qml.PauliY(self._beta(q))
                )
                qml.exp(op=op_xx_a, coeff=coeff)
                qml.exp(op=op_yy_a, coeff=coeff)
                qml.exp(op=op_xx_b, coeff=coeff)
                qml.exp(op=op_yy_b, coeff=coeff)

    def _apply_fourZ_pair(self, chi: qml.numpy.ndarray) -> None:
        for i, d in enumerate(self.D_pp):
            if i >= len(chi):
                break
            c = -1j * chi[i]
            for (p, q) in self.pairs_by_distance.get(d, []):
                op = (
                    qml.PauliZ(self._alpha(p))
                    @ qml.PauliZ(self._beta(p))
                    @ qml.PauliZ(self._alpha(q))
                    @ qml.PauliZ(self._beta(q))
                )
                qml.exp(op=op, coeff=c)

    # ------------------------- Circuit ------------------------- #

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the GRing-S2StarX-SJtail ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with shape (n_params,).
        """
        # Prepare Hartree-Fock reference (fill first n_active_electrons spin-orbitals)
        try:
            n_e = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_e = 0
        for w in range(min(self.n_qubits, max(n_e, 0))):
            qml.PauliX(wires=w)

        idx = 0
        for block_id in range(self.depth):
            blk, idx = self._unpack_block(params, idx)

            # D_z(phi)
            if self._block_param_shapes["phi"] > 0:
                self._apply_Dz(blk["phi"])

            # J(lambda/4)
            if self._block_param_shapes["lambda"] > 0:
                self._apply_J(blk["lambda"], scale=0.25)

            # 1/2 layers
            if self._block_param_shapes["theta"] > 0:
                self._apply_pair2(blk["theta"], scale=0.5)
            if self._block_param_shapes["gamma_ring"] > 0:
                self._apply_ring_xy(blk["gamma_ring"], scale=0.5)
            if self._block_param_shapes["kappa"] > 0:
                self._apply_correlated_hopping(blk["kappa"], scale=0.5)
            if self._block_param_shapes["gamma2"] > 0:
                self._apply_skip2_xy(blk["gamma2"], scale=0.5)
            if self._block_param_shapes["alpha"] > 0:
                self._apply_starX(blk["alpha"], hubs=self.hub_pairs[block_id], scale=0.5)

            # J(lambda/2)
            if self._block_param_shapes["lambda"] > 0:
                self._apply_J(blk["lambda"], scale=0.5)

            # 1/2 layers (reverse order)
            if self._block_param_shapes["alpha"] > 0:
                self._apply_starX(blk["alpha"], hubs=self.hub_pairs[block_id], scale=0.5)
            if self._block_param_shapes["gamma2"] > 0:
                self._apply_skip2_xy(blk["gamma2"], scale=0.5)
            if self._block_param_shapes["kappa"] > 0:
                self._apply_correlated_hopping(blk["kappa"], scale=0.5)
            if self._block_param_shapes["gamma_ring"] > 0:
                self._apply_ring_xy(blk["gamma_ring"], scale=0.5)
            if self._block_param_shapes["theta"] > 0:
                self._apply_pair2(blk["theta"], scale=0.5)

            # J(lambda/4)
            if self._block_param_shapes["lambda"] > 0:
                self._apply_J(blk["lambda"], scale=0.25)

            # Tail four-Z J_pair(chi)
            if self._block_param_shapes["chi"] > 0:
                self._apply_fourZ_pair(blk["chi"])