from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class GRingS2StarSJtail(BaseVQEAnsatz):
    """GRing-S2Star-SJtail ansatz.

    A block-echo ansatz combining spin-summed diagonal Jastrow terms, per-edge ring XY (geminal)
    couplings, skip-2 couplings, a two-hub star, pair-doubles (seniority-zero) excitations,
    correlated hopping, and a tail four-Z pair Jastrow. The construction is O(M) in gate count per
    block and conserves N and S_z.

    Default design choices favor robust accuracy and device-agnostic behavior:
    - Orbital order: use given ordering; spatial orbitals are inferred as consecutive spin pair (2p,2p+1).
    - Distance bins: D = {1, 2} for J and correlated hopping; D_pair = {1}; D_pp = {1}.
    - Skip-2 activation: enabled automatically for M >= 6 (can be overridden).
    - Depth: L = 2 blocks by default.
    - HF state preparation is performed before applying the ansatz.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (methods limited by spec)
        depth (int, optional): number of echo blocks L. Defaults to 2.
        include_dist_3 (bool, optional): include distance 3 in J and correlated hopping (only if valid for M).
            Defaults to False.
        enable_skip2 (Optional[bool], optional): explicitly enable/disable skip-2 geminal stage.
            If None, enabled when M >= 6. Defaults to None.
        use_pair_d2 (bool, optional): include distance 2 in pair-doubles and four-Z pair Jastrow.
            Defaults to False.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth: int = 2,
        include_dist_3: bool = False,
        enable_skip2: Optional[bool] = None,
        use_pair_d2: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Qubit and orbital bookkeeping
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = max(self.n_qubits // 2, 0)  # number of spatial orbitals

        # Depth (number of blocks)
        self.depth: int = max(int(depth), 1)

        # Distance sets (ring distances) for diagonal J and correlated hopping
        base_D: List[int] = [1, 2]
        if include_dist_3:
            base_D.append(3)
        # cap distances to valid unique ring distances <= floor(M/2)
        self.D: List[int] = sorted(list({d for d in base_D if 1 <= d <= max(self.M // 2, 0)}))

        # Pair distances for pair-doubles and 4-Z pair Jastrow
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

        # Hubs for star coupling: choose two far apart indices
        if self.M <= 1:
            self.hub1, self.hub2 = 0, 0
        else:
            h1 = 0
            h2 = (self.M // 2) % self.M
            if h2 == h1:
                h2 = (h1 + 1) % self.M
            self.hub1, self.hub2 = h1, h2

        # Precompute topologies
        self.ring_edges: List[Tuple[int, int]] = self._build_ring_edges()
        self.pairs_by_distance: Dict[int, List[Tuple[int, int]]] = {
            d: self._pairs_at_distance(d) for d in set(self.D + self.D_pair + self.D_pp)
        }
        self.skip2_edges_even: List[Tuple[int, int]] = []
        self.skip2_edges_odd: List[Tuple[int, int]] = []
        if self.M >= 3 and self.enable_skip2:
            for p in range(self.M):
                q = (p + 2) % self.M
                if p % 2 == 0:
                    self.skip2_edges_even.append((p, q))
                else:
                    self.skip2_edges_odd.append((p, q))

        # Parameter counting per block
        n_phi = self.M  # on-site Z phases per spatial orbital
        n_lambda = len(self.D)  # Jastrow ZZ distance-binned
        n_gamma_ring = len(self.ring_edges)  # per-edge ring XY (ideally M for M>=2)
        n_gamma2 = 2 if self.enable_skip2 and self.M >= 3 else 0  # two shared angles e/o
        n_alpha = 2  # two hubs
        n_theta = len(self.D_pair)  # pair-doubles bins
        n_kappa = len(self.D)  # correlated hopping bins
        n_chi = len(self.D_pp)  # tail four-Z bins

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

    # ------------------------- Helpers: topology and indexing ------------------------- #

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _build_ring_edges(self) -> List[Tuple[int, int]]:
        # Per-edge ring edges (p, p+1) unique with p in [0..M-1]
        if self.M < 2:
            return []
        edges: List[Tuple[int, int]] = []
        for p in range(self.M):
            q = (p + 1) % self.M
            if p < q:
                edges.append((p, q))
            else:
                # For wrap-around (M-1, 0), ensure uniqueness
                edges.append((q, p))
        # Deduplicate potential duplicates from wrap handling
        unique = []
        seen = set()
        for a, b in edges:
            key = (min(a, b), max(a, b))
            if key not in seen:
                seen.add(key)
                unique.append(key)
        return unique

    def _pairs_at_distance(self, d: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.M < 2 or d <= 0:
            return pairs
        for p in range(self.M):
            q = (p + d) % self.M
            a, b = min(p, q), max(p, q)
            if a != b:
                pairs.append((a, b))
        # Deduplicate
        pairs = sorted(list(set(pairs)))
        return pairs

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

    # ------------------------- Gate primitives ------------------------- #

    def _apply_Dz(self, phi: qml.numpy.ndarray) -> None:
        # D_z: per spatial orbital p, RZ on both spin wires
        for p in range(self.M):
            a, b = self._alpha(p), self._beta(p)
            qml.RZ(phi=phi[p], wires=a)
            qml.RZ(phi=phi[p], wires=b)

    def _apply_J(self, lambdas: qml.numpy.ndarray, scale: float) -> None:
        # J: for each distance d and each pair (p,q) at that distance, apply four ZZ terms
        # exp(-i (lambda_d*scale) (Zpa+Zpb)(Zqa+Zqb) / 4) -> per ZZ term coeff = (lambda_d*scale)/4
        # qml.IsingZZ(phi) implements exp(-i phi/2 ZZ), so phi = 2 * coeff = (lambda_d*scale)/2
        for i, d in enumerate(self.D):
            if i >= len(lambdas):
                break
            lam_eff = lambdas[i] * scale
            phi = lam_eff / 2.0
            for (p, q) in self.pairs_by_distance.get(d, []):
                for sp in (0, 1):
                    for sq in (0, 1):
                        w1 = 2 * p + sp
                        w2 = 2 * q + sq
                        qml.IsingZZ(phi=phi, wires=(w1, w2))

    def _apply_ring_xy(self, gamma_ring: qml.numpy.ndarray, scale: float) -> None:
        # Two-pass schedule: even- and odd-starting edges for shallow depth
        # U_gem^ring with per-edge gamma; each edge applies on alpha-alpha and beta-beta
        if not self.ring_edges:
            return
        # Build per-edge lookup from canonical (a,b) -> angle
        # Map edges ordered by starting index along ring (use p then p+1)
        edge_angles: Dict[Tuple[int, int], qml.numpy.ndarray] = {}
        # Assign gamma in ring order (p, p+1) for p=0..M-1 (unique)
        ordered_edges: List[Tuple[int, int]] = []
        seen = set()
        for p in range(self.M):
            q = (p + 1) % self.M
            a, b = min(p, q), max(p, q)
            if (a, b) not in seen:
                seen.add((a, b))
                ordered_edges.append((a, b))
        for k, e in enumerate(ordered_edges):
            if k < len(gamma_ring):
                edge_angles[e] = gamma_ring[k] * scale
        # Apply even then odd
        for parity in (0, 1):
            for p in range(self.M):
                if p % 2 != parity:
                    continue
                q = (p + 1) % self.M
                a, b = min(p, q), max(p, q)
                if (a, b) not in edge_angles:
                    continue
                ang = edge_angles[(a, b)]
                # IsingXY: exp(i phi/4 (XX+YY)); need exp(-i ang/2 (XX+YY)) -> phi = -2*ang
                phi_xy = -2.0 * ang
                qa_a, qa_b = self._alpha(a), self._alpha(b)
                qb_a, qb_b = self._beta(a), self._beta(b)
                qml.IsingXY(phi=phi_xy, wires=(qa_a, qa_b))
                qml.IsingXY(phi=phi_xy, wires=(qb_a, qb_b))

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

    def _apply_star_xy(self, alpha_: qml.numpy.ndarray, scale: float) -> None:
        if self.M <= 1 or len(alpha_) < 2:
            return
        a1 = alpha_[0] * scale
        a2 = alpha_[1] * scale
        h1, h2 = self.hub1, self.hub2
        # Interleave targets excluding hubs
        targets = [p for p in range(self.M) if p not in (h1, h2)]
        for idx, t in enumerate(targets):
            # hub1 -> t
            phi_xy_1 = -2.0 * a1
            qml.IsingXY(phi=phi_xy_1, wires=(self._alpha(h1), self._alpha(t)))
            qml.IsingXY(phi=phi_xy_1, wires=(self._beta(h1), self._beta(t)))
            # hub2 -> mirrored target
            t2 = targets[(idx + len(targets) // 2) % len(targets)] if targets else h2
            phi_xy_2 = -2.0 * a2
            qml.IsingXY(phi=phi_xy_2, wires=(self._alpha(h2), self._alpha(t2)))
            qml.IsingXY(phi=phi_xy_2, wires=(self._beta(h2), self._beta(t2)))

    def _apply_pair2(self, theta: qml.numpy.ndarray, scale: float) -> None:
        # Pair-doubles by ring distance bins using qml.DoubleExcitation
        for i, d in enumerate(self.D_pair):
            if i >= len(theta):
                break
            th = theta[i] * scale
            for (p, q) in self.pairs_by_distance.get(d, []):
                wires = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
                qml.DoubleExcitation(phi=th, wires=wires)

    def _apply_correlated_hopping(self, kappa: qml.numpy.ndarray, scale: float) -> None:
        # For each bin: apply exp(-i (kappa*scale)/2 * (XX_a Zb Zb + YY_a Zb Zb + XX_b Za Za + YY_b Za Za))
        for i, d in enumerate(self.D):
            if i >= len(kappa):
                break
            coeff = -1j * (kappa[i] * scale) / 2.0
            for (p, q) in self.pairs_by_distance.get(d, []):
                # alpha sector conditioned on beta parities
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
                # beta sector conditioned on alpha parities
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
        # Tail four-Z J_pair: exp(-i chi Zpa Zpb Zqa Zqb)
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
        """Define the GRing-S2Star-SJtail ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
        """
        # Hartree-Fock reference state preparation (fill lowest active spin-orbitals)
        try:
            n_e = self.hamiltonian.get_active_electrons()
        except Exception:
            n_e = 0
        n_e = int(n_e)
        for w in range(min(self.n_qubits, max(n_e, 0))):
            qml.PauliX(wires=w)

        # Apply L blocks
        idx = 0
        for _ in range(self.depth):
            blk, idx = self._unpack_block(params, idx)

            # D_z(phi)
            if self._block_param_shapes["phi"] > 0:
                self._apply_Dz(blk["phi"])

            # J(lambda/4)
            if self._block_param_shapes["lambda"] > 0:
                self._apply_J(blk["lambda"], scale=0.25)

            # [ 1/2 layers ]
            # U_pair2^{bin}(theta/2)
            if self._block_param_shapes["theta"] > 0:
                self._apply_pair2(blk["theta"], scale=0.5)
            # U_gem^{ring}(gamma/2)
            if self._block_param_shapes["gamma_ring"] > 0:
                self._apply_ring_xy(blk["gamma_ring"], scale=0.5)
            # U_ch(kappa/2)
            if self._block_param_shapes["kappa"] > 0:
                self._apply_correlated_hopping(blk["kappa"], scale=0.5)
            # U_gem^{skip2}(gamma2/2)
            if self._block_param_shapes["gamma2"] > 0:
                self._apply_skip2_xy(blk["gamma2"], scale=0.5)
            # U_star(alpha/2)
            if self._block_param_shapes["alpha"] > 0:
                self._apply_star_xy(blk["alpha"], scale=0.5)

            # J(lambda/2)
            if self._block_param_shapes["lambda"] > 0:
                self._apply_J(blk["lambda"], scale=0.5)

            # [ 1/2 layers ] (reverse order)
            # U_star(alpha/2)
            if self._block_param_shapes["alpha"] > 0:
                self._apply_star_xy(blk["alpha"], scale=0.5)
            # U_gem^{skip2}(gamma2/2)
            if self._block_param_shapes["gamma2"] > 0:
                self._apply_skip2_xy(blk["gamma2"], scale=0.5)
            # U_ch(kappa/2)
            if self._block_param_shapes["kappa"] > 0:
                self._apply_correlated_hopping(blk["kappa"], scale=0.5)
            # U_gem^{ring}(gamma/2)
            if self._block_param_shapes["gamma_ring"] > 0:
                self._apply_ring_xy(blk["gamma_ring"], scale=0.5)
            # U_pair2^{bin}(theta/2)
            if self._block_param_shapes["theta"] > 0:
                self._apply_pair2(blk["theta"], scale=0.5)

            # J(lambda/4)
            if self._block_param_shapes["lambda"] > 0:
                self._apply_J(blk["lambda"], scale=0.25)

            # Tail: J_pair(chi)
            if self._block_param_shapes["chi"] > 0:
                self._apply_fourZ_pair(blk["chi"])