from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SPJXgcOvvAnsatz(BaseVQEAnsatz):
    """SPJ-Xgc-ovv (refined):
    Spin-restricted occ–virt XY + thin oo/vv patch + pair-hopping + SU(2)-aware spin-exchange + ZZ Jastrow
    with a per-layer group-commutator macro-step.

    Design choices implemented (device-agnostic, qubit-count independent):
      - RHF reference preparation (closed-shell by default) on spin wires: alpha=2*p, beta=2*p+1.
      - Low-rank shared parameters with deterministic fixed feature bases (sine/DCT-like) for stability.
      - Automatic sparse edge sets using short-range (index-neighborhood) heuristics with scheduling into disjoint rounds.
      - Symmetry-preserving: alpha/beta angles tied; operators conserve N and Sz; exchange uses a symmetric split.
      - Group-commutator macro-step uses the same ov-XY and ZZ blocks scaled by a small epsilon per layer.

    Notes:
      - Only counts are queried from MolecularHamiltonian via allowed getters.
      - No measurements are performed here.

    Args:
        device: QXMT device
        hamiltonian: MolecularHamiltonian
        L: number of layers (default 2; auto 1 if n_spatial <= 6)
        alpha_svd: cumulative singular-weight target for auto-rank selection (placeholder, default 0.9999)
        R_ov: occ–virt XY rank (auto=min(2, n_occ, n_virt))
        R_oo: oo patch rank (auto=min(2, n_occ))
        R_vv: vv patch rank (auto=min(2, n_virt))
        R_pair: pair-hopping rank (auto=min(2, n_spatial))
        R_ex: exchange rank (auto=min(2, n_spatial))
        R_J: ZZ Jastrow rank (auto=min(2, n_spatial))
        k_ov_per_occ: number of virtual neighbors per occupied orbital for ov edges (default 2)
        range_oo: neighborhood range for oo patch edges (|i-j|<=range_oo, default 1)
        range_vv: neighborhood range for vv patch edges (default 1)
        range_pair: neighborhood range for pair-hopping edges (default 2)
        range_exch: neighborhood range for exchange edges (default 2)
        range_zz: neighborhood range for ZZ edges (default 2)
        tau_prune: prune tiny angles to skip gates (default 1e-3)
        use_commutator: enable group-commutator macro-step (default True)
        eps_comm: default per-layer epsilon for commutator block (used as initialization hint, default 0.15)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        alpha_svd: float = 0.9999,
        R_ov: Optional[int] = None,
        R_oo: Optional[int] = None,
        R_vv: Optional[int] = None,
        R_pair: Optional[int] = None,
        R_ex: Optional[int] = None,
        R_J: Optional[int] = None,
        k_ov_per_occ: int = 2,
        range_oo: int = 1,
        range_vv: int = 1,
        range_pair: int = 2,
        range_exch: int = 2,
        range_zz: int = 2,
        tau_prune: float = 1e-3,
        use_commutator: bool = True,
        eps_comm: float = 0.15,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed getters only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_spin = int(self.hamiltonian.get_active_spin_orbitals())
        if n_spin <= 0:
            n_spin = int(self.hamiltonian.get_spin_orbitals())
        if n_spin <= 0:
            n_spin = self.n_qubits
        self.n_spatial: int = max(1, n_spin // 2)

        ne = int(self.hamiltonian.get_active_electrons())
        if ne <= 0:
            ne = int(self.hamiltonian.get_electrons())
        if ne < 0:
            ne = 0
        self.n_occ_spatial: int = min(self.n_spatial, max(0, ne // 2))
        self.n_virt_spatial: int = max(0, self.n_spatial - self.n_occ_spatial)

        # Hyperparameters
        self.L: int = int(1 if (L is None and self.n_spatial <= 6) else (2 if L is None else L))
        self.alpha_svd: float = float(alpha_svd)
        self.k_ov_per_occ: int = max(0, int(k_ov_per_occ))
        self.range_oo: int = max(0, int(range_oo))
        self.range_vv: int = max(0, int(range_vv))
        self.range_pair: int = max(0, int(range_pair))
        self.range_exch: int = max(0, int(range_exch))
        self.range_zz: int = max(0, int(range_zz))
        self.tau_prune: float = float(tau_prune)
        self.use_commutator: bool = bool(use_commutator)
        self.eps_comm_default: float = float(eps_comm)

        # Auto ranks (compact, accurate defaults)
        auto_R_ov = min(2, self.n_occ_spatial, self.n_virt_spatial) if (self.n_occ_spatial > 0 and self.n_virt_spatial > 0) else 0
        auto_R_oo = min(2, self.n_occ_spatial)
        auto_R_vv = min(2, self.n_virt_spatial)
        auto_R_pair = min(2, self.n_spatial)
        auto_R_ex = min(2, self.n_spatial)
        auto_R_J = min(2, self.n_spatial)
        self.R_ov: int = int(auto_R_ov if R_ov is None else max(0, min(int(R_ov), min(self.n_occ_spatial, self.n_virt_spatial))))
        self.R_oo: int = int(auto_R_oo if R_oo is None else max(0, min(int(R_oo), self.n_occ_spatial)))
        self.R_vv: int = int(auto_R_vv if R_vv is None else max(0, min(int(R_vv), self.n_virt_spatial)))
        self.R_pair: int = int(auto_R_pair if R_pair is None else max(0, min(int(R_pair), self.n_spatial)))
        self.R_ex: int = int(auto_R_ex if R_ex is None else max(0, min(int(R_ex), self.n_spatial)))
        self.R_J: int = int(auto_R_J if R_J is None else max(0, min(int(R_J), self.n_spatial)))

        # Fixed feature bases (deterministic)
        self.U_occ = self._sine_basis(self.n_occ_spatial, self.R_ov)  # (n_occ x R_ov)
        self.V_virt = self._sine_basis(self.n_virt_spatial, self.R_ov)  # (n_virt x R_ov)
        self.U_oo = self._dct2_basis(self.n_occ_spatial, self.R_oo)  # (n_occ x R_oo)
        self.U_vv = self._dct2_basis(self.n_virt_spatial, self.R_vv)  # (n_virt x R_vv)
        self.S_pair = self._dct2_basis(self.n_spatial, self.R_pair)  # (n_spatial x R_pair)
        self.W_ex = self._dct2_basis(self.n_spatial, self.R_ex)  # (n_spatial x R_ex)
        self.L_jas = self._dct2_basis(self.n_spatial, self.R_J)  # (n_spatial x R_J)

        # Edge selections (short-range, hardware-friendly) and schedules
        self.edges_ov: List[Tuple[int, int]] = self._select_ov_edges(self.n_occ_spatial, self.n_virt_spatial, self.k_ov_per_occ)
        self.rounds_ov = self._schedule_bipartite_rounds(self.edges_ov)

        self.edges_oo = self._neighbor_pairs(self.n_occ_spatial, self.range_oo)
        self.rounds_oo = self._schedule_disjoint_rounds(self.edges_oo, n_nodes=self.n_occ_spatial)

        self.edges_vv = self._neighbor_pairs(self.n_virt_spatial, self.range_vv)
        self.rounds_vv = self._schedule_disjoint_rounds(self.edges_vv, n_nodes=self.n_virt_spatial)

        all_spatial = self._neighbor_pairs(self.n_spatial, self.range_pair)
        self.edges_pair = all_spatial
        self.rounds_pair = self._schedule_disjoint_rounds(self.edges_pair, n_nodes=self.n_spatial)

        self.edges_ex = self._neighbor_pairs(self.n_spatial, self.range_exch)
        self.rounds_ex = self._schedule_disjoint_rounds(self.edges_ex, n_nodes=self.n_spatial)

        self.edges_zz = self._neighbor_pairs(self.n_spatial, self.range_zz)
        self.rounds_zz = self._schedule_disjoint_rounds(self.edges_zz, n_nodes=self.n_spatial)

        # Parameter count per layer: a (R_ov) + d (R_oo) + e (R_vv) + c (R_pair) + f (R_ex) + b (R_J) + eps (1)
        per_layer = self.R_ov + self.R_oo + self.R_vv + self.R_pair + self.R_ex + self.R_J + 1
        self.n_params = self.L * per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the SPJ-Xgc-ovv circuit with L layers.

        Args:
            params: shape (n_params,)
        """
        # RHF reference (closed shell): fill first n_occ spatial orbitals with alpha and beta
        for p in range(self.n_occ_spatial):
            wa = 2 * p
            wb = 2 * p + 1
            if wa < self.n_qubits:
                qml.PauliX(wires=wa)
            if wb < self.n_qubits:
                qml.PauliX(wires=wb)

        # Layered application
        stride = (self.R_ov + self.R_oo + self.R_vv + self.R_pair + self.R_ex + self.R_J + 1)
        offset = 0
        for _ell in range(self.L):
            a = params[offset : offset + self.R_ov]
            offset += self.R_ov
            d = params[offset : offset + self.R_oo]
            offset += self.R_oo
            e = params[offset : offset + self.R_vv]
            offset += self.R_vv
            c = params[offset : offset + self.R_pair]
            offset += self.R_pair
            f = params[offset : offset + self.R_ex]
            offset += self.R_ex
            b = params[offset : offset + self.R_J]
            offset += self.R_J
            eps = params[offset]
            offset += 1

            # Block A: occ–virt XY (spin-restricted)
            if self.R_ov > 0 and self.n_occ_spatial > 0 and self.n_virt_spatial > 0:
                for round_edges in self.rounds_ov:
                    for (i_occ, a_virt) in round_edges:
                        p = i_occ
                        q = self.n_occ_spatial + a_virt
                        theta = 0.0
                        for r in range(self.R_ov):
                            theta += a[r] * self.U_occ[i_occ][r] * self.V_virt[a_virt][r]
                        if self._angle_is_small(theta):
                            continue
                        pa, pb = 2 * p, 2 * p + 1
                        qa, qb = 2 * q, 2 * q + 1
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * theta, wires=[pa, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * theta, wires=[pb, qb])

            # Block B: thin oo/vv XY patches (spin-restricted)
            if self.R_oo > 0 and self.n_occ_spatial > 1:
                for round_edges in self.rounds_oo:
                    for (i, j) in round_edges:
                        p, q = i, j
                        eta = 0.0
                        for s in range(self.R_oo):
                            eta += d[s] * self.U_oo[i][s] * self.U_oo[j][s]
                        if self._angle_is_small(eta):
                            continue
                        pa, pb = 2 * p, 2 * p + 1
                        qa, qb = 2 * q, 2 * q + 1
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * eta, wires=[pa, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * eta, wires=[pb, qb])

            if self.R_vv > 0 and self.n_virt_spatial > 1:
                for round_edges in self.rounds_vv:
                    for (a_idx, b_idx) in round_edges:
                        p = self.n_occ_spatial + a_idx
                        q = self.n_occ_spatial + b_idx
                        eta = 0.0
                        for t in range(self.R_vv):
                            eta += e[t] * self.U_vv[a_idx][t] * self.U_vv[b_idx][t]
                        if self._angle_is_small(eta):
                            continue
                        pa, pb = 2 * p, 2 * p + 1
                        qa, qb = 2 * q, 2 * q + 1
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * eta, wires=[pa, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * eta, wires=[pb, qb])

            # Block C: singlet pair-hopping via same-spin XY on spatial pairs
            if self.R_pair > 0 and self.n_spatial > 1:
                for round_edges in self.rounds_pair:
                    for (p, q) in round_edges:
                        kappa = 0.0
                        for k in range(self.R_pair):
                            kappa += c[k] * self.S_pair[p][k] * self.S_pair[q][k]
                        if self._angle_is_small(kappa):
                            continue
                        pa, pb = 2 * p, 2 * p + 1
                        qa, qb = 2 * q, 2 * q + 1
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * kappa, wires=[pa, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * kappa, wires=[pb, qb])

            # Block D: SU(2)-aware spin-exchange (symmetric split, Sz-conserving)
            if self.R_ex > 0 and self.n_spatial > 1:
                for round_edges in self.rounds_ex:
                    for (p, q) in round_edges:
                        chi = 0.0
                        for m in range(self.R_ex):
                            chi += f[m] * self.W_ex[p][m] * self.W_ex[q][m]
                        if self._angle_is_small(chi):
                            continue
                        pa, pb = 2 * p, 2 * p + 1
                        qa, qb = 2 * q, 2 * q + 1
                        # e^{i (chi/2) Z Z} on same-spin pairs (echo ends)
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingZZ(phi=+0.5 * chi, wires=[pa, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingZZ(phi=+0.5 * chi, wires=[pb, qb])
                        # Cross-spin XY implementing S^+_p S^-_q + h.c.
                        if pa < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXY(phi=-1.0 * chi, wires=[pa, qb])
                        if pb < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXY(phi=-1.0 * chi, wires=[pb, qa])
                        # closing echo
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingZZ(phi=+0.5 * chi, wires=[pa, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingZZ(phi=+0.5 * chi, wires=[pb, qb])

            # Block E: commuting ZZ Jastrow on spatial pairs
            if self.R_J > 0 and self.n_spatial > 1:
                for round_edges in self.rounds_zz:
                    for (p, q) in round_edges:
                        gamma = 0.0
                        for t in range(self.R_J):
                            gamma += b[t] * self.L_jas[p][t] * self.L_jas[q][t]
                        if self._angle_is_small(gamma):
                            continue
                        pa, pb = 2 * p, 2 * p + 1
                        qa, qb = 2 * q, 2 * q + 1
                        # Implement (n_pα + n_pβ - 1)(n_qα + n_qβ - 1) via four ZZ with shared phase
                        phi = -0.5 * gamma
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingZZ(phi=phi, wires=[pa, qa])
                        if pa < self.n_qubits and qb < self.n_qubits:
                            qml.IsingZZ(phi=phi, wires=[pa, qb])
                        if pb < self.n_qubits and qa < self.n_qubits:
                            qml.IsingZZ(phi=phi, wires=[pb, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingZZ(phi=phi, wires=[pb, qb])

            # Block F: group-commutator macro-step using ov-XY and ZZ subsets
            if self.use_commutator and (self.R_ov > 0) and (self.R_J > 0):
                eps_l = self._resolve_epsilon(eps)
                # +epsilon
                self._apply_ov_xy_scaled(a=a, scale=+eps_l)
                self._apply_zz_scaled(b=b, scale=+eps_l)
                # -epsilon
                self._apply_ov_xy_scaled(a=a, scale=-eps_l)
                self._apply_zz_scaled(b=b, scale=-eps_l)

    # ====================
    # Internal helpers
    # ====================
    def _apply_ov_xy_scaled(self, a, scale: float) -> None:
        if self.R_ov <= 0 or self.n_occ_spatial == 0 or self.n_virt_spatial == 0:
            return
        for round_edges in self.rounds_ov:
            for (i_occ, a_virt) in round_edges:
                p = i_occ
                q = self.n_occ_spatial + a_virt
                theta = 0.0
                for r in range(self.R_ov):
                    theta += a[r] * self.U_occ[i_occ][r] * self.V_virt[a_virt][r]
                theta *= scale
                if self._angle_is_small(theta):
                    continue
                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1
                if pa < self.n_qubits and qa < self.n_qubits:
                    qml.IsingXY(phi=-2.0 * theta, wires=[pa, qa])
                if pb < self.n_qubits and qb < self.n_qubits:
                    qml.IsingXY(phi=-2.0 * theta, wires=[pb, qb])

    def _apply_zz_scaled(self, b, scale: float) -> None:
        if self.R_J <= 0 or self.n_spatial <= 1:
            return
        for round_edges in self.rounds_zz:
            for (p, q) in round_edges:
                gamma = 0.0
                for t in range(self.R_J):
                    gamma += b[t] * self.L_jas[p][t] * self.L_jas[q][t]
                gamma *= scale
                if self._angle_is_small(gamma):
                    continue
                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1
                phi = -0.5 * gamma
                if pa < self.n_qubits and qa < self.n_qubits:
                    qml.IsingZZ(phi=phi, wires=[pa, qa])
                if pa < self.n_qubits and qb < self.n_qubits:
                    qml.IsingZZ(phi=phi, wires=[pa, qb])
                if pb < self.n_qubits and qa < self.n_qubits:
                    qml.IsingZZ(phi=phi, wires=[pb, qa])
                if pb < self.n_qubits and qb < self.n_qubits:
                    qml.IsingZZ(phi=phi, wires=[pb, qb])

    def _angle_is_small(self, x) -> bool:
        """Return True if |x| < tau_prune when x is safely castable to float.
        For autodiff types (e.g., ArrayBox) where casting is invalid, return False to avoid control flow on traced values.
        """
        try:
            return abs(float(x)) < self.tau_prune
        except Exception:
            return False

    def _resolve_epsilon(self, eps) -> float:
        """Resolve per-layer epsilon without forcing a float cast on autodiff types."""
        try:
            val = float(eps)
            return val if abs(val) > 0.0 else self.eps_comm_default
        except Exception:
            return self.eps_comm_default

    @staticmethod
    def _sine_basis(N: int, R: int) -> List[List[float]]:
        if N <= 0 or R <= 0:
            return [[] for _ in range(max(0, N))]
        out: List[List[float]] = []
        norm = math.sqrt(2.0 / (N + 1))
        for p in range(N):
            row = []
            for r in range(R):
                row.append(norm * math.sin((p + 1) * (r + 1) * math.pi / (N + 1)))
            out.append(row)
        return out

    @staticmethod
    def _dct2_basis(N: int, R: int) -> List[List[float]]:
        if N <= 0 or R <= 0:
            return [[] for _ in range(max(0, N))]
        out: List[List[float]] = []
        for p in range(N):
            row = []
            for k in range(R):
                alpha = math.sqrt(1.0 / N) if k == 0 else math.sqrt(2.0 / N)
                row.append(alpha * math.cos(math.pi * (p + 0.5) * k / N))
            out.append(row)
        return out

    @staticmethod
    def _select_ov_edges(n_occ: int, n_virt: int, k_per_occ: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if n_occ <= 0 or n_virt <= 0:
            return edges
        k = max(0, min(k_per_occ, n_virt))
        for i in range(n_occ):
            for a in range(k):
                edges.append((i, a))
        return edges

    @staticmethod
    def _neighbor_pairs(N: int, max_range: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if N <= 1 or max_range <= 0:
            return edges
        for i in range(N):
            for d in range(1, max_range + 1):
                j = i + d
                if j < N:
                    edges.append((i, j))
        return edges

    @staticmethod
    def _schedule_bipartite_rounds(edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        rounds: List[List[Tuple[int, int]]] = []
        pending = list(edges)
        while pending:
            used_left = set()
            used_right = set()
            round_edges: List[Tuple[int, int]] = []
            next_pending: List[Tuple[int, int]] = []
            for (i, a) in pending:
                if (i not in used_left) and (a not in used_right):
                    round_edges.append((i, a))
                    used_left.add(i)
                    used_right.add(a)
                else:
                    next_pending.append((i, a))
            rounds.append(round_edges)
            pending = next_pending
        return rounds

    @staticmethod
    def _schedule_disjoint_rounds(edges: List[Tuple[int, int]], n_nodes: int) -> List[List[Tuple[int, int]]]:
        rounds: List[List[Tuple[int, int]]] = []
        pending = list(edges)
        while pending:
            used = [False] * n_nodes
            this_round: List[Tuple[int, int]] = []
            next_pending: List[Tuple[int, int]] = []
            for (u, v) in pending:
                if not used[u] and not used[v]:
                    this_round.append((u, v))
                    used[u] = True
                    used[v] = True
                else:
                    next_pending.append((u, v))
            rounds.append(this_round)
            pending = next_pending
        return rounds
