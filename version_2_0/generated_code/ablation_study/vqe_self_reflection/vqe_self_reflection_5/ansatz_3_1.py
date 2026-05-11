from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SPJXsAnsatz(BaseVQEAnsatz):
    """SPJ-Xs (final): Spin-restricted occ–virt XY + explicit Pair-Hopping + Spin-Exchange + ZZ Jastrow

    Layer structure per ℓ (left→right):
      A) U_XY,ov: same-spin occ–virt XY (angles tied across spin)
      B) U_pair: singlet pair-hopping via two same-spin XYs per spatial pair
      C) U_exch: spin-exchange (approximate symmetric split by default)
      D) U_ZZ: spin-free ZZ Jastrow across spatial pairs

    Notes
    - Spin mapping: wire for spatial orbital p: alpha=2*p, beta=2*p+1 (Jordan–Wigner-like convention)
    - No measurements are applied here; the VQE driver handles expectation evaluation.
    - Low-rank shared parameterization with fixed feature matrices; sparse δκ corrections on selected pairs.

    Args:
        device: QXMT device
        hamiltonian: MolecularHamiltonian (use only get_* methods)
        L: number of layers (default auto: 2, or 1 if N_spatial ≤ 6)
        R_ov: rank for occ–virt XY low-rank sharing (default auto)
        R_pair: rank for pair-hopping low-rank sharing (default auto)
        R_ex: rank for exchange low-rank sharing (default auto)
        R_J: rank for ZZ Jastrow low-rank sharing (default auto)
        rho: density multiplier to select count of sparse δκ pairs (default 2.0)
        alpha_percentile: placeholder for percentile selection (not used without integrals; kept for API completeness)
        tau_prune: pruning threshold for skipping near-zero rotations (default 1e-3)
        symmetry_tying: flag kept for API completeness (spin-restriction enforced regardless)
        exact_exchange: if True, reserved for exact SU(2) exchange path (approximate split used by default)
        seed: random/feature seed (deterministic bases; seed kept for API completeness)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        R_ov: Optional[int] = None,
        R_pair: Optional[int] = None,
        R_ex: Optional[int] = None,
        R_J: Optional[int] = None,
        rho: float = 2.0,
        alpha_percentile: float = 99.0,
        tau_prune: Optional[float] = None,
        symmetry_tying: bool = True,
        exact_exchange: bool = False,
        seed: int = 13,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes from allowed API only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_spin_active = int(self.hamiltonian.get_active_spin_orbitals())
        if n_spin_active <= 0:
            n_spin_active = int(self.hamiltonian.get_spin_orbitals())
        if n_spin_active <= 0:
            n_spin_active = self.n_qubits
        # Spatial orbitals assumed to be half the spin orbitals
        self.n_spatial: int = max(1, n_spin_active // 2)

        ne_act = int(self.hamiltonian.get_active_electrons())
        if ne_act <= 0:
            ne_act = int(self.hamiltonian.get_electrons())
        if ne_act < 0:
            ne_act = 0
        # Closed-shell default (spin restricted)
        self.n_occ_spatial: int = min(self.n_spatial, max(0, ne_act // 2))
        self.n_virt_spatial: int = max(0, self.n_spatial - self.n_occ_spatial)

        # Hyperparameters
        self.L: int = L if L is not None else (1 if self.n_spatial <= 6 else 2)
        self.rho: float = float(rho)
        self.alpha_percentile: float = float(alpha_percentile)
        self.tau_prune: float = 1e-3 if tau_prune is None else float(tau_prune)
        self.symmetry_tying: bool = bool(symmetry_tying)
        self.exact_exchange: bool = bool(exact_exchange)
        self.seed: int = int(seed)

        # Ranks (automatic defaults emphasizing compact yet expressive models)
        auto_R_ov = min(2, self.n_occ_spatial, self.n_virt_spatial) if (self.n_occ_spatial > 0 and self.n_virt_spatial > 0) else 0
        auto_R_pair = min(2, self.n_spatial)
        auto_R_ex = min(2, self.n_spatial)
        auto_R_J = min(2, self.n_spatial)
        self.R_ov: int = int(auto_R_ov if R_ov is None else max(0, min(int(R_ov), min(self.n_occ_spatial, self.n_virt_spatial) if self.n_virt_spatial > 0 else 0)))
        self.R_pair: int = int(auto_R_pair if R_pair is None else max(0, min(int(R_pair), self.n_spatial)))
        self.R_ex: int = int(auto_R_ex if R_ex is None else max(0, min(int(R_ex), self.n_spatial)))
        self.R_J: int = int(auto_R_J if R_J is None else max(0, min(int(R_J), self.n_spatial)))

        # Fixed feature matrices (deterministic orthonormal-like bases)
        # - occ–virt XY: U_occ (n_occ x R_ov), V_virt (n_virt x R_ov) via sine basis
        self.U_occ = self._sine_basis(self.n_occ_spatial, self.R_ov)
        self.V_virt = self._sine_basis(self.n_virt_spatial, self.R_ov)
        # - pair-hopping s_k, exchange w_m, Jastrow L_t: use DCT-like bases
        self.S_pair = self._dct2_basis(self.n_spatial, self.R_pair)
        self.W_ex = self._dct2_basis(self.n_spatial, self.R_ex)
        self.L_jas = self._dct2_basis(self.n_spatial, self.R_J)

        # Sparse corrections selection T_K: choose K ≈ round(rho * N_spatial), clipped
        max_pairs = self.n_spatial * (self.n_spatial - 1) // 2
        K_target = 0 if self.n_spatial <= 1 else int(max(0, min(max_pairs, round(self.rho * self.n_spatial))))
        all_pairs = self._complete_graph_pairs(self.n_spatial)
        self.T_K: List[Tuple[int, int]] = all_pairs[:K_target]
        self.K_sparse: int = len(self.T_K)
        # Map pair -> index for δκ lookup per layer
        self.sparse_index = {pair: i for i, pair in enumerate(self.T_K)}

        # Schedules (FSN-like rounds)
        self.xy_ov_rounds: List[List[Tuple[int, int]]] = self._bipartite_rounds(self.n_occ_spatial, self.n_virt_spatial)
        self.full_pair_rounds: List[List[Tuple[int, int]]] = self._complete_graph_rounds(self.n_spatial)

        # Total trainable params per layer: a_r + c_k + d_m + b_t + |T_K|
        per_layer = self.R_ov + self.R_pair + self.R_ex + self.R_J + self.K_sparse
        self.n_params = self.L * per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-Xs ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat vector of shape (n_params,)
        """
        # 1) Prepare restricted HF reference (closed-shell)
        for p in range(self.n_occ_spatial):
            wa = 2 * p
            wb = 2 * p + 1
            if wa < self.n_qubits:
                qml.PauliX(wires=wa)
            if wb < self.n_qubits:
                qml.PauliX(wires=wb)

        # 2) Variational layers
        idx = 0
        for _layer in range(self.L):
            # Slice parameters for this layer (do not modify params)
            a = params[idx : idx + self.R_ov]
            idx += self.R_ov
            c = params[idx : idx + self.R_pair]
            idx += self.R_pair
            d = params[idx : idx + self.R_ex]
            idx += self.R_ex
            b = params[idx : idx + self.R_J]
            idx += self.R_J
            dk = params[idx : idx + self.K_sparse]
            idx += self.K_sparse

            # Build sparse δκ lookup for this layer
            delta_kappa = {}
            for i, pair in enumerate(self.T_K):
                delta_kappa[pair] = dk[i]

            # A) U_XY,ov: spin-restricted same-spin XY on occ–virt edges
            if self.R_ov > 0 and self.n_occ_spatial > 0 and self.n_virt_spatial > 0:
                for round_pairs in self.xy_ov_rounds:
                    for (p_occ, q_virt) in round_pairs:
                        # spatial indices
                        p = p_occ
                        q = self.n_occ_spatial + q_virt
                        if p >= self.n_spatial or q >= self.n_spatial:
                            continue
                        # shared low-rank angle θ(p,q) = sum_r a_r U[p,r] V[q-Occ,r]
                        theta = 0.0
                        for r in range(self.R_ov):
                            theta += a[r] * self.U_occ[p_occ][r] * self.V_virt[q_virt][r]
                        if qml.math.less(qml.math.abs(theta), self.tau_prune):
                            continue
                        wa = 2 * p
                        wb = 2 * p + 1
                        xa = 2 * q
                        xb = 2 * q + 1
                        if xa < self.n_qubits and wa < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * theta, wires=[wa, xa])
                        if xb < self.n_qubits and wb < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * theta, wires=[wb, xb])

            # B) U_pair: singlet pair-hopping via same-spin XY on (p,q)
            if self.R_pair > 0 or self.K_sparse > 0:
                for round_pairs in self.full_pair_rounds:
                    for (p, q) in round_pairs:
                        if p >= self.n_spatial or q >= self.n_spatial:
                            continue
                        kappa = 0.0
                        for k in range(self.R_pair):
                            kappa += c[k] * self.S_pair[p][k] * self.S_pair[q][k]
                        if (p, q) in delta_kappa:
                            kappa = kappa + delta_kappa[(p, q)]
                        if qml.math.less(qml.math.abs(kappa), self.tau_prune):
                            continue
                        pa = 2 * p
                        pb = 2 * p + 1
                        qa = 2 * q
                        qb = 2 * q + 1
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * kappa, wires=[pa, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * kappa, wires=[pb, qb])

            # C) U_exch: spin-exchange (approximate symmetric split)
            #    Apply XY on same-spin and cross-spin pairs with shared χ(p,q)
            if self.R_ex > 0:
                for round_pairs in self.full_pair_rounds:
                    for (p, q) in round_pairs:
                        if p >= self.n_spatial or q >= self.n_spatial:
                            continue
                        chi = 0.0
                        for m in range(self.R_ex):
                            chi += d[m] * self.W_ex[p][m] * self.W_ex[q][m]
                        if qml.math.less(qml.math.abs(chi), self.tau_prune):
                            continue
                        pa = 2 * p
                        pb = 2 * p + 1
                        qa = 2 * q
                        qb = 2 * q + 1
                        # same-spin
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * chi, wires=[pa, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * chi, wires=[pb, qb])
                        # cross-spin (symmetric split to better preserve SU(2) in practice)
                        if pa < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * chi, wires=[pa, qb])
                        if pb < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * chi, wires=[pb, qa])

            # D) U_ZZ: spin-free Jastrow across spatial pairs
            if self.R_J > 0:
                for round_pairs in self.full_pair_rounds:
                    for (p, q) in round_pairs:
                        if p >= self.n_spatial or q >= self.n_spatial:
                            continue
                        gamma = 0.0
                        for t in range(self.R_J):
                            gamma += b[t] * self.L_jas[p][t] * self.L_jas[q][t]
                        if qml.math.less(qml.math.abs(gamma), self.tau_prune):
                            continue
                        pa = 2 * p
                        pb = 2 * p + 1
                        qa = 2 * q
                        qb = 2 * q + 1
                        phi = -0.5 * gamma  # since IsingZZ = exp(-i phi/2 Z⊗Z) and (n_tot-1)(n_tot-1) → 1/4 Σ ZZ
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingZZ(phi=phi, wires=[pa, qa])
                        if pa < self.n_qubits and qb < self.n_qubits:
                            qml.IsingZZ(phi=phi, wires=[pa, qb])
                        if pb < self.n_qubits and qa < self.n_qubits:
                            qml.IsingZZ(phi=phi, wires=[pb, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingZZ(phi=phi, wires=[pb, qb])

    # --------------------------
    # Helpers (deterministic bases and schedules)
    # --------------------------
    @staticmethod
    def _sine_basis(N: int, R: int) -> List[List[float]]:
        """Sine basis (orthonormal in continuum limit): U[p,r] = sqrt(2/(N+1)) * sin((p+1)*(r+1)*pi/(N+1))."""
        if N <= 0 or R <= 0:
            return [[] for _ in range(max(0, N))]
        out: List[List[float]] = []
        norm = math.sqrt(2.0 / (N + 1))
        for p in range(N):
            row = []
            for r in range(R):
                val = norm * math.sin((p + 1) * (r + 1) * math.pi / (N + 1))
                row.append(val)
            out.append(row)
        return out

    @staticmethod
    def _dct2_basis(N: int, R: int) -> List[List[float]]:
        """DCT-II-like basis (orthonormal-ish discrete cosines). Index k=0..R-1."""
        if N <= 0 or R <= 0:
            return [[] for _ in range(max(0, N))]
        out: List[List[float]] = []
        for p in range(N):
            row = []
            for k in range(R):
                alpha = math.sqrt(1.0 / N) if k == 0 else math.sqrt(2.0 / N)
                val = alpha * math.cos(math.pi * (p + 0.5) * k / N)
                row.append(val)
            out.append(row)
        return out

    @staticmethod
    def _bipartite_rounds(n_occ: int, n_virt: int) -> List[List[Tuple[int, int]]]:
        """Edge-coloring schedule for complete bipartite K_{n_occ, n_virt}. Returns rounds of disjoint pairs.
        Uses ghost padding to M=max(n_occ, n_virt)."""
        rounds: List[List[Tuple[int, int]]] = []
        if n_occ <= 0 or n_virt <= 0:
            return rounds
        M = max(n_occ, n_virt)
        for r in range(M):
            rpairs: List[Tuple[int, int]] = []
            for p in range(M):
                q = (p + r) % M
                if p < n_occ and q < n_virt:
                    rpairs.append((p, q))
            rounds.append(rpairs)
        return rounds

    @staticmethod
    def _complete_graph_pairs(N: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for i in range(N):
            for j in range(i + 1, N):
                pairs.append((i, j))
        return pairs

    @staticmethod
    def _complete_graph_rounds(N: int) -> List[List[Tuple[int, int]]]:
        """Round-robin (edge coloring) for K_N using circle method (with ghost if odd)."""
        if N <= 1:
            return []
        has_ghost = (N % 2 == 1)
        M = N + 1 if has_ghost else N
        verts = list(range(N)) + ([-1] if has_ghost else [])
        rounds: List[List[Tuple[int, int]]] = []
        for _ in range(M - 1):
            rpairs: List[Tuple[int, int]] = []
            for i in range(M // 2):
                a = verts[i]
                b = verts[M - 1 - i]
                if a != -1 and b != -1 and a < b:
                    rpairs.append((a, b))
                elif a != -1 and b != -1 and b < a:
                    rpairs.append((b, a))
            rounds.append(rpairs)
            # rotate (keep first fixed)
            fixed = verts[0]
            rest = verts[1:]
            rest = [rest[-1]] + rest[:-1]
            verts = [fixed] + rest
        return rounds
