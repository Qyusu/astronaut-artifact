from typing import List, Tuple, Dict, Any, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LRJAGAnsatz(BaseVQEAnsatz):
    """LR-JAG: Low-Rank Jastrow–Assisted Gaussian with screened pairs

    Structure per layer ℓ:
      A) Number-conserving XY mixers on a screened set of pairs Q (edge-colored into K_X groups)
      B) Low-rank Jastrow ZZ phases: for each rank μ in 1..R_eff, apply ZZ on a sparse set S_μ
         with a single shared angle α_μ for that μ and fixed coefficients c_p^μ c_q^μ
      C) Optional onsite phases RZ(γ_i)

    All selections are computed once (one shot) from size-based, low-rank proxies so the ansatz is
    independent of the number of qubits and device-agnostic.

    Args:
        device: Execution device wrapper
        hamiltonian: Molecular Hamiltonian wrapper
        tau: Variance capture threshold for selecting effective low-rank R_eff (default 0.9)
        alpha_X: XY edge budget, |Q| ≈ round(alpha_X * N_spin_orbitals) (default 1.0)
        alpha_J: Total Jastrow ZZ pair budget across all ranks, \sum_μ K_μ ≈ round(alpha_J * N) (default 1.0)
        K_X: Number of color groups for XY scheduling (default 2)
        onsite_phases: Include per-qubit RZ(γ) in each layer (default True)
        L: Number of layers; if None, chosen from explained-ratio heuristic (default None)
        R_eff_cap: Optional cap on R_eff; if None, capped by min(12, ceil(0.5*N))
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        tau: float = 0.9,
        alpha_X: float = 1.0,
        alpha_J: float = 1.0,
        K_X: int = 2,
        onsite_phases: bool = True,
        L: int | None = None,
        R_eff_cap: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        try:
            n_so = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            n_so = self.n_qubits
        self.n_spin_orbitals: int = max(1, n_so)

        # Hyperparameters
        self.tau: float = float(qml.numpy.clip(tau, 0.5, 0.99))
        self.alpha_X: float = float(qml.numpy.clip(alpha_X, 0.2, 1.5))
        self.alpha_J: float = float(qml.numpy.clip(alpha_J, 0.2, 1.5))
        self.K_X: int = max(1, int(K_X))
        self.onsite_phases: bool = bool(onsite_phases)

        # Low-rank synthetic factors and screened pair construction
        self._build_low_rank_and_pairs(R_eff_cap=R_eff_cap)

        # Choose L based on explained ratio R if not provided
        if L is None:
            R = self._explained_ratio
            if R > 0.85:
                self.L = 2
            elif R > 0.7:
                self.L = 3
            else:
                self.L = 4
        else:
            self.L = max(1, int(L))

        # Parameter count per layer
        num_xy = len(self.xy_pairs_order)
        num_mu = self.R_eff
        num_rz = self.n_qubits if self.onsite_phases else 0
        self.n_params: int = self.L * (num_xy + num_mu + num_rz)

    # ------------------------
    # Construction helpers
    # ------------------------
    def _prepare_hf_state(self) -> None:
        # Hartree-Fock |111..1000..> in the chosen spin-orbital ordering
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_elec = int(self.hamiltonian.get_electrons())
        n_elec = max(0, min(self.n_qubits, n_elec))
        occ = qml.numpy.zeros(self.n_qubits, dtype=int)
        if n_elec > 0:
            occ[:n_elec] = 1
        qml.BasisState(state=occ, wires=list(range(self.n_qubits)))

    def _edge_color_groups(self, pairs: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        # Greedy decomposition into matchings
        remaining = list(pairs)
        groups: List[List[Tuple[int, int]]] = []
        while remaining:
            used = set()
            group: List[Tuple[int, int]] = []
            nxt: List[Tuple[int, int]] = []
            for (u, v) in remaining:
                if (u not in used) and (v not in used):
                    group.append((u, v))
                    used.add(u)
                    used.add(v)
                else:
                    nxt.append((u, v))
            groups.append(group)
            remaining = nxt
        return groups

    def _coalesce_groups(self, groups: List[List[Tuple[int, int]]], K: int) -> List[List[Tuple[int, int]]]:
        if len(groups) <= K:
            return groups
        base = groups[: max(1, K - 1)]
        tail: List[Tuple[int, int]] = []
        for g in groups[max(1, K - 1) :]:
            tail.extend(g)
        base.append(tail)
        return base

    def _build_low_rank_and_pairs(self, R_eff_cap: int | None) -> None:
        N = self.n_spin_orbitals
        if N <= 0:
            # Degenerate case
            self.R_eff = 1
            self.c_list: List[qml.numpy.ndarray] = [qml.numpy.zeros(1)]
            self.xy_color_groups: List[List[Tuple[int, int]]] = []
            self.xy_pairs_order: List[Tuple[int, int]] = []
            self.jastrow_pairs_per_mu: List[List[Tuple[int, int]]] = [[]]
            self._explained_ratio = 1.0
            return

        # Build candidate low-rank coefficient vectors c^μ using smooth low-frequency modes
        # and an occupancy-biased first mode for physical priors.
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_elec = int(self.hamiltonian.get_electrons())
        n_elec = max(0, min(N, n_elec))

        # Occupancy profile (HF-like), centered
        occ = qml.numpy.zeros(N)
        if n_elec > 0:
            occ[:n_elec] = 1.0
        occ -= qml.numpy.mean(occ)

        # Candidate rank cap
        R_cap_default = int(qml.numpy.ceil(0.5 * float(N)))
        R_cap_default = max(1, min(12, R_cap_default))
        R_cap = max(1, int(R_eff_cap)) if R_eff_cap is not None else R_cap_default

        c_list: List[qml.numpy.ndarray] = []
        w_list: List[float] = []

        # μ=0: occupancy-biased smooth mode
        if N > 0:
            c0 = occ.copy()
            if qml.numpy.linalg.norm(c0) < 1e-8:
                # fallback to constant-mean-free vector
                grid = qml.numpy.arange(N)
                c0 = qml.numpy.cos(2.0 * qml.numpy.pi * (grid + 0.5) / (2.0 * N))
                c0 -= qml.numpy.mean(c0)
            c0 = c0 / (qml.numpy.linalg.norm(c0) + 1e-12)
            c0 = 1.5 * c0  # emphasize leading component weight
            c_list.append(c0)
            w_list.append(float(qml.numpy.linalg.norm(c0) ** 2))

        # Subsequent μ: low-frequency sin/cos modes with exponentially decaying weights
        grid = qml.numpy.arange(N)
        for mu in range(1, R_cap):
            freq = mu
            c_mu = qml.numpy.sin(2.0 * qml.numpy.pi * freq * (grid + 0.5) / float(N))
            c_mu += 0.7 * qml.numpy.cos(2.0 * qml.numpy.pi * freq * (grid + 0.5) / float(N))
            c_mu -= qml.numpy.mean(c_mu)
            norm = qml.numpy.linalg.norm(c_mu) + 1e-12
            c_mu = c_mu / norm
            # Exponential decay envelope to encourage low-rank dominance
            c_mu = (qml.numpy.exp(-0.5 * mu) * c_mu).astype(float)
            c_list.append(c_mu)
            w_list.append(float(qml.numpy.linalg.norm(c_mu) ** 2))

        # Normalize weights and choose R_eff by explained variance tau
        w_total = float(qml.numpy.sum(qml.numpy.array(w_list))) if len(w_list) > 0 else 1.0
        cum = 0.0
        R_eff = 1
        for idx, w in enumerate(w_list):
            cum += float(w)
            R_eff = idx + 1
            if cum / w_total >= self.tau:
                break
        R_eff = max(2, R_eff)
        R_eff = min(R_eff, len(c_list))
        self.R_eff: int = R_eff
        self.c_list: List[qml.numpy.ndarray] = c_list[:R_eff]
        self._explained_ratio: float = float(cum / w_total) if w_total > 0 else 1.0

        # Screening scores for XY pairs: s_pq = sum_{μ<=R_eff} |c_p^μ c_q^μ|
        # Build all pairs (p<q)
        all_pairs: List[Tuple[int, int]] = []
        scores_xy: Dict[Tuple[int, int], float] = {}
        for p in range(N):
            for q in range(p + 1, N):
                s = 0.0
                for mu in range(self.R_eff):
                    cp = float(self.c_list[mu][p])
                    cq = float(self.c_list[mu][q])
                    s += abs(cp * cq)
                pair = (p, q)
                all_pairs.append(pair)
                scores_xy[pair] = s

        # Select top M_X pairs
        M_X_target = int(round(self.alpha_X * float(N)))
        M_X_target = max(0, min(len(all_pairs), M_X_target))
        # Always allow at least one XY pair when possible
        if M_X_target == 0 and len(all_pairs) > 0:
            M_X_target = 1
        sorted_pairs = sorted(all_pairs, key=lambda e: scores_xy[e], reverse=True)
        xy_pairs = sorted_pairs[:M_X_target]

        # Edge-coloring XY pairs and flatten order for parameter indexing
        xy_groups = self._edge_color_groups(xy_pairs)
        xy_groups = self._coalesce_groups(xy_groups, self.K_X)
        self.xy_color_groups: List[List[Tuple[int, int]]] = xy_groups
        self.xy_pairs_order: List[Tuple[int, int]] = [e for g in xy_groups for e in g]

        # Jastrow ZZ pairs per μ with shared α_μ. Budget across μ by weights w_list (normalized over R_eff)
        w_eff = w_list[: self.R_eff]
        sum_w_eff = float(qml.numpy.sum(qml.numpy.array(w_eff))) if len(w_eff) > 0 else 1.0
        K_total = int(round(self.alpha_J * float(N)))
        K_total = max(self.R_eff if len(all_pairs) > 0 else 0, min(len(all_pairs), K_total))

        # Precompute pair magnitudes per μ
        pair_lists_per_mu: List[List[Tuple[int, int]]] = []
        for mu in range(self.R_eff):
            magnitudes: List[Tuple[Tuple[int, int], float]] = []
            c_mu = self.c_list[mu]
            for p in range(N):
                cp = float(c_mu[p])
                for q in range(p + 1, N):
                    cq = float(c_mu[q])
                    magnitudes.append(((p, q), abs(cp * cq)))
            magnitudes.sort(key=lambda x: x[1], reverse=True)
            pair_lists_per_mu.append([e for (e, _) in magnitudes])

        # Allocate K_μ proportionally to w_μ
        jastrow_pairs_per_mu: List[List[Tuple[int, int]]] = []
        if K_total == 0:
            jastrow_pairs_per_mu = [[] for _ in range(self.R_eff)]
        else:
            remaining = K_total
            provisional: List[int] = []
            for mu in range(self.R_eff):
                share = float(w_eff[mu]) / (sum_w_eff + 1e-12)
                k_mu = int(round(share * K_total))
                k_mu = max(1, k_mu)  # at least one per μ when budget allows
                k_mu = min(k_mu, len(pair_lists_per_mu[mu]))
                provisional.append(k_mu)
            # Adjust to match K_total
            diff = sum(provisional) - K_total
            if diff > 0:
                # reduce from the largest k_mu until total matches
                for _ in range(diff):
                    j = int(qml.numpy.argmax(qml.numpy.array(provisional)))
                    if provisional[j] > 1:
                        provisional[j] -= 1
            elif diff < 0:
                for _ in range(-diff):
                    j = int(qml.numpy.argmin(qml.numpy.array(provisional)))
                    if provisional[j] < len(pair_lists_per_mu[j]):
                        provisional[j] += 1
            for mu in range(self.R_eff):
                k_mu = provisional[mu]
                jastrow_pairs_per_mu.append(pair_lists_per_mu[mu][:k_mu])

        self.jastrow_pairs_per_mu: List[List[Tuple[int, int]]] = jastrow_pairs_per_mu

    # ------------------------
    # Circuit
    # ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LR-JAG ansatz circuit.

        Parameter ordering per layer ℓ:
          - XY angles β for each pair in xy_pairs_order (respecting color-group order)
          - Jastrow angles α_μ for μ = 1..R_eff (shared across S_μ)
          - Onsite phases γ_i for i = 0..N-1 (if enabled)
        """
        # Reference state
        self._prepare_hf_state()

        idx = 0
        N = self.n_spin_orbitals

        for _ in range(self.L):
            # A) XY mixers on screened pairs (edge-colored)
            for group in self.xy_color_groups:
                for (p, q) in group:
                    if p < 0 or q < 0 or p >= N or q >= N:
                        continue
                    beta = params[idx]
                    idx += 1
                    qml.IsingXX(phi=beta, wires=[p, q])
                    qml.IsingYY(phi=beta, wires=[p, q])

            # B) Low-rank Jastrow ZZ phases: shared α_μ across S_μ with coefficients c_p^μ c_q^μ
            for mu in range(self.R_eff):
                alpha_mu = params[idx]
                idx += 1
                c_mu = self.c_list[mu]
                pairs_mu = self.jastrow_pairs_per_mu[mu]
                if len(pairs_mu) == 0:
                    continue
                for (p, q) in pairs_mu:
                    coeff = float(c_mu[p]) * float(c_mu[q])
                    # IsingZZ(phi) = exp(-i phi/2 ZZ). We need exp(-i alpha_mu * coeff ZZ), so set phi = 2*alpha_mu*coeff
                    qml.IsingZZ(phi=2.0 * alpha_mu * coeff, wires=[p, q])

            # C) Onsite phases
            if self.onsite_phases:
                for w in range(self.n_qubits):
                    gamma = params[idx]
                    idx += 1
                    qml.RZ(phi=gamma, wires=w)

        # No measurement operations here; external VQE handles expectation values
