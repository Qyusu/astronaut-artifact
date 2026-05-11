from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Dict, List, Sequence, Tuple


class LRXJSNPlusAnsatz(BaseVQEAnsatz):
    """LR-XJ Swap-Network Compiled with Pair Micro-Layer and Bin Offsets (LRXJ-SN+).

    Implements a JW-friendly fermionic-swap-network (FSN) delivery of compiled XY interactions,
    commuting ZZ Jastrow terms, a grouped seniority-zero pair micro-layer, and optional on-site ZZ.

    Parameter layout per layer l (0-indexed):
        beta[0:R], alpha[0:R], delta_bin[0:D], kappa[0:G], [eta]

    Total params: n_params = L * (2R + D + G + (1 if include_onsite else 0)).

    Args:
        device: wrapped device
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        L: number of variational layers (default 2)
        R: low-rank coefficient count for XY/ZZ (default None -> min(6, ceil(log2(max(2, n_orb)))+1))
        D: number of distance/magnitude bins for XY offsets (default min(5, ceil(log2 N)))
        G: number of micro-layer groups (default None -> min(8, max(1, ceil(log2(max(2, n_orb))))))
        include_onsite: include on-site alpha-beta ZZ term with shared parameter per layer (default True)
        binning: 'quantile' or 'linear' for XY binning (default 'quantile')
        target_degree_zz: target average degree for ZZ sparsity (default 10)
        tau_xy: sparsification threshold for |theta_eff| in XY FSN (default 0.0 disables pruning)
        micro_before_jastrow: if True, apply micro-layer before ZZ Jastrow (default True)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        R: int | None = None,
        D: int | None = None,
        G: int | None = None,
        include_onsite: bool = True,
        binning: str = "quantile",
        target_degree_zz: int = 10,
        tau_xy: float = 0.0,
        micro_before_jastrow: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin: int = self.hamiltonian.get_spin_orbitals()
        n_elec: int = self.hamiltonian.get_electrons()
        self.n_orb: int = max(1, n_spin // 2)
        self._m: int = self.n_orb  # spin block offset (alpha [0..m-1], beta [m..2m-1])

        # Hyperparameters with defaults derived from system size
        if R is None:
            R = min(6, max(1, math.ceil(math.log2(max(2, self.n_orb))) + 1))
        if D is None:
            D = min(5, max(1, math.ceil(math.log2(max(2, self.n_orb)))))
        if G is None:
            G = min(8, max(1, math.ceil(math.log2(max(2, self.n_orb)))))
        self.L: int = max(1, int(L))
        self.R: int = max(1, int(R))
        self.D: int = max(1, int(D))
        self.G: int = max(1, int(G))
        self.include_onsite: bool = bool(include_onsite)
        self.binning: str = binning.lower()
        self.target_degree_zz: int = max(0, int(target_degree_zz))
        self.tau_xy: float = float(tau_xy)
        self.micro_before_jastrow: bool = bool(micro_before_jastrow)

        # Parameter count
        self.n_params: int = self.L * (2 * self.R + self.D + self.G + (1 if self.include_onsite else 0))

        # Precompute FSN schedule (position pairs per time slice)
        self._fsn_schedule: List[List[Tuple[int, int]]] = self._build_fsn_schedule(self.n_orb)

        # Precompute pair index sets and binning
        self._all_pairs_spatial: List[Tuple[int, int]] = [(p, q) for p in range(self.n_orb) for q in range(p + 1, self.n_orb)]
        self._xy_bins: Dict[Tuple[int, int], int] = self._build_bins(self._all_pairs_spatial)

        # Low-rank-like surrogate weight tables W^{xy}_k and W^{zz}_k based on distance decay
        self._Wxy: List[Dict[Tuple[int, int], float]] = self._build_rank_weights(self._all_pairs_spatial)
        self._Wzz: List[Dict[Tuple[int, int], float]] = self._build_rank_weights(self._all_pairs_spatial)

        # ZZ sparsity mask via target average degree heuristic
        self._zz_active_pairs: List[Tuple[int, int]] = self._select_zz_pairs(self._all_pairs_spatial)

        # Micro-layer groups from top-weight XY pairs (cumulative weight >= 0.8), grouped cyclically
        self._groups: List[List[Tuple[int, int]]] = self._build_micro_groups(self._all_pairs_spatial)

        # Store electrons for HF prep
        self._n_elec: int = max(0, min(self.n_qubits, n_elec))

    # ---------------------- helper builders ----------------------
    def _build_fsn_schedule(self, m: int) -> List[List[Tuple[int, int]]]:
        schedule: List[List[Tuple[int, int]]] = []
        if m <= 1:
            return schedule
        # Odd-even adjacent matchings over T = m - 1 rounds
        for t in range(m - 1):
            pairs: List[Tuple[int, int]] = []
            start = t % 2
            i = start
            while i + 1 < m:
                pairs.append((i, i + 1))
                i += 2
            schedule.append(pairs)
        return schedule

    def _build_bins(self, pairs: Sequence[Tuple[int, int]]) -> Dict[Tuple[int, int], int]:
        bins: Dict[Tuple[int, int], int] = {}
        if not pairs:
            return bins
        dvals = [abs(q - p) for (p, q) in pairs]
        if self.binning == "linear":
            max_d = max(1, max(dvals))
            for (p, q) in pairs:
                d = max(1, abs(q - p))
                b = min(self.D - 1, (d - 1) * self.D // max_d)
                bins[(p, q)] = int(b)
        else:
            # quantile-like
            sorted_pairs = sorted(pairs, key=lambda pq: abs(pq[1] - pq[0]))
            n = len(sorted_pairs)
            for r, pq in enumerate(sorted_pairs):
                b = min(self.D - 1, (r * self.D) // n)
                bins[pq] = int(b)
        return bins

    def _build_rank_weights(self, pairs: Sequence[Tuple[int, int]]) -> List[Dict[Tuple[int, int], float]]:
        tables: List[Dict[Tuple[int, int], float]] = []
        for k in range(self.R):
            tab: Dict[Tuple[int, int], float] = {}
            for (p, q) in pairs:
                d = abs(q - p)
                base = 1.0 / (1.0 + float(d))
                tab[(p, q)] = base ** (k + 1)
            tables.append(tab)
        return tables

    def _select_zz_pairs(self, pairs: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
        if not pairs:
            return []
        # Base magnitude proxy for ZZ coupling: sum_k Wzz_k
        mag: Dict[Tuple[int, int], float] = {}
        for pq in pairs:
            mag[pq] = sum(self._Wzz[k][pq] for k in range(self.R))
        # Choose threshold so that average degree ~ target_degree_zz
        values = sorted(set(mag.values()), reverse=True)
        if not values:
            return list(pairs)
        best_thr = 0.0
        best_err = float("inf")
        target = float(self.target_degree_zz)
        for thr in list(values) + [0.0]:
            deg_sum = 0
            for p in range(self.n_orb):
                deg = 0
                for q in range(self.n_orb):
                    if q == p:
                        continue
                    u, v = (p, q) if p < q else (q, p)
                    if (u, v) in mag and mag[(u, v)] >= thr:
                        deg += 1
                deg_sum += deg
            avg_deg = deg_sum / max(1, self.n_orb)
            err = abs(avg_deg - target)
            if err < best_err:
                best_err = err
                best_thr = thr
        active = [(p, q) for (p, q) in pairs if mag[(p, q)] >= best_thr]
        # Ensure at least nearest-neighbour pairs are included
        if not active:
            active = [(p, p + 1) for p in range(self.n_orb - 1)]
        return active

    def _build_micro_groups(self, pairs: Sequence[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        groups: List[List[Tuple[int, int]]] = [[] for _ in range(self.G)]
        if not pairs or self.G <= 0:
            return groups
        # Score pairs by XY weight magnitude proxy
        scores: List[Tuple[float, Tuple[int, int]]] = []
        total = 0.0
        for pq in pairs:
            s = sum(abs(self._Wxy[k][pq]) for k in range(self.R))
            scores.append((s, pq))
            total += s
        if total <= 0.0:
            return groups
        scores.sort(key=lambda x: x[0], reverse=True)
        # Select smallest top set reaching cumulative weight >= 0.8
        cum = 0.0
        selected: List[Tuple[int, int]] = []
        thresh = 0.80 * total
        for s, pq in scores:
            selected.append(pq)
            cum += s
            if cum >= thresh:
                break
        if not selected and scores:
            selected = [scores[0][1]]
        # Distribute cyclically with a soft cap per group
        s_max = max(1, math.ceil(self.n_orb / 8))
        g = 0
        for pq in selected:
            # place into next group with available capacity
            placed = False
            for _ in range(self.G):
                if len(groups[g]) < s_max:
                    groups[g].append(pq)
                    placed = True
                    g = (g + 1) % self.G
                    break
                g = (g + 1) % self.G
            if not placed:
                # all full by cap; still add to current g to avoid dropping
                groups[g].append(pq)
                g = (g + 1) % self.G
        return groups

    # ---------------------- circuit ----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Construct the LRXJ-SN+ ansatz.

        Args:
            params: flattened array of length n_params. For each layer l:
                beta[0:R], alpha[0:R], delta[0:D], kappa[0:G], [eta]
        """
        # Hartree-Fock reference: occupy first n_elec spin-orbitals under JW
        for w in range(self._n_elec):
            qml.PauliX(wires=w)

        idx = 0
        for _layer in range(self.L):
            beta = [params[idx + k] for k in range(self.R)]
            idx += self.R
            alpha = [params[idx + k] for k in range(self.R)]
            idx += self.R
            delta_bins = [params[idx + d] for d in range(self.D)]
            idx += self.D
            kappa = [params[idx + g] for g in range(self.G)]
            idx += self.G
            eta = 0.0
            if self.include_onsite:
                eta = params[idx]
                idx += 1

            # Helpers to compute effective angles
            def theta_eff(u: int, v: int):
                a, b = (u, v) if u < v else (v, u)
                val = 0.0
                for k in range(self.R):
                    val += beta[k] * self._Wxy[k][(a, b)]
                bidx = self._xy_bins.get((a, b), 0)
                val += delta_bins[bidx] if self.D > 0 else 0.0
                return val

            def gamma_eff(p: int, q: int):
                a, b = (p, q) if p < q else (q, p)
                val = 0.0
                for k in range(self.R):
                    val += alpha[k] * self._Wzz[k][(a, b)]
                return val

            # FSN XY pass (same schedule on alpha and beta sectors), includes fSWAPs
            perm: List[int] = list(range(self.n_orb))  # spatial orbital labels by position
            for pairs_pos in self._fsn_schedule:
                # apply interactions on current adjacencies
                for (i_pos, j_pos) in pairs_pos:
                    u = perm[i_pos]
                    v = perm[j_pos]
                    ang = theta_eff(u, v)
                    # avoid Python boolean on ArrayBox; mask below threshold if pruning is enabled
                    if self.tau_xy > 0.0:
                        ang = ang * qml.numpy.where(qml.numpy.abs(ang) >= self.tau_xy, 1.0, 0.0)
                    # alpha sector
                    ua = u
                    va = v
                    if ua < self.n_qubits and va < self.n_qubits:
                        qml.IsingXX(phi=-2.0 * ang, wires=[ua, va])
                        qml.IsingYY(phi=-2.0 * ang, wires=[ua, va])
                    # beta sector
                    ub = u + self._m
                    vb = v + self._m
                    if ub < self.n_qubits and vb < self.n_qubits:
                        qml.IsingXX(phi=-2.0 * ang, wires=[ub, vb])
                        qml.IsingYY(phi=-2.0 * ang, wires=[ub, vb])
                # perform fermionic swaps to propagate adjacency
                for (i_pos, j_pos) in pairs_pos:
                    u = perm[i_pos]
                    v = perm[j_pos]
                    # alpha fSWAP
                    ua = u
                    va = v
                    if ua < self.n_qubits and va < self.n_qubits:
                        qml.FermionicSWAP(phi=math.pi, wires=[ua, va])
                    # beta fSWAP
                    ub = u + self._m
                    vb = v + self._m
                    if ub < self.n_qubits and vb < self.n_qubits:
                        qml.FermionicSWAP(phi=math.pi, wires=[ub, vb])
                    # update permutation
                    perm[i_pos], perm[j_pos] = perm[j_pos], perm[i_pos]

            # Order of micro-layer and ZZ Jastrow
            if self.micro_before_jastrow:
                # Pair micro-layer groups
                for g in range(self.G):
                    kg = kappa[g]
                    # always apply; if exactly zero, angles are zero and gates are no-ops
                    for (p, q) in self._groups[g]:
                        pa = p
                        qa = q
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXX(phi=-2.0 * kg, wires=[pa, qa])
                            qml.IsingYY(phi=-2.0 * kg, wires=[pa, qa])
                        pb = p + self._m
                        qb = q + self._m
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXX(phi=-2.0 * kg, wires=[pb, qb])
                            qml.IsingYY(phi=-2.0 * kg, wires=[pb, qb])

            # ZZ Jastrow (commuting). Use sparsity-selected pairs.
            for (p, q) in self._zz_active_pairs:
                ge = gamma_eff(p, q)
                pa = p
                qa = q
                pb = p + self._m
                qb = q + self._m
                if pa < self.n_qubits and qa < self.n_qubits:
                    qml.IsingZZ(phi=-2.0 * ge, wires=[pa, qa])
                if pa < self.n_qubits and qb < self.n_qubits:
                    qml.IsingZZ(phi=-2.0 * ge, wires=[pa, qb])
                if pb < self.n_qubits and qa < self.n_qubits:
                    qml.IsingZZ(phi=-2.0 * ge, wires=[pb, qa])
                if pb < self.n_qubits and qb < self.n_qubits:
                    qml.IsingZZ(phi=-2.0 * ge, wires=[pb, qb])

            if not self.micro_before_jastrow:
                # Pair micro-layer groups after Jastrow
                for g in range(self.G):
                    kg = kappa[g]
                    # always apply; if exactly zero, angles are no-ops
                    for (p, q) in self._groups[g]:
                        pa = p
                        qa = q
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXX(phi=-2.0 * kg, wires=[pa, qa])
                            qml.IsingYY(phi=-2.0 * kg, wires=[pa, qa])
                        pb = p + self._m
                        qb = q + self._m
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXX(phi=-2.0 * kg, wires=[pb, qb])
                            qml.IsingYY(phi=-2.0 * kg, wires=[pb, qb])

            # On-site ZZ across spins per spatial orbital
            if self.include_onsite:
                for p in range(self.n_orb):
                    pa = p
                    pb = p + self._m
                    if pa < self.n_qubits and pb < self.n_qubits:
                        qml.IsingZZ(phi=-2.0 * eta, wires=[pa, pb])
