from typing import cast, List, Tuple, Optional

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class Circ2dSeed2XY2PHMinTailAdaptiveCircs(BaseVQEAnsatz):
    """Circ-2dSeed-2XY-2PH-MinTail+AdaptiveCircs (Fermi-compiled, gradient-pruned chords)

    Number- and Sz-conserving ansatz composed of:
      1) Screened FLO single-excitation Givens (occ->vir, alpha/beta tied)
      2) Two-distance seeds (NN, NNN)
      3) Screened XY layer (per-pair angles)
      4) Thin early pair-hopping on shortest bin
      5) Sparse low-rank spin-resolved Jastrow
      6) Second XY layer
      7) Adaptive circulant mixer (top-K distances; heuristic ranking by locality)
      8) Late NN XY booster
      9) Optional minimal diagonal tails (exchange, pair-density Jastrow)
     10) Late pair-hopping on all selected bins

    Defaults favor accuracy using small-distance emphasis, degree capping, and
    power-of-two chord selections truncated by K=ceil(log2(M)).

    Args:
        device: target device
        hamiltonian: molecular Hamiltonian
        mapping: "bk" or "jw" (kept for API completeness; mixers are number-conserving)
        periodic: if True, circulant/topology uses ring; else open chain
        flo_s_max: max virtuals per occupied in FLO screening (None -> min(3, ceil(log2 M)))
        delta_main: degree cap per orbital for screened XY set O* (default 3)
        delta_flo: degree cap per occupied for FLO edges (default 3)
        delta_j: degree cap per orbital for sparse Jastrow pairs (default 3)
        include_ex_tail: include late exchange tail block (default False)
        include_pair_jastrow_tail: include pair-density Jastrow tail on NN bin (default False)
        adapt_mode: selection mode for circulant distances: "heuristic" (default) or "fixed"
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "bk",
        periodic: bool = True,
        flo_s_max: Optional[int] = None,
        delta_main: int = 3,
        delta_flo: int = 3,
        delta_j: int = 3,
        include_ex_tail: bool = False,
        include_pair_jastrow_tail: bool = False,
        adapt_mode: str = "heuristic",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        self.n_electrons = int(self.hamiltonian.get_electrons())
        self.M = max(1, self.n_qubits // 2)  # spatial orbitals

        # Hyperparameters
        self.mapping = mapping.lower().strip()
        self.periodic = bool(periodic)
        self.delta_main = int(max(1, delta_main))
        self.delta_flo = int(max(1, delta_flo))
        self.delta_j = int(max(1, delta_j))
        self.include_ex_tail = bool(include_ex_tail)
        self.include_pair_jastrow_tail = bool(include_pair_jastrow_tail)
        self.adapt_mode = adapt_mode.lower().strip()

        # Derived defaults
        if flo_s_max is None:
            self.flo_s_max = 1 if self.M <= 1 else min(3, int(math.ceil(math.log2(self.M))))
        else:
            self.flo_s_max = int(max(1, flo_s_max))

        # Wire helpers for alpha/beta spins under (pα, pβ) ordering
        def w_alpha(p: int) -> int:
            return 2 * p

        def w_beta(p: int) -> int:
            return 2 * p + 1

        self.w_alpha = w_alpha
        self.w_beta = w_beta

        # Helper: pairs at a given spatial distance d
        def pairs_at_distance(d: int, periodic: bool) -> List[Tuple[int, int]]:
            ps: List[Tuple[int, int]] = []
            if self.M <= 1 or d <= 0:
                return ps
            if periodic:
                # ring topology with unique unordered pairs
                for p in range(self.M):
                    q = (p + d) % self.M
                    if p < q:
                        ps.append((p, q))
                    elif d * 2 == self.M:
                        # avoid double counting antipodal distance
                        continue
            else:
                for p in range(self.M - d):
                    ps.append((p, p + d))
            return ps

        # Helper: degree capped selection
        def degree_capped_pairs(candidates: List[Tuple[int, int]], cap: int) -> List[Tuple[int, int]]:
            if cap <= 0:
                return []
            deg = [0] * self.M
            sel: List[Tuple[int, int]] = []
            for (p, q) in candidates:
                if deg[p] < cap and deg[q] < cap:
                    sel.append((p, q))
                    deg[p] += 1
                    deg[q] += 1
            return sel

        # Occupancies for HF
        self.n_occ_spatial = max(0, min(self.M, self.n_electrons // 2))

        # 1) FLO screened occupied->virtual pairs (alpha/beta tied)
        flo_pairs: List[Tuple[int, int]] = []
        nvirt = max(0, self.M - self.n_occ_spatial)
        if nvirt > 0 and self.n_occ_spatial > 0:
            s = min(self.flo_s_max, self.delta_flo, nvirt)
            for i in range(self.n_occ_spatial):
                used = 0
                for k in range(s):
                    a = self.n_occ_spatial + k
                    if a < self.M and (i, a) not in flo_pairs:
                        flo_pairs.append((i, a))
                        used += 1
                    if used >= self.delta_flo:
                        break
        # safety fallback if no virt
        if not flo_pairs and self.n_occ_spatial > 1:
            cand = pairs_at_distance(1, periodic=False)
            flo_pairs = degree_capped_pairs([p for p in cand if p[0] < self.n_occ_spatial and p[1] < self.n_occ_spatial], self.delta_flo)
        self.flo_pairs = flo_pairs

        # 2) Two-distance seeds (open-chain NN and NNN; shared angles)
        nn_pairs_spatial = pairs_at_distance(1, periodic=False)
        nnn_pairs_spatial = pairs_at_distance(2, periodic=False)
        self.seed_nn_edges_alpha = [(w_alpha(p), w_alpha(q)) for (p, q) in nn_pairs_spatial]
        self.seed_nn_edges_beta = [(w_beta(p), w_beta(q)) for (p, q) in nn_pairs_spatial]
        self.seed_nnn_edges_alpha = [(w_alpha(p), w_alpha(q)) for (p, q) in nnn_pairs_spatial]
        self.seed_nnn_edges_beta = [(w_beta(p), w_beta(q)) for (p, q) in nnn_pairs_spatial]
        self.include_seed_nn = len(self.seed_nn_edges_alpha) + len(self.seed_nn_edges_beta) > 0
        self.include_seed_nnn = len(self.seed_nnn_edges_alpha) + len(self.seed_nnn_edges_beta) > 0

        # 3) Screened XY set O*: combine distances [1,2,4], degree-capped
        ostar_candidates: List[Tuple[int, int]] = []
        for d in [1, 2, 4]:
            ostar_candidates.extend(pairs_at_distance(d, periodic=False))
        # keep order and unique
        seen = set()
        tmp: List[Tuple[int, int]] = []
        for pr in ostar_candidates:
            if pr not in seen:
                seen.add(pr)
                tmp.append(pr)
        self.o_star_pairs = degree_capped_pairs(tmp, self.delta_main)
        # XY-safety: ensure at least 2 edges by augmenting NN ring if available
        if len(self.o_star_pairs) < 2 and self.M > 2:
            ring = pairs_at_distance(1, periodic=True)
            for pr in ring:
                if pr not in self.o_star_pairs:
                    self.o_star_pairs.append(pr)
                if len(self.o_star_pairs) >= 2:
                    break
        elif not self.o_star_pairs and self.M > 1:
            nn = pairs_at_distance(1, periodic=False)
            if nn:
                self.o_star_pairs = [nn[0]]

        # 4) Pair-hopping bins (early thin: shortest only)
        self.ph_short_bins: List[int] = []
        if self.M > 1 and pairs_at_distance(1, periodic=False):
            self.ph_short_bins.append(1)

        # 5) Sparse Jastrow pairs (degree-capped, distances [1,2,4])
        j_candidates: List[Tuple[int, int]] = []
        for d in [1, 2, 4]:
            j_candidates.extend(pairs_at_distance(d, periodic=False))
        self.jastrow_pairs = degree_capped_pairs(j_candidates, self.delta_j)

        # 7) Adaptive circulant distances
        # Candidates D0 = {1,2,4,...,2^floor(log2 M)} (+ M/2 if even, ring only)
        circ_candidates: List[int] = []
        if self.M >= 2:
            max_pow = int(math.floor(math.log2(self.M))) if self.M > 1 else 0
            for k in range(max_pow + 1):
                d = 2**k
                if d < self.M:
                    circ_candidates.append(d)
            if self.periodic and self.M % 2 == 0:
                d_half = self.M // 2
                if d_half not in circ_candidates and d_half < self.M:
                    circ_candidates.append(d_half)
        # Heuristic ranking: prefer smaller distances and those with more pairs
        def circ_score(d: int) -> float:
            npairs = len(pairs_at_distance(d, periodic=self.periodic))
            if npairs == 0:
                return -1.0
            # higher score for small d, scale by number of pairs
            return float(npairs) / float(d)

        K = max(1, int(math.ceil(math.log2(self.M)))) if self.M > 1 else 1
        if self.adapt_mode not in {"heuristic", "fixed"}:
            self.adapt_mode = "heuristic"
        if self.adapt_mode == "heuristic":
            ranked = sorted(circ_candidates, key=lambda d: (-circ_score(d), d))
            circ_distances = ranked[:K] if ranked else []
            # safety fallbacks
            if not circ_distances:
                circ_distances = [d for d in [1, 2] if d in circ_candidates]
            if 1 not in circ_distances and 1 in circ_candidates:
                circ_distances = [1] + [d for d in circ_distances if d != 1]
        else:
            # fixed: take first K in ascending order
            circ_distances = [d for d in sorted(circ_candidates)[:K]]
            if 1 not in circ_distances and 1 in circ_candidates:
                circ_distances.insert(0, 1)
        self.circ_distances = circ_distances

        # 8) Late NN XY booster edges (reuse NN seeds)
        self.nn_booster_edges_alpha = self.seed_nn_edges_alpha
        self.nn_booster_edges_beta = self.seed_nn_edges_beta
        self.include_nn_booster = len(self.nn_booster_edges_alpha) + len(self.nn_booster_edges_beta) > 0

        # 9) Tails (optional, gated by flags)
        self.ex_tail_pairs: List[Tuple[int, int]] = []
        if self.include_ex_tail and self.M > 2:
            ex_cand = pairs_at_distance(2, periodic=False)
            if not ex_cand:
                ex_cand = pairs_at_distance(1, periodic=False)
            self.ex_tail_pairs = ex_cand[:2]
        self.pair_jastrow_tail_pairs: List[Tuple[int, int]] = []
        if self.include_pair_jastrow_tail and self.M > 1:
            self.pair_jastrow_tail_pairs = pairs_at_distance(1, periodic=False)

        # 10) Late pair-hopping bins across all selected circulant distances
        self.ph_all_bins: List[int] = []
        for d in self.circ_distances:
            if len(pairs_at_distance(d, periodic=self.periodic)) > 0:
                self.ph_all_bins.append(d)

        # Count parameters (in consumption order)
        n_params = 0
        # FLO
        n_params += len(self.flo_pairs)
        # Seeds shared angles
        if self.include_seed_nn:
            n_params += 1
        if self.include_seed_nnn:
            n_params += 1
        # XY(1)
        n_params += len(self.o_star_pairs)
        # Pair-hopping early
        n_params += len(self.ph_short_bins)
        # Jastrow: per-orbital additive params only if pairs exist
        if len(self.jastrow_pairs) > 0:
            n_params += 2 * self.M
        # XY(2)
        n_params += len(self.o_star_pairs)
        # Circulant: one per selected distance
        n_params += len(self.circ_distances)
        # NN booster shared angle
        if self.include_nn_booster:
            n_params += 1
        # Tails
        if self.include_ex_tail and len(self.ex_tail_pairs) > 0:
            n_params += 1
        if self.include_pair_jastrow_tail and len(self.pair_jastrow_tail_pairs) > 0:
            n_params += 1
        # Pair-hopping late
        n_params += len(self.ph_all_bins)

        self.n_params = n_params

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the Circ-2dSeed-2XY-2PH-MinTail+AdaptiveCircs ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself. Access by indices.
        """
        # Prepare Hartree-Fock reference |HF> in (pα, pβ, ...) ordering
        ne = int(self.n_electrons)
        for w in range(min(ne, self.n_qubits)):
            qml.X(wires=w)

        pidx = 0

        # 1) U_FLO: alpha/beta tied single-excitation Givens for occ->vir pairs
        for (p, q) in self.flo_pairs:
            theta = params[pidx]
            pidx += 1
            wa, wb = self.w_alpha(p), self.w_alpha(q)
            if max(wa, wb) < self.n_qubits:
                qml.SingleExcitation(phi=theta, wires=[wa, wb])
            wa, wb = self.w_beta(p), self.w_beta(q)
            if max(wa, wb) < self.n_qubits:
                qml.SingleExcitation(phi=theta, wires=[wa, wb])

        # 2) U_seed2d: NN and NNN seeds (shared angles)
        if self.include_seed_nn:
            lam1 = params[pidx]
            pidx += 1
            for (i, j) in self.seed_nn_edges_alpha:
                if max(i, j) < self.n_qubits:
                    qml.SingleExcitation(phi=lam1, wires=[i, j])
            for (i, j) in self.seed_nn_edges_beta:
                if max(i, j) < self.n_qubits:
                    qml.SingleExcitation(phi=lam1, wires=[i, j])
        if self.include_seed_nnn:
            lam2 = params[pidx]
            pidx += 1
            for (i, j) in self.seed_nnn_edges_alpha:
                if max(i, j) < self.n_qubits:
                    qml.SingleExcitation(phi=lam2, wires=[i, j])
            for (i, j) in self.seed_nnn_edges_beta:
                if max(i, j) < self.n_qubits:
                    qml.SingleExcitation(phi=lam2, wires=[i, j])

        # 3) U_XY^(1): per-pair angles on O* (alpha/beta tied)
        for (p, q) in self.o_star_pairs:
            th = params[pidx]
            pidx += 1
            wa, wb = self.w_alpha(p), self.w_alpha(q)
            if max(wa, wb) < self.n_qubits:
                qml.SingleExcitation(phi=th, wires=[wa, wb])
            wa, wb = self.w_beta(p), self.w_beta(q)
            if max(wa, wb) < self.n_qubits:
                qml.SingleExcitation(phi=th, wires=[wa, wb])

        # 4) U_pair^(1): thin pair-hopping on shortest bins (shared per distance)
        for d in self.ph_short_bins:
            eta = params[pidx]
            pidx += 1
            for p in range(self.M - d):
                q = p + d
                wa, wb = self.w_alpha(p), self.w_beta(p)
                wc, wd = self.w_alpha(q), self.w_beta(q)
                if max(wa, wb, wc, wd) < self.n_qubits:
                    qml.DoubleExcitation(phi=eta, wires=[wa, wb, wc, wd])

        # 5) U_J^lr: sparse low-rank spin-resolved Jastrow (additive per orbital)
        if len(self.jastrow_pairs) > 0:
            mus = [params[pidx + k] for k in range(self.M)]
            pidx += self.M
            nus = [params[pidx + k] for k in range(self.M)]
            pidx += self.M
            for (p, q) in self.jastrow_pairs:
                kappa = mus[p] + mus[q]
                lamb = nus[p] + nus[q]
                # alpha-alpha and beta-beta with (kappa + lamb)
                for (i, j) in [
                    (self.w_alpha(p), self.w_alpha(q)),
                    (self.w_beta(p), self.w_beta(q)),
                ]:
                    if max(i, j) < self.n_qubits:
                        qml.IsingZZ(phi=-(kappa + lamb) / 2.0, wires=[i, j])
                # alpha-beta and beta-alpha with (kappa - lamb)
                for (i, j) in [
                    (self.w_alpha(p), self.w_beta(q)),
                    (self.w_beta(p), self.w_alpha(q)),
                ]:
                    if max(i, j) < self.n_qubits:
                        qml.IsingZZ(phi=-(kappa - lamb) / 2.0, wires=[i, j])

        # 6) U_XY^(2): second XY layer on O*
        for (p, q) in self.o_star_pairs:
            th2 = params[pidx]
            pidx += 1
            wa, wb = self.w_alpha(p), self.w_alpha(q)
            if max(wa, wb) < self.n_qubits:
                qml.SingleExcitation(phi=th2, wires=[wa, wb])
            wa, wb = self.w_beta(p), self.w_beta(q)
            if max(wa, wb) < self.n_qubits:
                qml.SingleExcitation(phi=th2, wires=[wa, wb])

        # 7) U_circ^adaptive: circulant mixer per selected distance (shared gamma per distance)
        for d in self.circ_distances:
            gamma_d = params[pidx]
            pidx += 1
            # build spatial pairs for the chosen topology
            if self.periodic:
                pairs: List[Tuple[int, int]] = []
                for p in range(self.M):
                    q = (p + d) % self.M
                    if p < q:
                        pairs.append((p, q))
                    elif d * 2 == self.M:
                        continue
            else:
                pairs = [(p, p + d) for p in range(self.M - d)]
            for (p, q) in pairs:
                wa, wb = self.w_alpha(p), self.w_alpha(q)
                if max(wa, wb) < self.n_qubits:
                    qml.SingleExcitation(phi=gamma_d, wires=[wa, wb])
                wa, wb = self.w_beta(p), self.w_beta(q)
                if max(wa, wb) < self.n_qubits:
                    qml.SingleExcitation(phi=gamma_d, wires=[wa, wb])

        # 8) U_XY^NN booster (shared angle)
        if self.include_nn_booster:
            lam = params[pidx]
            pidx += 1
            for (i, j) in self.nn_booster_edges_alpha:
                if max(i, j) < self.n_qubits:
                    qml.SingleExcitation(phi=lam, wires=[i, j])
            for (i, j) in self.nn_booster_edges_beta:
                if max(i, j) < self.n_qubits:
                    qml.SingleExcitation(phi=lam, wires=[i, j])

        # 9) Minimal tails (optional)
        if self.include_ex_tail and len(self.ex_tail_pairs) > 0:
            chi = params[pidx]
            pidx += 1
            for (p, q) in self.ex_tail_pairs:
                wa, wb = self.w_alpha(p), self.w_alpha(q)
                if max(wa, wb) < self.n_qubits:
                    qml.SingleExcitation(phi=chi, wires=[wa, wb])
                wa, wb = self.w_beta(p), self.w_beta(q)
                if max(wa, wb) < self.n_qubits:
                    qml.SingleExcitation(phi=chi, wires=[wa, wb])
        if self.include_pair_jastrow_tail and len(self.pair_jastrow_tail_pairs) > 0:
            xi1 = params[pidx]
            pidx += 1
            for (p, q) in self.pair_jastrow_tail_pairs:
                for (i, j) in [
                    (self.w_alpha(p), self.w_alpha(q)),
                    (self.w_beta(p), self.w_beta(q)),
                    (self.w_alpha(p), self.w_beta(q)),
                    (self.w_beta(p), self.w_alpha(q)),
                ]:
                    if max(i, j) < self.n_qubits:
                        qml.IsingZZ(phi=-xi1 / 2.0, wires=[i, j])

        # 10) U_pair^(2): late pair-hopping on all selected bins (shared per distance)
        for d in self.ph_all_bins:
            eta2 = params[pidx]
            pidx += 1
            pairs = [(p, p + d) for p in range(self.M - d)]
            for (p, q) in pairs:
                wa, wb = self.w_alpha(p), self.w_beta(p)
                wc, wd = self.w_alpha(q), self.w_beta(q)
                if max(wa, wb, wc, wd) < self.n_qubits:
                    qml.DoubleExcitation(phi=eta2, wires=[wa, wb, wc, wd])

        return None
