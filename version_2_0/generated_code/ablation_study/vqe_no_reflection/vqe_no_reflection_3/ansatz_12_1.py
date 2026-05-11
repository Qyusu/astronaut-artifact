from typing import cast, List, Tuple

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class Circ2dSeed2XY2PHMinTail(BaseVQEAnsatz):
    """Circ-2dSeed-2XY-2PH-MinTail (Fermi-compiled, k-free)

    Particle-number and Sz-preserving ansatz composed of:
      - Screened FLO-like single-excitation Givens (occupied->virtual, alpha/beta tied)
      - Two-distance XY seeds (NN/NNN)
      - Two screened XY layers with per-pair angles
      - Thin early and full late pair-hopping (double excitation) in distance bins
      - Low-rank spin-resolved Jastrow on sparse pairs
      - Circulant (power-of-two distances) XY layer per distance
      - Late NN XY booster
      - Optional minimal diagonal/exchange tails (gated by flags)

    Notes:
      - Uses spatial-orbital indexing with wires ordered (1α,1β, …, Mα,Mβ).
      - Compiles fermionic mixers via number-conserving gates (Single/DoubleExcitation) with α/β tied.
      - All sets are built from geometry-agnostic heuristics due to missing integral access.
      - HF state is prepared from the electron count reported by the Hamiltonian.

    Args:
        device (BaseDevice): target device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        mapping (str, optional): fermion-to-qubit mapping label ("bk" or "jw"). Kept for API completeness.
        periodic (bool, optional): if True, circulant and distance-based layers use ring topology; else open chain.
        flo_s_max (int | None, optional): max virtuals per occupied in FLO screening. If None, set to min(3, ceil(log2 M)).
        delta_main (int, optional): degree cap per orbital for screened XY pair set O*. Default 3.
        delta_flo (int, optional): degree cap per occupied for FLO edges. Default 3.
        delta_j (int, optional): degree cap per orbital for sparse Jastrow pairs. Default 3.
        include_ex_tail (bool, optional): include late exchange tail block. Default False.
        include_pair_jastrow_tail (bool, optional): include pair-density Jastrow tail on NN bin. Default False.

    Example:
        Initialize and call as a VQE ansatz. Trainable params are provided by the optimizer.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "bk",
        periodic: bool = True,
        flo_s_max: int | None = None,
        delta_main: int = 3,
        delta_flo: int = 3,
        delta_j: int = 3,
        include_ex_tail: bool = False,
        include_pair_jastrow_tail: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.n_electrons = int(self.hamiltonian.get_electrons())
        # spatial orbitals M from spin-orbital count; ignore odd tail wire if any
        self.M = max(1, self.n_qubits // 2)

        # Hyperparameters
        self.mapping = mapping.lower().strip()
        self.periodic = bool(periodic)
        self.delta_main = int(max(1, delta_main))
        self.delta_flo = int(max(1, delta_flo))
        self.delta_j = int(max(1, delta_j))
        self.include_ex_tail = bool(include_ex_tail)
        self.include_pair_jastrow_tail = bool(include_pair_jastrow_tail)

        if flo_s_max is None:
            if self.M <= 1:
                self.flo_s_max = 1
            else:
                self.flo_s_max = min(3, int(math.ceil(math.log2(self.M))))
        else:
            self.flo_s_max = int(max(1, flo_s_max))

        # Wire helpers for alpha/beta spins under (pα,pβ) ordering
        def w_alpha(p: int) -> int:
            return 2 * p

        def w_beta(p: int) -> int:
            return 2 * p + 1

        self.w_alpha = w_alpha
        self.w_beta = w_beta

        # Build distance-based spatial pairs
        def pairs_at_distance(d: int, periodic: bool) -> List[Tuple[int, int]]:
            ps: List[Tuple[int, int]] = []
            if self.M <= 1 or d <= 0:
                return ps
            if periodic:
                # ring with unique unordered pairs
                for p in range(self.M):
                    q = (p + d) % self.M
                    if p < q:
                        ps.append((p, q))
                    elif d * 2 == self.M and q < p:
                        # avoid double counting for antipodal distance in even rings
                        continue
            else:
                for p in range(self.M - d):
                    ps.append((p, p + d))
            return ps

        # Helper to cap degree per orbital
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

        # HF occupancy assumptions (closed shell typical). Prepare HF later via PauliX.
        self.n_occ_spatial = max(0, min(self.M, self.n_electrons // 2))

        # 1) FLO-like screened occupied->virtual pairs (alpha/beta tied)
        flo_pairs: List[Tuple[int, int]] = []
        nvirt = max(0, self.M - self.n_occ_spatial)
        if nvirt > 0 and self.n_occ_spatial > 0:
            s = min(self.flo_s_max, self.delta_flo, nvirt)
            # Greedy: for each occupied i, choose first s virtuals (deterministic fallback)
            for i in range(self.n_occ_spatial):
                used = 0
                for k in range(s):
                    a = self.n_occ_spatial + k
                    if a < self.M and (i, a) not in flo_pairs:
                        flo_pairs.append((i, a))
                        used += 1
                    if used >= self.delta_flo:
                        break
        # If no virtuals, fallback to short-range occ-occ mixing for safety (degree-capped)
        if not flo_pairs and self.n_occ_spatial > 1:
            cand = pairs_at_distance(1, periodic=False)
            flo_pairs = degree_capped_pairs([p for p in cand if p[0] < self.n_occ_spatial and p[1] < self.n_occ_spatial], self.delta_flo)
        self.flo_pairs = flo_pairs

        # 2) Two-distance fermionic seeds (NN and NNN) on spin chains
        # Build seed edges; parameters are shared (one angle per distance)
        nn_pairs_spatial = pairs_at_distance(1, periodic=False)
        nnn_pairs_spatial = pairs_at_distance(2, periodic=False)
        self.seed_nn_edges_alpha = [(w_alpha(p), w_alpha(q)) for (p, q) in nn_pairs_spatial]
        self.seed_nn_edges_beta = [(w_beta(p), w_beta(q)) for (p, q) in nn_pairs_spatial]
        self.seed_nnn_edges_alpha = [(w_alpha(p), w_alpha(q)) for (p, q) in nnn_pairs_spatial]
        self.seed_nnn_edges_beta = [(w_beta(p), w_beta(q)) for (p, q) in nnn_pairs_spatial]
        self.include_seed_nn = len(self.seed_nn_edges_alpha) + len(self.seed_nn_edges_beta) > 0
        self.include_seed_nnn = len(self.seed_nnn_edges_alpha) + len(self.seed_nnn_edges_beta) > 0

        # 3) Screened XY set O*: degree-capped by distances [1,2,4]
        ostar_candidates: List[Tuple[int, int]] = []
        for d in [1, 2, 4]:
            ostar_candidates.extend(pairs_at_distance(d, periodic=False))
        # unique order-preserving
        seen = set()
        ostar_candidates = [p for p in ostar_candidates if not (p in seen or seen.add(p))]
        self.o_star_pairs = degree_capped_pairs(ostar_candidates, self.delta_main)
        # Safety: ensure at least one pair if possible
        if not self.o_star_pairs and self.M > 1:
            self.o_star_pairs = pairs_at_distance(1, periodic=False)[:1]

        # 4) Pair-hopping bins (early thin: shortest only; late: all D)
        self.ph_short_bins: List[int] = []
        if self.M > 1:
            if pairs_at_distance(1, periodic=False):
                self.ph_short_bins.append(1)

        # 5) Sparse Jastrow pairs (degree-capped, distances [1,2,4])
        j_candidates: List[Tuple[int, int]] = []
        for d in [1, 2, 4]:
            j_candidates.extend(pairs_at_distance(d, periodic=False))
        self.jastrow_pairs = degree_capped_pairs(j_candidates, self.delta_j)

        # 7) Circulant distances D = {1,2,4,...}
        circ_distances: List[int] = []
        if self.M >= 2:
            max_pow = int(math.floor(math.log2(self.M))) if self.M > 1 else 0
            for k in range(max_pow + 1):
                d = 2**k
                if d >= self.M:
                    continue
                if pairs_at_distance(d, periodic=self.periodic):
                    circ_distances.append(d)
            if 1 not in circ_distances and pairs_at_distance(1, periodic=self.periodic):
                circ_distances.insert(0, 1)
            # optional add M/2 chord for even M
            if self.periodic and self.M % 2 == 0:
                d_half = self.M // 2
                if d_half not in circ_distances and pairs_at_distance(d_half, periodic=True):
                    circ_distances.append(d_half)
        self.circ_distances = circ_distances

        # 8) Late NN XY booster present?
        self.nn_booster_edges_alpha = self.seed_nn_edges_alpha
        self.nn_booster_edges_beta = self.seed_nn_edges_beta
        self.include_nn_booster = len(self.nn_booster_edges_alpha) + len(self.nn_booster_edges_beta) > 0

        # 9) Tails
        # Exchange tail small set at distance 2 if available (two pairs max)
        self.ex_tail_pairs: List[Tuple[int, int]] = []
        if self.include_ex_tail and self.M > 2:
            ex_cand = pairs_at_distance(2, periodic=False)
            if not ex_cand:
                ex_cand = pairs_at_distance(1, periodic=False)
            self.ex_tail_pairs = ex_cand[:2]
        # Pair-density Jastrow tail on d=1
        self.pair_jastrow_tail_pairs: List[Tuple[int, int]] = []
        if self.include_pair_jastrow_tail and self.M > 1:
            self.pair_jastrow_tail_pairs = pairs_at_distance(1, periodic=False)

        # 10) Late pair-hopping bins across all circulant distances
        self.ph_all_bins: List[int] = []
        for d in self.circ_distances:
            if pairs_at_distance(d, periodic=self.periodic):
                self.ph_all_bins.append(d)

        # Count parameters in the chosen structure (in the order they are consumed)
        n_params = 0
        # FLO: per selected (i->a)
        n_params += len(self.flo_pairs)
        # Seeds: NN and NNN shared angles
        if self.include_seed_nn:
            n_params += 1
        if self.include_seed_nnn:
            n_params += 1
        # XY(1): per O* pair
        n_params += len(self.o_star_pairs)
        # Pair-hopping early: one per short distance bin
        n_params += len(self.ph_short_bins)
        # Jastrow: 2*M if any pair is present
        if len(self.jastrow_pairs) > 0:
            n_params += 2 * self.M
        # XY(2): per O* pair
        n_params += len(self.o_star_pairs)
        # Circulant: one per distance
        n_params += len(self.circ_distances)
        # NN booster: shared angle
        if self.include_nn_booster:
            n_params += 1
        # Tails
        if self.include_ex_tail and len(self.ex_tail_pairs) > 0:
            n_params += 1
        if self.include_pair_jastrow_tail and len(self.pair_jastrow_tail_pairs) > 0:
            n_params += 1
        # Pair-hopping late: one per distance bin
        n_params += len(self.ph_all_bins)

        self.n_params = n_params

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the Circ-2dSeed-2XY-2PH-MinTail ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself. Access by indices.
        """
        # Prepare Hartree-Fock state in (pα, pβ, ...) ordering
        ne = int(self.n_electrons)
        for w in range(min(ne, self.n_qubits)):
            qml.PauliX(wires=w)

        pidx = 0

        # 1) U_FLO: alpha/beta tied single-excitation Givens for occupied->virtual pairs
        for (p, q) in self.flo_pairs:
            th = params[pidx]
            pidx += 1
            wa = self.w_alpha(p)
            wb = self.w_alpha(q)
            if max(wa, wb) < self.n_qubits:
                qml.SingleExcitation(phi=th, wires=[wa, wb])
            wa = self.w_beta(p)
            wb = self.w_beta(q)
            if max(wa, wb) < self.n_qubits:
                qml.SingleExcitation(phi=th, wires=[wa, wb])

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
            wa = self.w_alpha(p)
            wb = self.w_alpha(q)
            if max(wa, wb) < self.n_qubits:
                qml.SingleExcitation(phi=th, wires=[wa, wb])
            wa = self.w_beta(p)
            wb = self.w_beta(q)
            if max(wa, wb) < self.n_qubits:
                qml.SingleExcitation(phi=th, wires=[wa, wb])

        # 4) U_pair^(1): thin pair-hopping on shortest bins (shared per distance)
        for d in self.ph_short_bins:
            eta = params[pidx]
            pidx += 1
            # all spatial pairs at distance d
            for (p, q) in [(pi, pj) for (pi, pj) in [(i, i + d) for i in range(max(0, self.M - d))]]:
                wa, wb = self.w_alpha(p), self.w_beta(p)
                wc, wd = self.w_alpha(q), self.w_beta(q)
                if max(wa, wb, wc, wd) < self.n_qubits:
                    qml.DoubleExcitation(phi=eta, wires=[wa, wb, wc, wd])

        # 5) U_J^lr: sparse low-rank spin-resolved Jastrow
        if len(self.jastrow_pairs) > 0:
            # per-orbital additive parameters
            mus = [params[pidx + k] for k in range(self.M)]
            pidx += self.M
            nus = [params[pidx + k] for k in range(self.M)]
            pidx += self.M
            for (p, q) in self.jastrow_pairs:
                kappa = mus[p] + mus[q]
                lamb = nus[p] + nus[q]
                # Apply ZZ couplings approximating exp(-i (coeff) n_i n_j)
                # Using IsingZZ(phi) = exp(i phi/2 Z_i Z_j) -> set phi = -coeff/2 for the ZZ part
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

        # 6) U_XY^(2): second XY layer per O* pair (alpha/beta tied)
        for (p, q) in self.o_star_pairs:
            th = params[pidx]
            pidx += 1
            wa = self.w_alpha(p)
            wb = self.w_alpha(q)
            if max(wa, wb) < self.n_qubits:
                qml.SingleExcitation(phi=th, wires=[wa, wb])
            wa = self.w_beta(p)
            wb = self.w_beta(q)
            if max(wa, wb) < self.n_qubits:
                qml.SingleExcitation(phi=th, wires=[wa, wb])

        # 7) U_circ: circulant mixer per distance (alpha/beta tied, shared angle per distance)
        for d in self.circ_distances:
            gamma_d = params[pidx]
            pidx += 1
            # build pairs for the chosen topology
            if self.periodic:
                # ring unique pairs p<q
                pairs = []
                for p in range(self.M):
                    q = (p + d) % self.M
                    if p < q:
                        pairs.append((p, q))
                    elif d * 2 == self.M:
                        continue
            else:
                pairs = [(p, p + d) for p in range(max(0, self.M - d))]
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
            # SU(2) exchange approximated by extra XY on a tiny screened set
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
                # pair-density Jastrow on NN bin (shared angle)
                for (i, j) in [
                    (self.w_alpha(p), self.w_alpha(q)),
                    (self.w_beta(p), self.w_beta(q)),
                    (self.w_alpha(p), self.w_beta(q)),
                    (self.w_beta(p), self.w_alpha(q)),
                ]:
                    if max(i, j) < self.n_qubits:
                        qml.IsingZZ(phi=-xi1 / 2.0, wires=[i, j])

        # 10) U_pair^(2): late pair-hopping on all bins (shared per distance)
        for d in self.ph_all_bins:
            eta2 = params[pidx]
            pidx += 1
            if self.periodic:
                # use open pairs for compactness (pair-hopping with wrap is optional)
                pairs = [(p, p + d) for p in range(max(0, self.M - d))]
            else:
                pairs = [(p, p + d) for p in range(max(0, self.M - d))]
            for (p, q) in pairs:
                wa, wb = self.w_alpha(p), self.w_beta(p)
                wc, wd = self.w_alpha(q), self.w_beta(q)
                if max(wa, wb, wc, wd) < self.n_qubits:
                    qml.DoubleExcitation(phi=eta2, wires=[wa, wb, wc, wd])

        # End of circuit
        return None
