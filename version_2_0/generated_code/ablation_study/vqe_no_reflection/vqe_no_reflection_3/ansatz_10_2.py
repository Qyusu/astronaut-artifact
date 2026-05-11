from typing import cast, Dict, List, Tuple

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CKDSeedKSharedPD4(BaseVQEAnsatz):
    """CKD-Seed-kShared+PD4 ansatz.

    Chain-aware tail pair-density Jastrow {1,2,[4]}, no butterfly by default,
    and strictly shared |k|-parameters in clustered delocalizer. Number and Sz
    conserving, gradient-safe with mandatory NN-XY seed.

    Args:
        device (BaseDevice): target backend device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian descriptor
        mapping (str, optional): fermion-to-qubit mapping label ("bk" or "jw"). Default: "bk".
        delta_flo (int, optional): FLO degree cap per occupied orbital. Default: 3.
        delta_main (int, optional): main XY distance cap. Default: 3.
        delta_j (int, optional): Jastrow pair-distance cap. Default: 3.
        delta_pair (int, optional): pair-hopping matching degree cap. Default: 1.
        max_clusters (int, optional): max number of real-space clusters (<=3). Default: 3.
        init_scale (float, optional): metadata for recommended small-angle initialization. Default: 0.05.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "bk",
        delta_flo: int = 3,
        delta_main: int = 3,
        delta_j: int = 3,
        delta_pair: int = 1,
        max_clusters: int = 3,
        init_scale: float = 0.05,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = self.hamiltonian.get_electrons()
        self.M: int = max(0, self.n_qubits // 2)  # number of spatial orbitals

        # Hyperparameters
        self.mapping: str = mapping
        self.delta_flo: int = max(1, int(delta_flo))
        self.delta_main: int = max(1, int(delta_main))
        self.delta_j: int = max(1, int(delta_j))
        self.delta_pair: int = max(1, int(delta_pair))
        self.max_clusters: int = max(1, int(max_clusters))
        self.init_scale: float = float(init_scale)

        # HF filling info (interleaved spin ordering)
        self.n_occ_spin_orbs: int = int(min(self.n_qubits, self.n_electrons))
        self.n_occ_spatial: int = min(self.M, self.n_electrons // 2)

        # Build operator graphs and parameter layout
        self._build_graphs_and_counts()

    # ---------------------- helpers ----------------------
    def _a(self, p: int) -> int:
        return 2 * p

    def _b(self, p: int) -> int:
        return 2 * p + 1

    def _nn_pairs(self) -> List[Tuple[int, int]]:
        return [(p, p + 1) for p in range(self.M - 1)]

    def _pairs_at_distance(self, d: int) -> List[Tuple[int, int]]:
        if d <= 0:
            return []
        return [(p, p + d) for p in range(self.M - d)]

    def _ring_pairs_at_distance(self, d: int) -> List[Tuple[int, int]]:
        if self.M <= 1 or d <= 0:
            return []
        return [(p, (p + d) % self.M) for p in range(self.M)]

    def _cluster_partition(self) -> List[List[int]]:
        if self.M <= 1:
            return [list(range(self.M))]
        if self.M >= 8:
            K = min(3, self.max_clusters)
        elif self.M >= 4:
            K = min(2, self.max_clusters)
        else:
            K = 1
        sizes = [self.M // K] * K
        for i in range(self.M % K):
            sizes[i] += 1
        clusters: List[List[int]] = []
        s = 0
        for sz in sizes:
            clusters.append(list(range(s, s + sz)))
            s += sz
        return clusters

    def _build_graphs_and_counts(self) -> None:
        # FLO edges: per occupied orbital connect to s closest virtuals
        self.flo_edges: List[Tuple[int, int]] = []
        if self.n_occ_spatial > 0 and self.M - self.n_occ_spatial > 0:
            s = min(3, max(1, int(math.ceil(math.log2(max(2, self.M))))))
            for i in range(self.n_occ_spatial):
                virtuals = list(range(self.n_occ_spatial, self.M))
                virtuals.sort(key=lambda a: (abs(a - i), a))
                for a in virtuals[: min(self.delta_flo, s)]:
                    self.flo_edges.append((i, a))

        # Mandatory seed NN pairs
        self.seed_pairs: List[Tuple[int, int]] = self._nn_pairs()

        # Screened XY main graph O*: distances up to delta_main
        self.xy_pairs: List[Tuple[int, int]] = []
        for d in range(1, min(self.delta_main, max(0, self.M - 1)) + 1):
            self.xy_pairs.extend(self._pairs_at_distance(d))
        # XY safety: if empty or too small, augment with NN ring
        if len(self.xy_pairs) < 1 and self.M >= 2:
            self.xy_pairs = self._nn_pairs()

        # Jastrow graph J*: up to delta_j
        self.j_pairs: List[Tuple[int, int]] = []
        for d in range(1, min(self.delta_j, max(0, self.M - 1)) + 1):
            self.j_pairs.extend(self._pairs_at_distance(d))

        # Pair-hopping bins
        self.ph_bins_early: List[int] = [1] if self.M >= 2 else []
        self.long_chain: bool = self.M >= 5
        self.ph_bins_late: List[int] = [1, 2] if self.M >= 3 else ([1] if self.M >= 2 else [])
        if self.long_chain:
            self.ph_bins_late.append(4)

        # Clusters and boundary circulant chords
        self.clusters: List[List[int]] = self._cluster_partition()
        self.boundary_chords: List[int] = [1, 2] if self.M >= 3 else ([1] if self.M >= 2 else [])

        # Inter-cluster connectors (<=2 per cluster)
        self.xc_short: List[Tuple[int, int]] = []
        self.xc_long: List[Tuple[int, int]] = []
        K = len(self.clusters)
        if K >= 2:
            for c in range(K):
                cur = self.clusters[c]
                nxt = self.clusters[(c + 1) % K]
                if len(cur) >= 1 and len(nxt) >= 1:
                    self.xc_short.append((cur[-1], nxt[0]))
                if K >= 3:
                    nxt2 = self.clusters[(c + 2) % K]
                    if len(cur) >= 1 and len(nxt2) >= 1:
                        self.xc_long.append((cur[-1], nxt2[0]))
        # Deduplicate
        self.xc_short = list(dict.fromkeys(tuple(sorted(e)) for e in self.xc_short))
        self.xc_long = list(dict.fromkeys(tuple(sorted(e)) for e in self.xc_long))
        self.xc_short = [(a, b) for (a, b) in self.xc_short]
        self.xc_long = [(a, b) for (a, b) in self.xc_long]

        # Exchange micro-layer pairs: small set near center (<=2 pairs)
        self.ex_pairs: List[Tuple[int, int]] = []
        if self.M >= 2:
            center = self.M // 2
            candidates: List[Tuple[int, int]] = []
            for d in [1, 2]:
                for p in range(max(0, center - 2), min(self.M - d, center + 1)):
                    candidates.append((p, p + d))
            seen = set()
            for e in candidates:
                key = tuple(sorted(e))
                if key not in seen:
                    self.ex_pairs.append(e)
                    seen.add(key)
                if len(self.ex_pairs) >= min(2, max(0, self.M - 1)):
                    break

        # Tail pair-density Jastrow bins {1,2,[4]}
        self.pairJ_bins: List[int] = [1, 2] if self.M >= 3 else ([1] if self.M >= 2 else [])
        if self.long_chain:
            self.pairJ_bins.append(4)

        # ---------------- parameter counts ----------------
        n_flo = len(self.flo_edges)
        n_seed = 1
        n_xy1 = len(self.xy_pairs)
        n_pair1 = 1 if len(self.ph_bins_early) > 0 else 0
        n_j_lr_mu = self.M
        n_j_lr_nu = self.M
        n_xy2 = len(self.xy_pairs)
        n_kcluster = 6  # k1,k2, ek1,ek2, g1,g2
        n_xc = 2  # short, long
        n_nn = 1
        n_ex_bin = 1 if len(self.ex_pairs) > 0 else 0
        n_tail_pairJ = len(self.pairJ_bins)
        n_pair2 = len(self.ph_bins_late)

        self.param_layout: Dict[str, int] = {
            "flo": n_flo,
            "xy_seed": n_seed,
            "xy1": n_xy1,
            "pair1": n_pair1,
            "j_lr_mu": n_j_lr_mu,
            "j_lr_nu": n_j_lr_nu,
            "xy2": n_xy2,
            "kcluster": n_kcluster,
            "xc": n_xc,
            "nn": n_nn,
            "ex_bin": n_ex_bin,
            "tail_pairJ": n_tail_pairJ,
            "pair2": n_pair2,
        }
        self.n_params = sum(self.param_layout.values())

    # ---------------- gate primitives ----------------
    def _apply_xy(self, p: int, q: int, angle: float) -> None:
        qa, qb = self._a(p), self._a(q)
        qma, qmb = self._b(p), self._b(q)
        if qa != qb:
            qml.IsingXY(phi=angle, wires=(qa, qb))
        if qma != qmb:
            qml.IsingXY(phi=angle, wires=(qma, qmb))

    def _apply_double_excitation_pair_hop(self, p: int, q: int, weight: float) -> None:
        if self.n_qubits < 4:
            return
        qml.FermionicDoubleExcitation(weight=weight, wires1=(self._a(p), self._b(p)), wires2=(self._a(q), self._b(q)))

    def _apply_orbital_rotation(self, i: int, a: int, phi: float) -> None:
        if i == a:
            return
        qml.OrbitalRotation(phi=phi, wires=[self._a(i), self._a(a), self._b(i), self._b(a)])

    def _apply_zz(self, u: int, v: int, phi: float) -> None:
        # Implement exp(-i phi Z_u Z_v)
        if u == v:
            return
        qml.CNOT(wires=(u, v))
        qml.RZ(phi=2.0 * phi, wires=v)
        qml.CNOT(wires=(u, v))

    # ---------------- circuit ----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """CKD-Seed-kShared+PD4 circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,).
        """
        # Prepare |HF> in interleaved spin ordering
        for w in range(self.n_occ_spin_orbs):
            qml.X(wires=w)

        idx = 0

        def take(k: int) -> List[float]:
            nonlocal idx
            if k <= 0:
                return []
            out = params[idx : idx + k]
            idx += k
            # Avoid casting to Python float to preserve autodiff types (e.g., ArrayBox)
            return list(out)

        # 1) U_FLO(ϑ)
        for (edge, ang) in zip(self.flo_edges, take(self.param_layout["flo"])):
            i, a = edge
            self._apply_orbital_rotation(i=i, a=a, phi=ang)

        # 2) U_XY^seed(λ_seed), two-color schedule
        lam_seed = take(self.param_layout["xy_seed"])  # [lambda_seed]
        if len(lam_seed) == 1 and self.M >= 2:
            lam = lam_seed[0]
            for p in range(0, self.M - 1, 2):
                self._apply_xy(p, p + 1, lam)
            for p in range(1, self.M - 1, 2):
                self._apply_xy(p, p + 1, lam)

        # 3) U_XY^(1)(Θ(1))
        for (pair, ang) in zip(self.xy_pairs, take(self.param_layout["xy1"])):
            p, q = pair
            self._apply_xy(p, q, ang)

        # 4) U_pair^(1)(η(1)) on d=1 (thin)
        etas1 = take(self.param_layout["pair1"])  # [eta_d1] if applicable
        if len(etas1) == 1 and 1 in self.ph_bins_early:
            eta = etas1[0]
            for p in range(0, self.M - 1, 2):
                self._apply_double_excitation_pair_hop(p, p + 1, eta)

        # 5) U_J^lr(μ,ν): per-orbital mu,nu -> pair ZZs
        mu = take(self.param_layout["j_lr_mu"])  # length M
        nu = take(self.param_layout["j_lr_nu"])  # length M
        if len(mu) == self.M and len(nu) == self.M:
            for (p, q) in self.j_pairs:
                mupq = mu[p] + mu[q]
                nupq = nu[p] + nu[q]
                phi_same = 0.25 * (mupq + nupq)
                phi_cross = 0.25 * (mupq - nupq)
                self._apply_zz(self._a(p), self._a(q), phi_same)
                self._apply_zz(self._b(p), self._b(q), phi_same)
                self._apply_zz(self._a(p), self._b(q), phi_cross)
                self._apply_zz(self._b(p), self._a(q), phi_cross)

        # 6) U_XY^(2)(Θ(2))
        for (pair, ang) in zip(self.xy_pairs, take(self.param_layout["xy2"])):
            p, q = pair
            self._apply_xy(p, q, ang)

        # 7) U_k^Cluster(κ,η_k,γ), strict global |k|-sharing (proxy)
        kparams = take(self.param_layout["kcluster"])  # [k1,k2, ek1,ek2, g1,g2]
        if len(kparams) == 6:
            k1, k2, ek1, ek2, g1, g2 = kparams
            # Intra-cluster XY and pair-transport with shared angles
            for c in self.clusters:
                if len(c) >= 2:
                    for i in range(len(c) - 1):
                        self._apply_xy(c[i], c[i + 1], k1)
                if len(c) >= 3:
                    for i in range(len(c) - 2):
                        self._apply_xy(c[i], c[i + 2], k2)
                if len(c) >= 2 and not qml.math.isclose(ek1, 0.0):
                    for i in range(len(c) - 1):
                        self._apply_double_excitation_pair_hop(c[i], c[i + 1], ek1)
                if len(c) >= 3 and not qml.math.isclose(ek2, 0.0):
                    for i in range(len(c) - 2):
                        self._apply_double_excitation_pair_hop(c[i], c[i + 2], ek2)
            # Boundary circulant U_circ with chords {1,2}
            for d, g in zip(self.boundary_chords, [g1, g2][: len(self.boundary_chords)]):
                for (p, q) in self._ring_pairs_at_distance(d):
                    if p != q:
                        self._apply_xy(p, q, g)

        # 8) U_XY^xc(λ_xc^{(1)},λ_xc^{(2)})
        lambdaxc = take(self.param_layout["xc"])  # [lam_short, lam_long]
        if len(lambdaxc) == 2:
            lam_s, lam_l = lambdaxc
            for (p, q) in self.xc_short:
                self._apply_xy(p, q, lam_s)
            for (p, q) in self.xc_long:
                self._apply_xy(p, q, lam_l)

        # 9) U_XY^NN(λ)
        lam_nn = take(self.param_layout["nn"])  # [lambda]
        if len(lam_nn) == 1 and self.M >= 2:
            lam = lam_nn[0]
            for p in range(0, self.M - 1, 2):
                self._apply_xy(p, p + 1, lam)
            for p in range(1, self.M - 1, 2):
                self._apply_xy(p, p + 1, lam)

        # 10a) U_EX^bin(χ): proxy via same-spin XY
        chi = take(self.param_layout["ex_bin"])  # [chi] if ex_pairs exist
        if len(chi) == 1:
            ch = chi[0]
            for (p, q) in self.ex_pairs:
                self._apply_xy(p, q, ch)

        # 10b) U_J^pair,tail(ξ_{1},ξ_{2},[ξ_{4}]): proxy via cross-spin ZZs
        xis = take(self.param_layout["tail_pairJ"])  # per distance bin
        for d, xi in zip(self.pairJ_bins, xis):
            for (p, q) in self._pairs_at_distance(d):
                self._apply_zz(self._a(p), self._b(q), 0.25 * xi)
                self._apply_zz(self._b(p), self._a(q), 0.25 * xi)

        # 11) U_pair^(2)(η(2)) over all present bins, two-color matching per bin
        etas2 = take(self.param_layout["pair2"])  # per distance bin
        for d, eta in zip(self.ph_bins_late, etas2):
            for start in [0, 1]:
                for p in range(start, self.M - d, 2):
                    q = p + d
                    self._apply_double_excitation_pair_hop(p, q, eta)

        return
