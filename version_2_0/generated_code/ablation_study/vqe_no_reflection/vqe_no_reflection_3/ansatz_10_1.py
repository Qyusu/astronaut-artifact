from typing import cast, Dict, List, Tuple

import math
import warnings
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

# Suppress NumPy 2.0 __array_wrap__ deprecation warnings (upstream issue)
warnings.filterwarnings(
    "ignore",
    message=r"__array_wrap__ must accept context and return_scalar",
    category=DeprecationWarning,
)


class CKDSeedKShared(BaseVQEAnsatz):
    """CKD-Seed-kShared ansatz.

    A gradient-safe, number- and Sz-preserving clustered dual-basis-inspired ansatz
    with mandatory NN-XY seed, screened XY/pair layers, low-rank Jastrow, optional
    butterfly pair-hopping for long chains, clustered delocalizer with globally
    shared |k|-like parameters, lightweight diagonal tail, and late consolidation.

    Defaults are designed to give robust accuracy across small molecules while
    keeping O(N)–O(N log N) parameters/gates and independence from device size.

    Args:
        device (BaseDevice): target backend device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian descriptor
        mapping (str, optional): fermion-to-qubit mapping label ("bk" or "jw").
            Kept for compatibility; the circuit here uses qubit-native gates.
            Default: "bk".
        delta_flo (int, optional): FLO degree cap per occupied orbital. Default: 3.
        delta_main (int, optional): main XY distance cap. Default: 3.
        delta_j (int, optional): Jastrow pair-distance cap. Default: 3.
        delta_pair (int, optional): pair-hopping matching degree cap. Default: 1.
        enable_butterfly_if_long (bool, optional): enable butterfly pair-hopping
            only when chain is long (M >= 5). Default: True.
        max_clusters (int, optional): max number of real-space clusters (<=3 by design).
            Default: 3.
        init_scale (float, optional): recommended small-angle initialization scale.
            Not used to set params (optimizer provides them) but kept as metadata.
            Default: 0.05.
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
        enable_butterfly_if_long: bool = True,
        max_clusters: int = 3,
        init_scale: float = 0.05,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_electrons: int = self.hamiltonian.get_electrons()
        # For chemistry, n_qubits equals number of spin orbitals; assume even
        self.M: int = max(0, self.n_qubits // 2)  # number of spatial orbitals

        # Hyperparameters
        self.mapping: str = mapping
        self.delta_flo: int = max(1, int(delta_flo))
        self.delta_main: int = max(1, int(delta_main))
        self.delta_j: int = max(1, int(delta_j))
        self.delta_pair: int = max(1, int(delta_pair))
        self.enable_butterfly_if_long: bool = bool(enable_butterfly_if_long)
        self.max_clusters: int = max(1, int(max_clusters))
        self.init_scale: float = float(init_scale)

        # Derived electron counts for HF prep (interleaved alpha/beta ordering)
        # Fill lowest spin orbitals in order (1α,1β,2α,2β,...)
        self.n_occ_spin_orbs: int = int(min(self.n_qubits, self.n_electrons))
        self.n_occ_spatial: int = min(self.M, self.n_electrons // 2)

        # Precompute operator graphs and parameter counts
        self._build_graphs_and_counts()

    # ---------------------- helper indexers and builders ----------------------
    def _a(self, p: int) -> int:
        """Alpha spin wire for spatial orbital p (0-based)."""
        return 2 * p

    def _b(self, p: int) -> int:
        """Beta spin wire for spatial orbital p (0-based)."""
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
        # Circulant ring with chord d
        return [(p, (p + d) % self.M) for p in range(self.M)]

    def _cluster_partition(self) -> List[List[int]]:
        if self.M <= 1:
            return [list(range(self.M))]
        # Choose up to 3 clusters, roughly balanced contiguous blocks
        if self.M >= 8:
            K = min(3, self.max_clusters)
        elif self.M >= 4:
            K = min(2, self.max_clusters)
        else:
            K = 1
        sizes = [self.M // K] * K
        for i in range(self.M % K):
            sizes[i] += 1
        clusters = []
        start = 0
        for s in sizes:
            clusters.append(list(range(start, start + s)))
            start += s
        return clusters

    def _build_graphs_and_counts(self) -> None:
        # Build FLO edges: per occupied orbital i, connect to s closest virtuals
        self.flo_edges: List[Tuple[int, int]] = []  # (i_occ, a_vir) in spatial indices
        if self.n_occ_spatial > 0 and self.M - self.n_occ_spatial > 0:
            s = min(3, max(1, int(math.ceil(math.log2(max(2, self.M))))))
            for i in range(self.n_occ_spatial):
                virtuals = list(range(self.n_occ_spatial, self.M))
                # choose s closest by spatial distance |a - i|
                virtuals.sort(key=lambda a: (abs(a - i), a))
                chosen = virtuals[:s]
                # degree cap per occupied orbital already enforced by slicing
                for a in chosen[: self.delta_flo]:
                    self.flo_edges.append((i, a))
        # Mandatory seed NN pairs
        self.seed_pairs: List[Tuple[int, int]] = self._nn_pairs()

        # Screened XY main graph O*: distances up to delta_main
        self.xy_pairs: List[Tuple[int, int]] = []
        for d in range(1, min(self.delta_main, max(0, self.M - 1)) + 1):
            self.xy_pairs.extend(self._pairs_at_distance(d))

        # Jastrow graph J*: up to delta_j
        self.j_pairs: List[Tuple[int, int]] = []
        for d in range(1, min(self.delta_j, max(0, self.M - 1)) + 1):
            self.j_pairs.extend(self._pairs_at_distance(d))

        # Pair-hopping bins
        # Early thin: only d=1
        self.ph_bins_early: List[int] = [1] if self.M >= 2 else []
        # Late consolidation: d in {1,2} and optionally 4 for long chains
        self.long_chain: bool = self.M >= 5
        self.ph_bins_late: List[int] = [1, 2] if self.M >= 3 else ([1] if self.M >= 2 else [])
        if self.long_chain:
            self.ph_bins_late.append(4)

        # Butterfly enablement
        self.enable_butterfly: bool = self.enable_butterfly_if_long and self.long_chain

        # Cluster partition and boundary circulant chords
        self.clusters: List[List[int]] = self._cluster_partition()
        self.boundary_chords: List[int] = [1, 2] if self.M >= 3 else ([1] if self.M >= 2 else [])

        # Inter-cluster connectors (<=2 per cluster): short and (optional) long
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
        # De-duplicate
        self.xc_short = list(dict.fromkeys(tuple(sorted(e)) for e in self.xc_short))
        self.xc_long = list(dict.fromkeys(tuple(sorted(e)) for e in self.xc_long))
        self.xc_short = [(a, b) for (a, b) in self.xc_short]
        self.xc_long = [(a, b) for (a, b) in self.xc_long]

        # Exchange micro-layer set: tiny screened set near center, up to 2 pairs
        self.ex_pairs: List[Tuple[int, int]] = []
        if self.M >= 2:
            center = self.M // 2
            candidates = []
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

        # Tail pair-density Jastrow bins D_pd: {1,2} (+4 if long)
        self.pairJ_bins: List[int] = [1, 2] if self.M >= 3 else ([1] if self.M >= 2 else [])
        if self.long_chain:
            self.pairJ_bins.append(4)

        # ---------------------------- parameter counts ----------------------------
        n_flo = len(self.flo_edges)
        n_seed = 1
        n_xy1 = len(self.xy_pairs)
        n_pair1 = 1 if len(self.ph_bins_early) > 0 else 0
        n_j_lr = 2 * self.M  # mu_p and nu_p per spatial orbital
        n_xy2 = len(self.xy_pairs)
        n_bf = 1 if self.enable_butterfly else 0
        n_kcluster = 6  # kappa1, kappa2, eta_k1, eta_k2, gamma1, gamma2
        n_xc = 2  # short and long connectors (may be unused if empty)
        n_nn = 1
        n_ex_bin = 1 if len(self.ex_pairs) > 0 else 0
        n_tail_pairJ = len(self.pairJ_bins)
        n_pair2 = len(self.ph_bins_late)

        self.param_layout: Dict[str, int] = {
            "flo": n_flo,
            "xy_seed": n_seed,
            "xy1": n_xy1,
            "pair1": n_pair1,
            "j_lr_mu": self.M,
            "j_lr_nu": self.M,
            "xy2": n_xy2,
            "bf": n_bf,
            "kcluster": n_kcluster,
            "xc": n_xc,
            "nn": n_nn,
            "ex_bin": n_ex_bin,
            "tail_pairJ": n_tail_pairJ,
            "pair2": n_pair2,
        }
        self.n_params = sum(self.param_layout.values())

    # ---------------------------- gate primitives ----------------------------
    def _apply_xy(self, p: int, q: int, angle: float) -> None:
        # Apply XY on both spins for spatial pair (p,q)
        qa = self._a(p)
        qb = self._a(q)
        qma = self._b(p)
        qmb = self._b(q)
        if qa != qb:
            qml.IsingXY(phi=angle, wires=(qa, qb))
        if qma != qmb:
            qml.IsingXY(phi=angle, wires=(qma, qmb))

    def _apply_double_excitation_pair_hop(self, p: int, q: int, weight: float) -> None:
        # Singlet pair transport between spatial orbitals p and q
        if self.n_qubits < 4:
            return
        w1 = (self._a(p), self._b(p))
        w2 = (self._a(q), self._b(q))
        # PennyLane 0.39.0: pass angle positionally and a flat list of 4 wires
        qml.FermionicDoubleExcitation(weight, wires=[w1[0], w1[1], w2[0], w2[1]])

    def _apply_orbital_rotation(self, i: int, a: int, phi: float) -> None:
        # Spin-adapted FLO (alpha/beta tied)
        if i == a:
            return
        wires = [self._a(i), self._a(a), self._b(i), self._b(a)]
        qml.OrbitalRotation(phi=phi, wires=wires)

    def _apply_zz(self, u: int, v: int, phi: float) -> None:
        # exp(-i phi Z_u Z_v)
        if u == v:
            return
        qml.CNOT(wires=(u, v))
        qml.RZ(phi=2.0 * phi, wires=v)
        qml.CNOT(wires=(u, v))

    # ---------------------------- circuit definition ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the CKD-Seed-kShared ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,).
                The optimizer updates this in-place; do not reassign.
        """
        # 0) Prepare HF reference |HF> in interleaved spin ordering
        for w in range(self.n_occ_spin_orbs):
            qml.X(wires=w)

        idx = 0
        # Utility to consume parameters
        def take(count: int) -> List[float]:
            nonlocal idx
            if count <= 0:
                return []
            sl = params[idx : idx + count]
            idx += count
            # Preserve autodiff types; avoid casting to Python float
            return [x for x in sl]

        # 1) U_FLO(ϑ): screened occ<->vir orbital rotations, alpha/beta tied
        thetas_flo = take(self.param_layout["flo"])  # per selected (i,a)
        for (edge, ang) in zip(self.flo_edges, thetas_flo):
            i, a = edge
            self._apply_orbital_rotation(i=i, a=a, phi=ang)

        # 2) U_XY^seed(λ_seed): mandatory NN-XY seed (two-color schedule)
        lam_seed = take(self.param_layout["xy_seed"])  # [lambda_seed]
        if len(lam_seed) == 1 and self.M >= 2:
            lam = lam_seed[0]
            # color 0: pairs with left index even
            for p in range(0, self.M - 1, 2):
                self._apply_xy(p, p + 1, lam)
            # color 1: pairs with left index odd
            for p in range(1, self.M - 1, 2):
                self._apply_xy(p, p + 1, lam)

        # 3) U_XY^(1)(Θ(1)): screened XY with per-pair angles on O*
        thetas_xy1 = take(self.param_layout["xy1"])  # per-pair
        for (pair, ang) in zip(self.xy_pairs, thetas_xy1):
            p, q = pair
            self._apply_xy(p, q, ang)

        # 4) U_pair^(1)(η(1)): early thin singlet pair-hopping restricted to d=1
        etas1 = take(self.param_layout["pair1"])  # [eta_d1] if applicable
        if len(etas1) == 1 and 1 in self.ph_bins_early:
            eta = etas1[0]
            # Use a non-overlapping matching (even starts)
            for p in range(0, self.M - 1, 2):
                self._apply_double_excitation_pair_hop(p, p + 1, eta)

        # 5) U_J^lr(μ,ν): spin-resolved low-rank Jastrow (diagonal ZZ-style)
        # Parameters are per-orbital: mu_p, nu_p
        mu = take(self.param_layout["j_lr_mu"])  # length M
        nu = take(self.param_layout["j_lr_nu"])  # length M
        if len(mu) == self.M and len(nu) == self.M:
            for (p, q) in self.j_pairs:
                mupq = mu[p] + mu[q]
                nupq = nu[p] + nu[q]
                # same-spin terms: +(mu + nu)/4
                phi_same = 0.25 * (mupq + nupq)
                # cross-spin terms: +(mu - nu)/4
                phi_cross = 0.25 * (mupq - nupq)
                # same-spin ZZ: (pα,qα), (pβ,qβ)
                self._apply_zz(self._a(p), self._a(q), phi_same)
                self._apply_zz(self._b(p), self._b(q), phi_same)
                # cross-spin ZZ: (pα,qβ), (pβ,qα)
                self._apply_zz(self._a(p), self._b(q), phi_cross)
                self._apply_zz(self._b(p), self._a(q), phi_cross)

        # 6) U_XY^(2)(Θ(2)): second screened XY layer on O*
        thetas_xy2 = take(self.param_layout["xy2"])  # per-pair
        for (pair, ang) in zip(self.xy_pairs, thetas_xy2):
            p, q = pair
            self._apply_xy(p, q, ang)

        # 7) Optional U_pair^bf(d=1)(η_bf): enabled only for long chains
        etabf = take(self.param_layout["bf"])  # [eta_bf] if enabled
        if self.enable_butterfly and len(etabf) == 1:
            eta_bf = etabf[0]
            # Apply on all NN with two-color schedule to mimic d=1 butterfly
            for p in range(0, self.M - 1, 2):
                self._apply_double_excitation_pair_hop(p, p + 1, eta_bf)
            for p in range(1, self.M - 1, 2):
                self._apply_double_excitation_pair_hop(p, p + 1, eta_bf)

        # 8) U_k^Cluster(κ,η_k,γ): clustered delocalizer with global |k|-sharing (proxy)
        # We approximate with intra-cluster XY at distances 1,2 (κ1,κ2),
        # intra-cluster pair-hopping at distances 1,2 (η_k1,η_k2), then boundary circulant XY with chords {1,2} (γ1,γ2)
        kparams = take(self.param_layout["kcluster"])  # [k1,k2, ek1,ek2, g1,g2]
        if len(kparams) == 6:
            k1, k2, ek1, ek2, g1, g2 = kparams
            # Intra-cluster XY
            for c in self.clusters:
                if len(c) >= 2:
                    # d=1
                    for i in range(len(c) - 1):
                        self._apply_xy(c[i], c[i + 1], k1)
                    # d=2
                    for i in range(len(c) - 2):
                        self._apply_xy(c[i], c[i + 2], k2)
                # Intra-cluster pair transport (d=1,2)
                if len(c) >= 2 and ek1 != 0.0:
                    for i in range(len(c) - 1):
                        self._apply_double_excitation_pair_hop(c[i], c[i + 1], ek1)
                if len(c) >= 3 and ek2 != 0.0:
                    for i in range(len(c) - 2):
                        self._apply_double_excitation_pair_hop(c[i], c[i + 2], ek2)
            # Boundary circulant with chords D={1,2}
            for d, g in zip(self.boundary_chords, [g1, g2][: len(self.boundary_chords)]):
                for (p, q) in self._ring_pairs_at_distance(d):
                    if p != q:
                        self._apply_xy(p, q, g)

        # 9) U_XY^xc: inter-cluster XY connector ring (two shared angles)
        lambdaxc = take(self.param_layout["xc"])  # [lam_short, lam_long]
        if len(lambdaxc) == 2:
            lam_s, lam_l = lambdaxc
            for (p, q) in self.xc_short:
                self._apply_xy(p, q, lam_s)
            for (p, q) in self.xc_long:
                self._apply_xy(p, q, lam_l)

        # 10) U_XY^NN(λ): late NN-XY booster (two-color depth)
        lam_nn = take(self.param_layout["nn"])  # [lambda]
        if len(lam_nn) == 1 and self.M >= 2:
            lam = lam_nn[0]
            for p in range(0, self.M - 1, 2):
                self._apply_xy(p, p + 1, lam)
            for p in range(1, self.M - 1, 2):
                self._apply_xy(p, p + 1, lam)

        # 11a) U_EX^bin(χ): SU(2) exchange micro-layer (proxy via XY on same-spin)
        chi = take(self.param_layout["ex_bin"])  # [chi] if ex_pairs non-empty
        if len(chi) == 1:
            ch = chi[0]
            for (p, q) in self.ex_pairs:
                self._apply_xy(p, q, ch)

        # 11b) U_J^pair,tail(ξ_d): pair-density tail Jastrow (proxy via ZZ cross terms)
        xis = take(self.param_layout["tail_pairJ"])  # per distance bin
        for d, xi in zip(self.pairJ_bins, xis):
            for (p, q) in self._pairs_at_distance(d):
                # Cross-spin ZZs encourage/penalize simultaneous pairing
                self._apply_zz(self._a(p), self._b(q), 0.25 * xi)
                self._apply_zz(self._b(p), self._a(q), 0.25 * xi)

        # 12) U_pair^(2)(η(2)): late singlet pair-hopping using all bins
        etas2 = take(self.param_layout["pair2"])  # per distance bin
        for d, eta in zip(self.ph_bins_late, etas2):
            # Apply two-color matching to avoid collisions
            for start in [0, 1]:
                for p in range(start, self.M - d, 2):
                    q = p + d
                    self._apply_double_excitation_pair_hop(p, q, eta)

        # Safety: all params consumed
        # (Do not add measurements here.)
        return
