from typing import cast, Dict, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class KSharedSXCompactAnsatz(BaseVQEAnsatz):
    """kShared-SX-Compact: Shared-|k| Delocalizer, Distance-Binned Spin-Exchange, Dual Seeds (conditional NNN),
    Split Pair-Hopping, and Tails Off by Default.

    Number-preserving, Sz-preserving ansatz for n=2M wires (interleaved spin ordering: 1α,1β,...,Mα,Mβ).

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* accessors used)
        mapping (str, optional): 'BK' or 'JW' label (exposed; the circuit uses spin-adapted qubit templates). Defaults to 'BK'.
        cluster_size (int, optional): target spatial-orbital cluster size for the delocalizer. Defaults to 6.
        main_max_range (int, optional): maximum spatial distance in main XY layers. Defaults to 2.
        max_pair_bin_early (int, optional): maximum distance bin for early pair hopping. Defaults to 1.
        max_pair_bin_late (int, optional): maximum distance bin for late pair hopping. Defaults to 2.
        include_ring_edges (bool, optional): include wrap-around edges in NN layers for ring-like mixing. Defaults to True.
        ffft_angle (float, optional): fixed butterfly angle for proxy FFFT mixing inside clusters. Defaults to math.pi/4.
        enable_tails (bool, optional): enable minimal tail layers (Jastrow/exchange). Defaults to False.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "BK",
        cluster_size: int = 6,
        main_max_range: int = 2,
        max_pair_bin_early: int = 1,
        max_pair_bin_late: int = 2,
        include_ring_edges: bool = True,
        ffft_angle: float = math.pi / 4,
        enable_tails: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        # Ensure the ansatz does not reference wires beyond the device
        if self.n_spin_orb > self.n_qubits:
            self.n_spin_orb = self.n_qubits
        self.n_electrons: int = self.hamiltonian.get_active_electrons()
        if not isinstance(self.n_electrons, int) or self.n_electrons <= 0:
            self.n_electrons = self.hamiltonian.get_electrons()
        # Use the minimum available to guarantee 2*M <= n_qubits
        self.M: int = max(1, min(self.n_spin_orb, self.n_qubits) // 2)

        # hyperparameters
        self.mapping: str = mapping
        self.cluster_size: int = max(1, int(cluster_size))
        self.main_max_range: int = max(1, int(main_max_range)) if self.M > 1 else 0
        self.max_pair_bin_early: int = max(0, int(max_pair_bin_early)) if self.M > 1 else 0
        self.max_pair_bin_late: int = max(0, int(max_pair_bin_late)) if self.M > 1 else 0
        self.include_ring_edges: bool = bool(include_ring_edges)
        self.ffft_angle: float = float(ffft_angle)
        self.enable_tails: bool = bool(enable_tails)

        # spin-orbital wire helpers (interleaved ordering)
        self.alpha = lambda p: 2 * p
        self.beta = lambda p: 2 * p + 1

        # precompute connectivity, clusters, and bins
        self._build_topology()

        # parameter layout (flat vector):
        # FLO | seed | XY1 | seed2 (conditional) | pair1-bins | SX-bins | XY2 | kappa(|k|) | eta_k(|k|) | boundary(2) | xc(1) | NN | pair2-bins | tails(if enabled)
        self.param_slices: Dict[str, Tuple[int, int]] = {}
        start = 0

        # FLO
        flo_count = len(self.flo_pairs)
        self.param_slices["flo"] = (start, start + flo_count)
        start += flo_count

        # seed (NN, shared)
        seed_count = 1 if len(self.seed_pairs_nn) > 0 else 0
        self.param_slices["seed"] = (start, start + seed_count)
        start += seed_count

        # XY(1) per-pair
        xy1_count = len(self.main_pairs)
        self.param_slices["xy1"] = (start, start + xy1_count)
        start += xy1_count

        # conditional NNN seed2 (shared)
        seed2_count = 1 if (self.apply_seed2 and len(self.seed_pairs_nnn) > 0) else 0
        self.param_slices["seed2"] = (start, start + seed2_count)
        start += seed2_count

        # early pair-hopping (per distance bin)
        pair1_count = len(self.pair_bins_early)
        self.param_slices["pair1"] = (start, start + pair1_count)
        start += pair1_count

        # spin-exchange micro-layer (distance-binned shared)
        sx_count = len(self.sx_bins)
        self.param_slices["sx"] = (start, start + sx_count)
        start += sx_count

        # XY(2) per-pair
        xy2_count = len(self.main_pairs)
        self.param_slices["xy2"] = (start, start + xy2_count)
        start += xy2_count

        # k-space shared |k| bins (kappa, eta_k)
        self.param_slices["kappa"] = (start, start + self.k_bins)
        start += self.k_bins
        self.param_slices["eta_k"] = (start, start + self.k_bins)
        start += self.k_bins

        # boundary circulant (gamma1, gamma2)
        boundary_count = 2 if self.M >= 2 else 0
        self.param_slices["boundary"] = (start, start + boundary_count)
        start += boundary_count

        # inter-cluster connectors (single shared angle if >1 cluster)
        xc_count = 1 if self.num_clusters > 1 and (len(self.connector_pairs_len1) + len(self.connector_pairs_len2) > 0) else 0
        self.param_slices["xc"] = (start, start + xc_count)
        start += xc_count

        # late NN booster (shared)
        nn_count = 1 if len(self.nn_pairs) > 0 else 0
        self.param_slices["nn"] = (start, start + nn_count)
        start += nn_count

        # late pair-hopping (per distance bin)
        pair2_count = len(self.pair_bins_late)
        self.param_slices["pair2"] = (start, start + pair2_count)
        start += pair2_count

        # tails (default off). Minimal: Jastrow d=1 (xi1) and optional tiny exchange (chi)
        tails_count = 2 if self.enable_tails else 0
        self.param_slices["tails"] = (start, start + tails_count)
        start += tails_count

        self.n_params = start

    def _build_topology(self) -> None:
        M = self.M
        # occupied spatial orbitals in HF
        occ_sp = max(0, min(M, self.n_electrons // 2))

        # FLO pairs (screened nearest s virtuals)
        s = min(3, max(1, math.ceil(math.log2(M))) if M > 1 else 1)
        self.flo_pairs: List[Tuple[int, int]] = []
        if occ_sp > 0 and occ_sp < M:
            for i in range(occ_sp):
                for a in range(occ_sp, min(M, occ_sp + s)):
                    self.flo_pairs.append((i, a))
        if len(self.flo_pairs) == 0 and occ_sp > 0 and occ_sp < M:
            for i in range(occ_sp):
                self.flo_pairs.append((i, occ_sp))

        # Seed pairs (NN ring)
        self.seed_pairs_nn: List[Tuple[int, int]] = []
        if M >= 2:
            for p in range(M - 1):
                self.seed_pairs_nn.append((p, p + 1))
            if self.include_ring_edges and M > 2:
                self.seed_pairs_nn.append((M - 1, 0))

        # main XY pairs up to range R
        self.main_pairs: List[Tuple[int, int]] = []
        for d in range(1, min(self.main_max_range, M - 1) + 1):
            for p in range(M - d):
                self.main_pairs.append((p, p + d))
        # XY safety: if sparse, augment with a NN ring
        if len(self.main_pairs) < 2 and M >= 2:
            seen = set(self.main_pairs)
            for (p, q) in self.seed_pairs_nn:
                if (p, q) not in seen and (q > p):
                    self.main_pairs.append((p, q))

        # Conditional NNN seed2 (apply only if |FLO|<M and |O*|<M)
        self.seed_pairs_nnn: List[Tuple[int, int]] = []
        if M >= 3:
            for p in range(M - 2):
                self.seed_pairs_nnn.append((p, p + 2))
            if self.include_ring_edges and M > 3:
                self.seed_pairs_nnn.append((M - 2, 0))
                self.seed_pairs_nnn.append((M - 1, 1))
        self.apply_seed2: bool = (len(self.flo_pairs) < M) and (len(self.main_pairs) < M) and (len(self.seed_pairs_nnn) > 0)

        # Early pair-hopping bins
        self.pair_bins_early: List[int] = []
        if self.max_pair_bin_early > 0:
            self.pair_bins_early = list(range(1, min(self.max_pair_bin_early, M - 1) + 1))
        self.pairs_by_dist_early: Dict[int, List[Tuple[int, int]]] = {}
        for d in self.pair_bins_early:
            self.pairs_by_dist_early[d] = [(p, p + d) for p in range(M - d)]

        # Spin-exchange micro-layer bins: powers of two up to M-1
        self.sx_bins: List[int] = []
        if M >= 2:
            d = 1
            while d <= M - 1:
                self.sx_bins.append(d)
                d *= 2
        self.sx_pairs_by_bin: Dict[int, List[Tuple[int, int]]] = {}
        for d in self.sx_bins:
            # sparse sampling to cap degree
            pairs = []
            step = max(1, 2 * d)
            p = 0
            while p + d < M:
                pairs.append((p, p + d))
                p += step
            self.sx_pairs_by_bin[d] = pairs

        # Late pair-hopping bins
        self.pair_bins_late: List[int] = []
        if self.max_pair_bin_late > 0:
            self.pair_bins_late = list(range(1, min(self.max_pair_bin_late, M - 1) + 1))
        self.pairs_by_dist_late: Dict[int, List[Tuple[int, int]]] = {}
        for d in self.pair_bins_late:
            self.pairs_by_dist_late[d] = [(p, p + d) for p in range(M - d)]

        # NN booster pairs
        self.nn_pairs: List[Tuple[int, int]] = []
        if M >= 2:
            for p in range(M - 1):
                self.nn_pairs.append((p, p + 1))
            if self.include_ring_edges and M > 2:
                self.nn_pairs.append((M - 1, 0))

        # Clusters for k-space delocalizer
        self.clusters: List[List[int]] = []
        for cstart in range(0, M, self.cluster_size):
            self.clusters.append(list(range(cstart, min(M, cstart + self.cluster_size))))
        self.num_clusters: int = len(self.clusters)
        # shared |k| bins based on target cluster size
        self.k_bins: int = max(0, self.cluster_size // 2)

        # Boundary circulant chords D={1,2}
        self.boundary_pairs_D1: List[Tuple[int, int]] = []
        self.boundary_pairs_D2: List[Tuple[int, int]] = []
        if self.num_clusters >= 2:
            for ci in range(self.num_clusters - 1):
                cL = self.clusters[ci]
                cR = self.clusters[ci + 1]
                if len(cL) and len(cR):
                    self.boundary_pairs_D1.append((cL[-1], cR[0]))
                    if len(cL) >= 2 and len(cR) >= 2:
                        self.boundary_pairs_D2.append((cL[-2], cR[1]))
        elif self.num_clusters == 1 and M >= 2:
            c0 = self.clusters[0]
            self.boundary_pairs_D1.append((c0[-1], c0[0]))
            if len(c0) >= 4:
                self.boundary_pairs_D2.append((c0[-2], c0[1]))

        # Inter-cluster connectors (medoids), collapsed to single shared angle later
        self.connector_pairs_len1: List[Tuple[int, int]] = []
        self.connector_pairs_len2: List[Tuple[int, int]] = []
        if self.num_clusters >= 2:
            for ci in range(self.num_clusters - 1):
                cL = self.clusters[ci]
                cR = self.clusters[ci + 1]
                mL = cL[len(cL) // 2]
                mR = cR[len(cR) // 2]
                self.connector_pairs_len1.append((mL, mR))
                if len(cL) >= 2 and len(cR) >= 2:
                    mL2 = cL[max(0, len(cL) // 2 - 1)]
                    mR2 = cR[min(len(cR) - 1, len(cR) // 2 + 1)]
                    self.connector_pairs_len2.append((mL2, mR2))

    def _wires_pair(self, p: int, q: int) -> List[int]:
        return [self.alpha(p), self.alpha(q), self.beta(p), self.beta(q)]

    def _ffft_proxy(self, cluster: List[int], adjoint: bool = False) -> None:
        """Proxy for (FFFT)^±1: butterfly of spin-adapted Givens with fixed angle."""
        if len(cluster) < 2:
            return
        angle = (self.ffft_angle if adjoint else -self.ffft_angle)
        L = len(cluster)
        s = 1
        while s < L:
            j = 0
            while j + s < L:
                p = cluster[j]
                q = cluster[j + s]
                qml.OrbitalRotation(phi=angle, wires=self._wires_pair(p, q))
                j += 2 * s
            s *= 2

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the kShared-SX-Compact ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector (n_params,)
        """
        # Prepare Hartree-Fock reference |HF> with interleaved spin ordering
        for w in range(min(self.n_electrons, self.n_spin_orb)):
            qml.PauliX(wires=w)

        # params iterator
        idx = 0
        def take(count: int) -> List[float]:
            nonlocal idx
            vals = [params[i] for i in range(idx, idx + count)]
            idx += count
            return vals

        # 1) U_FLO
        flo_slice = self.param_slices["flo"]
        for phi, (p, q) in zip(take(flo_slice[1] - flo_slice[0]), self.flo_pairs):
            qml.OrbitalRotation(phi=phi, wires=self._wires_pair(p, q))

        # 2) U_XY^seed (NN, shared)
        seed_slice = self.param_slices["seed"]
        if seed_slice[1] - seed_slice[0] == 1 and len(self.seed_pairs_nn) > 0:
            (lam_seed,) = take(1)
            for (p, q) in self.seed_pairs_nn:
                qml.OrbitalRotation(phi=lam_seed, wires=self._wires_pair(p, q))

        # 3) U_XY^(1) per-pair
        xy1_slice = self.param_slices["xy1"]
        for theta, (p, q) in zip(take(xy1_slice[1] - xy1_slice[0]), self.main_pairs):
            qml.OrbitalRotation(phi=theta, wires=self._wires_pair(p, q))

        # 4) U_XY^seed2 (conditional NNN, shared)
        seed2_slice = self.param_slices["seed2"]
        if seed2_slice[1] - seed2_slice[0] == 1 and self.apply_seed2 and len(self.seed_pairs_nnn) > 0:
            (lam_seed2,) = take(1)
            for (p, q) in self.seed_pairs_nnn:
                qml.OrbitalRotation(phi=lam_seed2, wires=self._wires_pair(p, q))

        # 5) U_pair^(1): early pair hopping (distance-binned, shared per bin)
        pair1_slice = self.param_slices["pair1"]
        for eta, d in zip(take(pair1_slice[1] - pair1_slice[0]), self.pair_bins_early):
            for (p, q) in self.pairs_by_dist_early.get(d, []):
                qml.FermionicDoubleExcitation(
                    weight=eta,
                    wires1=[self.alpha(q), self.beta(q)],
                    wires2=[self.alpha(p), self.beta(p)],
                )

        # 6) U_SX: spin-exchange XY micro-layer (distance-binned shared)
        sx_slice = self.param_slices["sx"]
        for zeta, d in zip(take(sx_slice[1] - sx_slice[0]), self.sx_bins):
            for (p, q) in self.sx_pairs_by_bin.get(d, []):
                qml.IsingXY(phi=zeta, wires=[self.alpha(p), self.beta(q)])
                qml.IsingXY(phi=zeta, wires=[self.beta(p), self.alpha(q)])

        # 7) U_XY^(2)
        xy2_slice = self.param_slices["xy2"]
        for theta, (p, q) in zip(take(xy2_slice[1] - xy2_slice[0]), self.main_pairs):
            qml.OrbitalRotation(phi=theta, wires=self._wires_pair(p, q))

        # 8) U_k^Cluster: clustered shared-|k| delocalizer
        kappa_slice = self.param_slices["kappa"]
        eta_k_slice = self.param_slices["eta_k"]
        kappa_vals = take(kappa_slice[1] - kappa_slice[0])
        eta_k_vals = take(eta_k_slice[1] - eta_k_slice[0])
        for cluster in self.clusters:
            L = len(cluster)
            if L < 2:
                continue
            # (FFFT^c)^†
            self._ffft_proxy(cluster=cluster, adjoint=True)
            max_pairs = L // 2
            for j in range(max_pairs):
                p = cluster[j]
                q = cluster[L - 1 - j]
                b = j  # |k|-bin index
                if b < len(kappa_vals):
                    qml.OrbitalRotation(phi=kappa_vals[b], wires=self._wires_pair(p, q))
                if b < len(eta_k_vals):
                    qml.FermionicDoubleExcitation(
                        weight=eta_k_vals[b],
                        wires1=[self.alpha(q), self.beta(q)],
                        wires2=[self.alpha(p), self.beta(p)],
                    )
            # FFFT^c
            self._ffft_proxy(cluster=cluster, adjoint=False)

        # boundary circulant U_circ^boundary with chords D={1,2}
        boundary_slice = self.param_slices["boundary"]
        boundary_vals = take(boundary_slice[1] - boundary_slice[0])
        if len(boundary_vals) >= 1:
            gamma1 = boundary_vals[0]
            for (p, q) in self.boundary_pairs_D1:
                qml.OrbitalRotation(phi=gamma1, wires=self._wires_pair(p, q))
        if len(boundary_vals) >= 2:
            gamma2 = boundary_vals[1]
            for (p, q) in self.boundary_pairs_D2:
                qml.OrbitalRotation(phi=gamma2, wires=self._wires_pair(p, q))

        # 9) U_XY^xc: inter-cluster connectors (collapsed to single shared angle)
        xc_slice = self.param_slices["xc"]
        if xc_slice[1] - xc_slice[0] == 1:
            (lam_xc,) = take(1)
            for (p, q) in self.connector_pairs_len1:
                qml.OrbitalRotation(phi=lam_xc, wires=self._wires_pair(p, q))
            for (p, q) in self.connector_pairs_len2:
                qml.OrbitalRotation(phi=lam_xc, wires=self._wires_pair(p, q))

        # 10) U_XY^NN: late NN booster (shared)
        nn_slice = self.param_slices["nn"]
        if nn_slice[1] - nn_slice[0] == 1 and len(self.nn_pairs) > 0:
            (lam_nn,) = take(1)
            for (p, q) in self.nn_pairs:
                qml.OrbitalRotation(phi=lam_nn, wires=self._wires_pair(p, q))

        # 11) Tails (default off). Minimal Jastrow/exchange when enabled
        tails_slice = self.param_slices["tails"]
        tails_cnt = tails_slice[1] - tails_slice[0]
        if tails_cnt == 2:
            xi1, chi = take(2)
            # d=1 Jastrow (pair-density) on nearest neighbors (alpha-alpha and beta-beta)
            if self.M >= 2:
                for p in range(self.M - 1):
                    qml.IsingZZ(phi=xi1, wires=[self.alpha(p), self.alpha(p + 1)])
                    qml.IsingZZ(phi=xi1, wires=[self.beta(p), self.beta(p + 1)])
            # tiny exchange micro-layer on two shortest screened pairs
            used = 0
            for (p, q) in self.main_pairs:
                if used >= 2:
                    break
                qml.IsingXY(phi=chi, wires=[self.alpha(p), self.beta(q)])
                qml.IsingXY(phi=chi, wires=[self.beta(p), self.alpha(q)])
                used += 1

        # 12) U_pair^(2): late pair hopping (distance-binned)
        pair2_slice = self.param_slices["pair2"]
        for eta, d in zip(take(pair2_slice[1] - pair2_slice[0]), self.pair_bins_late):
            for (p, q) in self.pairs_by_dist_late.get(d, []):
                qml.FermionicDoubleExcitation(
                    weight=eta,
                    wires1=[self.alpha(q), self.beta(q)],
                    wires2=[self.alpha(p), self.beta(p)],
                )
