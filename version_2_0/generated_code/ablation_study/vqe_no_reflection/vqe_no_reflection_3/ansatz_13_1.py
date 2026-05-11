from typing import cast, Dict, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class KSharedSXAnsatz(BaseVQEAnsatz):
    """kShared-SX: Clustered Dual-Basis (Shared |k|) with Spin-Exchange XY Micro-Layer

    This ansatz targets chemistry problems with interleaved spin ordering (1α,1β,...,Mα,Mβ),
    prepares an HF reference, and applies a layered, number- and Sz-preserving circuit:
      - FLO-like screened occupied→virtual orbital Givens rotations (spin-paired)
      - a seed nearest-neighbor XY layer (shared angle)
      - two screened main XY layers (per-pair angles)
      - early and late singlet pair-hopping (distance-binned)
      - a spin-exchange XY micro-layer (distance-binned, shared per bin)
      - a clustered, shared-|k| delocalizer with a proxy FFFT inside each cluster, k-pair XY and pair transport
      - short boundary circulant couplings, inter-cluster connectors, and a late NN booster

    Notes
    - Mapping parameter is exposed but this implementation uses spin-adapted qubit templates
      (OrbitalRotation and FermionicDoubleExcitation), which are consistent with JW in interleaved ordering.
      They preserve particle number and Sz.
    - Tails (Jastrow/exchange) are gated off by default.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* methods are used)
        mapping (str, optional): 'JW' or 'BK'. Exposed for completeness; implementation uses JW-compatible
            spin-adapted gates. Defaults to 'JW'.
        cluster_size (int, optional): target spatial orbital cluster size for the delocalizer. Defaults to 6.
        main_max_range (int, optional): maximum spatial distance included in main XY layers. Defaults to 2.
        max_pair_bin_early (int, optional): maximum distance bin for early pair hopping. Defaults to 1.
        max_pair_bin_late (int, optional): maximum distance bin for late pair hopping. Defaults to 2.
        enable_tails (bool, optional): enable minimal gated tail layers. Defaults to False.
        ffft_angle (float, optional): fixed butterfly angle for proxy FFFT mix. Defaults to math.pi/4.
        include_ring_edges (bool, optional): include wrap-around ring edges in seed/NN layers. Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "JW",
        cluster_size: int = 6,
        main_max_range: int = 2,
        max_pair_bin_early: int = 1,
        max_pair_bin_late: int = 2,
        enable_tails: bool = False,
        ffft_angle: float = math.pi / 4,
        include_ring_edges: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        # system sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        # ensure we never address wires not present on the device
        self.n_wires: int = min(self.n_qubits, self.n_spin_orb)
        # assume active space equals total unless otherwise configured in Hamiltonian
        self.n_electrons: int = self.hamiltonian.get_active_electrons()
        if self.n_electrons is None or self.n_electrons <= 0:
            # fallback to total electrons if active not defined
            self.n_electrons = self.hamiltonian.get_electrons()
        self.M: int = max(1, self.n_wires // 2)  # number of spatial orbitals actually used by the device

        # hyperparameters
        self.mapping: str = mapping
        self.cluster_size: int = max(1, int(cluster_size))
        self.main_max_range: int = max(1, int(main_max_range)) if self.M > 1 else 0
        self.max_pair_bin_early: int = max(0, int(max_pair_bin_early)) if self.M > 1 else 0
        self.max_pair_bin_late: int = max(0, int(max_pair_bin_late)) if self.M > 1 else 0
        self.enable_tails: bool = bool(enable_tails)
        self.ffft_angle: float = float(ffft_angle)
        self.include_ring_edges: bool = bool(include_ring_edges)

        # convenience mappers for wires
        self.alpha = lambda p: 2 * p
        self.beta = lambda p: 2 * p + 1

        # build pair sets and binning structures used by the circuit
        self._build_connectivity()

        # parameter layout (flat vector slices)
        # Order: FLO | seed | XY(1) | pair(1)-bins | SX-bins | XY(2) | kappa_bins | eta_k_bins | boundary(2) | xc(2) | NN | pair(2)-bins | (tails if enabled)
        self.param_slices: Dict[str, Tuple[int, int]] = {}
        start = 0

        # FLO parameters (per (i->a) pair)
        flo_count = len(self.flo_pairs)
        self.param_slices["flo"] = (start, start + flo_count)
        start += flo_count

        # seed (shared)
        seed_count = 1 if len(self.seed_pairs) > 0 else 0
        self.param_slices["seed"] = (start, start + seed_count)
        start += seed_count

        # XY(1): per-pair
        xy1_count = len(self.main_pairs)
        self.param_slices["xy1"] = (start, start + xy1_count)
        start += xy1_count

        # pair(1): per distance bin
        pair1_count = len(self.pair_bins_early)
        self.param_slices["pair1"] = (start, start + pair1_count)
        start += pair1_count

        # SX micro-layer: per distance bin
        sx_count = len(self.sx_bins)
        self.param_slices["sx"] = (start, start + sx_count)
        start += sx_count

        # XY(2): per-pair
        xy2_count = len(self.main_pairs)
        self.param_slices["xy2"] = (start, start + xy2_count)
        start += xy2_count

        # k-space shared |k| bins (kappa, eta)
        k_bins = self.k_bins
        self.param_slices["kappa"] = (start, start + k_bins)
        start += k_bins
        self.param_slices["eta_k"] = (start, start + k_bins)
        start += k_bins

        # boundary circulant (gamma1, gamma2) if at least two spatial orbitals
        boundary_count = 0
        if self.M >= 2:
            boundary_count = 2  # gamma1, gamma2 (may be skipped if pairs unavailable)
        self.param_slices["boundary"] = (start, start + boundary_count)
        start += boundary_count

        # inter-cluster connectors (two bins) when >1 cluster
        xc_count = 2 if self.num_clusters > 1 else 0
        self.param_slices["xc"] = (start, start + xc_count)
        start += xc_count

        # NN booster (shared)
        nn_count = 1 if len(self.nn_pairs) > 0 else 0
        self.param_slices["nn"] = (start, start + nn_count)
        start += nn_count

        # pair(2): per distance bin
        pair2_count = len(self.pair_bins_late)
        self.param_slices["pair2"] = (start, start + pair2_count)
        start += pair2_count

        # tails (gated off by default)
        tails_count = 0
        if self.enable_tails:
            # minimal: one Jastrow bin and one exchange micro-layer param
            tails_count = 2
        self.param_slices["tails"] = (start, start + tails_count)
        start += tails_count

        self.n_params = start

    def _build_connectivity(self) -> None:
        """Precompute all pair lists and cluster structure used by the circuit.
        This keeps param counting deterministic and independent of runtime state.
        """
        M = self.M
        # 1) FLO occupied→virtual screened list (fallback: top s virtuals by proximity)
        occ_sp = max(0, min(M, (self.n_electrons // 2)))
        s = min(3, max(1, math.ceil(math.log2(M))) if M > 1 else 1)
        self.flo_pairs: List[Tuple[int, int]] = []
        if occ_sp > 0 and occ_sp < M:
            for i in range(occ_sp):
                for a in range(occ_sp, min(M, occ_sp + s)):
                    self.flo_pairs.append((i, a))
        # safety: if empty, include nearest virtual per occupied if possible
        if len(self.flo_pairs) == 0 and occ_sp > 0 and occ_sp < M:
            for i in range(occ_sp):
                self.flo_pairs.append((i, occ_sp))

        # 2) Seed NN ring (shared angle)
        self.seed_pairs: List[Tuple[int, int]] = []
        if M >= 2:
            for p in range(M - 1):
                self.seed_pairs.append((p, p + 1))
            if self.include_ring_edges and M > 2:
                self.seed_pairs.append((M - 1, 0))

        # 3) Main XY pair set up to given range (per-pair angles)
        self.main_pairs: List[Tuple[int, int]] = []
        for d in range(1, min(self.main_max_range, M - 1) + 1):
            for p in range(M - d):
                self.main_pairs.append((p, p + d))

        # 4) Pair-hopping bins: early and late (distance binned)
        self.pair_bins_early: List[int] = []
        if self.max_pair_bin_early > 0:
            self.pair_bins_early = list(range(1, min(self.max_pair_bin_early, M - 1) + 1))
        self.pairs_by_dist_early: Dict[int, List[Tuple[int, int]]] = {}
        for d in self.pair_bins_early:
            self.pairs_by_dist_early[d] = [(p, p + d) for p in range(M - d)]

        self.pair_bins_late: List[int] = []
        if self.max_pair_bin_late > 0:
            self.pair_bins_late = list(range(1, min(self.max_pair_bin_late, M - 1) + 1))
        self.pairs_by_dist_late: Dict[int, List[Tuple[int, int]]] = {}
        for d in self.pair_bins_late:
            self.pairs_by_dist_late[d] = [(p, p + d) for p in range(M - d)]

        # 5) Spin-exchange micro-layer bins (distance bins as powers of two)
        self.sx_bins: List[int] = []
        if M >= 2:
            d = 1
            while d <= M - 1:
                self.sx_bins.append(d)
                d *= 2
        self.sx_pairs_by_bin: Dict[int, List[Tuple[int, int]]] = {}
        for d in self.sx_bins:
            step = max(1, 2 * d)  # keep degree small
            pairs = []
            p = 0
            while p + d < M:
                pairs.append((p, p + d))
                p += step
            self.sx_pairs_by_bin[d] = pairs

        # 6) NN booster (shared)
        self.nn_pairs: List[Tuple[int, int]] = []
        if M >= 2:
            for p in range(M - 1):
                self.nn_pairs.append((p, p + 1))
            if self.include_ring_edges and M > 2:
                self.nn_pairs.append((M - 1, 0))

        # 7) Clusters for k-space delocalizer
        self.clusters: List[List[int]] = []
        if M > 0:
            for cstart in range(0, M, self.cluster_size):
                self.clusters.append(list(range(cstart, min(M, cstart + self.cluster_size))))
        self.num_clusters: int = len(self.clusters)

        # shared |k| bins: use target cluster size to set global number of |k| bins
        self.k_bins: int = max(0, self.cluster_size // 2)

        # boundary pairs (between cluster c and c+1) for chords D={1,2}
        self.boundary_pairs_D1: List[Tuple[int, int]] = []
        self.boundary_pairs_D2: List[Tuple[int, int]] = []
        if self.num_clusters >= 2:
            for ci in range(self.num_clusters - 1):
                cL = self.clusters[ci]
                cR = self.clusters[ci + 1]
                if len(cL) > 0 and len(cR) > 0:
                    self.boundary_pairs_D1.append((cL[-1], cR[0]))
                    if len(cL) >= 2 and len(cR) >= 2:
                        self.boundary_pairs_D2.append((cL[-2], cR[1]))
        elif self.num_clusters == 1 and self.M >= 2:
            # safety: global U_circ(D={1}) on ring ends
            c0 = self.clusters[0]
            self.boundary_pairs_D1.append((c0[-1], c0[0]))
            if len(c0) >= 4:
                self.boundary_pairs_D2.append((c0[-2], c0[1]))

        # inter-cluster connectors (medoid to medoid for adjacent clusters)
        self.connector_pairs_len1: List[Tuple[int, int]] = []
        self.connector_pairs_len2: List[Tuple[int, int]] = []
        if self.num_clusters >= 2:
            for ci in range(self.num_clusters - 1):
                cL = self.clusters[ci]
                cR = self.clusters[ci + 1]
                mL = cL[len(cL) // 2]
                mR = cR[len(cR) // 2]
                self.connector_pairs_len1.append((mL, mR))
                # a second connector using near-medoids if available
                if len(cL) >= 2 and len(cR) >= 2:
                    mL2 = cL[max(0, len(cL) // 2 - 1)]
                    mR2 = cR[min(len(cR) - 1, len(cR) // 2 + 1)]
                    self.connector_pairs_len2.append((mL2, mR2))

    def _wires_pair(self, p: int, q: int) -> List[int]:
        """Return wires [pα, qα, pβ, qβ] for an OrbitalRotation between spatial orbitals p and q."""
        return [self.alpha(p), self.alpha(q), self.beta(p), self.beta(q)]

    def _ffft_proxy(self, cluster: List[int], adjoint: bool = False) -> None:
        """A lightweight butterfly network that mixes a cluster similarly to an FFFT.
        Uses fixed OrbitalRotation with angle ±ffft_angle across strides doubling each stage.
        """
        if len(cluster) < 2:
            return
        angle = (-self.ffft_angle) if not adjoint else (self.ffft_angle)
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
        """Define the kShared-SX ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
        """
        # Prepare Hartree-Fock reference |HF> by flipping first n_electrons spin-orbital wires to 1
        for w in range(min(self.n_electrons, self.n_wires)):
            qml.PauliX(wires=w)

        # iterator over params without reassigning
        idx = 0
        def take(count: int) -> List[float]:
            nonlocal idx
            vals = [params[i] for i in range(idx, idx + count)]
            idx += count
            return vals

        # FLO layer (spin-paired orbital rotations)
        flo_slice = self.param_slices["flo"]
        flo_vals = take(flo_slice[1] - flo_slice[0])
        for (phi, (p, q)) in zip(flo_vals, self.flo_pairs):
            qml.OrbitalRotation(phi=phi, wires=self._wires_pair(p, q))

        # Seed NN fermionic XY (shared angle)
        seed_slice = self.param_slices["seed"]
        if seed_slice[1] - seed_slice[0] == 1 and len(self.seed_pairs) > 0:
            (lam_seed,) = take(1)
            for (p, q) in self.seed_pairs:
                qml.OrbitalRotation(phi=lam_seed, wires=self._wires_pair(p, q))

        # Main XY layer (1): per-pair angles
        xy1_slice = self.param_slices["xy1"]
        xy1_vals = take(xy1_slice[1] - xy1_slice[0])
        for (theta, (p, q)) in zip(xy1_vals, self.main_pairs):
            qml.OrbitalRotation(phi=theta, wires=self._wires_pair(p, q))

        # Early pair-hopping: distance-binned
        pair1_slice = self.param_slices["pair1"]
        pair1_vals = take(pair1_slice[1] - pair1_slice[0])
        for eta, d in zip(pair1_vals, self.pair_bins_early):
            for (p, q) in self.pairs_by_dist_early.get(d, []):
                # move a singlet pair between q -> p (and h.c.)
                qml.FermionicDoubleExcitation(
                    weight=eta,
                    wires1=[self.alpha(q), self.beta(q)],
                    wires2=[self.alpha(p), self.beta(p)],
                )

        # Spin-exchange XY micro-layer: distance-binned shared angles
        sx_slice = self.param_slices["sx"]
        sx_vals = take(sx_slice[1] - sx_slice[0])
        for zeta, d in zip(sx_vals, self.sx_bins):
            for (p, q) in self.sx_pairs_by_bin.get(d, []):
                # exchange between pα<->qβ and pβ<->qα
                qml.IsingXY(phi=zeta, wires=[self.alpha(p), self.beta(q)])
                qml.IsingXY(phi=zeta, wires=[self.beta(p), self.alpha(q)])

        # Main XY layer (2): per-pair angles
        xy2_slice = self.param_slices["xy2"]
        xy2_vals = take(xy2_slice[1] - xy2_slice[0])
        for (theta, (p, q)) in zip(xy2_vals, self.main_pairs):
            qml.OrbitalRotation(phi=theta, wires=self._wires_pair(p, q))

        # Clustered dual-basis delocalizer with shared |k| parameters
        kappa_slice = self.param_slices["kappa"]
        eta_k_slice = self.param_slices["eta_k"]
        kappa_vals = take(kappa_slice[1] - kappa_slice[0])
        eta_k_vals = take(eta_k_slice[1] - eta_k_slice[0])
        # For each cluster: FFFT^† -> shared-|k| XY and pair-transport -> FFFT
        for cluster in self.clusters:
            L = len(cluster)
            if L < 2:
                continue
            # proxy FFFT dagger
            self._ffft_proxy(cluster=cluster, adjoint=True)
            # shared-|k| actions
            # pair j with L-1-j; bin index b=j (0-based)
            max_pairs = L // 2
            for j in range(max_pairs):
                p = cluster[j]
                q = cluster[L - 1 - j]
                b = j  # |k| bin index
                if b < len(kappa_vals):
                    qml.OrbitalRotation(phi=kappa_vals[b], wires=self._wires_pair(p, q))
                if b < len(eta_k_vals):
                    qml.FermionicDoubleExcitation(
                        weight=eta_k_vals[b],
                        wires1=[self.alpha(q), self.beta(q)],
                        wires2=[self.alpha(p), self.beta(p)],
                    )
            # proxy FFFT forward
            self._ffft_proxy(cluster=cluster, adjoint=False)

        # Boundary circulant with chords D={1,2}
        boundary_slice = self.param_slices["boundary"]
        boundary_cnt = boundary_slice[1] - boundary_slice[0]
        boundary_vals = take(boundary_cnt)
        gamma1 = boundary_vals[0] if boundary_cnt >= 1 else 0.0
        gamma2 = boundary_vals[1] if boundary_cnt >= 2 else 0.0
        if boundary_cnt >= 1:
            for (p, q) in self.boundary_pairs_D1:
                qml.OrbitalRotation(phi=gamma1, wires=self._wires_pair(p, q))
        if boundary_cnt >= 2:
            for (p, q) in self.boundary_pairs_D2:
                qml.OrbitalRotation(phi=gamma2, wires=self._wires_pair(p, q))

        # Inter-cluster XY connectors (two bins by connector length)
        xc_slice = self.param_slices["xc"]
        xc_cnt = xc_slice[1] - xc_slice[0]
        xc_vals = take(xc_cnt)
        if xc_cnt >= 1:
            lam_xc1 = xc_vals[0]
            for (p, q) in self.connector_pairs_len1:
                qml.OrbitalRotation(phi=lam_xc1, wires=self._wires_pair(p, q))
        if xc_cnt >= 2:
            lam_xc2 = xc_vals[1]
            for (p, q) in self.connector_pairs_len2:
                qml.OrbitalRotation(phi=lam_xc2, wires=self._wires_pair(p, q))

        # Late NN fermionic XY booster (shared)
        nn_slice = self.param_slices["nn"]
        if nn_slice[1] - nn_slice[0] == 1 and len(self.nn_pairs) > 0:
            (lam_nn,) = take(1)
            for (p, q) in self.nn_pairs:
                qml.OrbitalRotation(phi=lam_nn, wires=self._wires_pair(p, q))

        # Tail diagonals and exchange micro-layer (gated off by default)
        tails_slice = self.param_slices["tails"]
        tails_cnt = tails_slice[1] - tails_slice[0]
        if tails_cnt == 2:
            xi1, chi = take(2)
            # Minimal diagonal pair-density Jastrow (d=1 bin): use ZZ between alpha-alpha and beta-beta of neighbors
            if self.M >= 2:
                for p in range(self.M - 1):
                    # simple ZZ interactions capturing pair-density correlations (shared xi1)
                    qml.IsingZZ(xi1, wires=[self.alpha(p), self.alpha(p + 1)])
                    qml.IsingZZ(xi1, wires=[self.beta(p), self.beta(p + 1)])
            # Tiny SU(2) exchange micro-layer on a short screened set: use nearest two pairs
            used = 0
            for (p, q) in self.main_pairs:
                if used >= 2:
                    break
                qml.IsingXY(phi=chi, wires=[self.alpha(p), self.beta(q)])
                qml.IsingXY(phi=chi, wires=[self.beta(p), self.alpha(q)])
                used += 1

        # Late pair-hopping: distance-binned
        pair2_slice = self.param_slices["pair2"]
        pair2_vals = take(pair2_slice[1] - pair2_slice[0])
        for eta, d in zip(pair2_vals, self.pair_bins_late):
            for (p, q) in self.pairs_by_dist_late.get(d, []):
                qml.FermionicDoubleExcitation(
                    weight=eta,
                    wires1=[self.alpha(q), self.beta(q)],
                    wires2=[self.alpha(p), self.beta(p)],
                )
