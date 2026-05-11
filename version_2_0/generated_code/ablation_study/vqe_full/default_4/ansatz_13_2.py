from typing import Dict, List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class S2SigmaPiUG1JMDSeedRankKCrossMixLREcho(BaseVQEAnsatz):
    """S2-σπ-UG1-J + MD-Seed + Rank-k σ↔π Cross-Mix + Long-Range Echo Booster.

    Spin-adapted UG1 with per-distance-binned Jastrow (with per-orbital prefactors),
    MD seed (frontier excitations + intra-orbital ZZ phase), rank-k cross-sector
    σ↔π mixing, and a long-range echoed booster with per-bin scalars. Structure and
    parameter counts adapt automatically to the problem size (number of spin orbitals).

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        nn_only (bool, optional): If True, restrict UG1 to nearest-neighbor spatial pairs. Default False.
        max_distance_ug1 (Optional[int], optional): If set, UG1 only for |P-Q| <= this value. Default None.
        seed_pairs (int, optional): Number of MD-seed frontier excitation pairs. Default 4.
        rank_k (int, optional): Number of σ↔π cross-mix modes. Default depends on size; fallback 2.
        sparse_extra_p (int, optional): Extra sparse Givens (ADAPT-lite fallback count). Default 0.
        enable_booster (bool, optional): Enable long-range echo booster on mid/far bins. Default True.
        use_distance_bins (bool, optional): Use distance bins {near(1), mid(2-3), far(>=4)}. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        nn_only: bool = False,
        max_distance_ug1: Optional[int] = None,
        seed_pairs: int = 4,
        rank_k: Optional[int] = None,
        sparse_extra_p: int = 0,
        enable_booster: bool = True,
        use_distance_bins: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes (via allowed API only)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_so = self.hamiltonian.get_active_spin_orbitals()
        if not n_so:
            n_so = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orbitals: int = int(n_so)
        self.m_spatial: int = max(1, self.n_spin_orbitals // 2)

        ne = self.hamiltonian.get_active_electrons()
        if not ne:
            ne = self.hamiltonian.get_electrons()
        self.n_electrons: int = int(ne)

        # Hyperparameters (defaults are cost-aware and accurate for small/medium active spaces)
        self.nn_only: bool = bool(nn_only)
        self.max_distance_ug1: Optional[int] = int(max_distance_ug1) if max_distance_ug1 is not None else None
        self.seed_pairs: int = max(0, int(seed_pairs))
        # rank_k default based on size
        if rank_k is None:
            if self.m_spatial <= 6:
                self.rank_k = 2
            elif self.m_spatial <= 12:
                self.rank_k = 2
            else:
                self.rank_k = 1
        else:
            self.rank_k = max(0, int(rank_k))
        self.sparse_extra_p: int = max(0, int(sparse_extra_p))
        self.enable_booster: bool = bool(enable_booster)
        self.use_distance_bins: bool = bool(use_distance_bins)

        # Helpers for wires (spin-interleaved JW): (P,alpha)=2P, (P,beta)=2P+1
        self._alpha = lambda P: 2 * P
        self._beta = lambda P: 2 * P + 1

        # Spatial pair lists
        self.spatial_pairs_all = [(p, q) for p in range(self.m_spatial) for q in range(p + 1, self.m_spatial)]
        self.spatial_pairs_nn = [(p, p + 1) for p in range(self.m_spatial - 1)]

        # UG1 pair selection
        if self.nn_only:
            ug1_pairs = list(self.spatial_pairs_nn)
        elif self.max_distance_ug1 is not None:
            D = int(self.max_distance_ug1)
            ug1_pairs = [(p, q) for (p, q) in self.spatial_pairs_all if (q - p) <= D]
        else:
            ug1_pairs = list(self.spatial_pairs_all)
        self.ug1_pairs = ug1_pairs

        # Distance bins
        def bin_of(p: int, q: int) -> str:
            d = q - p
            if d == 1:
                return "near"
            if 2 <= d <= 3:
                return "mid"
            return "far"

        self.pair_bin: Dict[Tuple[int, int], str] = {(p, q): bin_of(p, q) for (p, q) in self.spatial_pairs_all}
        bins_present_all = sorted(set(self.pair_bin[pq] for pq in self.spatial_pairs_all))
        self.jastrow_bins = [b for b in ["near", "mid", "far"] if b in bins_present_all] if self.use_distance_bins else []

        # MD seed frontier pairs: (HOMO - t) -> (LUMO + t)
        n_occ_spatial = max(0, min(self.m_spatial, self.n_electrons // 2))
        homo = max(0, n_occ_spatial - 1)
        lumo = min(self.m_spatial - 1, n_occ_spatial)
        md_pairs: List[Tuple[int, int]] = []
        for t in range(self.seed_pairs):
            r = homo - t
            a = lumo + t
            if 0 <= r < self.m_spatial and 0 <= a < self.m_spatial and r < a:
                md_pairs.append((r, a))
        self.md_pairs = md_pairs

        # σ↔π cross-mix pairing (heuristic, cost-aware): lower half ↔ upper half
        self.cross_pairs: List[Tuple[int, int]] = []
        if self.m_spatial >= 2:
            half = self.m_spatial // 2
            for i in range(half):
                p = i
                q = i + half
                if q < self.m_spatial:
                    self.cross_pairs.append((p, q))
        # Support size per mode (short chains)
        self.rank_support_size = min(4, len(self.cross_pairs)) if len(self.cross_pairs) > 0 else 0

        # Sparse extra pairs (ADAPT-lite fallback): choose farthest remaining pairs
        remaining_pairs = [pq for pq in self.spatial_pairs_all]
        remaining_pairs.sort(key=lambda pq: (pq[1] - pq[0]), reverse=True)
        self.sparse_pairs = remaining_pairs[: self.sparse_extra_p]

        # Booster bins (long-range only)
        self.booster_bins = [b for b in ["mid", "far"] if b in bins_present_all]

        # Parameter bookkeeping
        self.slices: Dict[str, slice] = {}
        idx = 0

        # 1) MD-seed: per-pair excitation angle θ_e (spin-tied)
        self.n_md_exc = len(self.md_pairs)
        self.slices["md_theta"] = slice(idx, idx + self.n_md_exc)
        idx += self.n_md_exc
        # 2) MD-seed: per-pair intra-orbital ZZ phase φ_e (applied on both orbitals)
        self.n_md_phi = len(self.md_pairs)
        self.slices["md_phi"] = slice(idx, idx + self.n_md_phi)
        idx += self.n_md_phi

        # 3) UG1 base angles (spin-tied) per selected spatial pair
        self.n_ug1 = len(self.ug1_pairs)
        self.slices["ug1"] = slice(idx, idx + self.n_ug1)
        idx += self.n_ug1

        # 4) Jastrow magnitudes per distance bin OR per pair + per-orbital prefactors gamma_P
        if self.jastrow_bins:
            self.n_j_bins = len(self.jastrow_bins)
        else:
            self.n_j_bins = len(self.ug1_pairs)
        self.slices["jastrow_bins"] = slice(idx, idx + self.n_j_bins)
        idx += self.n_j_bins
        # per-orbital prefactors gamma_P (one per spatial orbital)
        self.n_gamma = self.m_spatial
        self.slices["gamma_orb"] = slice(idx, idx + self.n_gamma)
        idx += self.n_gamma

        # 5) Rank-k σ↔π cross-mix short chains
        self.n_rank_per_mode = self.rank_support_size
        self.n_rank_total = self.rank_k * self.n_rank_per_mode
        self.slices["rank_cross"] = slice(idx, idx + self.n_rank_total)
        idx += self.n_rank_total

        # 6) Sparse extra Givens
        self.n_sparse = len(self.sparse_pairs)
        self.slices["sparse_extra"] = slice(idx, idx + self.n_sparse)
        idx += self.n_sparse

        # 7) Booster per long-range bin: (kappa_d, lambda_d, rho_d)
        self.n_boost_bins = len(self.booster_bins) if self.enable_booster else 0
        if self.n_boost_bins > 0:
            self.slices["boost_kappa"] = slice(idx, idx + self.n_boost_bins)
            idx += self.n_boost_bins
            self.slices["boost_lambda"] = slice(idx, idx + self.n_boost_bins)
            idx += self.n_boost_bins
            self.slices["boost_rho"] = slice(idx, idx + self.n_boost_bins)
            idx += self.n_boost_bins
        else:
            self.slices["boost_kappa"] = slice(idx, idx)
            self.slices["boost_lambda"] = slice(idx, idx)
            self.slices["boost_rho"] = slice(idx, idx)

        # Total params
        self.n_params: int = idx

    # ------------------------------ Gate helpers ------------------------------
    def _range_inclusive(self, a: int, b: int) -> List[int]:
        lo, hi = (a, b) if a <= b else (b, a)
        return list(range(lo, hi + 1))

    def _spin_tied_exchange(self, angle, P: int, Q: int) -> None:
        # Fermionic single excitation on each spin channel with JW parity chain
        w_a = self._range_inclusive(self._alpha(P), self._alpha(Q))
        qml.FermionicSingleExcitation(weight=angle, wires=w_a)
        w_b = self._range_inclusive(self._beta(P), self._beta(Q))
        qml.FermionicSingleExcitation(weight=angle, wires=w_b)

    def _intra_orbital_ZZ(self, phi, P: int) -> None:
        # exp(-i phi/2 Z_alpha Z_beta) -> qml.IsingZZ(phi) uses exp(-i phi/2 Z⊗Z)
        qml.IsingZZ(phi=phi, wires=[self._alpha(P), self._beta(P)])

    def _jastrow_pair(self, lam, P: int, Q: int, gammaP, gammaQ) -> None:
        # Weighted diagonal exp(-i lam * w_{PQ} * n̄_P n̄_Q), implement with ZZ and single-qubit Z
        wmag = 0.5 * (gammaP + gammaQ)
        lam_eff = lam * wmag
        # Per-spin Z phases
        qml.RZ(phi=-lam_eff, wires=self._alpha(P))
        qml.RZ(phi=-lam_eff, wires=self._beta(P))
        qml.RZ(phi=-lam_eff, wires=self._alpha(Q))
        qml.RZ(phi=-lam_eff, wires=self._beta(Q))
        # Cross ZZ terms, IsingZZ(phi = lam_eff/2)
        phi = lam_eff / 2.0
        for sP in [self._alpha(P), self._beta(P)]:
            for sQ in [self._alpha(Q), self._beta(Q)]:
                qml.IsingZZ(phi=phi, wires=[sP, sQ])

    # -------------------------------- Circuit --------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        # HF reference (closed shell): fill first n_electrons spin-orbitals
        ne = max(0, min(self.n_electrons, self.n_qubits))
        bitstring = np.zeros((self.n_qubits,), dtype=int)
        if ne > 0:
            bitstring[:ne] = 1
        qml.BasisState(state=bitstring, wires=list(range(self.n_qubits)))

        if self.n_params == 0:
            return

        s = self.slices

        # 1) MD-seed: excitation then intra-orbital ZZ phase on both orbitals in the pair
        if self.n_md_exc > 0:
            md_theta_start = s["md_theta"].start or 0
            md_phi_start = s["md_phi"].start or 0
            for idx_param, (P, Q) in enumerate(self.md_pairs):
                th = params[md_theta_start + idx_param]
                self._spin_tied_exchange(angle=th, P=P, Q=Q)
                ph = params[md_phi_start + idx_param]
                self._intra_orbital_ZZ(phi=ph, P=P)
                self._intra_orbital_ZZ(phi=ph, P=Q)

        # 2) UG1 block primitives (spin-tied exchanges)
        if self.n_ug1 > 0:
            for (theta, (P, Q)) in zip(params[s["ug1"]], self.ug1_pairs):
                self._spin_tied_exchange(angle=theta, P=P, Q=Q)

        # 3) Jastrow layer with per-distance-bin magnitudes and per-orbital prefactors
        if self.n_j_bins > 0:
            # Collect lambda per pair
            if self.jastrow_bins:
                lam_by_bin: Dict[str, float] = {}
                for i, b in enumerate(self.jastrow_bins):
                    lam_by_bin[b] = params[s["jastrow_bins"]][i]
                lams_per_pair = {pq: lam_by_bin[self.pair_bin[pq]] for pq in self.spatial_pairs_all}
            else:
                lams_per_pair = {pq: val for pq, val in zip(self.ug1_pairs, params[s["jastrow_bins"]])}
            # Gamma per spatial orbital
            gamma = [g for g in params[s["gamma_orb"]]] if self.n_gamma > 0 else [1.0] * self.m_spatial
            for (P, Q) in self.spatial_pairs_all:
                lam = lams_per_pair.get((P, Q), 0.0)
                if not qml.math.allclose(lam, 0.0):
                    self._jastrow_pair(lam=lam, P=P, Q=Q, gammaP=gamma[P], gammaQ=gamma[Q])

        # 4) Rank-k σ↔π cross-mix short chains
        if self.rank_k > 0 and self.n_rank_per_mode > 0:
            offset = 0
            base_start = s["rank_cross"].start or 0
            for _mode in range(self.rank_k):
                start = base_start + offset
                stop = start + self.n_rank_per_mode
                angles = params[start:stop]
                for j, ang in enumerate(angles):
                    pair_idx = (j + _mode) % len(self.cross_pairs)
                    P, Q = self.cross_pairs[pair_idx]
                    self._spin_tied_exchange(angle=ang, P=P, Q=Q)
                offset += self.n_rank_per_mode

        # 5) Sparse extra Givens (ADAPT-lite fallback)
        if self.n_sparse > 0:
            for (ang, (P, Q)) in zip(params[s["sparse_extra"]], self.sparse_pairs):
                self._spin_tied_exchange(angle=ang, P=P, Q=Q)

        # 6) Long-range echo booster on mid/far bins: Exchange(kappa_d) -> J(lambda_d) -> Exchange(+rho_d*kappa_d)
        if self.enable_booster and self.n_boost_bins > 0:
            kappa_vals: Dict[str, float] = {}
            lambda_vals: Dict[str, float] = {}
            rho_vals: Dict[str, float] = {}
            for i, b in enumerate(self.booster_bins):
                kappa_vals[b] = params[s["boost_kappa"]][i]
                lambda_vals[b] = params[s["boost_lambda"]][i]
                rho_vals[b] = params[s["boost_rho"]][i]
            # per-orbital gamma for weighting inside booster Jastrow as well
            gamma = [1.0] * self.m_spatial
            if self.n_gamma > 0:
                gamma = [g for g in params[s["gamma_orb"]]]
            for (P, Q) in self.spatial_pairs_all:
                b = self.pair_bin[(P, Q)]
                if b in self.booster_bins:
                    kap = kappa_vals[b]
                    lam = lambda_vals[b]
                    rho = rho_vals[b]
                    self._spin_tied_exchange(angle=kap, P=P, Q=Q)
                    self._jastrow_pair(lam=lam, P=P, Q=Q, gammaP=gamma[P], gammaQ=gamma[Q])
                    self._spin_tied_exchange(angle=(rho * kap), P=P, Q=Q)
