from typing import cast, List, Tuple, Optional

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class T2SEEDFLOORAnsatz(BaseVQEAnsatz):
    """Trial-2 Backbone + Always-On Seed Matching with Expressivity Floors (T2-SEED-FLOOR)

    This ansatz implements the macro-layer
        U_seed · U_XY_B · U_XY_A · U_ZZ · U_pair
    applied per layer, right-to-left on |HF>.

    Hyperparameters use automatic defaults following the idea spec with sensible floors/caps.

    Args:
        device: QXMT device wrapper
        hamiltonian: MolecularHamiltonian
        depth: number of macro-layers L; default 2 (recommended), can be 3 for larger systems
        eta: mixing weight for seed matching S = |F| + eta*|M_pair|
        feature_xi: length scale for index-distance proxy in feature matrices
        coverage_pair_small: trace coverage for geminal rank when N_spatial < 10
        coverage_pair_large: trace coverage for geminal rank when N_spatial >= 10
        cap_pair_small: max geminal rank when N_spatial < 10
        cap_pair_large: max geminal rank when N_spatial >= 10
        coverage_xy_small: spectral coverage for XY_A when N_spatial < 10
        coverage_xy_large: spectral coverage for XY_A when N_spatial >= 10 and not flat
        cap_xy_small: max XY_A rank when N_spatial < 10
        cap_xy_large: max XY_A rank when N_spatial >= 10 and flat spectrum
        flat_spectrum_threshold: threshold for flat spectrum (s_R/s_1)
        xy_floor: minimum rank floor for XY_A
        B_max: cap for ZZ feature bins
        B_floor_at: apply B floor when N_spatial >= B_floor_at
        B_floor_val: minimal B when floor active
        M_max: cap for XY_B feature count
        irrep_blocks: optional custom irrep partition over spatial orbitals (list of lists of indices)

    Notes:
        - Only allowed MolecularHamiltonian methods are used.
        - The variational parameters `params` are provided externally by the optimizer.
        - This implementation uses index-distance and simple energy proxies in absence of AO/MO integrals.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth: Optional[int] = None,
        eta: float = 0.3,
        feature_xi: float = 1.6,
        coverage_pair_small: float = 0.95,
        coverage_pair_large: float = 0.99,
        cap_pair_small: int = 4,
        cap_pair_large: int = 6,
        coverage_xy_small: float = 0.95,
        coverage_xy_large: float = 0.99,
        cap_xy_small: int = 4,
        cap_xy_large: int = 6,
        flat_spectrum_threshold: float = 0.6,
        xy_floor: int = 2,
        B_max: int = 6,
        B_floor_at: int = 8,
        B_floor_val: int = 4,
        M_max: int = 6,
        irrep_blocks: Optional[List[List[int]]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API only
        n_spin_orb_active = int(self.hamiltonian.get_active_spin_orbitals())
        if n_spin_orb_active <= 0:
            n_spin_orb_active = int(self.hamiltonian.get_spin_orbitals())
        if n_spin_orb_active <= 0:
            n_spin_orb_active = int(self.hamiltonian.get_n_qubits())
        self.n_qubits = n_spin_orb_active
        self.n_spatial = max(1, self.n_qubits // 2)

        # Electrons for HF preparation
        ne_active = int(self.hamiltonian.get_active_electrons())
        if ne_active <= 0:
            ne_active = int(self.hamiltonian.get_electrons())
        self.n_electrons = max(0, min(ne_active, self.n_qubits))

        # Depth default
        if depth is None:
            depth = 2
        self.depth = int(max(1, depth))

        # Hyperparameters
        self.eta = float(eta)
        self.feature_xi = float(feature_xi)
        self.coverage_pair_small = float(coverage_pair_small)
        self.coverage_pair_large = float(coverage_pair_large)
        self.cap_pair_small = int(cap_pair_small)
        self.cap_pair_large = int(cap_pair_large)
        self.coverage_xy_small = float(coverage_xy_small)
        self.coverage_xy_large = float(coverage_xy_large)
        self.cap_xy_small = int(cap_xy_small)
        self.cap_xy_large = int(cap_xy_large)
        self.flat_spectrum_threshold = float(flat_spectrum_threshold)
        self.xy_floor = int(xy_floor)
        self.B_max = int(B_max)
        self.B_floor_at = int(B_floor_at)
        self.B_floor_val = int(B_floor_val)
        self.M_max = int(M_max)

        # Irrep blocks: default single irrep containing all spatial orbitals
        if irrep_blocks is None or len(irrep_blocks) == 0:
            self.irrep_blocks: List[List[int]] = [list(range(self.n_spatial))]
        else:
            # sanitize and clip indices
            blocks: List[List[int]] = []
            for blk in irrep_blocks:
                clean = [int(i) for i in blk if 0 <= int(i) < self.n_spatial]
                if len(clean) > 0:
                    blocks.append(sorted(list(dict.fromkeys(clean))))
            if len(blocks) == 0:
                blocks = [list(range(self.n_spatial))]
            self.irrep_blocks = blocks

        # Precompute pair list within irreps (p<q over each block)
        self.spatial_pairs: List[Tuple[int, int]] = []
        for blk in self.irrep_blocks:
            for i in range(len(blk)):
                for j in range(i + 1, len(blk)):
                    self.spatial_pairs.append((blk[i], blk[j]))
        self.n_pairs = len(self.spatial_pairs)

        # Proxies: |F| and M_pair on spatial orbitals using index-distance kernels
        self.F_abs = self._build_F_abs(self.n_spatial, self.feature_xi)
        self.M_pair = np.copy(self.F_abs)  # proxy

        # Low-rank mode extraction for geminal (pair) block
        self.R_g, self.modes_g = self._compute_low_rank_modes(
            mat=self.M_pair,
            large=(self.n_spatial >= 10),
            cov_small=self.coverage_pair_small,
            cov_large=self.coverage_pair_large,
            cap_small=self.cap_pair_small,
            cap_large=self.cap_pair_large,
            floor_val=1,
        )

        # XY_A spectral modes from |F|
        self.R_xy, self.modes_xy = self._compute_xyA_modes(
            mat=self.F_abs,
            large=(self.n_spatial >= 10),
            cov_small=self.coverage_xy_small,
            cov_large=self.coverage_xy_large,
            cap_small=self.cap_xy_small,
            cap_large=self.cap_xy_large,
            flat_thr=self.flat_spectrum_threshold,
            floor_val=self.xy_floor,
        )

        # ZZ bins B and XY_B feature count M
        self.B = min(self.B_max, int(np.ceil(np.sqrt(self.n_spatial)) + 1))
        if self.n_spatial >= self.B_floor_at:
            self.B = max(self.B, self.B_floor_val)
        self.M = min(self.M_max, int(np.ceil(max(1.0, np.log2(max(2, self.n_spatial))))))
        self.M = max(2, self.M)  # ensure some breadth

        # Precompute feature maps per spatial pair for ZZ and XY_B
        self.zz_features = self._build_radial_features(self.spatial_pairs, self.n_spatial, self.B)
        self.xyb_features = self._build_joint_features(self.spatial_pairs, self.n_spatial, self.M)

        # Seed perfect matching per irrep
        self.seed_pairs: List[Tuple[int, int]] = self._build_seed_matching(
            self.irrep_blocks, self.F_abs, self.M_pair, self.eta
        )

        # Parameter layout per layer
        self.params_per_layer = 2 * self.R_g + self.B + self.R_xy + self.M + len(self.seed_pairs)
        self.n_params = self.depth * self.params_per_layer

    def _build_F_abs(self, n_spatial: int, xi: float) -> np.ndarray:
        # Exponential Toeplitz kernel as |F|
        idx = np.arange(n_spatial)
        dist = np.abs(idx[:, None] - idx[None, :])
        K = np.exp(-dist / max(1e-8, xi))
        # enhance near-neighbor couplings for chemical locality
        if n_spatial > 1:
            for p in range(n_spatial - 1):
                K[p, p + 1] *= 1.1
                K[p + 1, p] *= 1.1
        # normalize to [0,1]
        K /= np.max(K) if np.max(K) > 0 else 1.0
        return K

    def _compute_low_rank_modes(
        self,
        mat: np.ndarray,
        large: bool,
        cov_small: float,
        cov_large: float,
        cap_small: int,
        cap_large: int,
        floor_val: int,
    ) -> Tuple[int, np.ndarray]:
        # Symmetrize and eigendecompose PSD proxy
        A = 0.5 * (mat + mat.T)
        evals, evecs = np.linalg.eigh(A)
        evals = np.clip(evals, 0.0, None)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]
        total = np.sum(evals) + 1e-12
        cov = cov_large if large else cov_small
        cap = cap_large if large else cap_small
        k = 0
        acc = 0.0
        while k < len(evals) and acc / total < cov and k < cap:
            acc += evals[k]
            k += 1
        k = max(floor_val, min(k, len(evals)))
        modes = evecs[:, :k]
        return k, modes

    def _compute_xyA_modes(
        self,
        mat: np.ndarray,
        large: bool,
        cov_small: float,
        cov_large: float,
        cap_small: int,
        cap_large: int,
        flat_thr: float,
        floor_val: int,
    ) -> Tuple[int, np.ndarray]:
        A = 0.5 * (mat + mat.T)
        evals, evecs = np.linalg.eigh(A)
        evals = np.clip(evals, 0.0, None)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]
        total = np.sum(evals) + 1e-12
        # initial coverage/cap
        cov = cov_large if large else cov_small
        cap = cap_large if large else cap_small
        # tentative rank by coverage
        k = 0
        acc = 0.0
        while k < len(evals) and acc / total < cov and k < cap:
            acc += evals[k]
            k += 1
        k = max(floor_val, min(k, len(evals)))
        # flat spectrum adjustment
        if large and k > 0 and evals[0] > 0 and evals[min(k - 1, len(evals) - 1)] / evals[0] > flat_thr:
            cov = cov_large
            cap = cap_large
            k2 = 0
            acc = 0.0
            while k2 < len(evals) and acc / total < cov and k2 < cap:
                acc += evals[k2]
                k2 += 1
            k = max(floor_val, min(k2, len(evals)))
        modes = evecs[:, :k]
        return k, modes

    def _build_radial_features(
        self, pairs: List[Tuple[int, int]], n_spatial: int, B: int
    ) -> np.ndarray:
        # RBFs on normalized index distance
        if n_spatial <= 1 or len(pairs) == 0:
            return np.zeros((0, B), dtype=float)
        # centers in [0,1]
        centers = (np.arange(B) + 0.5) / B
        sigma2 = (0.5 / max(1, B)) ** 2
        feats = np.zeros((len(pairs), B), dtype=float)
        denom = max(1, n_spatial - 1)
        for t, (p, q) in enumerate(pairs):
            d = abs(p - q) / denom
            for b in range(B):
                feats[t, b] = np.exp(-((d - centers[b]) ** 2) / (2 * sigma2))
        # normalize per-feature
        m = np.max(feats, axis=0)
        m[m == 0] = 1.0
        feats = feats / m
        return feats

    def _build_joint_features(
        self, pairs: List[Tuple[int, int]], n_spatial: int, M: int
    ) -> np.ndarray:
        # Joint features using distance and a simple energy proxy eps[p]=p/(N-1)
        if n_spatial <= 1 or len(pairs) == 0:
            return np.zeros((0, M), dtype=float)
        denom = max(1, n_spatial - 1)
        eps = np.linspace(0.0, 1.0, n_spatial)
        # Build M features: half radial, half energy-diff RBFs
        feats = np.zeros((len(pairs), M), dtype=float)
        half = max(1, M // 2)
        centers_d = (np.arange(half) + 0.5) / max(1, half)
        centers_e = (np.arange(M - half) + 0.5) / max(1, M - half)
        sigma2_d = (0.5 / max(1, half)) ** 2
        sigma2_e = (0.5 / max(1, M - half)) ** 2
        for t, (p, q) in enumerate(pairs):
            d = abs(p - q) / denom
            de = abs(eps[p] - eps[q])
            for i in range(half):
                feats[t, i] = np.exp(-((d - centers_d[i]) ** 2) / (2 * sigma2_d))
            for j in range(M - half):
                feats[t, half + j] = np.exp(-((de - centers_e[j]) ** 2) / (2 * sigma2_e))
        m = np.max(feats, axis=0)
        m[m == 0] = 1.0
        feats = feats / m
        return feats

    def _build_seed_matching(
        self,
        blocks: List[List[int]],
        F_abs: np.ndarray,
        M_pair: np.ndarray,
        eta: float,
    ) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        # Normalize weights to comparable scales
        Fa = F_abs / (np.max(F_abs) if np.max(F_abs) > 0 else 1.0)
        Ma = M_pair / (np.max(M_pair) if np.max(M_pair) > 0 else 1.0)
        S = np.abs(Fa) + float(eta) * np.abs(Ma)
        for blk in blocks:
            if len(blk) < 2:
                continue
            used = set()
            # Build weighted edge list
            edges: List[Tuple[float, int, int]] = []
            for i in range(len(blk)):
                for j in range(i + 1, len(blk)):
                    p, q = blk[i], blk[j]
                    edges.append((S[p, q], p, q))
            # Greedy maximum-cardinality maximum-weight matching
            edges.sort(reverse=True)
            for w, p, q in edges:
                if p in used or q in used:
                    continue
                used.add(p)
                used.add(q)
                pairs.append((p, q))
        return pairs

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _prepare_hf(self) -> None:
        # Closed-shell default: fill alpha then beta as balanced as possible
        n_alpha = int(np.ceil(self.n_electrons / 2))
        n_beta = int(self.n_electrons - n_alpha)
        n_alpha = min(n_alpha, self.n_spatial)
        n_beta = min(n_beta, self.n_spatial)
        for p in range(n_alpha):
            qml.PauliX(wires=self._alpha(p))
        for p in range(n_beta):
            qml.PauliX(wires=self._beta(p))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the T2-SEED-FLOOR ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign or modify.
        """
        # 1) Prepare |HF>
        self._prepare_hf()

        if self.n_spatial < 2 or self.n_pairs == 0:
            return

        # Precompute pair index map for features
        # Indices for parameter slicing per layer
        layer_stride = self.params_per_layer

        for L in range(self.depth):
            base = L * layer_stride
            # Geminal s_k and t_k
            s_slice = slice(base + 0, base + self.R_g)
            t_slice = slice(base + self.R_g, base + 2 * self.R_g)
            s_vec = params[s_slice]
            t_vec = params[t_slice]

            # ZZ coefficients gamma_b (single irrep pair aggregate)
            gamma_start = base + 2 * self.R_g
            gamma_end = gamma_start + self.B
            gamma = params[slice(gamma_start, gamma_end)]

            # XY_A betas
            betaA_start = gamma_end
            betaA_end = betaA_start + self.R_xy
            betaA = params[slice(betaA_start, betaA_end)]

            # XY_B betas
            betaB_start = betaA_end
            betaB_end = betaB_start + self.M
            betaB = params[slice(betaB_start, betaB_end)]

            # Seed thetas
            seed_start = betaB_end
            seed_end = seed_start + len(self.seed_pairs)
            seed_thetas = params[slice(seed_start, seed_end)]

            # --- U_pair: pair-first AGP-like block ---
            # kappa_pq = sum_k s_k u_k(p)u_k(q), lambda_pq similar with t_k
            for idx_pair, (p, q) in enumerate(self.spatial_pairs):
                up = self.modes_g[p, :]
                uq = self.modes_g[q, :]
                if self.R_g > 0:
                    kappa_pq = qml.math.dot(s_vec, up * uq)
                    lambda_pq = qml.math.dot(t_vec, up * uq)
                else:
                    kappa_pq = 0.0
                    lambda_pq = 0.0
                # same-spin XY on alpha/beta with tied angles
                pa, qa = self._alpha(p), self._alpha(q)
                pb, qb = self._beta(p), self._beta(q)
                qml.IsingXX(phi=-kappa_pq, wires=[pa, qa])
                qml.IsingYY(phi=-kappa_pq, wires=[pa, qa])
                qml.IsingXX(phi=-kappa_pq, wires=[pb, qb])
                qml.IsingYY(phi=-kappa_pq, wires=[pb, qb])
                # exp(i lambda/4 Z_a Z_b) => IsingZZ(alpha=-lambda/2)
                qml.IsingZZ(phi=-(lambda_pq) / 2.0, wires=[pa, self._beta(p)])  # Z_{pα}Z_{pβ}
                qml.IsingZZ(phi=-(lambda_pq) / 2.0, wires=[qa, self._beta(q)])  # Z_{qα}Z_{qβ}
                qml.IsingZZ(phi=(lambda_pq) / 2.0, wires=[pa, self._beta(q)])   # -Z_{pα}Z_{qβ}
                qml.IsingZZ(phi=(lambda_pq) / 2.0, wires=[self._beta(p), qa])   # -Z_{pβ}Z_{qα}

            # --- U_ZZ: irrep-aware ZZ-Jastrow (single irrep pair aggregated) ---
            for idx_pair, (p, q) in enumerate(self.spatial_pairs):
                # phi(u,v) = sum_b gamma_b * Phi_b
                Phi = self.zz_features[idx_pair]
                phi_pq = qml.math.dot(gamma, Phi) if self.B > 0 else 0.0
                pa, qa = self._alpha(p), self._alpha(q)
                pb, qb = self._beta(p), self._beta(q)
                # same-spin
                qml.IsingZZ(phi=-(phi_pq) / 2.0, wires=[pa, qa])
                qml.IsingZZ(phi=-(phi_pq) / 2.0, wires=[pb, qb])
                # cross-spin shared
                qml.IsingZZ(phi=-(phi_pq) / 2.0, wires=[pa, qb])
                qml.IsingZZ(phi=-(phi_pq) / 2.0, wires=[pb, qa])

            # --- U_XY_A: spectral Gaussian XY ---
            for (p, q) in self.spatial_pairs:
                if self.R_xy > 0:
                    up = self.modes_xy[p, :]
                    uq = self.modes_xy[q, :]
                    thetaA = qml.math.dot(betaA, up * uq)
                else:
                    thetaA = 0.0
                pa, qa = self._alpha(p), self._alpha(q)
                pb, qb = self._beta(p), self._beta(q)
                qml.IsingXX(phi=-thetaA, wires=[pa, qa])
                qml.IsingYY(phi=-thetaA, wires=[pa, qa])
                qml.IsingXX(phi=-thetaA, wires=[pb, qb])
                qml.IsingYY(phi=-thetaA, wires=[pb, qb])

            # --- U_XY_B: feature-binned XY ---
            for idx_pair, (p, q) in enumerate(self.spatial_pairs):
                Psi = self.xyb_features[idx_pair]
                thetaB = qml.math.dot(betaB, Psi) if self.M > 0 else 0.0
                pa, qa = self._alpha(p), self._alpha(q)
                pb, qb = self._beta(p), self._beta(q)
                qml.IsingXX(phi=-thetaB, wires=[pa, qa])
                qml.IsingYY(phi=-thetaB, wires=[pa, qa])
                qml.IsingXX(phi=-thetaB, wires=[pb, qb])
                qml.IsingYY(phi=-thetaB, wires=[pb, qb])

            # --- U_seed: always-on perfect matching XY ---
            for i, (p, q) in enumerate(self.seed_pairs):
                th = seed_thetas[i] if i < len(seed_thetas) else 0.0
                pa, qa = self._alpha(p), self._alpha(q)
                pb, qb = self._beta(p), self._beta(q)
                qml.IsingXX(phi=-th, wires=[pa, qa])
                qml.IsingYY(phi=-th, wires=[pa, qa])
                qml.IsingXX(phi=-th, wires=[pb, qb])
                qml.IsingYY(phi=-th, wires=[pb, qb])

        # End of circuit; no measurements here.
