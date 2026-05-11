from typing import cast, List, Tuple, Optional

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane.numpy as qnp


class T2ROTSEEDFLOORAnsatz(BaseVQEAnsatz):
    """Trial-2 Backbone + Coverage-Aware Rotating Seed with Expressivity Floors (T2-ROTSEED-FLOOR).

    U^(ℓ) = U_seed^(ℓ) · U_XY_B^(ℓ) · U_XY_A^(ℓ) · U_ZZ^(ℓ) · U_pair^(ℓ)

    Args:
        device: device wrapper
        hamiltonian: MolecularHamiltonian
        depth: macro-layer depth L (default 2)
        eta: seed blending weight for |F| and |M_pair|
        feature_xi: length scale for |F| proxy
        irrep_blocks: optional spatial-orbital partitions (list of lists of indices)
        coverage_pair_small: geminal coverage when N_spatial<10
        coverage_pair_large: geminal coverage when N_spatial>=10
        cap_pair_small: geminal rank cap when N_spatial<10
        cap_pair_large: geminal rank cap when N_spatial>=10
        coverage_xy_small: XY_A spectral coverage when N_spatial<10
        coverage_xy_large: XY_A spectral coverage when N_spatial>=10
        cap_xy_small: XY_A rank cap when N_spatial<10
        cap_xy_large: XY_A rank cap when N_spatial>=10 and flat spectrum
        flat_spectrum_threshold: flat spectrum threshold (s_k/s_1)
        xy_floor: minimum XY_A rank
        B_max: ZZ feature bin cap
        B_floor_at: ZZ feature floor activation size
        B_floor_val: ZZ feature minimum when floor active
        M_max: XY_B feature cap
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth: Optional[int] = None,
        eta: float = 0.3,
        feature_xi: float = 1.6,
        irrep_blocks: Optional[List[List[int]]] = None,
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
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes (allowed API only)
        n_spin = int(self.hamiltonian.get_active_spin_orbitals())
        if n_spin <= 0:
            n_spin = int(self.hamiltonian.get_spin_orbitals())
        if n_spin <= 0:
            n_spin = int(self.hamiltonian.get_n_qubits())
        self.n_qubits = n_spin
        self.n_spatial = max(1, self.n_qubits // 2)

        ne = int(self.hamiltonian.get_active_electrons())
        if ne <= 0:
            ne = int(self.hamiltonian.get_electrons())
        self.n_electrons = max(0, min(ne, self.n_qubits))

        # Depth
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

        # Irreps (default: single full block)
        if not irrep_blocks:
            self.irrep_blocks: List[List[int]] = [list(range(self.n_spatial))]
        else:
            blocks: List[List[int]] = []
            for b in irrep_blocks:
                clean = [int(i) for i in b if 0 <= int(i) < self.n_spatial]
                if clean:
                    blocks.append(sorted(list(dict.fromkeys(clean))))
            if not blocks:
                blocks = [list(range(self.n_spatial))]
            self.irrep_blocks = blocks

        # Spatial pair list (within irreps)
        self.spatial_pairs: List[Tuple[int, int]] = []
        for blk in self.irrep_blocks:
            for i in range(len(blk)):
                for j in range(i + 1, len(blk)):
                    self.spatial_pairs.append((blk[i], blk[j]))
        self.n_pairs = len(self.spatial_pairs)

        # Proxies |F| and M_pair
        self.F_abs = self._build_F_abs(self.n_spatial, self.feature_xi)
        self.M_pair = np.copy(self.F_abs)

        # Geminal low-rank modes
        self.R_g, self.modes_g = self._compute_low_rank_modes(
            mat=self.M_pair,
            large=(self.n_spatial >= 10),
            cov_small=self.coverage_pair_small,
            cov_large=self.coverage_pair_large,
            cap_small=self.cap_pair_small,
            cap_large=self.cap_pair_large,
            floor_val=1,
        )
        # Ensure autodiff-compatible arrays
        self.modes_g = qnp.array(self.modes_g)

        # XY_A spectral modes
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
        # Ensure autodiff-compatible arrays
        self.modes_xy = qnp.array(self.modes_xy)

        # ZZ bins B and XY_B features M
        self.B = min(self.B_max, int(np.ceil(np.sqrt(self.n_spatial)) + 1))
        if self.n_spatial >= self.B_floor_at:
            self.B = max(self.B, self.B_floor_val)
        self.M = min(self.M_max, int(np.ceil(max(1.0, np.log2(max(2, self.n_spatial))))))
        self.M = max(2, self.M)

        # Features
        self.zz_features = self._build_radial_features(self.spatial_pairs, self.n_spatial, self.B)
        self.xyb_features = self._build_joint_features(self.spatial_pairs, self.n_spatial, self.M)

        # Coverage-aware seed weights and rotating matchings per layer
        self.coverage_scores = self._compute_coverage_scores()
        self.seed_layers: List[List[Tuple[int, int]]] = self._build_rotating_seed_layers(
            blocks=self.irrep_blocks,
            F_abs=self.F_abs,
            M_pair=self.M_pair,
            coverage=self.coverage_scores,
            eta=self.eta,
            depth=self.depth,
        )

        # Parameter accounting per layer (untied between layers)
        self.layer_sizes: List[int] = []
        base_per = 2 * self.R_g + self.B + self.R_xy + self.M
        for L in range(self.depth):
            self.layer_sizes.append(base_per + len(self.seed_layers[L]))
        self.n_params = int(np.sum(self.layer_sizes))

    # ---------- helpers ----------
    def _build_F_abs(self, n_spatial: int, xi: float) -> np.ndarray:
        idx = np.arange(n_spatial)
        dist = np.abs(idx[:, None] - idx[None, :])
        K = np.exp(-dist / max(1e-8, xi))
        if n_spatial > 1:
            for p in range(n_spatial - 1):
                K[p, p + 1] *= 1.1
                K[p + 1, p] *= 1.1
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
        return k, evecs[:, :k]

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
        cov = cov_large if large else cov_small
        cap = cap_large if large else cap_small
        k = 0
        acc = 0.0
        while k < len(evals) and acc / total < cov and k < cap:
            acc += evals[k]
            k += 1
        k = max(floor_val, min(k, len(evals)))
        if large and k > 0 and evals[0] > 0 and evals[min(k - 1, len(evals) - 1)] / evals[0] > flat_thr:
            cov = cov_large
            cap = cap_large
            k2 = 0
            acc = 0.0
            while k2 < len(evals) and acc / total < cov and k2 < cap:
                acc += evals[k2]
                k2 += 1
            k = max(floor_val, min(k2, len(evals)))
        return k, evecs[:, :k]

    def _build_radial_features(self, pairs: List[Tuple[int, int]], n_spatial: int, B: int) -> np.ndarray:
        if n_spatial <= 1 or len(pairs) == 0:
            return np.zeros((0, B), dtype=float)
        centers = (np.arange(B) + 0.5) / B
        sigma2 = (0.5 / max(1, B)) ** 2
        feats = np.zeros((len(pairs), B), dtype=float)
        denom = max(1, n_spatial - 1)
        for t, (p, q) in enumerate(pairs):
            d = abs(p - q) / denom
            for b in range(B):
                feats[t, b] = np.exp(-((d - centers[b]) ** 2) / (2 * sigma2))
        m = np.max(feats, axis=0)
        m[m == 0] = 1.0
        feats = feats / m
        return feats

    def _build_joint_features(self, pairs: List[Tuple[int, int]], n_spatial: int, M: int) -> np.ndarray:
        if n_spatial <= 1 or len(pairs) == 0:
            return np.zeros((0, M), dtype=float)
        denom = max(1, n_spatial - 1)
        eps = np.linspace(0.0, 1.0, n_spatial)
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

    def _pair_index(self, p: int, q: int) -> int:
        if p > q:
            p, q = q, p
        # linear search (pairs are small in practice); could be replaced by dict if needed
        for idx, (a, b) in enumerate(self.spatial_pairs):
            if a == p and b == q:
                return idx
        return -1

    def _compute_coverage_scores(self) -> np.ndarray:
        # Build normalized columns for W_k^{xy}(p,q) and Ψ_m(p,q)
        cov = np.zeros(self.n_pairs, dtype=float)
        # XY_A coverage
        if self.R_xy > 0:
            for k in range(self.R_xy):
                col = np.zeros(self.n_pairs, dtype=float)
                for t, (p, q) in enumerate(self.spatial_pairs):
                    col[t] = abs(self.modes_xy[p, k] * self.modes_xy[q, k])
                m = np.max(col)
                if m > 0:
                    col = col / m
                cov += col
        # XY_B features coverage
        if self.M > 0 and self.xyb_features.size > 0:
            for m_idx in range(self.M):
                col = np.abs(self.xyb_features[:, m_idx])
                m = np.max(col)
                if m > 0:
                    col = col / m
                cov += col
        return cov  # shape (n_pairs,)

    def _greedy_max_weight_matching(
        self,
        blk: List[int],
        weight: np.ndarray,
        banned_edges: set,
    ) -> List[Tuple[int, int]]:
        # weight is spatial NxN symmetric matrix over all orbitals; restrict to blk
        if len(blk) < 2:
            return []
        pairs = []
        used = set()
        # Build candidate list
        edges: List[Tuple[float, int, int]] = []
        for i in range(len(blk)):
            for j in range(i + 1, len(blk)):
                p, q = blk[i], blk[j]
                if (min(p, q), max(p, q)) in banned_edges:
                    continue
                edges.append((float(weight[p, q]), p, q))
        edges.sort(reverse=True)
        for w, p, q in edges:
            if p in used or q in used:
                continue
            used.add(p)
            used.add(q)
            pairs.append((p, q))
        # If near-perfect needed, allow edges previously banned to fill remaining vertices
        if len(used) + 1 < len(blk):
            edges2: List[Tuple[float, int, int]] = []
            for i in range(len(blk)):
                for j in range(i + 1, len(blk)):
                    p, q = blk[i], blk[j]
                    if (p in used) or (q in used):
                        continue
                    edges2.append((float(weight[p, q]) * 1e-3, p, q))  # small penalty
            edges2.sort(reverse=True)
            for w, p, q in edges2:
                if p in used or q in used:
                    continue
                used.add(p)
                used.add(q)
                pairs.append((p, q))
        return pairs

    def _build_rotating_seed_layers(
        self,
        blocks: List[List[int]],
        F_abs: np.ndarray,
        M_pair: np.ndarray,
        coverage: np.ndarray,
        eta: float,
        depth: int,
    ) -> List[List[Tuple[int, int]]]:
        # Seed weight S_seed = (|F| + eta |M_pair|) / (1 + C)
        Fa = F_abs / (np.max(F_abs) if np.max(F_abs) > 0 else 1.0)
        Ma = M_pair / (np.max(M_pair) if np.max(M_pair) > 0 else 1.0)
        base = np.abs(Fa) + float(eta) * np.abs(Ma)
        # Build per-layer matching with rotation (avoid re-using edges across layers when possible)
        layers: List[List[Tuple[int, int]]] = [[] for _ in range(depth)]
        banned_edges: set = set()
        for L in range(depth):
            # Adjust weights by coverage: divide by (1 + C)
            W = np.array(base, copy=True)
            for (p, q) in self.spatial_pairs:
                idx = self._pair_index(p, q)
                if idx >= 0:
                    W[p, q] = W[p, q] / (1.0 + coverage[idx])
                    W[q, p] = W[p, q]
            layer_pairs: List[Tuple[int, int]] = []
            for blk in blocks:
                pairs_blk = self._greedy_max_weight_matching(blk, W, banned_edges)
                layer_pairs.extend(pairs_blk)
            layers[L] = layer_pairs
            # Update banned edges to promote rotation for subsequent layers
            for (p, q) in layer_pairs:
                banned_edges.add((min(p, q), max(p, q)))
        return layers

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _prepare_hf(self) -> None:
        n_alpha = int(np.ceil(self.n_electrons / 2))
        n_beta = int(self.n_electrons - n_alpha)
        n_alpha = min(n_alpha, self.n_spatial)
        n_beta = min(n_beta, self.n_spatial)
        for p in range(n_alpha):
            qml.PauliX(wires=self._alpha(p))
        for p in range(n_beta):
            qml.PauliX(wires=self._beta(p))

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened parameters (shape (n_params,))
        """
        self._prepare_hf()
        if self.n_spatial < 2 or self.n_pairs == 0:
            return

        # Layered slicing with variable seed sizes
        offset = 0
        for L in range(self.depth):
            # Slices
            s_vec = params[slice(offset, offset + self.R_g)]
            offset += self.R_g
            t_vec = params[slice(offset, offset + self.R_g)]
            offset += self.R_g
            gamma = params[slice(offset, offset + self.B)]
            offset += self.B
            betaA = params[slice(offset, offset + self.R_xy)] if self.R_xy > 0 else qml.numpy.array([])
            offset += self.R_xy
            betaB = params[slice(offset, offset + self.M)] if self.M > 0 else qml.numpy.array([])
            offset += self.M
            seed_pairs = self.seed_layers[L]
            seed_thetas = params[slice(offset, offset + len(seed_pairs))]
            offset += len(seed_pairs)

            # U_pair
            for (p, q) in self.spatial_pairs:
                if self.R_g > 0:
                    up = self.modes_g[p, :]
                    uq = self.modes_g[q, :]
                    kappa_pq = qnp.dot(s_vec, up * uq)
                    lambda_pq = qnp.dot(t_vec, up * uq)
                else:
                    kappa_pq = 0.0
                    lambda_pq = 0.0
                pa, qa = self._alpha(p), self._alpha(q)
                pb, qb = self._beta(p), self._beta(q)
                if not qml.math.allclose(kappa_pq, 0.0):
                    qml.IsingXX(phi=-kappa_pq, wires=[pa, qa])
                    qml.IsingYY(phi=-kappa_pq, wires=[pa, qa])
                    qml.IsingXX(phi=-kappa_pq, wires=[pb, qb])
                    qml.IsingYY(phi=-kappa_pq, wires=[pb, qb])
                if not qml.math.allclose(lambda_pq, 0.0):
                    qml.IsingZZ(phi=-(lambda_pq) / 2.0, wires=[pa, self._beta(p)])
                    qml.IsingZZ(phi=-(lambda_pq) / 2.0, wires=[qa, self._beta(q)])
                    qml.IsingZZ(phi=(lambda_pq) / 2.0, wires=[pa, self._beta(q)])
                    qml.IsingZZ(phi=(lambda_pq) / 2.0, wires=[self._beta(p), qa])

            # U_ZZ
            for idx_pair, (p, q) in enumerate(self.spatial_pairs):
                Phi = qnp.array(self.zz_features[idx_pair])
                phi_pq = qnp.dot(gamma, Phi) if self.B > 0 else 0.0
                if not qml.math.allclose(phi_pq, 0.0):
                    pa, qa = self._alpha(p), self._alpha(q)
                    pb, qb = self._beta(p), self._beta(q)
                    qml.IsingZZ(phi=-(phi_pq) / 2.0, wires=[pa, qa])
                    qml.IsingZZ(phi=-(phi_pq) / 2.0, wires=[pb, qb])
                    qml.IsingZZ(phi=-(phi_pq) / 2.0, wires=[pa, qb])
                    qml.IsingZZ(phi=-(phi_pq) / 2.0, wires=[pb, qa])

            # U_XY_A
            for (p, q) in self.spatial_pairs:
                if self.R_xy > 0:
                    up = self.modes_xy[p, :]
                    uq = self.modes_xy[q, :]
                    thetaA = qnp.dot(betaA, up * uq)
                else:
                    thetaA = 0.0
                if not qml.math.allclose(thetaA, 0.0):
                    pa, qa = self._alpha(p), self._alpha(q)
                    pb, qb = self._beta(p), self._beta(q)
                    qml.IsingXX(phi=-thetaA, wires=[pa, qa])
                    qml.IsingYY(phi=-thetaA, wires=[pa, qa])
                    qml.IsingXX(phi=-thetaA, wires=[pb, qb])
                    qml.IsingYY(phi=-thetaA, wires=[pb, qb])

            # U_XY_B
            for idx_pair, (p, q) in enumerate(self.spatial_pairs):
                Psi = qnp.array(self.xyb_features[idx_pair])
                thetaB = qnp.dot(betaB, Psi) if self.M > 0 else 0.0
                if not qml.math.allclose(thetaB, 0.0):
                    pa, qa = self._alpha(p), self._alpha(q)
                    pb, qb = self._beta(p), self._beta(q)
                    qml.IsingXX(phi=-thetaB, wires=[pa, qa])
                    qml.IsingYY(phi=-thetaB, wires=[pa, qa])
                    qml.IsingXX(phi=-thetaB, wires=[pb, qb])
                    qml.IsingYY(phi=-thetaB, wires=[pb, qb])

            # U_seed (rotating matching for this layer)
            for i, (p, q) in enumerate(seed_pairs):
                th = seed_thetas[i] if i < len(seed_thetas) else 0.0
                if not qml.math.allclose(th, 0.0):
                    pa, qa = self._alpha(p), self._alpha(q)
                    pb, qb = self._beta(p), self._beta(q)
                    qml.IsingXX(phi=-th, wires=[pa, qa])
                    qml.IsingYY(phi=-th, wires=[pa, qa])
                    qml.IsingXX(phi=-th, wires=[pb, qb])
                    qml.IsingYY(phi=-th, wires=[pb, qb])

        # no measurements
