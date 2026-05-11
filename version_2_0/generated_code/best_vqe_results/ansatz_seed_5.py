from typing import cast, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class MoGAA(BaseVQEAnsatz):
    """Fragmented Molecular Graph-Attention Ansatz (MoGAA).

    Builds a weighted interaction graph over spin-orbitals, fragments it via
    spectral clustering, and applies per-fragment number-conserving mixers,
    optional fragment Jastrow ZZ terms, and inter-fragment attention-weighted
    mixers on sparsified cross edges.

    Only allowed MolecularHamiltonian get_* methods are used.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        layers (int, optional): number of layers L. Defaults to 3.
        kappa (float, optional): mixing factor for proxy two-electron indicator
            in the graph weights. Defaults to 0.5.
        F_max (int, optional): maximum number of fragments. Defaults to 6.
        inter_k (int, optional): cross-edge scaling; per pair (A,B) keep
            k = inter_k * min(|A|, |B|) top edges. Defaults to 2.
        use_jastrow (bool, optional): enable fragment ZZ corrections. Defaults to False.
        small_angle (float, optional): nominal small-angle scale for external initialization.
            Defaults to 0.05.

    Notes:
        - Per-layer parameter layout: [alpha_A for A=0..F-1, beta_{AB} over active
          unordered fragment pairs (A<B) with nonempty edge sets, (optional) zeta_A for A=0..F-1].
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        kappa: float = 0.5,
        F_max: int = 6,
        inter_k: int = 2,
        use_jastrow: bool = False,
        small_angle: float = 0.05,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        N = self.n_qubits
        n_elec_active = int(self.hamiltonian.get_active_electrons())
        n_elec_full = int(self.hamiltonian.get_electrons())
        n_elec = n_elec_active if n_elec_active > 0 else n_elec_full
        n_spatial = max(1, N // 2)

        # Spin-resolved electron counts (alpha first, then beta block)
        n_alpha = min(n_spatial, (n_elec + 1) // 2)
        n_beta = min(n_spatial, n_elec - n_alpha)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.kappa: float = float(max(0.0, kappa))
        self.F_max: int = max(2, int(F_max))
        self.inter_k: int = max(1, int(inter_k))
        self.use_jastrow: bool = bool(use_jastrow)
        self.small_angle: float = float(small_angle)

        # HF reference state |Phi_HF>
        self.hf_state = self._build_hf_state(N=N, n_spatial=n_spatial, n_alpha=n_alpha, n_beta=n_beta)

        # Occupation partitions
        self.alpha_occ = list(range(0, max(0, n_alpha)))
        self.alpha_vir = list(range(max(0, n_alpha), n_spatial))
        self.beta_occ = list(range(n_spatial, n_spatial + max(0, n_beta)))
        self.beta_vir = list(range(n_spatial + max(0, n_beta), N))
        self.occ_set = set(self.alpha_occ + self.beta_occ)

        # Build weighted interaction matrix (proxy for |h_ij| + kappa * max_r |h_ir rj|)
        self.W = self._build_weight_matrix(N=N, n_spatial=n_spatial, occ_set=self.occ_set, kappa=self.kappa)

        # Fragmentation via spectral clustering
        min_F = 2 if N < 6 else 3
        cap_F = min(self.F_max, max(2, N // 2), N)
        F = self._choose_num_fragments(self.W, min_F=min_F, max_F=cap_F)
        self.fragments: List[List[int]] = self._spectral_cluster(self.W, F=F)
        # Remove any empty fragments (robustness)
        self.fragments = [frag for frag in self.fragments if len(frag) > 0]
        self.F = len(self.fragments) if len(self.fragments) > 0 else 1
        if self.F == 1:
            self.fragments = [list(range(N))]

        # Intra-fragment topology (ring per spin within fragment)
        self.intra_edges: List[List[Tuple[int, int]]] = []
        for frag in self.fragments:
            self.intra_edges.append(self._build_intra_edges_for_fragment(frag=frag, n_spatial=n_spatial))

        # Inter-fragment attention edges per unordered pair with normalized weights
        self.frag_pairs: List[Tuple[int, int]] = []
        self.inter_edges: Dict[Tuple[int, int], List[Tuple[int, int, float]]] = {}
        for a in range(self.F):
            for b in range(a + 1, self.F):
                pairs = self._build_inter_pairs(
                    frag_a=self.fragments[a],
                    frag_b=self.fragments[b],
                    W=self.W,
                    n_spatial=n_spatial,
                    inter_k=self.inter_k,
                )
                if len(pairs) > 0:
                    self.frag_pairs.append((a, b))
                    self.inter_edges[(a, b)] = pairs

        # Optional fragment Jastrow pairs per fragment (normalized weights)
        self.jastrow_pairs: List[List[Tuple[int, int, float]]] = []
        for frag in self.fragments:
            self.jastrow_pairs.append(self._build_jastrow_pairs(frag=frag, N=N, n_spatial=n_spatial))

        # Parameter counting per layer
        num_alpha = self.F
        num_beta = len(self.frag_pairs)
        num_zeta = self.F if self.use_jastrow else 0
        per_layer = num_alpha + num_beta + num_zeta
        self.n_params = int(self.layers * per_layer)

    def _build_hf_state(self, N: int, n_spatial: int, n_alpha: int, n_beta: int):
        bits = [0] * N
        for i in range(min(n_alpha, n_spatial)):
            bits[i] = 1
        for j in range(min(n_beta, n_spatial)):
            w = n_spatial + j
            if w < N:
                bits[w] = 1
        return qml.numpy.array(bits, dtype=int)

    def _build_weight_matrix(self, N: int, n_spatial: int, occ_set: set, kappa: float) -> np.ndarray:
        # Heuristic proxy combining one-electron-like proximity and two-electron-like indicators
        if N <= 1:
            return np.zeros((N, N), dtype=float)
        M = np.zeros((N, N), dtype=float)
        sigma = max(1.0, n_spatial / 4.0)
        for i in range(N - 1):
            sp_i = i if i < n_spatial else i - n_spatial
            spin_i = 0 if i < n_spatial else 1
            occ_i = i in occ_set
            for j in range(i + 1, N):
                sp_j = j if j < n_spatial else j - n_spatial
                spin_j = 0 if j < n_spatial else 1
                occ_j = j in occ_set
                dist = abs(sp_i - sp_j)
                # one-electron proxy (stronger for near neighbors and occ-vir same-spin)
                base = np.exp(-dist / sigma)
                same_spin = (spin_i == spin_j)
                occvir = (occ_i != occ_j)
                occvir_boost = 1.5 if (same_spin and occvir) else 1.0
                nn_boost = 1.2 if dist == 1 else 1.0
                edge_boost = 1.1 if (sp_i == 0 or sp_j == 0 or sp_i == n_spatial - 1 or sp_j == n_spatial - 1) else 1.0
                w1 = base * occvir_boost * nn_boost * edge_boost
                # two-electron-like proxy (on-site alpha-beta, near-neighbor density terms)
                cross_spin_on_site = 1.5 if ((spin_i != spin_j) and (sp_i == sp_j)) else 1.0
                density_decay = 1.0 / (1.0 + dist)
                w2 = density_decay * cross_spin_on_site
                # combine; allow small cross-spin connectivity for clustering but XY will filter later
                spin_scale = 1.0 if same_spin else 0.3
                w = spin_scale * (w1 + kappa * w2)
                M[i, j] = w
                M[j, i] = w
        # Small diagonal to stabilize Laplacian
        diag_eps = 1e-6 if np.all(M == 0) else 1e-3 * np.mean(M[M > 0])
        np.fill_diagonal(M, diag_eps)
        return M

    def _choose_num_fragments(self, W: np.ndarray, min_F: int, max_F: int) -> int:
        N = W.shape[0]
        max_F = max(min_F, min(max_F, N))
        if N <= min_F:
            return max(1, N)
        D = np.diag(np.sum(W, axis=1))
        # normalized Laplacian
        with np.errstate(divide="ignore"):
            D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(np.diag(D), 1e-12)))
        L = np.eye(N) - D_inv_sqrt @ W @ D_inv_sqrt
        vals, _ = np.linalg.eigh(L)
        vals = np.clip(vals, 0.0, None)
        diffs = np.diff(vals)
        if diffs.size == 0:
            return min_F
        # Take index of the largest eigengap beyond the very first element, then clip
        order = np.argsort(diffs)[::-1]
        # Prefer the second-largest gap when available to avoid trivial split
        idx_choice = int(order[1]) if order.size >= 2 else int(order[0])
        F_raw = idx_choice + 1  # number of clusters suggestion
        F = int(max(min_F, min(max_F, max(1, F_raw))))
        return F

    def _spectral_cluster(self, W: np.ndarray, F: int) -> List[List[int]]:
        N = W.shape[0]
        if F <= 1 or N <= 1:
            return [list(range(N))]
        D = np.diag(np.sum(W, axis=1))
        with np.errstate(divide="ignore"):
            D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(np.diag(D), 1e-12)))
        L = np.eye(N) - D_inv_sqrt @ W @ D_inv_sqrt
        vals, vecs = np.linalg.eigh(L)
        order = np.argsort(vals)
        U = vecs[:, order[:F]]  # N x F (smallest eigenvectors)
        # Row-normalize
        norms = np.linalg.norm(U, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        X = U / norms
        # K-means (deterministic init)
        rng = np.random.RandomState(0)
        cent_idx = rng.choice(N, size=F, replace=False)
        C = X[cent_idx, :].copy()
        labels = np.zeros(N, dtype=int)
        for _ in range(25):
            dists = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for k in range(F):
                mask = labels == k
                if np.any(mask):
                    C[k, :] = X[mask, :].mean(axis=0)
                else:
                    # reinitialize empty cluster center
                    C[k, :] = X[rng.randint(0, N), :]
        frags: List[List[int]] = []
        for k in range(F):
            frag = [i for i in range(N) if labels[i] == k]
            if len(frag) > 0:
                frags.append(frag)
        if len(frags) == 0:
            frags = [list(range(N))]
        return frags

    def _same_spin(self, i: int, j: int, n_spatial: int) -> bool:
        return (i < n_spatial) == (j < n_spatial)

    def _build_intra_edges_for_fragment(self, frag: Sequence[int], n_spatial: int) -> List[Tuple[int, int]]:
        # Build ring per spin inside fragment using ordering by spatial index
        edges: List[Tuple[int, int]] = []
        for spin in [0, 1]:
            nodes = [w for w in frag if ((w < n_spatial) == (spin == 0))]
            if len(nodes) >= 2:
                nodes_sorted = sorted(nodes, key=lambda x: (x if x < n_spatial else x - n_spatial))
                # ring connections
                for t in range(len(nodes_sorted)):
                    p = nodes_sorted[t]
                    q = nodes_sorted[(t + 1) % len(nodes_sorted)]
                    if p != q:
                        edges.append((p, q))
        # Deduplicate
        seen = set()
        uniq: List[Tuple[int, int]] = []
        for (p, q) in edges:
            e = (min(p, q), max(p, q))
            if e not in seen:
                seen.add(e)
                uniq.append(e)
        return uniq

    def _build_inter_pairs(
        self,
        frag_a: Sequence[int],
        frag_b: Sequence[int],
        W: np.ndarray,
        n_spatial: int,
        inter_k: int,
    ) -> List[Tuple[int, int, float]]:
        # Candidate same-spin cross pairs with weights from W
        cands: List[Tuple[int, int, float]] = []
        for i in frag_a:
            for j in frag_b:
                if self._same_spin(i, j, n_spatial):
                    w = float(W[i, j])
                    if w > 0:
                        cands.append((i, j, w))
        if len(cands) == 0:
            return []
        cands.sort(key=lambda t: t[2], reverse=True)
        k_keep = min(len(cands), inter_k * min(len(frag_a), len(frag_b)))
        sel = cands[:k_keep]
        ssum = float(sum(w for _, _, w in sel))
        if ssum > 0:
            sel = [(p, q, w / ssum) for (p, q, w) in sel]
        else:
            uni = 1.0 / float(len(sel))
            sel = [(p, q, uni) for (p, q, _) in sel]
        return sel

    def _build_jastrow_pairs(self, frag: Sequence[int], N: int, n_spatial: int) -> List[Tuple[int, int, float]]:
        # Select top-|frag| pairs within fragment by a Coulomb-like proxy and normalize
        nodes = list(frag)
        if len(nodes) < 2:
            return []
        pairs: List[Tuple[int, int, float]] = []
        sigma = max(1.0, n_spatial / 4.0)
        for a in range(len(nodes) - 1):
            i = nodes[a]
            sp_i = i if i < n_spatial else i - n_spatial
            spin_i = 0 if i < n_spatial else 1
            for b in range(a + 1, len(nodes)):
                j = nodes[b]
                sp_j = j if j < n_spatial else j - n_spatial
                spin_j = 0 if j < n_spatial else 1
                dist = abs(sp_i - sp_j)
                base = np.exp(-dist / sigma)
                same_spin = (spin_i == spin_j)
                same_orb_cross_spin = (spin_i != spin_j) and (sp_i == sp_j)
                boost = 1.2 if same_orb_cross_spin else (1.05 if same_spin else 1.0)
                w = float(base * boost)
                if w > 0:
                    pairs.append((i, j, w))
        if len(pairs) == 0:
            return []
        pairs.sort(key=lambda t: t[2], reverse=True)
        t_keep = min(len(nodes), len(pairs))
        sel = pairs[:t_keep]
        ssum = float(sum(w for _, _, w in sel))
        if ssum > 0:
            sel = [(p, q, w / ssum) for (p, q, w) in sel]
        else:
            uni = 1.0 / float(len(sel))
            sel = [(p, q, uni) for (p, q, _) in sel]
        return sel

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the MoGAA ansatz circuit.

        Per-layer parameter layout: [alpha_A (A=0..F-1), beta_{AB} over active
        unordered pairs in self.frag_pairs, (optional) zeta_A (A=0..F-1)].
        """
        N = self.n_qubits
        qml.BasisState(state=self.hf_state, wires=list(range(N)))

        idx = 0
        for _ in range(self.layers):
            # Slice layer parameters
            # Alphas for intra-fragment mixers
            alphas = [params[idx + a] for a in range(self.F)]
            idx += self.F
            # Betas for inter-fragment attention blocks (in self.frag_pairs order)
            betas: Dict[Tuple[int, int], float] = {}
            for pair in self.frag_pairs:
                betas[pair] = params[idx]
                idx += 1
            # Zetas for Jastrow (if enabled)
            zetas = [params[idx + a] for a in range(self.F)] if self.use_jastrow else None
            if self.use_jastrow:
                idx += self.F

            # Intra-fragment XY mixers and optional Jastrow ZZ per fragment
            for a in range(self.F):
                alpha_a = alphas[a]
                for (p, q) in self.intra_edges[a]:
                    # IsingXY(phi) = exp(i * phi/4 (XX+YY)); want exp(-i alpha * (XX+YY)/2)
                    qml.IsingXY(phi=-2.0 * alpha_a, wires=[p, q])
                if self.use_jastrow and zetas is not None:
                    zeta_a = zetas[a]
                    for (p, q, w) in self.jastrow_pairs[a]:
                        # IsingZZ(phi) = exp(i * phi/2 ZZ); want exp(-i zeta * w * ZZ)
                        qml.IsingZZ(phi=-2.0 * zeta_a * w, wires=[p, q])

            # Inter-fragment attention-weighted XY mixers
            for (a, b) in self.frag_pairs:
                beta_ab = betas[(a, b)]
                for (p, q, w) in self.inter_edges[(a, b)]:
                    qml.IsingXY(phi=-2.0 * beta_ab * w, wires=[p, q])
