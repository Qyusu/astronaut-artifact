import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class NE_CDA_RxMC_DkZZFeatureMap(BaseFeatureMap):
    """NE‑CDA‑RxMC‑DkZZ feature map (device-agnostic, low-coherence selection, preflight checks).

    Args:
        n_qubits (int): number of qubits
        s_slot (int, optional): logical slots per canonical layer (n_min requirement). Defaults to 10.
        theta_max (float, optional): max rotation budget per encoder block. Defaults to np.pi/4.
        epsilon (float, optional): jitter magnitude for r-vectors. Defaults to 2**-12.
        mu_support (float, optional): target mutual coherence cap for ZZ supports. Defaults to 0.15.
        k_support (int, optional): sparsity of support vectors h (nonzeros). Defaults to 8.
        tau_overlap (float, optional): allowed pairwise overlap fraction (not explicitly used but kept for design). Defaults to 0.10.
        alpha_Q (float, optional): per-parameter absolute cap. Defaults to 0.5.
        Sc_y (Optional[float], optional): global budget for Y-channel; if None set to s_slot. Defaults to None.
        Sc_z (Optional[float], optional): global budget for Z-channel; if None set to s_slot. Defaults to None.
        chi (float, optional): RX pre/post conjugation angle for ZZ scaffolding. Defaults to 0.42.
        phi (float, optional): pre-inserted ZZ phase (IsingZZ) inside Rx sandwich. Defaults to 0.12.
        gamma (float, optional): per-layer global RX mixer angle. Defaults to 0.18.
        seed (int, optional): RNG seed for deterministic artifacts. Defaults to 37.

    Notes:
        - Enforces canonical preflight: requires s_slot <= n_qubits. If violated, feature_map(...) will raise RuntimeError.
        - F (feature dimension) is fixed to 80 for MNIST-PCA80.
        - No measurements are included; only state preparation/encoding operations are queued.
    """

    def __init__(
        self,
        n_qubits: int,
        s_slot: int = 10,
        theta_max: float = np.pi / 4,
        epsilon: float = 2 ** -12,
        mu_support: float = 0.15,
        k_support: int = 8,
        tau_overlap: float = 0.10,
        alpha_Q: float = 0.5,
        Sc_y: Optional[float] = None,
        Sc_z: Optional[float] = None,
        chi: float = 0.42,
        phi: float = 0.12,
        gamma: float = 0.18,
        seed: int = 37,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.s_slot: int = int(s_slot)
        self.n_min: int = int(s_slot)
        self.theta_max: float = float(theta_max)
        self.epsilon: float = float(epsilon)
        self.mu_support_target: float = float(mu_support)
        self.k_support: int = int(k_support)
        self.tau_overlap: float = float(tau_overlap)
        self.alpha_Q: float = float(alpha_Q)
        self.chi: float = float(chi)
        self.phi: float = float(phi)
        self.gamma: float = float(gamma)
        self.seed: int = int(seed)

        # constants
        self.F: int = 80  # PCA reduced feature dimension
        self._rng = np.random.RandomState(self.seed)

        # preflight policy
        self.preflight_status: str = "PASS" if self.s_slot <= self.n_qubits else "REJECT"
        self.canonical_run: bool = self.preflight_status == "PASS"

        # canonical layer count
        self.L: int = int(np.ceil(self.F / self.s_slot)) if self.s_slot > 0 else 0

        # logical-to-physical mapping policy (injective per layer): choose first s_slot wires deterministically
        self.logical_wires: List[int] = list(range(min(self.s_slot, self.n_qubits)))

        # budgets for channels (defaults)
        self.Sc_y: float = float(self.s_slot if Sc_y is None else Sc_y)
        self.Sc_z: float = float(self.s_slot if Sc_z is None else Sc_z)

        # build canonical edge schedule (one perfect matching per layer with cyclic rotation)
        self.layer_pairs: List[List[Tuple[int, int]]] = self._build_layer_pairs()
        self.m_edges_per_layer: int = len(self.layer_pairs[0]) if self.L > 0 else 0
        self.M_edges_total: int = self.m_edges_per_layer * self.L

        # construct encoder r-vectors (deterministic, near one-sparse with jitter)
        self.rY: np.ndarray
        self.rZ: np.ndarray
        self.active_mask: np.ndarray
        self.rY, self.rZ, self.active_mask = self._build_r_vectors()

        # compute alpha coefficients (box∩L2 projection and global scaling)
        self.alphaY: np.ndarray = self._compute_alpha(self.rY, self.Sc_y)
        self.alphaZ: np.ndarray = self._compute_alpha(self.rZ, self.Sc_z)

        # build low-coherence ZZ supports and beta coefficients
        self.h_list: List[np.ndarray]
        self.beta_edges: np.ndarray
        self.edge_index_map: List[List[int]]  # per-layer mapping to global edge index
        self.h_list, self.beta_edges, self.edge_index_map = self._build_zz_supports_and_betas()

    # ============================= helper builders ============================= #
    def _build_layer_pairs(self) -> List[List[Tuple[int, int]]]:
        pairs_per_layer: List[List[Tuple[int, int]]] = []
        if self.L == 0 or self.s_slot < 2:
            return [[] for _ in range(max(1, self.L))]

        # Ensure even count for perfect matching; drop last slot if odd (canonical, deterministic)
        n_match = self.s_slot if self.s_slot % 2 == 0 else self.s_slot - 1
        base_idx = list(range(n_match))

        for l in range(self.L):
            # cyclic rotation per layer l
            rot = l % n_match
            perm = base_idx[rot:] + base_idx[:rot]
            layer_pairs: List[Tuple[int, int]] = []
            for i in range(0, n_match, 2):
                a_log = perm[i]
                b_log = perm[i + 1]
                a = self.logical_wires[a_log]
                b = self.logical_wires[b_log]
                if a != b:
                    layer_pairs.append((a, b))
            pairs_per_layer.append(layer_pairs)
        return pairs_per_layer

    def _one_hot_with_jitter(self, idx: Optional[int]) -> np.ndarray:
        v = np.zeros(self.F, dtype=float)
        if idx is not None:
            v[idx] = 1.0
        # add balanced jitter with zero-mean, magnitude epsilon
        signs = self._rng.choice([-1.0, 1.0], size=self.F)
        v = v + self.epsilon * signs
        return v

    def _build_r_vectors(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # rY and rZ each of shape (L, s_slot, F);
        rY = np.zeros((self.L, self.s_slot, self.F), dtype=float)
        rZ = np.zeros((self.L, self.s_slot, self.F), dtype=float)
        active = np.zeros((self.L, self.s_slot), dtype=bool)
        for l in range(self.L):
            for j in range(self.s_slot):
                feat_idx = l * self.s_slot + j
                if feat_idx < self.F:
                    active[l, j] = True
                    rY[l, j] = self._one_hot_with_jitter(feat_idx)
                    rZ[l, j] = self._one_hot_with_jitter(feat_idx)
                else:
                    # inactive slots get jitter-only r vectors but will be masked by alpha=0
                    rY[l, j] = self._one_hot_with_jitter(None)
                    rZ[l, j] = self._one_hot_with_jitter(None)
        return rY, rZ, active

    def _compute_alpha(self, r: np.ndarray, Sc: float) -> np.ndarray:
        # r: (L, s_slot, F)
        hat_alpha = np.zeros((self.L, self.s_slot), dtype=float)
        # compute per-slot cap from ||r||_1
        for l in range(self.L):
            for j in range(self.s_slot):
                if self.active_mask[l, j]:
                    l1 = float(np.sum(np.abs(r[l, j])))
                    if l1 > 0.0:
                        cap = min(self.theta_max / (np.pi * l1), self.alpha_Q)
                    else:
                        cap = 0.0
                    hat_alpha[l, j] = cap
                else:
                    hat_alpha[l, j] = 0.0
        # per-layer L2 projection to radius R_layer = sqrt(Sc/L)
        R_layer = float(np.sqrt(Sc / max(1, self.L)))
        proj = np.zeros_like(hat_alpha)
        norms_sq_sum = 0.0
        for l in range(self.L):
            u = hat_alpha[l].copy()
            nrm = float(np.linalg.norm(u))
            if nrm > R_layer and nrm > 0.0:
                u *= (R_layer / nrm)
            proj[l] = u
            norms_sq_sum += float(np.dot(u, u))
        # global scaling to meet total budget Sc
        eta = 1.0
        if norms_sq_sum > 0.0:
            eta = min(1.0, float(np.sqrt(Sc / norms_sq_sum)))
        return proj * eta

    def _candidate_supports(self, num_candidates: int) -> List[np.ndarray]:
        # Build a deterministic low-coherence candidate library of sparse ± supports in R^F
        cands: List[np.ndarray] = []
        used_signatures = set()

        def vec_from_indices(idxs: List[int], signs: List[int]) -> np.ndarray:
            v = np.zeros(self.F, dtype=float)
            for t, s in zip(idxs, signs):
                v[t] = float(s)
            v /= np.sqrt(self.k_support)
            return v

        def add_candidate(idxs: List[int], alt_sign: bool = True):
            # canonical ordering and signature for dedup
            idxs = list(dict.fromkeys([i % self.F for i in idxs]))  # unique, preserve order
            if len(idxs) < self.k_support:
                return
            idxs = idxs[: self.k_support]
            signs = [1 if (i % 2 == 0) else -1 for i in range(self.k_support)] if alt_sign else [1] * self.k_support
            sig = tuple(sorted(idxs))
            if sig in used_signatures:
                return
            used_signatures.add(sig)
            cands.append(vec_from_indices(idxs, signs))

        # chirp-like
        A = 13
        for a in range(1, A + 1):
            for b in range(0, 3):
                idxs = [((a * i + i * i + 7 * b) % self.F) for i in range(self.k_support)]
                add_candidate(idxs, alt_sign=True)

        # expander-like via LCG
        m = 2 ** 31 - 1
        for base in range(5):
            x = 17 + 19 * base
            idxs = []
            for _ in range(self.k_support):
                x = (1103515245 * x + 12345) % m
                idxs.append(int(x % self.F))
            add_candidate(idxs, alt_sign=True)

        # arithmetic progression with coprime steps
        steps = [3, 7, 9, 11, 13, 17, 19, 21, 23]
        for s in steps:
            if np.gcd(s, self.F) != 1:
                continue
            for start in range(0, min(self.F, 8)):
                idxs = [(start + s * i) % self.F for i in range(self.k_support)]
                add_candidate(idxs, alt_sign=True)

        # random balanced (fallback diversity)
        while len(cands) < num_candidates:
            idxs = list(self._rng.choice(self.F, size=self.k_support, replace=False))
            add_candidate(idxs, alt_sign=True)

        return cands[:num_candidates]

    def _select_low_coherence(self, needed: int, relax_max: float = 0.25) -> List[np.ndarray]:
        # Greedy min-max coherence selection with deterministic ordering and relaxations
        # Build an oversized candidate pool
        pool = self._candidate_supports(num_candidates=max(5 * needed, 4 * self.F))
        selected: List[np.ndarray] = []
        mu_cap = float(self.mu_support_target)
        relax_step = 0.02

        # Precompute Gram matrix progressively for speed
        def mu_with_set(v: np.ndarray, S: List[np.ndarray]) -> float:
            if not S:
                return 0.0
            dots = [float(abs(np.dot(v, w))) for w in S]
            return max(dots)

        remaining = pool.copy()
        while len(selected) < needed:
            best = None
            best_mu = float("inf")
            best_idx = -1
            for i, cand in enumerate(remaining):
                mu = mu_with_set(cand, selected)
                if mu < best_mu:
                    best_mu = mu
                    best = cand
                    best_idx = i
            if best is None:
                break
            if best_mu <= mu_cap:
                selected.append(best)
                remaining.pop(best_idx)
            else:
                # Try to relax mu_cap deterministically
                mu_cap = min(relax_max, mu_cap + relax_step)
                # If still too strict after relaxation at this iteration, pick and move on
                selected.append(best)
                remaining.pop(best_idx)
        # If still not enough, pad deterministically
        i = 0
        while len(selected) < needed and i < len(remaining):
            selected.append(remaining[i])
            i += 1
        return selected[:needed]

    def _build_zz_supports_and_betas(self) -> Tuple[List[np.ndarray], np.ndarray, List[List[int]]]:
        # total edges across all layers
        total_edges = self.M_edges_total
        if total_edges == 0:
            return [], np.zeros(0, dtype=float), []

        # Low-coherence selection
        supports = self._select_low_coherence(needed=total_edges, relax_max=0.25)

        # hat beta per edge: min(theta_max/(pi*sqrt(k)), alpha_Q)
        b_cap = min(self.theta_max / (np.pi * np.sqrt(self.k_support)), self.alpha_Q)
        hat_beta = np.full(total_edges, b_cap, dtype=float)

        # Project to L2 ball and global scaling to meet a simple budget S_ZZ = total_edges
        S_ZZ = float(total_edges)
        nrm = float(np.linalg.norm(hat_beta))
        if nrm > 0.0 and nrm > np.sqrt(S_ZZ):
            hat_beta = hat_beta * (np.sqrt(S_ZZ) / nrm)
        # simple eta (here equals 1.0 after above projection)
        beta = hat_beta

        # Build per-layer mapping
        edge_index_map: List[List[int]] = []
        idx = 0
        for _ in range(self.L):
            layer_m = []
            for __ in range(self.m_edges_per_layer):
                layer_m.append(idx)
                idx += 1
            edge_index_map.append(layer_m)

        return supports, beta, edge_index_map

    # ============================= main circuit ============================= #
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Preflight enforcement (canonical policy)
        if self.preflight_status != "PASS":
            raise RuntimeError(
                "Preflight REJECT: s_slot (n_min) > n_qubits. Canonical run refused. "
                "Alternatives: (A) run in logical-mode simulator with >= s_slot qubits, "
                "(B) use hardware with n_qubits >= s_slot."
            )

        # Input processing
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.F:
            raise ValueError(f"Expected x shape ({self.F},), got {x.shape}.")
        x_prime = x - 0.5  # center to [−0.5,0.5]

        # Initial Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # Layers
        for l in range(self.L):
            # Pre ZZ: RX-sandwiched fixed ZZ scaffolding per edge
            pairs = self.layer_pairs[l]
            for (a, b) in pairs:
                qml.RX(phi=self.chi, wires=a)
                qml.RX(phi=self.chi, wires=b)
                qml.IsingZZ(phi=2.0 * self.phi, wires=[a, b])  # exp(-i phi Z⊗Z)
                qml.RX(phi=-self.chi, wires=a)
                qml.RX(phi=-self.chi, wires=b)

            # Data-dependent ZZ encoders
            for e_local, (a, b) in enumerate(pairs):
                e_idx = self.edge_index_map[l][e_local]
                h = self.h_list[e_idx]
                beta = self.beta_edges[e_idx]
                arg = 2.0 * np.pi * beta * float(np.dot(h, x_prime))
                qml.IsingZZ(phi=2.0 * arg, wires=[a, b])  # exp(-i arg Z⊗Z)

            # Single-qubit encoders per slot on mapped wires
            for j, w in enumerate(self.logical_wires):
                # Z-channel
                aZ = self.alphaZ[l, j]
                if aZ != 0.0:
                    rz = 2.0 * np.pi * aZ * float(np.dot(self.rZ[l, j], x_prime))
                    qml.RZ(phi=rz, wires=w)
                # Y-channel
                aY = self.alphaY[l, j]
                if aY != 0.0:
                    ry = 2.0 * np.pi * aY * float(np.dot(self.rY[l, j], x_prime))
                    qml.RY(phi=ry, wires=w)

            # Global RX mixer across all physical qubits
            for w in range(self.n_qubits):
                qml.RX(phi=self.gamma, wires=w)

        # Final Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)
