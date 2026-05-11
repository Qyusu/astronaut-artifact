from typing import cast, List, Tuple, Optional, Sequence

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import warnings

import numpy as np

# Suppress NumPy 2.0 deprecation warning emitted by autograd's ArrayBox
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r".*__array_wrap__ must accept context and return_scalar.*",
)


class S2BE2JPGExactTwistNetV3(BaseVQEAnsatz):
    """S2-BE-2J-PG-ExactTwistNet-v3 ansatz.

    Skeleton per layer: Mixer A -> PT-kicker -> PT(kappa) -> J1 (low-rank, SU(2) & seniority-0) -> PT(-lambda kappa) -> Mixer B -> Twisted J2.

    Notes:
    - Spin-orbital wire convention: for spatial orbital p, wires are (2*p -> alpha, 2*p+1 -> beta).
    - Jastrow factors operate on spatial pair-number operators N_p = n_{pα}+n_{pβ}, compiled into single-qubit RZ and IsingZZ gates in Z basis.
    - PT and mixers are pair-preserving Givens rotations (SingleExcitation) applied identically on α and β to preserve SU(2).
    - The low-rank factors can be provided; if None, synthetic Coulomb-like factors are generated and sparsified.

    Hyperparameters (with symmetry- and practicality-oriented defaults):
    - layers: number of repeating skeleton layers.
    - eta_ev: explained variance target for automatic rank selection m (proxy based on factor norms).
    - tau: relative truncation threshold for factor entries.
    - s_max: cap on spatial support size for each factor (None -> automatic).
    - lambda_scale: scaling used in PT(-lambda * kappa) block.
    - epsilon_kicker: small angle for the PT-kicker and its diagonal sandwich.
    - cluster_count: number of twist scalars (twisted J2 clusters).
    - mix_depth: number of mixer cycles; each cycle applies both even and odd neighbor couplings once.
    - closed_ring: if True, neighbor graph is a ring; otherwise, an open chain.
    - l_factors: optional external low-rank factors with shape (R_full, n_spatial).
    - twist_scale: base scale for twisted J2 ZZ couplings.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        eta_ev: float = 0.95,
        tau: float = 1e-3,
        s_max: Optional[int] = None,
        lambda_scale: float = 0.5,
        epsilon_kicker: float = 0.04,
        cluster_count: Optional[int] = None,
        mix_depth: int = 1,
        closed_ring: bool = True,
        l_factors: Optional[Sequence[Sequence[float]]] = None,
        twist_scale: float = 0.2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.n_qubits
        # spatial orbital count (assume even number of spin orbitals)
        self.n_spatial: int = max(1, self.n_spin_orbitals // 2)

        # Store hyperparameters
        self.layers: int = max(1, int(layers))
        self.eta_ev: float = float(eta_ev)
        self.tau: float = float(tau)
        self.lambda_scale: float = float(lambda_scale)
        self.epsilon_kicker: float = float(epsilon_kicker)
        self.mix_depth: int = max(1, int(mix_depth))
        self.closed_ring: bool = bool(closed_ring)
        self.twist_scale: float = float(twist_scale)

        # Derived hyperparameters with automatic defaults
        default_smax = min(32, max(8, self.n_spatial // 4))
        if s_max is None:
            self.s_max: int = max(1, min(default_smax, self.n_spatial))
        else:
            self.s_max = max(1, min(int(s_max), self.n_spatial))

        default_clusters = min(8, max(2, self.n_spatial // 6))
        if cluster_count is None:
            self.cluster_count: int = max(1, min(default_clusters, max(1, self.n_spatial - 1)))
        else:
            self.cluster_count = max(1, min(int(cluster_count), max(1, self.n_spatial - 1)))

        # Mapping: spatial -> wires (alpha, beta)
        self.spatial_wires: List[Tuple[int, int]] = [
            (2 * p, 2 * p + 1) if 2 * p + 1 < self.n_spin_orbitals else (2 * p, 2 * p)
            for p in range(self.n_spatial)
        ]

        # Build neighbor edges on spatial graph (for mixers and PT)
        self.spatial_edges_all: List[Tuple[int, int]] = self._build_neighbor_edges(
            n_sp=self.n_spatial, closed=self.closed_ring
        )
        self.edges_even, self.edges_odd = self._split_even_odd_edges(self.spatial_edges_all)

        # Build twisted J2 cluster edges
        self.cluster_edges: List[List[Tuple[int, int]]] = self._build_twist_clusters(
            n_sp=self.n_spatial, cluster_count=self.cluster_count
        )

        # Low-rank factors (spatial) with SU(2) symmetry by construction
        self.L_factors: List[np.ndarray] = self._init_low_rank_factors(
            l_factors_in=l_factors
        )
        self.m_factors: int = len(self.L_factors)

        # PT-kicker diagonal direction u^(1)
        if self.m_factors > 0:
            self.u1_lvec: np.ndarray = self.L_factors[0].copy()
        else:
            # uniform fallback
            self.u1_lvec = np.ones(self.n_spatial, dtype=float)
            norm = np.linalg.norm(self.u1_lvec)
            if norm > 0:
                self.u1_lvec = self.u1_lvec / norm

        # Parameter counting per layer
        edges_total = len(self.spatial_edges_all)
        mix_params_per_mixer = self.mix_depth * edges_total
        pt_params_per_layer = edges_total
        jastrow_params_per_layer = self.m_factors
        twist_params_per_layer = self.cluster_count

        params_per_layer = (
            mix_params_per_mixer  # Mixer A
            + pt_params_per_layer  # PT(kappa)
            + jastrow_params_per_layer  # J1
            + mix_params_per_mixer  # Mixer B
            + twist_params_per_layer  # Twisted J2
        )
        self.n_params: int = self.layers * params_per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-BE-2J-PG-ExactTwistNet-v3 quantum circuit.

        Args:
            params (qml.numpy.ndarray): Flattened parameter vector of shape (n_params,).
                Order per layer:
                    [MixerA (mix_depth * |E|), PT kappa (|E|), J1 (m), MixerB (mix_depth * |E|), Twist (cluster_count)].
        """
        # Prepare HF reference by occupying lowest spin orbitals
        n_e = self._get_active_electron_count()
        n_occ = int(min(max(0, n_e), self.n_spin_orbitals))
        for w in range(n_occ):
            qml.PauliX(wires=w)

        # Early exit if trivial system
        if self.n_spatial <= 0:
            return

        idx = 0
        edges_all = self.spatial_edges_all
        E = len(edges_all)

        for _layer in range(self.layers):
            # Mixer A: pair-preserving Givens rotations (α and β identical)
            idx = self._apply_mixer_from_params(params=params, start_idx=idx)

            # PT-kicker sandwich with diagonal exact twist using u^(1)
            self._apply_PT_constant(angle=self.epsilon_kicker)
            self._apply_jastrow_from_lvec(theta=self.epsilon_kicker, lvec=self.u1_lvec)
            self._apply_PT_constant(angle=-self.epsilon_kicker)
            self._apply_jastrow_from_lvec(theta=-self.epsilon_kicker, lvec=self.u1_lvec)

            # PT(kappa): trainable transport on neighbor graph
            if E > 0:
                kappa_vals: List[float] = []
                # one parameter per spatial edge
                for _ in range(E):
                    kappa_vals.append(params[idx])
                    idx += 1
                self._apply_PT_from_list(kappa_vals)
            else:
                kappa_vals = []

            # J1: low-rank diagonal SU(2) Jastrow with m factors
            for r in range(self.m_factors):
                theta_r = params[idx]
                idx += 1
                self._apply_jastrow_from_lvec(theta=theta_r, lvec=self.L_factors[r])

            # PT(-lambda * kappa): reuse the same kappa with scaling
            if E > 0 and len(kappa_vals) == E:
                self._apply_PT_from_list([-self.lambda_scale * kv for kv in kappa_vals])

            # Mixer B
            idx = self._apply_mixer_from_params(params=params, start_idx=idx)

            # Twisted J2: cluster-based ZZ with shared scalars per cluster
            for c in range(self.cluster_count):
                s_c = params[idx]
                idx += 1
                self._apply_twist_cluster(cluster_index=c, scalar=s_c)

        # Ensure we've consumed exactly n_params (helpful during development; benign if not used).
        # No measurement operations here.
        return

    # ----------------------------
    # Internal helpers
    # ----------------------------
    def _get_active_electron_count(self) -> int:
        try:
            ne_act = int(self.hamiltonian.get_active_electrons())
            if ne_act > 0:
                return ne_act
        except Exception:
            pass
        try:
            return int(self.hamiltonian.get_electrons())
        except Exception:
            return 0

    @staticmethod
    def _build_neighbor_edges(n_sp: int, closed: bool = True) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if n_sp <= 1:
            return edges
        for p in range(n_sp - 1):
            edges.append((p, p + 1))
        if closed and n_sp > 2:
            edges.append((n_sp - 1, 0))
        return edges

    @staticmethod
    def _split_even_odd_edges(edges: List[Tuple[int, int]]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        even_edges: List[Tuple[int, int]] = []
        odd_edges: List[Tuple[int, int]] = []
        for (u, v) in edges:
            low = min(u, v)
            if low % 2 == 0:
                even_edges.append((u, v))
            else:
                odd_edges.append((u, v))
        return even_edges, odd_edges

    @staticmethod
    def _largest_m_indices_by_magnitude(vec: np.ndarray, m: int) -> np.ndarray:
        if m >= vec.size:
            return np.arange(vec.size, dtype=int)
        idxs = np.argpartition(np.abs(vec), -m)[-m:]
        return idxs[np.argsort(-np.abs(vec[idxs]))]

    def _init_low_rank_factors(self, l_factors_in: Optional[Sequence[Sequence[float]]]) -> List[np.ndarray]:
        n_sp = self.n_spatial
        if n_sp <= 0:
            return []

        # Acquire candidate factors
        if l_factors_in is not None:
            L = np.array(l_factors_in, dtype=float).reshape(len(l_factors_in), n_sp)
        else:
            # Synthetic Coulomb-like low-rank factors: localized exponentials placed across the chain
            # Choose rank via geometric weight model to meet eta_ev
            rho = 0.5
            # Find minimal m so that 1 - rho^m >= eta_ev
            if self.eta_ev >= 1.0:
                m_guess = min(n_sp, 8)
            else:
                m_guess = int(math.ceil(max(1e-9, math.log(max(1e-12, 1.0 - self.eta_ev), rho))))
                m_guess = min(max(1, m_guess), min(n_sp, 8))
            centers = np.linspace(0, n_sp - 1, num=m_guess)
            gamma = max(0.6, 1.2 * (1.0 / max(1, n_sp - 1)))
            L_list = []
            for c in centers:
                coords = np.arange(n_sp)
                lvec = np.exp(-gamma * np.abs(coords - c))
                # center-zero mean to roughly emulate Coulomb repulsion structure
                lvec = lvec - np.mean(lvec)
                # normalize
                nrm = np.linalg.norm(lvec)
                lvec = lvec / nrm if nrm > 0 else lvec
                L_list.append(lvec)
            L = np.stack(L_list, axis=0)

        # Rank selection using factor norms as proxy for explained variance
        norms2 = np.sum(L * L, axis=1)
        order = np.argsort(-norms2)
        L = L[order]
        cum = np.cumsum(norms2[order])
        total = float(np.sum(norms2)) if float(np.sum(norms2)) > 0 else 1.0
        m_auto = int(np.searchsorted(cum, self.eta_ev * total) + 1)
        m_auto = min(max(1, m_auto), L.shape[0])
        L = L[:m_auto]

        # Truncate/sparsify each factor at spatial level; enforce identical α/β by construction
        L_out: List[np.ndarray] = []
        for r in range(L.shape[0]):
            lvec = L[r].copy()
            if lvec.size == 0:
                continue
            # relative magnitude threshold
            thr = self.tau * float(np.max(np.abs(lvec)))
            mask = np.abs(lvec) >= thr
            lvec = np.where(mask, lvec, 0.0)
            # cap support to s_max by taking top-|.| entries
            supp_idx = np.nonzero(np.abs(lvec) > 0)[0]
            if supp_idx.size > self.s_max:
                keep_idx = self._largest_m_indices_by_magnitude(lvec, self.s_max)
                new_l = np.zeros_like(lvec)
                new_l[keep_idx] = lvec[keep_idx]
                lvec = new_l
            # renormalize to L2=1 for numerical stability
            nrm = float(np.linalg.norm(lvec))
            if nrm > 0:
                lvec = lvec / nrm
            L_out.append(lvec)

        return L_out

    def _apply_pair_excitation(self, p: int, q: int, angle: float) -> None:
        # Apply identical single-excitation on α-α and β-β pairs to preserve SU(2)
        wa_alpha, wa_beta = self.spatial_wires[p]
        wb_alpha, wb_beta = self.spatial_wires[q]
        # alpha-alpha
        qml.SingleExcitation(phi=angle, wires=[wa_alpha, wb_alpha])
        # beta-beta
        # avoid duplicate when beta wire equals alpha (degenerate odd-qubit edge case)
        if wa_beta != wb_beta:
            qml.SingleExcitation(phi=angle, wires=[wa_beta, wb_beta])

    def _apply_PT_constant(self, angle: float) -> None:
        for (p, q) in self.spatial_edges_all:
            self._apply_pair_excitation(p=p, q=q, angle=angle)

    def _apply_PT_from_list(self, kappa_vals: Sequence[float]) -> None:
        # kappa_vals ordered according to self.spatial_edges_all
        for (edge, kappa) in zip(self.spatial_edges_all, kappa_vals):
            p, q = edge
            self._apply_pair_excitation(p=p, q=q, angle=kappa)

    def _apply_mixer_from_params(self, params: qml.numpy.ndarray, start_idx: int) -> int:
        idx = start_idx
        # Each mixer cycle sweeps even then odd edges; one parameter per edge per cycle
        for _cycle in range(self.mix_depth):
            for (p, q) in self.edges_even:
                angle = params[idx]
                idx += 1
                self._apply_pair_excitation(p=p, q=q, angle=angle)
            for (p, q) in self.edges_odd:
                angle = params[idx]
                idx += 1
                self._apply_pair_excitation(p=p, q=q, angle=angle)
        return idx

    def _apply_jastrow_from_lvec(self, theta: float, lvec: np.ndarray) -> None:
        # Implements exp(-i theta (sum_p l_p N_p)^2) with N_p = n_{pα}+n_{pβ}
        # Decomposition: up to a global phase,
        #   exp(+i theta C * sum_{i in spin} l_{p(i)} Z_i) * prod_{i<j} exp(-i (theta/2) l_i l_j Z_i Z_j)
        # where C = sum_p l_p and l_i == l_{p(i)} for spin orbital i.
        if self.n_spatial <= 0:
            return
        C = float(np.sum(lvec))

        # Apply single-qubit Z rotations (identical for α and β of same spatial orbital)
        for p in range(self.n_spatial):
            l_p = float(lvec[p])
            if l_p == 0.0:
                continue
            phi = -2.0 * theta * C * l_p  # RZ(phi) = exp(-i phi/2 Z) matches exp(+i theta C l_p Z)
            wa, wb = self.spatial_wires[p]
            qml.RZ(phi=phi, wires=wa)
            if wb != wa:
                qml.RZ(phi=phi, wires=wb)

        # Apply ZZ couplings over all unordered pairs of spin wires within truncated support
        # Collect spin wires belonging to nonzero spatial indices
        active_spatial = np.nonzero(np.abs(lvec) > 0)[0].tolist()
        spin_wires: List[Tuple[int, float]] = []
        for p in active_spatial:
            lw = float(lvec[p])
            wa, wb = self.spatial_wires[p]
            spin_wires.append((wa, lw))
            if wb != wa:
                spin_wires.append((wb, lw))
        # Unique pairs
        n_sw = len(spin_wires)
        for i in range(n_sw):
            wi, li = spin_wires[i]
            for j in range(i + 1, n_sw):
                wj, lj = spin_wires[j]
                if wi == wj:
                    continue
                # exp(-i (theta/2) li*lj Z_i Z_j) -> IsingZZ(phi) with phi = theta * li * lj
                phi_zz = theta * li * lj
                qml.IsingZZ(phi=phi_zz, wires=[wi, wj])

    def _build_twist_clusters(self, n_sp: int, cluster_count: int) -> List[List[Tuple[int, int]]]:
        # Build cluster edge sets with strides 1..cluster_count (capped by n_sp-1), avoiding duplicates
        clusters: List[List[Tuple[int, int]]] = []
        if n_sp <= 1:
            for _ in range(max(1, cluster_count)):
                clusters.append([])
            return clusters
        max_stride = max(1, min(cluster_count, n_sp - 1))
        for c in range(max_stride):
            stride = c + 1
            edges_set = set()
            for p in range(n_sp):
                q = (p + stride) % n_sp
                if p == q:
                    continue
                a, b = (p, q) if p < q else (q, p)
                edges_set.add((a, b))
            clusters.append(sorted(list(edges_set)))
        # If requested cluster_count > max_stride, pad with empty clusters
        while len(clusters) < cluster_count:
            clusters.append([])
        return clusters

    def _apply_twist_cluster(self, cluster_index: int, scalar: float) -> None:
        # Apply ZZ with shared scalar on selected cluster edges (α-α and β-β)
        if cluster_index < 0 or cluster_index >= len(self.cluster_edges):
            return
        edges = self.cluster_edges[cluster_index]
        if not edges:
            return
        for (p, q) in edges:
            wa_a, wa_b = self.spatial_wires[p]
            wb_a, wb_b = self.spatial_wires[q]
            phi = self.twist_scale * scalar
            # alpha-alpha
            qml.IsingZZ(phi=phi, wires=[wa_a, wb_a])
            # beta-beta
            if wa_b != wb_b:
                qml.IsingZZ(phi=phi, wires=[wa_b, wb_b])
