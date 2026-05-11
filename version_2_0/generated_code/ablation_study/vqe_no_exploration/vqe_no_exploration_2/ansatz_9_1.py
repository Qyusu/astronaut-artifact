from typing import List, Tuple, Optional, cast

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TwinPDExactR2SAGLRJv3(BaseVQEAnsatz):
    """TwinPD-Exact-R2-SAG-LRJ v3 (scored+manifold-aware)

    Hardware-efficient, spin-adapted, particle-conserving ansatz featuring:
      - Two PD (pair-doubles-like) layers with mode supports (SU(2) singlet preserved via twin-spin operations)
      - Spin-adapted Gaussian Givens blocks (local and long-range/R2)
      - On-site spin-summed Z phases
      - Long-range low-rank Jastrow and residual Jastrow density-density entanglers

    Design is independent of qubit number, using only Hamiltonian getters.

    Args:
        device: Target device wrapper
        hamiltonian: MolecularHamiltonian (use only allowed getters)
        K1: number of PD(1) modes (default set adaptively)
        K2: number of PD(2) modes (default set adaptively as ceil(K1/2))
        s1_size: support size per PD(1) mode (edges per mode)
        s2_size: support size per PD(2) mode (edges per mode)
        loc_range: local Gaussian coupling range (in spatial orbital index distance)
        r2_degree: number of long-range Gaussian links per spatial orbital
        r2_max_range: maximum range considered for R2 links (None -> full span)
        include_lambda_phases: include spin-summed on-site Z phases
        jastrow_rank: rank R' of the LR Jastrow (None -> adaptive)
        jastrow_xi: spatial correlation length for LR Jastrow weights v_{rp}
        jastrow_edges_per_orb: residual Jastrow degree per spatial orbital
        seed_support: deterministic seed for mode center spacing (int)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        K1: Optional[int] = None,
        K2: Optional[int] = None,
        s1_size: Optional[int] = None,
        s2_size: Optional[int] = None,
        loc_range: int = 1,
        r2_degree: int = 2,
        r2_max_range: Optional[int] = None,
        include_lambda_phases: bool = True,
        jastrow_rank: Optional[int] = None,
        jastrow_xi: float = 1.5,
        jastrow_edges_per_orb: int = 2,
        seed_support: int = 13,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes (only allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        if n_spin_orb is None or n_spin_orb <= 0:
            n_spin_orb = self.n_qubits
        self.n_spin_orb = n_spin_orb
        self.n_spatial: int = max(1, self.n_spin_orb // 2)

        # electrons for HF state
        n_act_e = self.hamiltonian.get_active_electrons()
        self.n_elec: int = n_act_e if (n_act_e is not None and n_act_e > 0) else self.hamiltonian.get_electrons()
        if self.n_elec is None or self.n_elec < 0:
            self.n_elec = min(self.n_spin_orb, self.n_spin_orb // 2 * 2)

        # hyperparameters (adaptive defaults aiming for high accuracy while efficient)
        m = self.n_spatial
        self.loc_range = max(0, int(loc_range))
        self.r2_degree = max(0, int(r2_degree))
        self.r2_max_range = r2_max_range if (r2_max_range is not None) else (m - 1)
        self.include_lambda_phases = bool(include_lambda_phases)
        self.jastrow_xi = float(jastrow_xi)
        self.jastrow_edges_per_orb = max(0, int(jastrow_edges_per_orb))

        # PD mode counts and supports (adaptive defaults)
        if K1 is None:
            # robust default: cover majority with ~min(8, m), but at least 1
            K1 = max(1, min(8, m))
        if K2 is None:
            K2 = max(1, int(np.ceil(K1 / 2)))
        if s1_size is None:
            s1_size = max(2, min(8, 2 * m // 3))
        if s2_size is None:
            s2_size = max(1, min(6, m // 2))
        if jastrow_rank is None:
            jastrow_rank = max(1, min(3, max(1, m // 4)))

        self.K1 = int(K1)
        self.K2 = int(K2)
        self.s1_size = int(s1_size)
        self.s2_size = int(s2_size)
        self.jastrow_rank = int(jastrow_rank)
        self.seed_support = int(seed_support)

        # build deterministic supports and edge sets
        rng = np.random.RandomState(self.seed_support)

        # Gaussian blocks
        self.loc_edges: List[Tuple[int, int]] = self._build_local_edges(m, self.loc_range)
        self.r2_edges: List[Tuple[int, int]] = self._build_r2_edges(m, self.loc_range + 1, self.r2_max_range, self.r2_degree)

        # PD mode supports (edges per mode) and normalized coefficients c_{pq}
        self.pd1_supports, self.pd1_coeffs = self._build_pd_modes(m, self.K1, self.s1_size, local_bias=True, rng=rng)
        self.pd2_supports, self.pd2_coeffs = self._build_pd_modes(m, self.K2, self.s2_size, local_bias=False, rng=rng)

        # Residual Jastrow edges (sparse, local-plus-2nd-neighbor by default)
        self.jastrow_edges: List[Tuple[int, int]] = self._build_residual_jastrow_edges(m, degree=self.jastrow_edges_per_orb)

        # Low-rank Jastrow weights v_{rp}
        self.jastrow_v: List[np.ndarray] = self._build_lr_jastrow_weights(m, self.jastrow_rank, self.jastrow_xi)

        # parameter count
        n_pd1 = self.K1
        n_pd2 = self.K2
        n_loc = len(self.loc_edges)
        n_r2 = len(self.r2_edges)
        n_lambda = m if self.include_lambda_phases else 0
        n_lrj = self.jastrow_rank  # a_r scalars
        n_resj = len(self.jastrow_edges)

        self.n_params = n_pd1 + n_loc + n_r2 + n_pd2 + n_lrj + n_resj + n_lambda

    # ------------------------- helper builders -------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _edge(self, p: int, q: int) -> Tuple[int, int]:
        a, b = (int(p), int(q))
        return (a, b) if a < b else (b, a)

    def _build_local_edges(self, m: int, loc_range: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        for d in range(1, max(1, loc_range) + 1):
            for p in range(0, m - d):
                edges.append(self._edge(p, p + d))
        # unique
        edges = list(dict.fromkeys(edges))
        return edges

    def _build_r2_edges(self, m: int, dmin: int, dmax: int, degree: int) -> List[Tuple[int, int]]:
        dmax = max(dmin, min(dmax, m - 1))
        edges: List[Tuple[int, int]] = []
        if degree <= 0:
            return edges
        # select for each p, degree distances spaced roughly geometrically
        for p in range(m):
            distances = []
            cand = list(range(dmin, dmax + 1))
            # pick up to 'degree' distances spread across the range
            if len(cand) > 0:
                idxs = np.linspace(0, len(cand) - 1, num=min(degree, len(cand)), dtype=int)
                distances = [cand[i] for i in idxs]
            for d in distances:
                q = p + d
                if q < m:
                    edges.append(self._edge(p, q))
        # unique
        edges = list(dict.fromkeys(edges))
        # exclude any that are already local edges if they fall within loc_range (keep R2 distinct)
        return edges

    def _evenly_spaced_centers(self, m: int, K: int) -> List[int]:
        if K <= 1:
            return [m // 2]
        idxs = np.linspace(0, m - 1, num=K)
        centers = list(sorted({int(round(x)) for x in idxs}))
        while len(centers) < K:
            # fill any missing due to rounding collisions
            for i in range(m):
                if i not in centers:
                    centers.append(i)
                if len(centers) == K:
                    break
        return centers[:K]

    def _support_around_center(self, m: int, c: int, s: int, long_range: bool) -> List[Tuple[int, int]]:
        # build a set of edges (p,q) centered at c, preferring local if not long_range
        edges: List[Tuple[int, int]] = []
        # offsets increasing
        offsets = []
        # prioritize near neighbors then extend
        for d in range(1, m):
            offsets.append(d)
        if long_range:
            # start from farther ones
            offsets = list(reversed(offsets))
        for d in offsets:
            # connect center to c±d if within bounds
            if c - d >= 0:
                edges.append(self._edge(c, c - d))
            if c + d < m:
                edges.append(self._edge(c, c + d))
            if len(edges) >= s:
                break
        # make unique and truncate
        edges = list(dict.fromkeys(edges))[:s]
        return edges

    def _build_pd_modes(
        self,
        m: int,
        K: int,
        s: int,
        local_bias: bool,
        rng: np.random.RandomState,
    ) -> Tuple[List[List[Tuple[int, int]]], List[np.ndarray]]:
        supports: List[List[Tuple[int, int]]] = []
        coeffs: List[np.ndarray] = []
        centers = self._evenly_spaced_centers(m, K)
        for c in centers:
            supp = self._support_around_center(m, c, s, long_range=not local_bias)
            if not supp:
                supp = []
            supports.append(supp)
            if len(supp) > 0:
                cvec = np.ones(len(supp), dtype=float)
                cvec = cvec / np.sqrt(np.sum(cvec**2))
            else:
                cvec = np.zeros(0, dtype=float)
            coeffs.append(cvec)
        return supports, coeffs

    def _build_residual_jastrow_edges(self, m: int, degree: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if degree <= 0:
            return edges
        # include nearest and next-nearest by default up to degree
        distances = list(range(1, min(3, m - 1) + 1))
        for p in range(m):
            picked = 0
            for d in distances:
                q = p + d
                if q < m:
                    e = self._edge(p, q)
                    if e not in edges:
                        edges.append(e)
                        picked += 1
                        if picked >= degree:
                            break
        return edges

    def _build_lr_jastrow_weights(self, m: int, rank: int, xi: float) -> List[np.ndarray]:
        vs: List[np.ndarray] = []
        if rank <= 0:
            return vs
        centers = self._evenly_spaced_centers(m, rank)
        for c in centers:
            v = np.exp(-np.abs(np.arange(m) - c) / max(1e-9, xi))
            # L2 normalize to avoid scaling ambiguities
            nrm = np.sqrt(np.sum(v**2))
            v = v / (nrm if nrm > 0 else 1.0)
            vs.append(v)
        return vs

    # ------------------------- gate primitives -------------------------
    def _apply_pair_preserving_rotation(self, theta: float, p: int, q: int) -> None:
        # exp[-i theta/2 (XX+YY)] on alpha and beta spins separately
        wa = (self._alpha(p), self._alpha(q))
        wb = (self._beta(p), self._beta(q))
        if wa[0] < self.n_qubits and wa[1] < self.n_qubits:
            qml.IsingXX(phi=theta, wires=wa)
            qml.IsingYY(phi=theta, wires=wa)
        if wb[0] < self.n_qubits and wb[1] < self.n_qubits:
            qml.IsingXX(phi=theta, wires=wb)
            qml.IsingYY(phi=theta, wires=wb)

    def _apply_lambda_phase(self, lam: float, p: int) -> None:
        # exp[-i lam (Z_{pα}+Z_{pβ})/2] == RZ(lam) on both alpha and beta
        wa = self._alpha(p)
        wb = self._beta(p)
        if wa < self.n_qubits:
            qml.RZ(phi=lam, wires=wa)
        if wb < self.n_qubits:
            qml.RZ(phi=lam, wires=wb)

    def _apply_density_density(self, delta: float, p: int, q: int) -> None:
        # Implements exp[-i delta (n_{pα}+n_{pβ})(n_{qα}+n_{qβ})]
        # factor into four spin combinations; for a single pair (a,b):
        # exp[-i δ n_a n_b] = RZ_a(-δ/2) RZ_b(-δ/2) IsingZZ(δ/2) up to global phase
        for s_p in (self._alpha(p), self._beta(p)):
            for s_q in (self._alpha(q), self._beta(q)):
                if s_p < self.n_qubits and s_q < self.n_qubits:
                    qml.RZ(phi=-(delta) / 2.0, wires=s_p)
                    qml.RZ(phi=-(delta) / 2.0, wires=s_q)
                    qml.IsingZZ(phi=delta / 2.0, wires=(s_p, s_q))

    def _prepare_hf_state(self) -> None:
        # closed-shell by default; if odd electron, put extra in alpha channel next spatial orbital
        n = self.n_spin_orb
        occ = np.zeros(n, dtype=int)
        ne = int(self.n_elec)
        n_pairs = max(0, ne // 2)
        for p in range(min(n_pairs, self.n_spatial)):
            a = self._alpha(p)
            b = self._beta(p)
            if a < n:
                occ[a] = 1
            if b < n:
                occ[b] = 1
        if ne % 2 == 1 and 2 * n_pairs < n:
            a = self._alpha(n_pairs)
            if a < n:
                occ[a] = 1
        # embed into device wires (assume 0..n_qubits-1)
        bitstr = np.zeros(self.n_qubits, dtype=int)
        L = min(self.n_qubits, len(occ))
        bitstr[:L] = occ[:L]
        qml.BasisState(state=bitstr, wires=list(range(self.n_qubits)))

    # ------------------------- main circuit -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the TwinPD-Exact-R2-SAG-LRJ v3 ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        # 0) Reference state
        self._prepare_hf_state()

        idx = 0
        m = self.n_spatial

        # 1) PD(1) layer: modes with supports and normalized coefficients
        for r in range(self.K1):
            theta = params[idx]
            idx += 1
            supp = self.pd1_supports[r]
            coeff = self.pd1_coeffs[r]
            for e_i, (p, q) in enumerate(supp):
                ang = theta * (coeff[e_i] if len(coeff) > 0 else 0.0)
                if p < q:
                    self._apply_pair_preserving_rotation(ang, p, q)

        # 2) Gaussian local (spin-adapted Givens)
        for (p, q) in self.loc_edges:
            kappa = params[idx]
            idx += 1
            self._apply_pair_preserving_rotation(kappa, p, q)

        # 3) Gaussian R2 (long-range)
        for (p, q) in self.r2_edges:
            kappa = params[idx]
            idx += 1
            self._apply_pair_preserving_rotation(kappa, p, q)

        # 4) On-site spin-summed Z phases
        if self.include_lambda_phases:
            for p in range(m):
                lam = params[idx]
                idx += 1
                self._apply_lambda_phase(lam, p)

        # 5) PD(2) layer
        for r in range(self.K2):
            theta = params[idx]
            idx += 1
            supp = self.pd2_supports[r]
            coeff = self.pd2_coeffs[r]
            for e_i, (p, q) in enumerate(supp):
                ang = theta * (coeff[e_i] if len(coeff) > 0 else 0.0)
                if p < q:
                    self._apply_pair_preserving_rotation(ang, p, q)

        # 6) Low-rank long-range Jastrow (rank parameters a_r)
        for r in range(self.jastrow_rank):
            a_r = params[idx]
            idx += 1
            v = self.jastrow_v[r]
            # pairwise terms: 2 a_r v_p v_q (ignoring on-site constant terms)
            for p in range(m):
                for q in range(p + 1, m):
                    delta = 2.0 * a_r * v[p] * v[q]
                    self._apply_density_density(delta, p, q)

        # 7) Residual Jastrow on sparse edges (delta_{pq} parameters)
        for (p, q) in self.jastrow_edges:
            delta = params[idx]
            idx += 1
            self._apply_density_density(delta, p, q)

        # done (no measurements here)
        return
