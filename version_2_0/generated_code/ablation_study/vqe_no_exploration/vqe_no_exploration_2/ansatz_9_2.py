from typing import List, Tuple, Optional, Dict, cast

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TwinPDLocalFrameR2SAGIRLRJv3(BaseVQEAnsatz):
    """TwinPD-LocalFrame-R2-SAG-IRLRJ-v3

    Spin-adapted, particle-conserving ansatz with twin-PD layers, local-frame SAG blocks,
    R2 long-range mixing, and low-rank + residual Jastrow entanglers. Includes φ_max
    annealing (parameter capping) for stability. Qubit-count independent; relies only
    on allowed MolecularHamiltonian getters.

    Args:
        device: Target device
        hamiltonian: MolecularHamiltonian
        profile: one of {"conservative", "expressive", "fast"}; sets sensible defaults
        K1: number of PD(1) modes (None -> adaptive from system size and profile)
        K2: number of PD(2) modes (None -> ceil(K1/2))
        s1_size: support size (edges) per PD(1) mode (None -> adaptive)
        s2_size: support size (edges) per PD(2) mode (None -> adaptive)
        loc_range: local SAG coupling distance (spatial index distance)
        r2_degree: number of long-range links per orbital for the R2 SAG block
        r2_max_range: maximum separation for R2 links (None -> full span)
        include_lambda_phases: include spin-summed on-site phases in local SAG block
        jastrow_rank: rank of low-rank (IR-like) Jastrow (None -> adaptive by profile)
        jastrow_xi: correlation length controlling LR-Jastrow weight localization
        jastrow_edges_per_orb: residual Jastrow degree per spatial orbital
        seed_support: deterministic seed for supports
        # φ_max annealing (parameter capping)
        phi_max_start: initial cap (radians)
        phi_max_final: final cap (radians)
        n_anneal: steps to reach phi_max_final
        block_multipliers: optional cap multipliers per block name
            keys in {"PD1","GLOC","LAMBDA","PD2","GR2","LRJ","RESJ"}
        phi_cap_jastrow_factor: additional factor for Jastrow caps
        phi_cap_lambda_factor: additional factor for on-site lambda caps
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        profile: str = "conservative",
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
        seed_support: int = 17,
        phi_max_start: float = 0.12,
        phi_max_final: float = 0.24,
        n_anneal: int = 100,
        block_multipliers: Optional[Dict[str, float]] = None,
        phi_cap_jastrow_factor: float = 1.0,
        phi_cap_lambda_factor: float = 1.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes via allowed getters only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_spin = self.hamiltonian.get_spin_orbitals()
        if n_spin is None or n_spin <= 0:
            n_spin = self.n_qubits
        self.n_spin_orb: int = int(n_spin)
        self.n_spatial: int = max(1, self.n_spin_orb // 2)

        ne_act = self.hamiltonian.get_active_electrons()
        if ne_act is None or ne_act <= 0:
            ne_act = self.hamiltonian.get_electrons()
        if ne_act is None or ne_act < 0:
            ne_act = min(self.n_spin_orb, (self.n_spin_orb // 2) * 2)
        self.n_elec: int = int(ne_act)

        # profile presets
        prof = (profile or "conservative").lower()
        m = self.n_spatial
        if K1 is None:
            if prof == "expressive":
                K1 = max(1, min(m, max(4, (2 * m) // 3)))
            elif prof == "fast":
                K1 = max(1, min(m, max(2, m // 3)))
            else:  # conservative
                K1 = max(1, min(m, max(4, m // 2)))
        if K2 is None:
            if prof == "expressive":
                K2 = max(1, int(np.ceil((K1 or 1) * 0.75)))
            elif prof == "fast":
                K2 = max(1, int(np.ceil((K1 or 1) * 0.4)))
            else:
                K2 = max(1, int(np.ceil((K1 or 1) * 0.5)))
        if s1_size is None:
            if prof == "expressive":
                s1_size = max(3, min(2 * m // 3, 6))
            elif prof == "fast":
                s1_size = max(2, min(m // 3, 4))
            else:
                s1_size = max(3, min(m // 2, 5))
        if s2_size is None:
            if prof == "expressive":
                s2_size = max(2, min(m // 2, 5))
            elif prof == "fast":
                s2_size = max(1, min(m // 3, 3))
            else:
                s2_size = max(2, min(m // 2, 4))
        if jastrow_rank is None:
            if prof == "expressive":
                jastrow_rank = max(1, min(2, max(1, m // 4)))
            elif prof == "fast":
                jastrow_rank = 1
            else:
                jastrow_rank = 1

        self.K1 = int(K1)
        self.K2 = int(K2)
        self.s1_size = int(s1_size)
        self.s2_size = int(s2_size)
        self.loc_range = max(0, int(loc_range))
        self.r2_degree = max(0, int(r2_degree))
        self.r2_max_range = int(r2_max_range) if r2_max_range is not None else (m - 1)
        self.include_lambda_phases = bool(include_lambda_phases)
        self.jastrow_rank = int(jastrow_rank)
        self.jastrow_xi = float(jastrow_xi)
        self.jastrow_edges_per_orb = max(0, int(jastrow_edges_per_orb))
        self.seed_support = int(seed_support)

        # annealing caps
        self.phi_max_start = float(phi_max_start)
        self.phi_max_final = float(phi_max_final)
        self.n_anneal = max(1, int(n_anneal))
        self.anneal_step = 0  # user can update between iterations
        self.block_multipliers: Dict[str, float] = {
            "PD1": 1.0,
            "GLOC": 1.0,
            "LAMBDA": 1.0,
            "PD2": 1.0,
            "GR2": 1.0,
            "LRJ": 1.0,
            "RESJ": 1.0,
        }
        if block_multipliers is not None:
            for k, v in block_multipliers.items():
                if k in self.block_multipliers:
                    self.block_multipliers[k] = float(v)
        self.phi_cap_jastrow_factor = float(phi_cap_jastrow_factor)
        self.phi_cap_lambda_factor = float(phi_cap_lambda_factor)

        # deterministic construction
        rng = np.random.RandomState(self.seed_support)

        # Local and R2 edges for SAG blocks
        self.loc_edges: List[Tuple[int, int]] = self._build_local_edges(m, self.loc_range)
        self.r2_edges: List[Tuple[int, int]] = self._build_r2_edges(m, self.loc_range + 1, self.r2_max_range, self.r2_degree)

        # PD mode supports + coefficients (normalized)
        self.pd1_supports, self.pd1_coeffs = self._build_pd_modes(m, self.K1, self.s1_size, local_bias=True)
        self.pd2_supports, self.pd2_coeffs = self._build_pd_modes(m, self.K2, self.s2_size, local_bias=False)

        # Residual Jastrow sparse edges
        self.jastrow_edges: List[Tuple[int, int]] = self._build_residual_jastrow_edges(m, degree=self.jastrow_edges_per_orb)

        # Low-rank Jastrow weight vectors (IR-like local frames)
        self.jastrow_v: List[np.ndarray] = self._build_lr_jastrow_weights(m, self.jastrow_rank, self.jastrow_xi)

        # parameter count and ordering (PD1, GLOC(kappa), LAMBDA, PD2, GR2(kappa), LRJ(a_r), RESJ(delta))
        n_pd1 = self.K1
        n_gloc = len(self.loc_edges)
        n_lambda = m if self.include_lambda_phases else 0
        n_pd2 = self.K2
        n_gr2 = len(self.r2_edges)
        n_lrj = self.jastrow_rank
        n_resj = len(self.jastrow_edges)

        self.n_params = n_pd1 + n_gloc + n_lambda + n_pd2 + n_gr2 + n_lrj + n_resj

    # --------------------------- user helpers ---------------------------
    def set_anneal_step(self, t: int) -> None:
        self.anneal_step = max(0, int(t))

    # ------------------------- internal utilities -----------------------
    def _alpha(self, p: int) -> int:
        return 2 * int(p)

    def _beta(self, p: int) -> int:
        return 2 * int(p) + 1

    def _edge(self, p: int, q: int) -> Tuple[int, int]:
        a, b = (int(p), int(q))
        return (a, b) if a < b else (b, a)

    def _phi_cap(self, block: str, factor: float = 1.0) -> float:
        t = float(self.anneal_step)
        prog = min(1.0, max(0.0, t / float(self.n_anneal)))
        base = self.phi_max_start + prog * (self.phi_max_final - self.phi_max_start)
        mult = self.block_multipliers.get(block, 1.0)
        return float(base * mult * factor)

    def _build_local_edges(self, m: int, loc_range: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        R = max(0, loc_range)
        for d in range(1, R + 1):
            for p in range(0, m - d):
                edges.append(self._edge(p, p + d))
        return list(dict.fromkeys(edges))

    def _build_r2_edges(self, m: int, dmin: int, dmax: int, degree: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if degree <= 0:
            return edges
        dmin = max(1, dmin)
        dmax = max(dmin, min(dmax, m - 1))
        for p in range(m):
            candidates = list(range(dmin, dmax + 1))
            if not candidates:
                continue
            idxs = np.linspace(0, len(candidates) - 1, num=min(degree, len(candidates)), dtype=int)
            for i in idxs:
                q = p + candidates[i]
                if q < m:
                    edges.append(self._edge(p, q))
        return list(dict.fromkeys(edges))

    def _evenly_spaced_centers(self, m: int, K: int) -> List[int]:
        if K <= 1:
            return [m // 2]
        xs = np.linspace(0, m - 1, num=K)
        centers = list(sorted({int(round(x)) for x in xs}))
        i = 0
        while len(centers) < K and i < m:
            if i not in centers:
                centers.append(i)
            i += 1
        return centers[:K]

    def _support_around_center(self, m: int, c: int, s: int, long_range: bool) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if m <= 1 or s <= 0:
            return edges
        offsets = list(range(1, m))
        if long_range:
            offsets = list(reversed(offsets))
        for d in offsets:
            if c - d >= 0:
                edges.append(self._edge(c, c - d))
            if c + d < m:
                edges.append(self._edge(c, c + d))
            if len(edges) >= s:
                break
        return list(dict.fromkeys(edges))[:s]

    def _build_pd_modes(
        self,
        m: int,
        K: int,
        s: int,
        local_bias: bool,
    ) -> Tuple[List[List[Tuple[int, int]]], List[np.ndarray]]:
        supports: List[List[Tuple[int, int]]] = []
        coeffs: List[np.ndarray] = []
        centers = self._evenly_spaced_centers(m, K)
        for c in centers:
            supp = self._support_around_center(m, c, s, long_range=not local_bias)
            supports.append(supp)
            if len(supp) > 0:
                v = np.ones(len(supp), dtype=float)
                v = v / np.linalg.norm(v)
            else:
                v = np.zeros(0, dtype=float)
            coeffs.append(v)
        return supports, coeffs

    def _build_residual_jastrow_edges(self, m: int, degree: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if degree <= 0:
            return edges
        dists = list(range(1, min(3, m - 1) + 1))
        for p in range(m):
            picked = 0
            for d in dists:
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
            v = np.exp(-np.abs(np.arange(m) - c) / max(1e-8, xi))
            nrm = float(np.linalg.norm(v))
            v = v / (nrm if nrm > 0 else 1.0)
            vs.append(v)
        return vs

    # --------------------------- gate builders --------------------------
    def _apply_pair_conserving(self, theta: float, p: int, q: int) -> None:
        # spin-adapted twin channel: same mixing on alpha and beta channels
        wa = (self._alpha(p), self._alpha(q))
        wb = (self._beta(p), self._beta(q))
        if max(wa) < self.n_qubits:
            qml.SingleExcitation(phi=theta, wires=wa)
        if max(wb) < self.n_qubits:
            qml.SingleExcitation(phi=theta, wires=wb)

    def _apply_lambda_phase(self, lam: float, p: int) -> None:
        a = self._alpha(p)
        b = self._beta(p)
        if a < self.n_qubits:
            qml.RZ(phi=lam, wires=a)
        if b < self.n_qubits:
            qml.RZ(phi=lam, wires=b)

    def _apply_density_density(self, delta: float, p: int, q: int) -> None:
        # exp[-i delta (n_{pα}+n_{pβ})(n_{qα}+n_{qβ})]
        for sp in (self._alpha(p), self._beta(p)):
            for sq in (self._alpha(q), self._beta(q)):
                if sp < self.n_qubits and sq < self.n_qubits:
                    qml.RZ(phi=-(delta) / 2.0, wires=sp)
                    qml.RZ(phi=-(delta) / 2.0, wires=sq)
                    qml.IsingZZ(phi=delta / 2.0, wires=(sp, sq))

    def _prepare_hf_state(self) -> None:
        n = self.n_spin_orb
        occ = np.zeros(n, dtype=int)
        ne = int(self.n_elec)
        pairs = max(0, ne // 2)
        for p in range(min(pairs, self.n_spatial)):
            a = self._alpha(p)
            b = self._beta(p)
            if a < n:
                occ[a] = 1
            if b < n:
                occ[b] = 1
        if ne % 2 == 1 and 2 * pairs < n:
            a = self._alpha(pairs)
            if a < n:
                occ[a] = 1
        # map into device wires
        bitstr = np.zeros(self.n_qubits, dtype=int)
        L = min(self.n_qubits, len(occ))
        bitstr[:L] = occ[:L]
        qml.BasisState(state=bitstr, wires=list(range(self.n_qubits)))

    # ------------------------------ circuit -----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply TwinPD-LocalFrame-R2-SAG-IRLRJ-v3.

        Parameter ordering:
          [ PD1 angles (K1), GLOC kappas (|loc_edges|), LAMBDA (m, optional),
            PD2 angles (K2), GR2 kappas (|r2_edges|), LRJ a_r (rank), RESJ deltas (|E_J|) ]
        """
        self._prepare_hf_state()

        idx = 0
        m = self.n_spatial

        # PD(1)
        cap_pd1 = self._phi_cap("PD1")
        for r in range(self.K1):
            theta = qml.numpy.clip(params[idx], -cap_pd1, cap_pd1)
            idx += 1
            supp = self.pd1_supports[r]
            coeff = self.pd1_coeffs[r]
            for e_i, (p, q) in enumerate(supp):
                ang = theta * (coeff[e_i] if len(coeff) > 0 else 0.0)
                if p < q:
                    self._apply_pair_conserving(ang, p, q)

        # Gaussian local SAG (pair-conserving on local edges)
        cap_gloc = self._phi_cap("GLOC")
        for (p, q) in self.loc_edges:
            kappa = qml.numpy.clip(params[idx], -cap_gloc, cap_gloc)
            idx += 1
            self._apply_pair_conserving(kappa, p, q)

        # On-site phases λ_p
        if self.include_lambda_phases:
            cap_lam = self._phi_cap("LAMBDA", factor=self.phi_cap_lambda_factor)
            for p in range(m):
                lam = qml.numpy.clip(params[idx], -cap_lam, cap_lam)
                idx += 1
                self._apply_lambda_phase(lam, p)

        # PD(2)
        cap_pd2 = self._phi_cap("PD2")
        for r in range(self.K2):
            theta = qml.numpy.clip(params[idx], -cap_pd2, cap_pd2)
            idx += 1
            supp = self.pd2_supports[r]
            coeff = self.pd2_coeffs[r]
            for e_i, (p, q) in enumerate(supp):
                ang = theta * (coeff[e_i] if len(coeff) > 0 else 0.0)
                if p < q:
                    self._apply_pair_conserving(ang, p, q)

        # Gaussian R2 SAG (long-range edges)
        cap_gr2 = self._phi_cap("GR2")
        for (p, q) in self.r2_edges:
            kappa = qml.numpy.clip(params[idx], -cap_gr2, cap_gr2)
            idx += 1
            self._apply_pair_conserving(kappa, p, q)

        # Low-rank Jastrow (IR-like) with rank parameters a_r
        cap_ljr = self._phi_cap("LRJ", factor=self.phi_cap_jastrow_factor)
        for r in range(self.jastrow_rank):
            a_r = qml.numpy.clip(params[idx], -cap_ljr, cap_ljr)
            idx += 1
            v = self.jastrow_v[r]
            for p in range(m):
                for q in range(p + 1, m):
                    delta = 2.0 * a_r * float(v[p]) * float(v[q])
                    self._apply_density_density(delta, p, q)

        # Residual Jastrow on sparse edges
        cap_resj = self._phi_cap("RESJ", factor=self.phi_cap_jastrow_factor)
        for (p, q) in self.jastrow_edges:
            delta = qml.numpy.clip(params[idx], -cap_resj, cap_resj)
            idx += 1
            self._apply_density_density(delta, p, q)

        return
