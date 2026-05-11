from typing import Optional, List, Tuple, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings
import numpy as np

# Suppress deprecation warnings unrelated to algorithmic logic
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
)


class SPJ_GC_DRS(BaseVQEAnsatz):
    """SPJ-GC-DRS ansatz: XY(occ-virt) -> Pair -> ZZ -> Dense-reuse commutator (XY,ZZ).

    - Particle-number and S_z conserving.
    - Low-rank factor sharing for XY, pair, and ZZ blocks.
    - Optional sparse-pair overlay (top-K explicit pair angles per layer).
    - Palindromic echo option for the commutator block.

    Notes:
    - params are provided externally by the optimizer; this class only defines structure.
    - Interleaved spin-wire convention assumed: wires [pα, pβ, (p+1)α, (p+1)β, ...].
    - HF reference prepared automatically from electron count.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        R_ov: Optional[int] = None,
        R_pair: Optional[int] = None,
        R_J: Optional[int] = None,
        K_sparse_pair: Optional[int] = None,
        tau_J: float = 1e-6,
        tau_sparse: float = 1e-4,
        delta_BCH: float = 0.12,
        eps_min: float = 0.06,
        eps_max: float = 0.35,
        palindromic: bool = True,
        tie_symmetry: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbs: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orbs // 2)
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Active-space size proxy for auto-L
        try:
            n_active_so = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            n_active_so = self.n_spin_orbs

        # Closed-shell occ/virt split in spatial orbitals
        self.n_occ_spatial: int = max(0, min(self.n_spatial, self.n_electrons // 2))
        self.n_virt_spatial: int = max(0, self.n_spatial - self.n_occ_spatial)

        # Auto layer count
        if L is None:
            if n_active_so <= 6:
                self.L = 1
            elif n_active_so <= 14:
                self.L = 2
            else:
                self.L = 3
        else:
            self.L = max(1, int(L))

        # Auto ranks (conservative high-accuracy defaults with caps)
        self.R_ov = self._auto_rank_ov(R_ov)
        self.R_pair = self._auto_rank_pair(R_pair)
        self.R_J = self._auto_rank_j(R_J)

        # Sparse-pair overlay size K (top-K explicit pair parameters per layer)
        total_pairs = self.n_spatial * (self.n_spatial - 1) // 2
        if K_sparse_pair is None:
            self.K_sparse_pair = min(3 * self.n_spatial, total_pairs)
        else:
            self.K_sparse_pair = max(0, min(int(K_sparse_pair), total_pairs))
        self.TK_pairs: List[Tuple[int, int]] = self._build_TK_pairs(self.K_sparse_pair)

        # Hyperparameters
        self.tau_J: float = float(tau_J)
        self.tau_sparse: float = float(tau_sparse)
        self.delta_BCH: float = float(delta_BCH)
        self.eps_min: float = float(eps_min)
        self.eps_max: float = float(eps_max)
        self.palindromic: bool = bool(palindromic)
        self.tie_symmetry: bool = bool(tie_symmetry)

        # Low-rank factor matrices (orthonormal DCT seeds as symmetry-friendly proxies)
        self.U_ov = self._orthonormal_dct(self.n_occ_spatial, self.R_ov)   # (N_occ, R_ov)
        self.V_ov = self._orthonormal_dct(self.n_virt_spatial, self.R_ov)  # (N_virt, R_ov)
        self.S_pair = self._orthonormal_dct(self.n_spatial, self.R_pair)   # (N_spatial, R_pair)
        self.L_jast = self._orthonormal_dct(self.n_spatial, self.R_J)      # (N_spatial, R_J)

        # Optional lightweight symmetry tying (identity orbits by default)
        if self.tie_symmetry:
            self._apply_equivariant_tying()

        # Calibrate commutator epsilons
        self.epsilons: List[float] = self._calibrate_epsilons()

        # Parameter count per layer: a(R_ov) + c(R_pair) + b(R_J) + z(N_spatial) + dK(K_sparse_pair)
        self.n_params_per_layer: int = self.R_ov + self.R_pair + self.R_J + self.n_spatial + self.K_sparse_pair
        self.n_params: int = self.L * self.n_params_per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-GC-DRS ansatz.

        Args:
            params (qml.numpy.ndarray): parameters of shape (n_params,).
        """
        # HF reference: occupy first n_electrons spin orbitals
        self._prepare_hf()

        idx = 0
        for ell in range(self.L):
            a = params[idx : idx + self.R_ov]
            idx += self.R_ov
            c = params[idx : idx + self.R_pair]
            idx += self.R_pair
            b = params[idx : idx + self.R_J]
            idx += self.R_J
            z = params[idx : idx + self.n_spatial]
            idx += self.n_spatial
            dK = params[idx : idx + self.K_sparse_pair]
            idx += self.K_sparse_pair

            # Fiber-enriching identical Z phases on α and β
            self._apply_fiber_phases(z_angles=z)

            # A) XY occ-virt block
            self._apply_XY_ov(a_vec=a, scale=1.0)

            # B) Pair-hopping with sparse overlay
            self._apply_pair_hopping(c_vec=c, dK_vec=dK, scale=1.0)

            # C) Commuting ZZ Jastrow
            self._apply_ZZ_jastrow(b_vec=b, scale=1.0)

            # D) Dense-reuse commutator U_gc(XY, ZZ)
            eps = self.epsilons[ell]
            if self.palindromic:
                self._apply_XY_ov(a_vec=a, scale=+eps)
                self._apply_ZZ_jastrow(b_vec=b, scale=+0.5 * eps)
                self._apply_XY_ov(a_vec=a, scale=-eps)
                self._apply_ZZ_jastrow(b_vec=b, scale=-0.5 * eps)
            else:
                self._apply_XY_ov(a_vec=a, scale=+eps)
                self._apply_ZZ_jastrow(b_vec=b, scale=+eps)
                self._apply_XY_ov(a_vec=a, scale=-eps)
                self._apply_ZZ_jastrow(b_vec=b, scale=-eps)

    # ----------------------- Helpers -----------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _prepare_hf(self) -> None:
        for w in range(min(self.n_electrons, self.n_spin_orbs)):
            qml.PauliX(wires=w)

    def _to_float_if_possible(self, x):
        try:
            return float(x)
        except Exception:
            return None

    def _is_zero_scalar(self, x) -> bool:
        xf = self._to_float_if_possible(x)
        return xf is not None and xf == 0.0

    def _apply_fiber_phases(self, z_angles: qml.numpy.ndarray) -> None:
        for p in range(self.n_spatial):
            angle = z_angles[p] if hasattr(z_angles, "__len__") else z_angles
            a, b = self._alpha(p), self._beta(p)
            if a < self.n_spin_orbs:
                qml.RZ(phi=angle, wires=a)
            if b < self.n_spin_orbs:
                qml.RZ(phi=angle, wires=b)

    def _apply_XY_ov(self, a_vec: qml.numpy.ndarray, scale: float) -> None:
        if self.n_occ_spatial == 0 or self.n_virt_spatial == 0 or self.R_ov == 0:
            return
        # θ = (U_ov * a) @ V_ov^T
        Ua = self.U_ov * a_vec  # (N_occ, R_ov) broadcast over columns
        theta = qml.numpy.matmul(Ua, qml.numpy.transpose(self.V_ov))  # (N_occ, N_virt)

        for i_occ in range(self.n_occ_spatial):
            p = i_occ
            pa, pb = self._alpha(p), self._beta(p)
            for j_virt in range(self.n_virt_spatial):
                q = self.n_occ_spatial + j_virt
                qa, qb = self._alpha(q), self._beta(q)
                if qa >= self.n_spin_orbs or qb >= self.n_spin_orbs:
                    continue
                theta_pq = scale * theta[i_occ, j_virt]
                if self._is_zero_scalar(theta_pq):
                    continue
                wires_a = list(range(min(pa, qa), max(pa, qa) + 1))
                wires_b = list(range(min(pb, qb), max(pb, qb) + 1))
                qml.FermionicSingleExcitation(weight=theta_pq, wires=wires_a)
                qml.FermionicSingleExcitation(weight=theta_pq, wires=wires_b)

    def _apply_pair_hopping(self, c_vec: qml.numpy.ndarray, dK_vec: qml.numpy.ndarray, scale: float) -> None:
        if self.n_spatial < 2 or (self.R_pair == 0 and self.K_sparse_pair == 0):
            return
        # Low-rank κ
        kappa_lr = qml.numpy.matmul(self.S_pair * c_vec, qml.numpy.transpose(self.S_pair))  # (N_spatial, N_spatial)
        # Overlay explicit sparse deltas for T_K pairs without in-place mutation (ArrayBox-safe)
        overlay_list = [[0.0 for _ in range(self.n_spatial)] for _ in range(self.n_spatial)]
        for t, (p, q) in enumerate(self.TK_pairs):
            kpq_add = scale * (dK_vec[t] if t < len(dK_vec) else 0.0)
            if not self._is_zero_scalar(kpq_add):
                overlay_list[p][q] = overlay_list[p][q] + kpq_add
                overlay_list[q][p] = overlay_list[q][p] + kpq_add
        overlay = qml.numpy.array(overlay_list)
        kappa_lr = kappa_lr + overlay

        for p in range(self.n_spatial - 1):
            pa, pb = self._alpha(p), self._beta(p)
            if pb >= self.n_spin_orbs:
                continue
            for q in range(p + 1, self.n_spatial):
                qa, qb = self._alpha(q), self._beta(q)
                if qb >= self.n_spin_orbs:
                    continue
                kappa_pq = scale * kappa_lr[p, q]
                if self._is_zero_scalar(kappa_pq):
                    continue
                wires1 = list(range(min(pa, pb), max(pa, pb) + 1))
                wires2 = list(range(min(qa, qb), max(qa, qb) + 1))
                qml.FermionicDoubleExcitation(weight=kappa_pq, wires1=wires1, wires2=wires2)

    def _apply_ZZ_jastrow(self, b_vec: qml.numpy.ndarray, scale: float) -> None:
        if self.n_spatial < 2 or self.R_J == 0:
            return
        gamma_mat = qml.numpy.matmul(self.L_jast * b_vec, qml.numpy.transpose(self.L_jast))
        # Sparsification
        tri = qml.numpy.triu(gamma_mat, k=1)
        mask = tri != 0
        if qml.numpy.any(mask):
            tri_abs = qml.numpy.abs(tri[mask])
            # Detach before computing median to avoid undefined VJP
            tri_abs_np = qml.math.toarray(tri_abs)
            med = float(np.median(tri_abs_np))
            thresh = self.tau_sparse * med
        else:
            thresh = 0.0

        for p in range(self.n_spatial - 1):
            pa, pb = self._alpha(p), self._beta(p)
            if pb >= self.n_spin_orbs:
                continue
            for q in range(p + 1, self.n_spatial):
                qa, qb = self._alpha(q), self._beta(q)
                if qb >= self.n_spin_orbs:
                    continue
                gamma_pq = scale * gamma_mat[p, q]
                gamma_pq_f = self._to_float_if_possible(gamma_pq)
                thresh_f = self._to_float_if_possible(thresh)
                if gamma_pq_f is not None and thresh_f is not None and abs(gamma_pq_f) <= thresh_f:
                    continue
                # Implement (n_p-1)(n_q-1) = 1/4 (Zpα+Zpβ)(Zqα+Zqβ) -> four IsingZZ with phi = -γ/2
                phi = -0.5 * gamma_pq
                qml.IsingZZ(phi=phi, wires=[pa, qa])
                qml.IsingZZ(phi=phi, wires=[pa, qb])
                qml.IsingZZ(phi=phi, wires=[pb, qa])
                qml.IsingZZ(phi=phi, wires=[pb, qb])

    # ---------------- Rank and tying utilities ----------------
    def _auto_rank_ov(self, R_ov: Optional[int]) -> int:
        if self.n_occ_spatial == 0 or self.n_virt_spatial == 0:
            return 0
        cap = min(self.n_occ_spatial, self.n_virt_spatial, math.ceil(0.6 * self.n_spatial))
        if R_ov is None:
            val = max(1, min(cap, math.ceil(0.5 * min(self.n_occ_spatial, self.n_virt_spatial))))
        else:
            val = max(0, min(cap, int(R_ov)))
        return val

    def _auto_rank_pair(self, R_pair: Optional[int]) -> int:
        cap = min(self.n_spatial, math.ceil(0.5 * self.n_spatial))
        if R_pair is None:
            val = max(1, min(cap, math.ceil(0.4 * self.n_spatial)))
        else:
            val = max(0, min(cap, int(R_pair)))
        return val

    def _auto_rank_j(self, R_J: Optional[int]) -> int:
        cap = self.n_spatial
        if R_J is None:
            val = max(1, min(cap, math.ceil(0.5 * self.n_spatial)))
        else:
            val = max(0, min(cap, int(R_J)))
        return val

    def _orthonormal_dct(self, n: int, r: int) -> qml.numpy.ndarray:
        n = max(1, int(n))
        r = max(0, min(int(r), n))
        if r == 0:
            return qml.numpy.zeros((n, 0), dtype=float)
        M = qml.numpy.zeros((n, r), dtype=float)
        for k in range(r):
            for i in range(n):
                M[i, k] = math.cos((math.pi * (i + 0.5) * (k + 1)) / n)
        for k in range(r):
            norm = float(qml.numpy.linalg.norm(M[:, k]))
            if norm > 0:
                M[:, k] = M[:, k] / norm
        return M

    def _apply_equivariant_tying(self) -> None:
        # Placeholder: identity orbit partition; factors already symmetric under index relabeling.
        # Keep as no-op but structured for extension.
        return

    def _calibrate_epsilons(self) -> List[float]:
        a_small, b_small = 0.08, 0.06
        u_norm = float(qml.numpy.linalg.norm(self.U_ov)) if self.U_ov.size > 0 else 0.0
        v_norm = float(qml.numpy.linalg.norm(self.V_ov)) if self.V_ov.size > 0 else 0.0
        l_norm = float(qml.numpy.linalg.norm(self.L_jast)) if self.L_jast.size > 0 else 0.0
        size_scale = max(1.0, self.n_spatial)
        c_proxy = ((a_small * u_norm * v_norm) * (b_small * l_norm * l_norm)) / size_scale + 1e-12
        eps = math.sqrt(self.delta_BCH / abs(c_proxy))
        eps = max(self.eps_min, min(self.eps_max, eps))
        return [eps for _ in range(self.L)]

    def _build_TK_pairs(self, K: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if K <= 0:
            return pairs
        for p in range(self.n_spatial - 1):
            for q in range(p + 1, self.n_spatial):
                pairs.append((p, q))
                if len(pairs) >= K:
                    return pairs
        return pairs
