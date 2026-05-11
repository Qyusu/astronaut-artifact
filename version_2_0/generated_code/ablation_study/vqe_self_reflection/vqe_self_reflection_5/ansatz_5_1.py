from typing import Optional, List, Tuple, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SPJ_GC_DRB(BaseVQEAnsatz):
    """SPJ-GC-DRB (final refined) ansatz.

    Layer structure per layer ℓ: U_XY,ov -> U_pair -> U_ZZ -> U_gc(XY,ZZ).
    Number- and Sz-conserving, with low-rank factor sharing and optional palindromic echo for the gate-reuse commutator.

    Notes:
    - Initialization of trainable parameters (params) is external to this class.
    - This implementation assumes interleaved spin-orbital ordering: [pα, pβ, (p+1)α, (p+1)β, ...].
    - Hartree–Fock reference state is prepared automatically (first N_e electrons occupied).

    Args:
        device: quantum device (not used explicitly but kept for API parity)
        hamiltonian: MolecularHamiltonian (ONLY get_* methods are used)
        L: number of layers; if None, chosen automatically from active spin-orbital count
        R_ov: rank for occ–virt XY low-rank; if None, auto (capped as in idea)
        R_pair: rank for pair-hopping; if None, auto (capped as in idea)
        R_J: rank for ZZ Jastrow; if None, auto (capped as in idea)
        tau_J: Cholesky-like tolerance placeholder for ZZ (affects auto-rank); kept for API completeness
        tau_sparse: sparsification threshold factor for ZZ pairs relative to median |γ|
        delta_BCH: target commutator calibration parameter for ε selection
        eps_min: lower bound on commutator ε
        eps_max: upper bound on commutator ε
        palindromic: if True, use palindromic/echo sequence for U_gc (ZZ halves)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        R_ov: Optional[int] = None,
        R_pair: Optional[int] = None,
        R_J: Optional[int] = None,
        tau_J: float = 1e-6,
        tau_sparse: float = 1e-4,
        delta_BCH: float = 0.12,
        eps_min: float = 0.06,
        eps_max: float = 0.35,
        palindromic: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbs: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orbs // 2)
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Active space proxy (for auto L)
        try:
            n_active_so = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            n_active_so = self.n_spin_orbs

        # Closed-shell occ/virt partition on spatial orbitals
        self.n_occ_spatial: int = max(0, min(self.n_spatial, self.n_electrons // 2))
        self.n_virt_spatial: int = max(0, self.n_spatial - self.n_occ_spatial)

        # Auto layer count (high-accuracy defaults)
        if L is None:
            if n_active_so <= 6:
                self.L = 1
            elif n_active_so <= 14:
                self.L = 2
            else:
                self.L = 3
        else:
            self.L = max(1, int(L))

        # Auto ranks with conservative high-accuracy choices and caps
        self.R_ov = self._auto_rank_ov(R_ov)
        self.R_pair = self._auto_rank_pair(R_pair)
        self.R_J = self._auto_rank_j(R_J)

        # Hyperparameters
        self.tau_J: float = float(tau_J)
        self.tau_sparse: float = float(tau_sparse)
        self.delta_BCH: float = float(delta_BCH)
        self.eps_min: float = float(eps_min)
        self.eps_max: float = float(eps_max)
        self.palindromic: bool = bool(palindromic)

        # Precompute low-rank factor matrices (deterministic, symmetry-agnostic proxies)
        # Orthonormal cosine bases give stable, symmetry-respecting seeds.
        self.U_ov = self._orthonormal_dct(self.n_occ_spatial, self.R_ov)  # shape (N_occ, R_ov)
        self.V_ov = self._orthonormal_dct(self.n_virt_spatial, self.R_ov)  # shape (N_virt, R_ov)
        self.S_pair = self._orthonormal_dct(self.n_spatial, self.R_pair)  # shape (N_spatial, R_pair)
        self.L_jast = self._orthonormal_dct(self.n_spatial, self.R_J)  # shape (N_spatial, R_J)

        # Calibrate commutator ε per layer using factor norms (params magnitudes unseen; use small proxy)
        self.epsilons: List[float] = self._calibrate_epsilons()

        # Total trainable parameter count per layer: a_r (R_ov) + c_k (R_pair) + b_t (R_J) + z_phases (N_spatial)
        self.n_params_per_layer: int = self.R_ov + self.R_pair + self.R_J + self.n_spatial
        self.n_params: int = self.L * self.n_params_per_layer

    # -----------------------
    # Public circuit
    # -----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-GC-DRB ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign; slice by indices.
        """
        # Prepare HF reference (first n_electrons spin orbitals occupied)
        self._prepare_hf()

        # Unpack and apply layers
        idx = 0
        for ell in range(self.L):
            # Slices for this layer
            a = params[idx : idx + self.R_ov]
            idx += self.R_ov
            c = params[idx : idx + self.R_pair]
            idx += self.R_pair
            b = params[idx : idx + self.R_J]
            idx += self.R_J
            z = params[idx : idx + self.n_spatial]
            idx += self.n_spatial

            # Fiber-enriching Z phases (identical on α and β per spatial orbital)
            self._apply_fiber_phases(z_angles=z)

            # Block A: XY occ-virt (spin-restricted via tying α/β)
            self._apply_XY_ov(a_vec=a, scale=1.0)

            # Block B: singlet pair-hopping (seniority-zero)
            self._apply_pair_hopping(c_vec=c, scale=1.0)

            # Block C: commuting ZZ Jastrow (with sparsification)
            self._apply_ZZ_jastrow(b_vec=b, scale=1.0)

            # Block D: gate-reuse commutator with calibrated ε
            eps = self.epsilons[ell]
            if self.palindromic:
                # Palindromic/echo: halve ZZ amplitude to cancel odd orders
                self._apply_XY_ov(a_vec=a, scale=+eps)
                self._apply_ZZ_jastrow(b_vec=b, scale=+0.5 * eps)
                self._apply_XY_ov(a_vec=a, scale=-eps)
                self._apply_ZZ_jastrow(b_vec=b, scale=-0.5 * eps)
            else:
                self._apply_XY_ov(a_vec=a, scale=+eps)
                self._apply_ZZ_jastrow(b_vec=b, scale=+eps)
                self._apply_XY_ov(a_vec=a, scale=-eps)
                self._apply_ZZ_jastrow(b_vec=b, scale=-eps)

    # -----------------------
    # Helper methods
    # -----------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _prepare_hf(self) -> None:
        # Occupy first n_electrons spin orbitals
        for w in range(min(self.n_electrons, self.n_spin_orbs)):
            qml.PauliX(wires=w)

    def _apply_fiber_phases(self, z_angles: qml.numpy.ndarray) -> None:
        # Apply identical RZ on α and β for each spatial orbital
        for p in range(self.n_spatial):
            # Use differentiable types; avoid casting to float to prevent ArrayBox errors
            angle = z_angles if qml.math.ndim(z_angles) == 0 else z_angles[p]
            qml.RZ(phi=angle, wires=self._alpha(p))
            if self._beta(p) < self.n_spin_orbs:
                qml.RZ(phi=angle, wires=self._beta(p))

    def _apply_XY_ov(self, a_vec: qml.numpy.ndarray, scale: float) -> None:
        # θ(p,q) = sum_r a_r U[p,r] V[q,r]; p in occ, q in virt
        if self.n_occ_spatial == 0 or self.n_virt_spatial == 0:
            return
        # a_vec: (R_ov,), U_ov: (N_occ, R_ov), V_ov: (N_virt, R_ov)
        Ua = self.U_ov * a_vec  # (N_occ, R_ov)
        theta = Ua @ self.V_ov.T  # (N_occ, N_virt)

        for i_occ in range(self.n_occ_spatial):
            p = i_occ
            for j_virt in range(self.n_virt_spatial):
                q = self.n_occ_spatial + j_virt
                theta_pq = scale * theta[i_occ, j_virt]
                # Apply tied α/β single-excitation rotations with Jordan–Wigner parity chains
                pa = self._alpha(p)
                qa = self._alpha(q)
                pb = self._beta(p)
                qb = self._beta(q)
                # Ensure we are within available wires
                if qa < self.n_spin_orbs:
                    wires_a = list(range(min(pa, qa), max(pa, qa) + 1))
                    qml.FermionicSingleExcitation(theta_pq, wires=wires_a)
                if qb < self.n_spin_orbs and pb < self.n_spin_orbs:
                    wires_b = list(range(min(pb, qb), max(pb, qb) + 1))
                    qml.FermionicSingleExcitation(theta_pq, wires=wires_b)

    def _apply_pair_hopping(self, c_vec: qml.numpy.ndarray, scale: float) -> None:
        # κ(p,q) = sum_k c_k s_k[p] s_k[q] over spatial-orbital pairs (p<q)
        if self.n_spatial < 2:
            return
        Sc = self.S_pair * c_vec  # (N_spatial, R_pair)
        kappa_mat = Sc @ self.S_pair.T  # (N_spatial, N_spatial)

        for p in range(self.n_spatial - 1):
            pa, pb = self._alpha(p), self._beta(p)
            if pb >= self.n_spin_orbs:
                continue
            for q in range(p + 1, self.n_spatial):
                qa, qb = self._alpha(q), self._beta(q)
                if qb >= self.n_spin_orbs:
                    continue
                kappa_pq = scale * kappa_mat[p, q]
                # Provide contiguous intervals for each pair (here [2p,2p+1] and [2q,2q+1])
                wires1 = [min(pa, pb), max(pa, pb)]
                wires2 = [min(qa, qb), max(qa, qb)]
                # Seniority-zero singlet pair transfer
                qml.FermionicDoubleExcitation(kappa_pq, wires1=wires1, wires2=wires2)

    def _apply_ZZ_jastrow(self, b_vec: qml.numpy.ndarray, scale: float) -> None:
        # γ(p,q) = sum_t b_t L[p,t] L[q,t], applied as (n_p-1)(n_q-1) => 1/4(Zpα+Zpβ)(Zqα+Zqβ)
        if self.n_spatial < 2:
            return
        Lb = self.L_jast * b_vec  # (N_spatial, R_J)
        gamma_mat = Lb @ self.L_jast.T  # (N_spatial, N_spatial)

        # Sparsification threshold using differentiable-friendly ops; stop gradient through median
        abs_g = qml.numpy.abs(qml.numpy.triu(gamma_mat, k=1))
        pos_mask = abs_g > 0
        count_pos = qml.numpy.sum(pos_mask)
        med_raw = qml.numpy.where(count_pos > 0, qml.numpy.median(abs_g[pos_mask]), 0.0)
        med_val = qml.math.stop_gradient(med_raw)
        thresh = self.tau_sparse * med_val

        for p in range(self.n_spatial - 1):
            pa, pb = self._alpha(p), self._beta(p)
            if pb >= self.n_spin_orbs:
                continue
            for q in range(p + 1, self.n_spatial):
                qa, qb = self._alpha(q), self._beta(q)
                if qb >= self.n_spin_orbs:
                    continue
                gamma_pq = scale * gamma_mat[p, q]
                # Mask below threshold without Python conditional
                use_term = qml.numpy.greater(qml.numpy.abs(gamma_pq), thresh)
                phi = -0.5 * gamma_pq * use_term
                qml.IsingZZ(phi=phi, wires=[pa, qa])
                qml.IsingZZ(phi=phi, wires=[pa, qb])
                qml.IsingZZ(phi=phi, wires=[pb, qa])
                qml.IsingZZ(phi=phi, wires=[pb, qb])

    # -----------------------
    # Initialization utilities
    # -----------------------
    def _auto_rank_ov(self, R_ov: Optional[int]) -> int:
        if self.n_occ_spatial == 0 or self.n_virt_spatial == 0:
            return 1
        cap = min(self.n_occ_spatial, self.n_virt_spatial, math.ceil(0.6 * self.n_spatial))
        if R_ov is None:
            # High-accuracy yet conservative default
            val = max(1, min(cap, math.ceil(0.5 * min(self.n_occ_spatial, self.n_virt_spatial))))
        else:
            val = max(1, min(cap, int(R_ov)))
        return val

    def _auto_rank_pair(self, R_pair: Optional[int]) -> int:
        cap = min(self.n_spatial, math.ceil(0.5 * self.n_spatial))
        if R_pair is None:
            val = max(1, min(cap, math.ceil(0.4 * self.n_spatial)))
        else:
            val = max(1, min(cap, int(R_pair)))
        return val

    def _auto_rank_j(self, R_J: Optional[int]) -> int:
        cap = self.n_spatial
        if R_J is None:
            val = max(1, min(cap, math.ceil(0.5 * self.n_spatial)))
        else:
            val = max(1, min(cap, int(R_J)))
        return val

    def _orthonormal_dct(self, n: int, r: int) -> qml.numpy.ndarray:
        # Build first r DCT-II basis vectors (orthonormal) of size n
        n = max(1, int(n))
        r = max(1, min(int(r), n))
        M = qml.numpy.zeros((n, r), dtype=float)
        for k in range(r):
            for i in range(n):
                M[i, k] = math.cos((math.pi * (i + 0.5) * (k + 1)) / n)
        # Orthonormalize columns via simple normalization (DCT-II columns are nearly orthogonal)
        for k in range(r):
            norm = float(qml.numpy.linalg.norm(M[:, k]))
            if norm > 0:
                M[:, k] = M[:, k] / norm
        return M

    def _calibrate_epsilons(self) -> List[float]:
        # Use factor Frobenius norms with small-amplitude proxies to set ε per layer
        # Proxies from idea: a_small=0.08, c_small=0.07, b_small ~ 0.06
        a_small = 0.08
        c_small = 0.07
        b_small = 0.06
        # Norm proxies
        u_norm = float(qml.numpy.linalg.norm(self.U_ov)) if self.U_ov.size > 0 else 0.0
        v_norm = float(qml.numpy.linalg.norm(self.V_ov)) if self.V_ov.size > 0 else 0.0
        s_norm = float(qml.numpy.linalg.norm(self.S_pair)) if self.S_pair.size > 0 else 0.0
        l_norm = float(qml.numpy.linalg.norm(self.L_jast)) if self.L_jast.size > 0 else 0.0

        # Approximate commutator norm proxy (dimensionless scaling)
        # Combine XY and ZZ contributions; scale down by system size to avoid overshoot
        size_scale = max(1.0, self.n_spatial)
        c_proxy = ((a_small * u_norm * v_norm) * (b_small * l_norm * l_norm)) / (size_scale)
        c_proxy = c_proxy + 1e-12

        eps = math.sqrt(self.delta_BCH / abs(c_proxy))
        eps = max(self.eps_min, min(self.eps_max, eps))
        # Same epsilon per layer (cheap, stable)
        return [eps for _ in range(self.L)]
