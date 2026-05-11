from typing import Dict, List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress NumPy 2.0 __array_wrap__ deprecation warnings from upstream libraries
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class SPJ_GC_DBphi_OS_SplitAB(BaseVQEAnsatz):
    """SPJ-GC-DBφ-OS+SplitAB (refined)

    Dual-basis occ–virt fSim-like XY blocks (A, B), phase-shifted pair-hopping,
    ZZ Jastrow, on-site singlet Jastrow, plus split live commutator and A–B nested
    commutator sequences. Particle number and Sz preserved using spin-tied, seniority-zero
    operations (OrbitalRotation and FermionicDoubleExcitation, on-site ZZ).

    Hyperparameters default to stable settings; ranks are automatically sized from system size
    (integral-free surrogates) to keep parameters ≤ O(N^2).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        eta_ov: float = 0.999,
        eta_pair: float = 0.999,
        tau_J: float = 1e-6,
        eps_max: float = 0.5,
        m_max: int = 2,
        random_seed: int = 123,
        rA: int | None = None,
        rB: int | None = None,
        r_pair: int | None = None,
        r_J: int | None = None,
        r_ons: int = 1,
        include_ovv_patch: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.L = int(max(1, L))
        self.eta_ov = float(eta_ov)
        self.eta_pair = float(eta_pair)
        self.tau_J = float(tau_J)
        self.eps_max = float(eps_max)
        self.m_max = int(max(1, m_max))
        self.random_seed = int(random_seed)
        self.include_ovv_patch = bool(include_ovv_patch)

        # Basic system sizes
        self._n_spin = int(self.n_qubits)
        self._n_spatial = int(self._n_spin // 2)
        self._n_spin = 2 * self._n_spatial  # enforce even

        # Electron counts and closed-shell heuristic for HF initialization
        ne = int(self.hamiltonian.get_electrons())
        n_alpha = ne // 2 + (ne % 2)
        n_beta = ne // 2
        self._n_pair_occ = int(min(n_alpha, n_beta, self._n_spatial))
        self._occ_spatial: List[int] = list(range(self._n_pair_occ))
        self._virt_spatial: List[int] = list(range(self._n_pair_occ, self._n_spatial))

        # Rank caps based on system size (integral-free surrogates)
        def rank_cap(max_rank: int) -> int:
            return int(max(0, min(max_rank, self._n_pair_occ, len(self._virt_spatial), max(0, (self._n_spatial + 7) // 8), 4)))

        # Choose ranks (if None, set to size-aware defaults)
        R_A = rA if rA is not None else max(1, min(2, rank_cap(4)))
        R_B = rB if rB is not None else max(1, min(2, rank_cap(4)))
        R_pair = r_pair if r_pair is not None else max(1, min(2, self._n_spatial))
        R_J = r_J if r_J is not None else max(1, min(2, self._n_spatial))
        R_ons = int(max(1, r_ons))

        self.R_A = int(R_A)
        self.R_B = int(R_B)
        self.R_pair = int(R_pair)
        self.R_J = int(R_J)
        self.R_ons = int(R_ons)

        # Precompute constant structural matrices (orthonormal columns)
        rs = qml.numpy.random.default_rng(self.random_seed)

        # Helper to build orthonormal factor with given shape
        def ortho_matrix(n: int, r: int) -> qml.numpy.ndarray:
            if r <= 0 or n <= 0:
                return qml.numpy.zeros((n, 0))
            A = rs.standard_normal((n, r))
            # QR for orthonormal columns
            Q, _ = qml.numpy.linalg.qr(A)
            return Q[:, :r]

        n_occ = len(self._occ_spatial)
        n_virt = len(self._virt_spatial)

        self.U_occ_A = ortho_matrix(n_occ, self.R_A)
        self.V_virt_A = ortho_matrix(n_virt, self.R_A)
        self.U_occ_B = ortho_matrix(n_occ, self.R_B)
        self.V_virt_B = ortho_matrix(n_virt, self.R_B)

        # Orthogonalize B against A in the virt space (Gram-Schmidt-like)
        if self.R_A > 0 and self.R_B > 0 and n_virt > 0:
            # Project V_B onto V_A and subtract component
            VA = self.V_virt_A
            VB = self.V_virt_B
            proj = VA @ (VA.T @ VB)
            VB_orth = VB - proj
            # Re-orthonormalize
            if VB_orth.shape[1] > 0:
                Q, _ = qml.numpy.linalg.qr(VB_orth)
                self.V_virt_B = Q[:, : self.R_B]

        # Precompute pattern matrices for commutator normalization
        # P_XY_A and P_XY_B are n_occ x n_virt patterns
        self.P_XY_A = (
            self.U_occ_A @ self.V_virt_A.T if (self.R_A > 0 and n_occ > 0 and n_virt > 0) else qml.numpy.zeros((n_occ, n_virt))
        )
        self.P_XY_B = (
            self.U_occ_B @ self.V_virt_B.T if (self.R_B > 0 and n_occ > 0 and n_virt > 0) else qml.numpy.zeros((n_occ, n_virt))
        )
        self._norm_XY_A = float(qml.numpy.linalg.norm(self.P_XY_A)) + 1e-12
        self._norm_XY_B = float(qml.numpy.linalg.norm(self.P_XY_B)) + 1e-12

        # Pair-hopping low-rank vectors s_k (n_spatial x R_pair)
        self.S_pair = ortho_matrix(self._n_spatial, self.R_pair)
        # Pattern for normalization (symmetric)
        self.P_pair = self.S_pair @ self.S_pair.T if self.R_pair > 0 else qml.numpy.zeros((self._n_spatial, self._n_spatial))
        self._norm_pair = float(qml.numpy.linalg.norm(self.P_pair)) + 1e-12

        # ZZ Jastrow low-rank L (n_spatial x R_J) and pattern
        self.L_J = ortho_matrix(self._n_spatial, self.R_J)
        self.P_ZZ = self.L_J @ self.L_J.T if self.R_J > 0 else qml.numpy.zeros((self._n_spatial, self._n_spatial))
        self._norm_ZZ = float(qml.numpy.linalg.norm(self.P_ZZ)) + 1e-12

        # On-site low-rank W (n_spatial x R_ons) if R_ons > 1
        self.W_ons = ortho_matrix(self._n_spatial, self.R_ons) if self.R_ons > 1 else qml.numpy.zeros((self._n_spatial, 0))

        # Greedy low-degree matching overlay T_min for delta-kappa (integral-free neighbor heuristic)
        self.T_min: List[Tuple[int, int]] = []
        if self._n_spatial >= 2:
            deg = [0] * self._n_spatial
            # neighbor-first, then next-nearest, limiting degree by m_max
            for d in range(1, min(4, self._n_spatial)):
                for p in range(0, self._n_spatial - d):
                    q = p + d
                    if deg[p] < self.m_max and deg[q] < self.m_max:
                        self.T_min.append((p, q))
                        deg[p] += 1
                        deg[q] += 1
            # cap size O(N)
            target_cap = max(self._n_spatial - 1, 0)
            if len(self.T_min) > target_cap:
                self.T_min = self.T_min[:target_cap]
        self._T_len = len(self.T_min)

        # Parameter accounting per layer
        per_layer = 0
        # Dual-basis XY fSim (a and f coeffs)
        per_layer += 2 * (self.R_A + self.R_B)
        # Optional oo/vv patch scalars
        self._use_patch_oo = self.include_ovv_patch and (self._n_pair_occ >= 2)
        self._use_patch_vv = self.include_ovv_patch and (len(self._virt_spatial) >= 2)
        per_layer += (1 if self._use_patch_oo else 0) + (1 if self._use_patch_vv else 0)
        # Pair low-rank and overlay
        per_layer += self.R_pair + self._T_len
        # ZZ Jastrow low-rank
        per_layer += self.R_J
        # On-site Jastrow
        per_layer += (1 if self.R_ons == 1 else self.R_ons)
        # Split-commutator scalars (epsA, epsB, epsZZ) and nested AB (epsAB)
        per_layer += 4

        self._params_per_layer = per_layer
        self.n_params = self.L * self._params_per_layer

        # Build param slice map for each layer
        self._layer_slices: List[Dict[str, slice]] = []
        for l in range(self.L):
            start = l * self._params_per_layer
            idx = start
            s: Dict[str, slice] = {}
            # a_A, f_A, a_B, f_B
            s["a_A"] = slice(idx, idx + self.R_A)
            idx += self.R_A
            s["f_A"] = slice(idx, idx + self.R_A)
            idx += self.R_A
            s["a_B"] = slice(idx, idx + self.R_B)
            idx += self.R_B
            s["f_B"] = slice(idx, idx + self.R_B)
            idx += self.R_B
            if self._use_patch_oo:
                s["phi_oo"] = slice(idx, idx + 1)
                idx += 1
            if self._use_patch_vv:
                s["phi_vv"] = slice(idx, idx + 1)
                idx += 1
            s["c_pair"] = slice(idx, idx + self.R_pair)
            idx += self.R_pair
            s["dkappa"] = slice(idx, idx + self._T_len)
            idx += self._T_len
            s["b_J"] = slice(idx, idx + self.R_J)
            idx += self.R_J
            if self.R_ons == 1:
                s["zeta"] = slice(idx, idx + 1)
                idx += 1
            else:
                s["zeta_vec"] = slice(idx, idx + self.R_ons)
                idx += self.R_ons
            s["eps_A"] = slice(idx, idx + 1)
            idx += 1
            s["eps_B"] = slice(idx, idx + 1)
            idx += 1
            s["eps_ZZ"] = slice(idx, idx + 1)
            idx += 1
            s["eps_AB"] = slice(idx, idx + 1)
            idx += 1
            self._layer_slices.append(s)

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _apply_orbital_rotation(self, p: int, q: int, angle):
        if qml.math.isclose(angle, 0.0):
            return
        # Wires: [p_alpha, q_alpha, p_beta, q_beta]
        wires = [self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)]
        qml.OrbitalRotation(phi=angle, wires=wires)

    def _apply_pair_double_excitation(self, p: int, q: int, angle):
        if qml.math.isclose(angle, 0.0):
            return
        qml.FermionicDoubleExcitation(
            weight=angle,
            wires1=[self._alpha(p), self._beta(p)],
            wires2=[self._alpha(q), self._beta(q)],
        )

    def _apply_ising_zz(self, wires: Tuple[int, int], theta):
        if qml.math.isclose(theta, 0.0):
            return
        qml.IsingZZ(phi=theta, wires=list(wires))

    def _xy_fsim_block(
        self,
        a: qml.numpy.ndarray,
        f: qml.numpy.ndarray,
        U_occ: qml.numpy.ndarray,
        V_virt: qml.numpy.ndarray,
    ) -> None:
        # Apply OrbitalRotation and same-spin ZZ phases (fSim-like)
        if U_occ.size == 0 or V_virt.size == 0:
            return
        n_occ = U_occ.shape[0]
        n_virt = V_virt.shape[0]
        for io, p in enumerate(self._occ_spatial):
            for iv, q in enumerate(self._virt_spatial):
                # θ and φ from low-rank maps
                theta = qml.numpy.dot(a, U_occ[io, :] * V_virt[iv, :])
                phi = qml.numpy.dot(f, U_occ[io, :] * V_virt[iv, :])
                if not qml.math.isclose(theta, 0.0):
                    self._apply_orbital_rotation(p, q, theta)
                if not qml.math.isclose(phi, 0.0):
                    # phase on same-spin pairs
                    self._apply_ising_zz((self._alpha(p), self._alpha(q)), phi)
                    self._apply_ising_zz((self._beta(p), self._beta(q)), phi)

    def _xy_pattern_block(self, scale, P: qml.numpy.ndarray) -> None:
        # Lightweight XY using precomputed pattern (used in commutator macros)
        if P.size == 0:
            return
        for io, p in enumerate(self._occ_spatial):
            for iv, q in enumerate(self._virt_spatial):
                angle = scale * P[io, iv]
                if not qml.math.isclose(angle, 0.0):
                    self._apply_orbital_rotation(p, q, angle)

    def _zz_block_from_b(self, b: qml.numpy.ndarray) -> None:
        if self.L_J.size == 0:
            return
        # gamma(p,q) = sum_t b_t L[p,t] L[q,t]
        gamma_mat = (self.L_J * b) @ self.L_J.T  # (n_spatial x n_spatial)
        for p in range(self._n_spatial):
            for q in range(p + 1, self._n_spatial):
                gamma = gamma_mat[p, q]
                if not qml.math.isclose(gamma, 0.0):
                    self._apply_ising_zz((self._alpha(p), self._alpha(q)), gamma)
                    self._apply_ising_zz((self._beta(p), self._beta(q)), gamma)

    def _zz_pattern_block(self, scale, P: qml.numpy.ndarray) -> None:
        if P.size == 0:
            return
        for p in range(self._n_spatial):
            for q in range(p + 1, self._n_spatial):
                gamma = scale * P[p, q]
                if not qml.math.isclose(gamma, 0.0):
                    self._apply_ising_zz((self._alpha(p), self._alpha(q)), gamma)
                    self._apply_ising_zz((self._beta(p), self._beta(q)), gamma)

    def _pair_block(self, c: qml.numpy.ndarray, dkappa: qml.numpy.ndarray) -> None:
        if self.S_pair.size == 0:
            return
        # kappa_tot(p,q) = sum_k c_k s_k(p) s_k(q) + overlay
        kappa_mat = (self.S_pair * c) @ self.S_pair.T
        # overlay (avoid in-place item assignment on differentiable arrays)
        if self._T_len > 0:
            I = qml.numpy.eye(self._n_spatial)
            for idx, (p, q) in enumerate(self.T_min):
                e_p = I[:, p]
                e_q = I[:, q]
                add_mat = dkappa[idx] * (qml.numpy.outer(e_p, e_q) + qml.numpy.outer(e_q, e_p))
                kappa_mat = kappa_mat + add_mat
        for p in range(self._n_spatial):
            for q in range(p + 1, self._n_spatial):
                kappa = kappa_mat[p, q]
                if not qml.math.isclose(kappa, 0.0):
                    self._apply_pair_double_excitation(p, q, kappa)

    def _onsite_block(self, zeta_scalar: float | None, zeta_vec: qml.numpy.ndarray | None) -> None:
        if self._n_spatial == 0:
            return
        if zeta_vec is not None and len(zeta_vec) == self.R_ons and self.R_ons > 1 and self.W_ons.size > 0:
            # ζ_p = sum_u g_u w_u(p)
            zeta_p = self.W_ons @ zeta_vec
            for p in range(self._n_spatial):
                z = zeta_p[p]
                if not qml.math.isclose(z, 0.0):
                    self._apply_ising_zz((self._alpha(p), self._beta(p)), z)
        else:
            z = zeta_scalar if zeta_scalar is not None else 0.0
            if qml.math.isclose(z, 0.0):
                return
            for p in range(self._n_spatial):
                self._apply_ising_zz((self._alpha(p), self._beta(p)), z)

    def _ovv_patch(self, phi_oo: float | None, phi_vv: float | None) -> None:
        # Small mixing within occ-occ and virt-virt neighborhoods
        if self._use_patch_oo and phi_oo is not None and len(self._occ_spatial) >= 2:
            seg = max(1, len(self._occ_spatial) - 1)
            per = phi_oo / seg
            for i in range(len(self._occ_spatial) - 1):
                p = self._occ_spatial[i]
                q = self._occ_spatial[i + 1]
                if not qml.math.isclose(per, 0.0):
                    self._apply_orbital_rotation(p, q, per)
        if self._use_patch_vv and phi_vv is not None and len(self._virt_spatial) >= 2:
            seg = max(1, len(self._virt_spatial) - 1)
            per = phi_vv / seg
            for i in range(len(self._virt_spatial) - 1):
                p = self._virt_spatial[i]
                q = self._virt_spatial[i + 1]
                if not qml.math.isclose(per, 0.0):
                    self._apply_orbital_rotation(p, q, per)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-GC-DBφ-OS+SplitAB ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape is (n_params,).
                Do not reassign or modify 'params' itself.
        """
        # Prepare Hartree–Fock-like reference (interleaved spin ordering αβ per spatial orbital)
        hf = qml.numpy.zeros(self._n_spin, dtype=int)
        # fill paired occ orbitals
        for p in range(self._n_pair_occ):
            hf[self._alpha(p)] = 1
            hf[self._beta(p)] = 1
        # If odd electron remains (open shell), place on next alpha
        ne = int(self.hamiltonian.get_electrons())
        if ne % 2 == 1 and self._n_pair_occ < self._n_spatial:
            hf[self._alpha(self._n_pair_occ)] = 1
        qml.BasisState(hf, wires=list(range(self._n_spin)))

        # Layered structure
        for l in range(self.L):
            s = self._layer_slices[l]
            # Dual-basis occ–virt fSim-like blocks
            a_A = params[s["a_A"]]
            f_A = params[s["f_A"]]
            a_B = params[s["a_B"]]
            f_B = params[s["f_B"]]
            self._xy_fsim_block(a=a_A, f=f_A, U_occ=self.U_occ_A, V_virt=self.V_virt_A)
            self._xy_fsim_block(a=a_B, f=f_B, U_occ=self.U_occ_B, V_virt=self.V_virt_B)

            # ovv patch (optional)
            phi_oo = params[s["phi_oo"]][0] if "phi_oo" in s else None
            phi_vv = params[s["phi_vv"]][0] if "phi_vv" in s else None
            self._ovv_patch(phi_oo=phi_oo, phi_vv=phi_vv)

            # Pair-hopping: low-rank + minimal overlay
            c_pair = params[s["c_pair"]]
            dkappa = params[s["dkappa"]] if self._T_len > 0 else qml.numpy.zeros((0,))
            self._pair_block(c=c_pair, dkappa=dkappa)

            # ZZ Jastrow (low-rank)
            b_J = params[s["b_J"]]
            self._zz_block_from_b(b=b_J)

            # On-site Jastrow
            if self.R_ons == 1:
                zeta_scalar = params[s["zeta"]][0]
                self._onsite_block(zeta_scalar=zeta_scalar, zeta_vec=None)
            else:
                zeta_vec = params[s["zeta_vec"]]
                self._onsite_block(zeta_scalar=None, zeta_vec=zeta_vec)

            # Split live commutator: A, B, ZZ with normalized scalars
            epsA = qml.numpy.clip(params[s["eps_A"]][0], -self.eps_max, self.eps_max) / self._norm_XY_A
            epsB = qml.numpy.clip(params[s["eps_B"]][0], -self.eps_max, self.eps_max) / self._norm_XY_B
            epsZZ = qml.numpy.clip(params[s["eps_ZZ"]][0], -self.eps_max, self.eps_max) / self._norm_ZZ

            # +A +B +ZZ -A -B -ZZ
            self._xy_pattern_block(scale=epsA, P=self.P_XY_A)
            self._xy_pattern_block(scale=epsB, P=self.P_XY_B)
            self._zz_pattern_block(scale=epsZZ, P=self.P_ZZ)
            self._xy_pattern_block(scale=-epsA, P=self.P_XY_A)
            self._xy_pattern_block(scale=-epsB, P=self.P_XY_B)
            self._zz_pattern_block(scale=-epsZZ, P=self.P_ZZ)

            # A–B nested commutator
            epsAB = qml.numpy.clip(params[s["eps_AB"]][0], 0.0, self.eps_max)
            # Normalize by average XY norm of A and B
            denom = 0.5 * (self._norm_XY_A + self._norm_XY_B)
            epsAB = epsAB / (denom + 1e-12)
            self._xy_pattern_block(scale=epsAB, P=self.P_XY_A)
            self._xy_pattern_block(scale=epsAB, P=self.P_XY_B)
            self._xy_pattern_block(scale=-epsAB, P=self.P_XY_A)
            self._xy_pattern_block(scale=-epsAB, P=self.P_XY_B)
