from typing import Dict, List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SPJ_GC_DBphi_OS_Split_Lean(BaseVQEAnsatz):
    """SPJ-GC-DBφ-OS+Split (Lean, Refined)

    Dual-basis low-rank fSim occ–virt blocks (A,B), thin oo/vv patch, phase-shifted
    pair channel with minimal overlay, low-rank ZZ Jastrow, on-site singlet Jastrow,
    and a split live-commutator gadget with per-block scalars (ε_A, ε_B, ε_ZZ).

    Particle number and Sz are preserved via spin-tied, seniority-zero operations.
    All hyperparameters have safe defaults; structure is independent of the device qubit count.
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

        # Layers and hyperparams
        self.L = int(max(1, L))
        self.eta_ov = float(eta_ov)
        self.eta_pair = float(eta_pair)
        self.tau_J = float(tau_J)
        self.eps_max = float(eps_max)
        self.m_max = int(max(1, m_max))
        self.random_seed = int(random_seed)
        self.include_ovv_patch = bool(include_ovv_patch)

        # System sizes
        self._n_spin = int(self.n_qubits)
        self._n_spatial = int(self._n_spin // 2)
        self._n_spin = 2 * self._n_spatial

        # Electron distribution (closed-shell heuristic for HF reference)
        ne = int(self.hamiltonian.get_electrons())
        n_alpha = ne // 2 + (ne % 2)
        n_beta = ne // 2
        self._n_pair_occ = int(min(n_alpha, n_beta, self._n_spatial))
        self._occ_spatial: List[int] = list(range(self._n_pair_occ))
        self._virt_spatial: List[int] = list(range(self._n_pair_occ, self._n_spatial))

        # Rank selection (integral-free, size-aware defaults; conservative small ranks by default)
        def rank_cap(max_rank: int) -> int:
            return int(max(0, min(max_rank, self._n_pair_occ, len(self._virt_spatial), max(0, (self._n_spatial + 7) // 8), 4)))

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

        # Orthonormal factor matrices (surrogates for low-rank structure)
        rs = qml.numpy.random.default_rng(self.random_seed)

        def ortho_matrix(n: int, r: int) -> qml.numpy.ndarray:
            if r <= 0 or n <= 0:
                return qml.numpy.zeros((n, 0))
            A = rs.standard_normal((n, r))
            Q, _ = qml.numpy.linalg.qr(A)
            return Q[:, :r]

        n_occ = len(self._occ_spatial)
        n_virt = len(self._virt_spatial)

        self.U_occ_A = ortho_matrix(n_occ, self.R_A)
        self.V_virt_A = ortho_matrix(n_virt, self.R_A)
        self.U_occ_B = ortho_matrix(n_occ, self.R_B)
        self.V_virt_B = ortho_matrix(n_virt, self.R_B)

        # Orthogonalize B's virtual factors against A to reduce redundancy
        if self.R_A > 0 and self.R_B > 0 and n_virt > 0:
            VA, VB = self.V_virt_A, self.V_virt_B
            proj = VA @ (VA.T @ VB)
            VB_orth = VB - proj
            if VB_orth.shape[1] > 0:
                Q, _ = qml.numpy.linalg.qr(VB_orth)
                self.V_virt_B = Q[:, : self.R_B]

        # Patterns and norms for normalization of split scalars
        self.P_XY_A = (
            self.U_occ_A @ self.V_virt_A.T if (self.R_A > 0 and n_occ > 0 and n_virt > 0) else qml.numpy.zeros((n_occ, n_virt))
        )
        self.P_XY_B = (
            self.U_occ_B @ self.V_virt_B.T if (self.R_B > 0 and n_occ > 0 and n_virt > 0) else qml.numpy.zeros((n_occ, n_virt))
        )
        self._norm_XY_A = float(qml.numpy.linalg.norm(self.P_XY_A)) + 1e-12
        self._norm_XY_B = float(qml.numpy.linalg.norm(self.P_XY_B)) + 1e-12

        # Pair low-rank vectors and norm pattern
        self.S_pair = ortho_matrix(self._n_spatial, self.R_pair)
        self.P_pair = self.S_pair @ self.S_pair.T if self.R_pair > 0 else qml.numpy.zeros((self._n_spatial, self._n_spatial))
        self._norm_pair = float(qml.numpy.linalg.norm(self.P_pair)) + 1e-12

        # ZZ Jastrow factors
        self.L_J = ortho_matrix(self._n_spatial, self.R_J)
        self.P_ZZ = self.L_J @ self.L_J.T if self.R_J > 0 else qml.numpy.zeros((self._n_spatial, self._n_spatial))
        self._norm_ZZ = float(qml.numpy.linalg.norm(self.P_ZZ)) + 1e-12

        # On-site factors (if R_ons > 1)
        self.W_ons = ortho_matrix(self._n_spatial, self.R_ons) if self.R_ons > 1 else qml.numpy.zeros((self._n_spatial, 0))

        # Minimal overlay edges T_min with bounded degree m_max (O(N) edges)
        self.T_min: List[Tuple[int, int]] = []
        if self._n_spatial >= 2:
            deg = [0] * self._n_spatial
            for d in range(1, min(4, self._n_spatial)):
                for p in range(0, self._n_spatial - d):
                    q = p + d
                    if deg[p] < self.m_max and deg[q] < self.m_max:
                        self.T_min.append((p, q))
                        deg[p] += 1
                        deg[q] += 1
            target_cap = max(self._n_spatial - 1, 0)
            if len(self.T_min) > target_cap:
                self.T_min = self.T_min[:target_cap]
        self._T_len = len(self.T_min)

        # Determine if thin oo/vv patch is applicable
        self._use_patch_oo = self.include_ovv_patch and (self._n_pair_occ >= 2)
        self._use_patch_vv = self.include_ovv_patch and (len(self._virt_spatial) >= 2)

        # Parameter counting per layer
        per_layer = 0
        # Dual-basis fSim low-rank coefficients: a_X and f_X for X in {A,B}
        per_layer += 2 * (self.R_A + self.R_B)
        # Thin oo/vv patches
        per_layer += (1 if self._use_patch_oo else 0) + (1 if self._use_patch_vv else 0)
        # Pair channel: low-rank c_k, overlay dkappa edges, and global phase phi
        per_layer += self.R_pair + self._T_len + 1
        # ZZ Jastrow low-rank b_t
        per_layer += self.R_J
        # On-site Jastrow
        per_layer += (1 if self.R_ons == 1 else self.R_ons)
        # Split scalars: eps_A, eps_B, eps_ZZ
        per_layer += 3

        self._params_per_layer = per_layer
        self.n_params = self.L * self._params_per_layer

        # Build parameter slices for each layer
        self._layer_slices: List[Dict[str, slice]] = []
        for l in range(self.L):
            start = l * self._params_per_layer
            idx = start
            s: Dict[str, slice] = {}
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
            s["phi_pair"] = slice(idx, idx + 1)
            idx += 1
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
            self._layer_slices.append(s)

    # Wire helpers (interleaved spin ordering)
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    # Gate primitives
    def _apply_orbital_rotation(self, p: int, q: int, angle):
        wires = [self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)]
        qml.OrbitalRotation(phi=angle, wires=wires)

    def _apply_ising_zz(self, wires: Tuple[int, int], theta):
        qml.IsingZZ(phi=theta, wires=list(wires))

    def _apply_pair_double_excitation(self, p: int, q: int, angle, phi):
        # Conjugate the pair transfer by number-dependent phases to embed a global phase φ
        qml.PhaseShift(phi=+phi, wires=self._alpha(p))
        qml.PhaseShift(phi=+phi, wires=self._beta(p))
        qml.PhaseShift(phi=-phi, wires=self._alpha(q))
        qml.PhaseShift(phi=-phi, wires=self._beta(q))
        qml.FermionicDoubleExcitation(
            weight=angle,
            wires1=[self._alpha(p), self._beta(p)],
            wires2=[self._alpha(q), self._beta(q)],
        )
        # Undo local phases (pure conjugation)
        qml.PhaseShift(phi=+phi, wires=self._alpha(q))
        qml.PhaseShift(phi=+phi, wires=self._beta(q))
        qml.PhaseShift(phi=-phi, wires=self._alpha(p))
        qml.PhaseShift(phi=-phi, wires=self._beta(p))

    # Blocks
    def _xy_fsim_block(
        self,
        a: qml.numpy.ndarray,
        f: qml.numpy.ndarray,
        U_occ: qml.numpy.ndarray,
        V_virt: qml.numpy.ndarray,
    ) -> None:
        if U_occ.size == 0 or V_virt.size == 0:
            return
        for io, p in enumerate(self._occ_spatial):
            for iv, q in enumerate(self._virt_spatial):
                theta = qml.numpy.dot(a, U_occ[io, :] * V_virt[iv, :])
                phi_d = qml.numpy.dot(f, U_occ[io, :] * V_virt[iv, :])
                self._apply_orbital_rotation(p, q, theta)
                self._apply_ising_zz((self._alpha(p), self._alpha(q)), phi_d)
                self._apply_ising_zz((self._beta(p), self._beta(q)), phi_d)

    def _xy_pattern_block(self, scale, P: qml.numpy.ndarray) -> None:
        if P.size == 0:
            return
        for io, p in enumerate(self._occ_spatial):
            for iv, q in enumerate(self._virt_spatial):
                ang = scale * P[io, iv]
                self._apply_orbital_rotation(p, q, ang)

    def _zz_block_from_b(self, b: qml.numpy.ndarray) -> None:
        if self.L_J.size == 0:
            return
        gamma_mat = (self.L_J * b) @ self.L_J.T
        for p in range(self._n_spatial):
            for q in range(p + 1, self._n_spatial):
                g = gamma_mat[p, q]
                self._apply_ising_zz((self._alpha(p), self._alpha(q)), g)
                self._apply_ising_zz((self._beta(p), self._beta(q)), g)

    def _zz_pattern_block(self, scale, P: qml.numpy.ndarray) -> None:
        if P.size == 0:
            return
        for p in range(self._n_spatial):
            for q in range(p + 1, self._n_spatial):
                g = scale * P[p, q]
                self._apply_ising_zz((self._alpha(p), self._alpha(q)), g)
                self._apply_ising_zz((self._beta(p), self._beta(q)), g)

    def _pair_block(self, c: qml.numpy.ndarray, dkappa: qml.numpy.ndarray, phi) -> None:
        if self.S_pair.size == 0:
            return
        kappa_mat = (self.S_pair * c) @ self.S_pair.T
        # Build overlay without in-place indexing to be compatible with autograd types
        if self._T_len > 0 and len(dkappa) > 0:
            n = self._n_spatial
            eye = qml.numpy.eye(n)
            overlay = qml.numpy.zeros_like(kappa_mat)
            for idx, (p, q) in enumerate(self.T_min):
                if idx >= len(dkappa):
                    break
                val = dkappa[idx]
                E = qml.numpy.outer(eye[p], eye[q]) + qml.numpy.outer(eye[q], eye[p])
                overlay = overlay + val * E
            kappa_total = kappa_mat + overlay
        else:
            kappa_total = kappa_mat
        for p in range(self._n_spatial):
            for q in range(p + 1, self._n_spatial):
                kappa = kappa_total[p, q]
                self._apply_pair_double_excitation(p, q, kappa, phi)

    def _onsite_block(self, zeta_scalar: float | None, zeta_vec: qml.numpy.ndarray | None) -> None:
        if self._n_spatial == 0:
            return
        if zeta_vec is not None and len(zeta_vec) == self.R_ons and self.R_ons > 1 and self.W_ons.size > 0:
            zeta_p = self.W_ons @ zeta_vec
            for p in range(self._n_spatial):
                z = zeta_p[p]
                self._apply_ising_zz((self._alpha(p), self._beta(p)), z)
        else:
            z = zeta_scalar if zeta_scalar is not None else 0.0
            for p in range(self._n_spatial):
                self._apply_ising_zz((self._alpha(p), self._beta(p)), z)

    def _ovv_patch(self, phi_oo: float | None, phi_vv: float | None) -> None:
        if self._use_patch_oo and phi_oo is not None and len(self._occ_spatial) >= 2:
            seg = max(1, len(self._occ_spatial) - 1)
            per = phi_oo / float(seg)
            for i in range(len(self._occ_spatial) - 1):
                p = self._occ_spatial[i]
                q = self._occ_spatial[i + 1]
                self._apply_orbital_rotation(p, q, per)
        if self._use_patch_vv and phi_vv is not None and len(self._virt_spatial) >= 2:
            seg = max(1, len(self._virt_spatial) - 1)
            per = phi_vv / float(seg)
            for i in range(len(self._virt_spatial) - 1):
                p = self._virt_spatial[i]
                q = self._virt_spatial[i + 1]
                self._apply_orbital_rotation(p, q, per)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-GC-DBφ-OS+Split (Lean, Refined) ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape is (n_params,).
                Note: 'params' is updated externally; do not reassign it here.
        """
        # Prepare HF-like reference in interleaved spin ordering
        hf = qml.numpy.zeros(self._n_spin, dtype=int)
        for p in range(self._n_pair_occ):
            hf[self._alpha(p)] = 1
            hf[self._beta(p)] = 1
        ne = int(self.hamiltonian.get_electrons())
        if ne % 2 == 1 and self._n_pair_occ < self._n_spatial:
            hf[self._alpha(self._n_pair_occ)] = 1
        qml.BasisState(hf, wires=list(range(self._n_spin)))

        # Layers
        for l in range(self.L):
            s = self._layer_slices[l]

            # Dual-basis occ–virt fSim blocks (A and B)
            a_A = params[s["a_A"]]
            f_A = params[s["f_A"]]
            a_B = params[s["a_B"]]
            f_B = params[s["f_B"]]
            self._xy_fsim_block(a=a_A, f=f_A, U_occ=self.U_occ_A, V_virt=self.V_virt_A)
            self._xy_fsim_block(a=a_B, f=f_B, U_occ=self.U_occ_B, V_virt=self.V_virt_B)

            # Thin oo/vv patch
            phi_oo = params[s["phi_oo"]][0] if "phi_oo" in s else None
            phi_vv = params[s["phi_vv"]][0] if "phi_vv" in s else None
            self._ovv_patch(phi_oo=phi_oo, phi_vv=phi_vv)

            # Pair channel (low-rank + minimal overlay) with global phase φ
            c_pair = params[s["c_pair"]]
            dkappa = params[s["dkappa"]] if self._T_len > 0 else qml.numpy.zeros((0,))
            phi_pair = params[s["phi_pair"]][0]
            self._pair_block(c=c_pair, dkappa=dkappa, phi=phi_pair)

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

            # Split live commutator with normalized scalars
            epsA = qml.numpy.clip(params[s["eps_A"]][0], -self.eps_max, self.eps_max) / self._norm_XY_A
            epsB = qml.numpy.clip(params[s["eps_B"]][0], -self.eps_max, self.eps_max) / self._norm_XY_B
            epsZZ = qml.numpy.clip(params[s["eps_ZZ"]][0], -self.eps_max, self.eps_max) / self._norm_ZZ

            # Sequence: +A +B +ZZ -A -B -ZZ
            self._xy_pattern_block(scale=epsA, P=self.P_XY_A)
            self._xy_pattern_block(scale=epsB, P=self.P_XY_B)
            self._zz_pattern_block(scale=epsZZ, P=self.P_ZZ)
            self._xy_pattern_block(scale=-epsA, P=self.P_XY_A)
            self._xy_pattern_block(scale=-epsB, P=self.P_XY_B)
            self._zz_pattern_block(scale=-epsZZ, P=self.P_ZZ)
