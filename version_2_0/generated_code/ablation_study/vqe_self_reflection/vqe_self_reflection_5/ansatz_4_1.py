from typing import Optional, List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SPJGC2LRSV2(BaseVQEAnsatz):
    """SPJ-GC2-LRS v2 ansatz (Dual dense commutators with low-rank fields and sparse pair corrections).

    This implementation follows the design principles in the provided idea:
    - Low-rank XY (occ-virt), pair (seniority-zero), and ZZ fields.
    - Two group-commutator blocks: XY–ZZ and Pair–ZZ (pair commutator uses only low-rank pair field).
    - HF reference preparation; spin-adapted XY and pair generators by construction.
    - Parameters are per-layer scalars for the low-rank factors and optional sparse pair corrections.

    Notes:
    - Only allowed MolecularHamiltonian methods are used (get_* accessors).
    - No measurement operations are included in the circuit.

    Args:
        device: execution device wrapper
        hamiltonian: MolecularHamiltonian object
        layers: number of ansatz layers (L)
        rank_ov: low-rank for occ-virt XY field; None => auto
        rank_pair: low-rank for pair field; None => auto
        rank_J: low-rank for ZZ field; None => auto
        k_sparse: number of sparse, untied pair-correction parameters (δκ)
        eps_xz: small angle for XY–ZZ group commutator (ε_XZ)
        eps_pz: small angle for Pair–ZZ group commutator (ε_pZ)
        angle_box: scaling box for mapping unconstrained scalars to bounded gate angles
        enable_commutators: whether to include commutator blocks
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        rank_ov: Optional[int] = None,
        rank_pair: Optional[int] = None,
        rank_J: Optional[int] = None,
        k_sparse: int = 0,
        eps_xz: float = 0.10,
        eps_pz: float = 0.08,
        angle_box: float = 0.30,
        enable_commutators: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes from allowed accessors
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        nso: int = self.n_qubits
        if nso < 1:
            nso = 1

        ne_act = self.hamiltonian.get_active_electrons()
        if not isinstance(ne_act, int) or ne_act <= 0:
            ne_act = self.hamiltonian.get_electrons()
        nelec: int = int(ne_act) if isinstance(ne_act, int) else 0
        nelec = max(0, min(nelec, nso))

        nsp: int = nso // 2  # number of spatial orbitals under interleaved spin mapping
        nocc_sp: int = min(nsp, nelec // 2)
        nvirt_sp: int = max(0, nsp - nocc_sp)

        # hyperparameters
        self.layers: int = max(1, int(layers))
        self.eps_xz: float = float(eps_xz)
        self.eps_pz: float = float(eps_pz)
        self.angle_box: float = float(angle_box)
        self.enable_commutators: bool = bool(enable_commutators)

        # ranks with conservative, accuracy-oriented defaults
        if rank_ov is None:
            self.rank_ov: int = 0 if (nocc_sp == 0 or nvirt_sp == 0) else int(min(4, nocc_sp, nvirt_sp))
        else:
            self.rank_ov = max(0, int(rank_ov))

        if rank_pair is None:
            self.rank_pair: int = 0 if (nsp <= 1 or nocc_sp == 0 or nvirt_sp == 0) else int(min(3, nsp))
        else:
            self.rank_pair = max(0, int(rank_pair))

        if rank_J is None:
            self.rank_J: int = 0 if nso <= 1 else int(min(4, nso))
        else:
            self.rank_J = max(0, int(rank_J))

        self.k_sparse: int = max(0, int(k_sparse))

        # index structure
        self.nso = nso
        self.nsp = nsp
        self.nelec = nelec
        self.nocc_sp = nocc_sp
        self.nvirt_sp = nvirt_sp
        self.occ_sp_indices: List[int] = list(range(self.nocc_sp))
        self.virt_sp_indices: List[int] = list(range(self.nocc_sp, self.nsp))

        # precompute deterministic, symmetry-aware-like low-rank factors via DCT-II columns
        # XY field factors: U_occ (nocc_sp x R_ov), V_virt (nvirt_sp x R_ov)
        self.U_occ = self._dct_cols(self.nocc_sp, self.rank_ov) if self.rank_ov > 0 else qml.numpy.zeros((self.nocc_sp, 0))
        self.V_virt = self._dct_cols(self.nvirt_sp, self.rank_ov) if self.rank_ov > 0 else qml.numpy.zeros((self.nvirt_sp, 0))

        # Pair field factors over spatial orbitals: S (nsp x R_pair)
        self.S_pair = self._dct_cols(self.nsp, self.rank_pair) if self.rank_pair > 0 else qml.numpy.zeros((self.nsp, 0))

        # ZZ field factors over spin orbitals: L (nso x R_J)
        self.L_zz = self._dct_cols(self.nso, self.rank_J) if self.rank_J > 0 else qml.numpy.zeros((self.nso, 0))

        # choose sparse pair-correction targets T_K among (i in occ_sp, a in virt_sp), lexicographic
        all_pairs: List[Tuple[int, int]] = []
        if self.nocc_sp > 0 and self.nvirt_sp > 0:
            for i in range(self.nocc_sp):
                for a in range(self.nocc_sp, self.nsp):
                    all_pairs.append((i, a))
        if self.k_sparse > 0:
            self.sparse_pairs: List[Tuple[int, int]] = all_pairs[: min(self.k_sparse, len(all_pairs))]
            self.k_sparse = len(self.sparse_pairs)
        else:
            self.sparse_pairs = []
            self.k_sparse = 0

        # total trainable parameters: per-layer (R_ov + R_pair + R_J + K)
        self._per_layer = self.rank_ov + self.rank_pair + self.rank_J + self.k_sparse
        self.n_params = self.layers * self._per_layer

    def _dct_cols(self, n: int, r: int):
        """Deterministic, normalized DCT-II columns (orthonormal) of size (n x r)."""
        x = qml.numpy.zeros((n, r))
        if n <= 0 or r <= 0:
            return x
        pi = qml.numpy.pi
        for k in range(r):
            alpha = qml.numpy.sqrt(1.0 / n) if k == 0 else qml.numpy.sqrt(2.0 / n)
            # column k
            idxs = qml.numpy.arange(n)
            vec = qml.numpy.cos(pi * (idxs + 0.5) * k / n)
            x = qml.numpy.where(qml.numpy.arange(r) == k, (alpha * vec)[:, None], x)
        return x

    def _squash(self, x, scale: float):
        """Smooth monotone map from R to (-scale, scale)."""
        return scale * qml.numpy.tanh(x)

    def _layer_param_slices(self, layer: int) -> Tuple[slice, slice, slice, slice]:
        base = layer * self._per_layer
        s_a = slice(base, base + self.rank_ov)
        base += self.rank_ov
        s_c = slice(base, base + self.rank_pair)
        base += self.rank_pair
        s_b = slice(base, base + self.rank_J)
        base += self.rank_J
        s_d = slice(base, base + self.k_sparse)
        return s_a, s_c, s_b, s_d

    def _apply_xy_block(self, theta_ov_mat, scale: float) -> None:
        # spin-adapted: apply same angle for alpha and beta channels
        if self.nsp == 0:
            return
        for i_occ in range(self.nocc_sp):
            for a_virt_idx, a_sp in enumerate(self.virt_sp_indices):
                theta = scale * theta_ov_mat[i_occ, a_virt_idx]
                # alpha
                p = 2 * i_occ
                q = 2 * a_sp
                wires_alpha = list(range(p, q + 1))
                qml.FermionicSingleExcitation(weight=theta, wires=wires_alpha)
                # beta
                p_b = 2 * i_occ + 1
                q_b = 2 * a_sp + 1
                wires_beta = list(range(p_b, q_b + 1))
                qml.FermionicSingleExcitation(weight=theta, wires=wires_beta)

    def _apply_pair_block(self, kappa_lr_mat, delta_vals_map: Optional[dict], scale: float, include_sparse: bool) -> None:
        if self.nsp == 0:
            return
        for i_occ in range(self.nocc_sp):
            for a_virt_idx, a_sp in enumerate(self.virt_sp_indices):
                kappa = kappa_lr_mat[i_occ, a_virt_idx]
                if include_sparse and delta_vals_map is not None:
                    kappa = kappa + delta_vals_map.get((i_occ, a_sp), 0.0)
                weight = scale * kappa
                # seniority-zero double excitation: (i_alpha,i_beta) -> (a_alpha,a_beta)
                wires1 = [2 * i_occ + 1, 2 * i_occ]
                wires2 = [2 * a_sp + 1, 2 * a_sp]
                qml.FermionicDoubleExcitation(weight=weight, wires1=wires1, wires2=wires2)

    def _apply_zz_block(self, b_eff, scale: float) -> None:
        if self.rank_J == 0 or self.nso <= 1:
            return
        # apply ZZ with angles from low-rank factors: phi = 2 * sum_t b_t L[p,t] L[q,t]
        L = self.L_zz
        for p in range(self.nso):
            Lp = L[p, :]
            for q in range(p + 1, self.nso):
                Lq = L[q, :]
                gamma_pq = qml.numpy.dot(b_eff, Lp * Lq)
                phi = scale * 2.0 * gamma_pq
                qml.IsingZZ(phi=phi, wires=[p, q])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-GC2-LRS v2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign 'params'.
        """
        # 0) Prepare HF reference (|1> on lowest nelec spin orbitals)
        for w in range(self.nelec):
            qml.PauliX(wires=w)

        if self._per_layer == 0:
            return

        # Precompute constant factor matrices for convenience
        U_occ = self.U_occ  # (nocc_sp x R_ov)
        V_virt = self.V_virt  # (nvirt_sp x R_ov)
        S_pair = self.S_pair  # (nsp x R_pair)

        for layer in range(self.layers):
            s_a, s_c, s_b, s_d = self._layer_param_slices(layer)

            # map scalars via smooth squashing to bounded angles
            a_eff = self._squash(params[s_a], scale=self.angle_box) if self.rank_ov > 0 else params[s_a]
            c_eff = self._squash(params[s_c], scale=self.angle_box) if self.rank_pair > 0 else params[s_c]
            b_eff = self._squash(params[s_b], scale=self.angle_box) if self.rank_J > 0 else params[s_b]
            # sparse deltas kept as raw additive scalars (small by recommended init)
            d_vals = params[s_d]

            # Build low-rank coefficient fields
            # θ_ov(i,a) = sum_r a_r U_i,r V_a,r
            if self.rank_ov > 0 and self.nocc_sp > 0 and self.nvirt_sp > 0:
                theta_ov = (U_occ * a_eff) @ qml.numpy.transpose(V_virt)  # shape (nocc_sp x nvirt_sp)
            else:
                theta_ov = qml.numpy.zeros((self.nocc_sp, self.nvirt_sp))

            # κ_LR(i,a) = sum_k c_k S_i,k S_a,k  (i in occ_sp, a in virt_sp)
            if self.rank_pair > 0 and self.nocc_sp > 0 and self.nvirt_sp > 0:
                S_occ = S_pair[0 : self.nocc_sp, :]
                S_virt = S_pair[self.nocc_sp : self.nsp, :]
                kappa_lr = (S_occ * c_eff) @ qml.numpy.transpose(S_virt)  # (nocc_sp x nvirt_sp)
            else:
                kappa_lr = qml.numpy.zeros((self.nocc_sp, self.nvirt_sp))

            # sparse delta map (i_sp, a_sp) -> δκ
            delta_map = None
            if self.k_sparse > 0:
                delta_map = {(i, a): d_vals[idx] for idx, (i, a) in enumerate(self.sparse_pairs)}

            # Base blocks per layer: U_XY · U_pair(κ_LR+δ) · U_ZZ
            if self.rank_ov > 0:
                self._apply_xy_block(theta_ov_mat=theta_ov, scale=1.0)
            if self.rank_pair > 0:
                self._apply_pair_block(kappa_lr_mat=kappa_lr, delta_vals_map=delta_map, scale=1.0, include_sparse=True)
            if self.rank_J > 0:
                self._apply_zz_block(b_eff=b_eff, scale=1.0)

            # Commutator blocks
            if self.enable_commutators:
                # XY–ZZ commutator with ε_XZ
                if self.eps_xz > 0.0 and self.rank_ov > 0 and self.rank_J > 0:
                    def xy_eps():
                        self._apply_xy_block(theta_ov_mat=theta_ov, scale=self.eps_xz)

                    def zz_eps():
                        self._apply_zz_block(b_eff=b_eff, scale=self.eps_xz)

                    xy_eps()
                    zz_eps()
                    qml.adjoint(xy_eps)()
                    qml.adjoint(zz_eps)()

                # Pair–ZZ commutator with ε_pZ (pair commutator uses only κ_LR)
                if self.eps_pz > 0.0 and self.rank_pair > 0 and self.rank_J > 0:
                    def pair_lr_eps():
                        self._apply_pair_block(kappa_lr_mat=kappa_lr, delta_vals_map=None, scale=self.eps_pz, include_sparse=False)

                    def zz_eps2():
                        self._apply_zz_block(b_eff=b_eff, scale=self.eps_pz)

                    pair_lr_eps()
                    zz_eps2()
                    qml.adjoint(pair_lr_eps)()
                    qml.adjoint(zz_eps2)()
