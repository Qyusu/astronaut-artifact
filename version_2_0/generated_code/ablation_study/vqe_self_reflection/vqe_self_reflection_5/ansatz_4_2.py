from typing import cast, Optional, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SPJGCfusedEXFinal(BaseVQEAnsatz):
    """SPJ-GC-fusedEX (final): Fused pair–exchange + dual dense commutators.

    Fixed-architecture, low-rank ansatz with:
      - Low-rank XY(occ-virt), Pair (seniority-zero) fields, and ZZ field.
      - Fused exchange (Heisenberg-like) coupled to the Pair field.
      - Two commutator blocks: XY–ZZ and Pair–ZZ (pair-only inside commutator).

    Hyperparameters are automatically chosen from system sizes when unspecified.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        rank_ov: Optional[int] = None,
        rank_pair: Optional[int] = None,
        rank_J: Optional[int] = None,
        eps_xz: float = 0.15,
        eps_pz: float = 0.10,
        angle_box: float = 0.30,
        enable_commutators: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # sizes from allowed accessors only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        nso: int = self.n_qubits
        nso = max(1, nso)

        ne_act = self.hamiltonian.get_active_electrons()
        if not isinstance(ne_act, int) or ne_act <= 0:
            ne_act = self.hamiltonian.get_electrons()
        nelec: int = int(ne_act) if isinstance(ne_act, int) else 0
        nelec = max(0, min(nelec, nso))

        # spatial-orbital counts assuming interleaved spin mapping
        nsp: int = nso // 2
        nocc_sp: int = min(nsp, nelec // 2)
        nvirt_sp: int = max(0, nsp - nocc_sp)

        self.layers: int = max(1, int(layers))
        self.eps_xz: float = float(eps_xz)
        self.eps_pz: float = float(eps_pz)
        self.angle_box: float = float(angle_box)
        self.enable_commutators: bool = bool(enable_commutators)

        # automated rank defaults (conservative, accuracy-oriented)
        if rank_ov is None:
            self.rank_ov = 0 if (nocc_sp == 0 or nvirt_sp == 0) else int(min(4, nocc_sp, nvirt_sp))
        else:
            self.rank_ov = max(0, int(rank_ov))
        if rank_pair is None:
            self.rank_pair = 0 if (nsp <= 1 or nocc_sp == 0 or nvirt_sp == 0) else int(min(3, nsp))
        else:
            self.rank_pair = max(0, int(rank_pair))
        if rank_J is None:
            self.rank_J = 0 if nso <= 1 else int(min(4, nso))
        else:
            self.rank_J = max(0, int(rank_J))

        # store counts and index helpers
        self.nso = nso
        self.nsp = nsp
        self.nelec = nelec
        self.nocc_sp = nocc_sp
        self.nvirt_sp = nvirt_sp
        self.occ_sp_indices: List[int] = list(range(self.nocc_sp))
        self.virt_sp_indices: List[int] = list(range(self.nocc_sp, self.nsp))

        # Deterministic low-rank factor columns (orthonormal DCT-II)
        self.U_occ = self._dct_cols(self.nocc_sp, self.rank_ov) if self.rank_ov > 0 else qml.numpy.zeros((self.nocc_sp, 0))
        self.V_virt = self._dct_cols(self.nvirt_sp, self.rank_ov) if self.rank_ov > 0 else qml.numpy.zeros((self.nvirt_sp, 0))
        self.S_pair = self._dct_cols(self.nsp, self.rank_pair) if self.rank_pair > 0 else qml.numpy.zeros((self.nsp, 0))
        self.L_zz = self._dct_cols(self.nso, self.rank_J) if self.rank_J > 0 else qml.numpy.zeros((self.nso, 0))

        # Per-layer trainables: a_r (R_ov), c_k (R_pair), b_t (R_J), r_fuse (1)
        self._per_layer = self.rank_ov + self.rank_pair + self.rank_J + 1
        self.n_params = self.layers * self._per_layer

    def _dct_cols(self, n: int, r: int):
        """Return (n x r) orthonormal DCT-II first r columns.
        Deterministic, well-conditioned low-rank basis.
        """
        if n <= 0 or r <= 0:
            return qml.numpy.zeros((n, 0))
        x = qml.numpy.zeros((n, r))
        pi = qml.numpy.pi
        idxs = qml.numpy.arange(n)
        for k in range(r):
            alpha = qml.numpy.sqrt(1.0 / n) if k == 0 else qml.numpy.sqrt(2.0 / n)
            col = alpha * qml.numpy.cos(pi * (idxs + 0.5) * k / n)
            x = x.at[:, k].set(col) if hasattr(x, "at") else self._set_col(x, k, col)
        return x

    def _set_col(self, mat, k: int, col):
        mat[:, k] = col
        return mat

    def _squash(self, x, scale: float):
        """Map R -> (-scale, scale) smoothly (tanh)."""
        return scale * qml.numpy.tanh(x)

    def _layer_param_slices(self, layer: int) -> Tuple[slice, slice, slice, slice]:
        base = layer * self._per_layer
        s_a = slice(base, base + self.rank_ov)
        base += self.rank_ov
        s_c = slice(base, base + self.rank_pair)
        base += self.rank_pair
        s_b = slice(base, base + self.rank_J)
        base += self.rank_J
        s_r = slice(base, base + 1)
        return s_a, s_c, s_b, s_r

    def _apply_xy_block(self, theta_ov_mat, scale: float) -> None:
        # spin-adapted singles on alpha and beta channels
        if self.nsp == 0:
            return
        for i_occ in range(self.nocc_sp):
            for a_virt_idx, a_sp in enumerate(self.virt_sp_indices):
                theta = scale * theta_ov_mat[i_occ, a_virt_idx]
                # alpha chain
                p = 2 * i_occ
                q = 2 * a_sp
                if q > p:
                    qml.FermionicSingleExcitation(weight=theta, wires=list(range(p, q + 1)))
                # beta chain
                p_b = 2 * i_occ + 1
                q_b = 2 * a_sp + 1
                if q_b > p_b:
                    qml.FermionicSingleExcitation(weight=theta, wires=list(range(p_b, q_b + 1)))

    def _apply_pair_block(self, kappa_lr_mat, scale: float) -> None:
        # seniority-zero doubles per (i -> a) spatial pair
        if self.nsp == 0:
            return
        for i_occ in range(self.nocc_sp):
            for a_virt_idx, a_sp in enumerate(self.virt_sp_indices):
                weight = scale * kappa_lr_mat[i_occ, a_virt_idx]
                if weight == 0.0:
                    continue
                wires1 = [2 * i_occ + 1, 2 * i_occ]
                wires2 = [2 * a_sp + 1, 2 * a_sp]
                qml.FermionicDoubleExcitation(weight=weight, wires1=wires1, wires2=wires2)

    def _apply_exchange_block(self, kappa_lr_mat, r_scale: float) -> None:
        # Heisenberg-like exchange on same-spin pairs scaled by r_scale * kappa(i,a)
        if self.nsp == 0:
            return
        for i_occ in range(self.nocc_sp):
            for a_virt_idx, a_sp in enumerate(self.virt_sp_indices):
                theta = r_scale * kappa_lr_mat[i_occ, a_virt_idx]
                if theta == 0.0:
                    continue
                # For exp(i theta (XX+YY+ZZ)), use Ising gates with phi = -2*theta
                phi = -2.0 * theta
                # alpha-alpha
                wa = 2 * i_occ
                wb = 2 * a_sp
                qml.IsingXX(phi=phi, wires=[wa, wb])
                qml.IsingYY(phi=phi, wires=[wa, wb])
                qml.IsingZZ(phi=phi, wires=[wa, wb])
                # beta-beta
                wa = 2 * i_occ + 1
                wb = 2 * a_sp + 1
                qml.IsingXX(phi=phi, wires=[wa, wb])
                qml.IsingYY(phi=phi, wires=[wa, wb])
                qml.IsingZZ(phi=phi, wires=[wa, wb])

    def _apply_zz_block(self, b_eff, scale: float) -> None:
        if self.rank_J == 0 or self.nso <= 1:
            return
        L = self.L_zz
        for p in range(self.nso):
            Lp = L[p, :]
            for q in range(p + 1, self.nso):
                Lq = L[q, :]
                gamma_pq = qml.numpy.dot(b_eff, Lp * Lq)
                phi = scale * 2.0 * gamma_pq
                if phi != 0.0:
                    qml.IsingZZ(phi=phi, wires=[p, q])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define SPJ-GC-fusedEX (final) ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        # Prepare Hartree–Fock reference
        for w in range(self.nelec):
            qml.PauliX(wires=w)

        if self._per_layer == 0:
            return

        U_occ = self.U_occ
        V_virt = self.V_virt
        S_pair = self.S_pair

        for layer in range(self.layers):
            s_a, s_c, s_b, s_r = self._layer_param_slices(layer)

            a_eff = self._squash(params[s_a], scale=self.angle_box) if self.rank_ov > 0 else params[s_a]
            c_eff = self._squash(params[s_c], scale=self.angle_box) if self.rank_pair > 0 else params[s_c]
            b_eff = self._squash(params[s_b], scale=self.angle_box) if self.rank_J > 0 else params[s_b]
            r_eff = self._squash(params[s_r][0], scale=self.angle_box) if self._per_layer > 0 else 0.0

            # Low-rank fields
            if self.rank_ov > 0 and self.nocc_sp > 0 and self.nvirt_sp > 0:
                theta_ov = (U_occ * a_eff) @ qml.numpy.transpose(V_virt)
            else:
                theta_ov = qml.numpy.zeros((self.nocc_sp, self.nvirt_sp))

            if self.rank_pair > 0 and self.nocc_sp > 0 and self.nvirt_sp > 0:
                S_occ = S_pair[0 : self.nocc_sp, :]
                S_virt = S_pair[self.nocc_sp : self.nsp, :]
                kappa_lr = (S_occ * c_eff) @ qml.numpy.transpose(S_virt)
            else:
                kappa_lr = qml.numpy.zeros((self.nocc_sp, self.nvirt_sp))

            # Base blocks: U_XY · U_pair⊕exch · U_ZZ
            if self.rank_ov > 0:
                self._apply_xy_block(theta_ov_mat=theta_ov, scale=1.0)
            if self.rank_pair > 0:
                self._apply_pair_block(kappa_lr_mat=kappa_lr, scale=1.0)
                # fused exchange scaled by r_eff
                self._apply_exchange_block(kappa_lr_mat=kappa_lr, r_scale=r_eff)
            if self.rank_J > 0:
                self._apply_zz_block(b_eff=b_eff, scale=1.0)

            # Commutator blocks (compiled conceptually; here implemented directly)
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

                # Pair–ZZ commutator with ε_pZ (pair-only inside commutator)
                if self.eps_pz > 0.0 and self.rank_pair > 0 and self.rank_J > 0:
                    def pair_lr_eps():
                        self._apply_pair_block(kappa_lr_mat=kappa_lr, scale=self.eps_pz)

                    def zz_eps2():
                        self._apply_zz_block(b_eff=b_eff, scale=self.eps_pz)

                    pair_lr_eps()
                    zz_eps2()
                    qml.adjoint(pair_lr_eps)()
                    qml.adjoint(zz_eps2)()
