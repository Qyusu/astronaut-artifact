from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import numpy as _np


class SPJ_GC_SeedFourier_ovv_Final(BaseVQEAnsatz):
    """SPJ-GC-SeedFourier-ovv (final refinement).

    Layered ansatz with:
      - Low-rank OV SingleExcitations (alpha/beta tied)
      - Fourier-Givens lattice XY round (same-spin nearest-neighbour SingleExcitations)
      - Thin OO and VV Givens patches
      - Seniority-zero pair-hopping DoubleExcitations in a low-rank sine basis
      - Low-rank ZZ Jastrow (IsingZZ)
      - Seeded commutator micro-layer with Frobenius-normalized templates and optional pruning

    Defaults are automatic and system-size-aware; parameter count does not depend on the device connectivity
    and scales O(N^2) in the worst case, typically lower due to rank truncations and pruning.

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (queried only via allowed getters)
        n_layers (int): number of layers L. Default: 2
        R_ov (int | None): rank for OV singles. If None, chosen automatically. Default: None
        R_J (int | None): rank for ZZ Jastrow. If None, chosen automatically. Default: None
        R_pair (int | None): rank for pair-hopping sine basis. If None, chosen automatically. Default: None
        R_oo (int): rounds in OO patch. Default: 1
        R_vv (int): rounds in VV patch. Default: 1
        M (int | None): number of Fourier modes for lattice XY. If None, set by clamp(2, floor(N_sp/8), 6). Default: None
        tau_prune (float): relative pruning threshold for templates. Default: 1e-3
        kernel_scale_ov (float): OV kernel length-scale (heuristic). Default: 0.35
        kernel_scale_spatial (float): spatial kernel length-scale (heuristic). Default: 1.25
        seed (int): random seed placeholder (templates are deterministic). Default: 13
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        R_ov: int | None = None,
        R_J: int | None = None,
        R_pair: int | None = None,
        R_oo: int = 1,
        R_vv: int = 1,
        M: int | None = None,
        tau_prune: float = 1e-3,
        kernel_scale_ov: float = 0.35,
        kernel_scale_spatial: float = 1.25,
        seed: int = 13,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # system metadata (strictly via allowed getters)
        self._n_spin = self.hamiltonian.get_spin_orbitals()
        self._n_elec = self.hamiltonian.get_electrons()
        self._n_spatial = max(1, self._n_spin // 2)
        self._n_occ_spatial = max(0, min(self._n_spatial, self._n_elec // 2))
        self._n_virt_spatial = max(0, self._n_spatial - self._n_occ_spatial)

        # ensure consistency with device wires
        if self._n_spin != self.n_qubits:
            self._n_spin = self.n_qubits
            self._n_spatial = max(1, self._n_spin // 2)
            self._n_occ_spatial = max(0, min(self._n_spatial, self._n_elec // 2))
            self._n_virt_spatial = max(0, self._n_spatial - self._n_occ_spatial)

        # hyperparameters
        self.n_layers = max(1, int(n_layers))
        self.R_oo = max(0, int(R_oo))
        self.R_vv = max(0, int(R_vv))
        self.tau_prune = float(tau_prune)
        self.kernel_scale_ov = float(kernel_scale_ov)
        self.kernel_scale_spatial = float(kernel_scale_spatial)
        self.seed = int(seed)

        # wire helpers (alpha/beta per spatial orbital)
        self._wa = lambda p: 2 * p
        self._wb = lambda p: 2 * p + 1

        # auto-set Fourier modes
        if M is None:
            self.M = int(max(2, min(6, self._n_spatial // 8)))
        else:
            self.M = max(0, int(M))

        # choose ranks (automatic if None)
        self.R_ov = self._auto_rank_ov(R_ov)
        self.R_J = self._auto_rank_J(R_J)
        self.R_pair = self._auto_rank_pair(R_pair)

        # precompute deterministic kernels/templates
        self._build_templates()

        # parameter count
        # global: c_XY_gc, c_ZZ_gc
        per_layer = self.R_ov + (2 * self.M) + self.R_oo + self.R_vv + self.R_pair + self.R_J + 1  # +1 for epsilon_l
        self.n_params = 2 + self.n_layers * per_layer

    # ---------------- internal utilities ----------------
    def _auto_rank_ov(self, R_ov: int | None) -> int:
        if self._n_occ_spatial == 0 or self._n_virt_spatial == 0:
            return 0
        if R_ov is not None:
            return max(0, min(int(R_ov), min(self._n_occ_spatial, self._n_virt_spatial)))
        # small but expressive default
        return max(1, min(6, min(self._n_occ_spatial, self._n_virt_spatial)))

    def _auto_rank_J(self, R_J: int | None) -> int:
        if self._n_spatial <= 1:
            return 0
        if R_J is not None:
            return max(0, min(int(R_J), self._n_spatial))
        return max(1, min(8, self._n_spatial))

    def _auto_rank_pair(self, R_pair: int | None) -> int:
        if self._n_occ_spatial == 0 or self._n_virt_spatial == 0 or self._n_spatial <= 1:
            return 0
        if R_pair is not None:
            return max(0, min(int(R_pair), self._n_spatial))
        return max(1, min(6, self._n_spatial))

    def _build_templates(self) -> None:
        nocc = self._n_occ_spatial
        nvirt = self._n_virt_spatial
        nsp = self._n_spatial

        # OV kernel and low-rank factors
        if nocc > 0 and nvirt > 0 and self.R_ov > 0:
            x = _np.linspace(0.0, 1.0, num=max(2, nocc))
            y = _np.linspace(0.0, 1.0, num=max(2, nvirt))
            K_ov = _np.exp(-_np.abs(x[:, None] - y[None, :]) / max(1e-6, self.kernel_scale_ov))
            U, s, Vh = _np.linalg.svd(K_ov, full_matrices=False)
            # energy fraction retention 0.999
            if s.size > 0:
                frac = _np.cumsum(s**2) / _np.sum(s**2)
                r = min(self.R_ov, max(1, int(_np.searchsorted(frac, 0.999) + 1)))
            else:
                r = 0
            r = min(r, self.R_ov)
            self._U_ov = (U[:, :r] * _np.sqrt(s[:r][None, :])) if r > 0 else _np.zeros((max(1, nocc), 0))
            self._V_ov = (Vh[:r, :].T * _np.sqrt(s[:r][None, :])) if r > 0 else _np.zeros((max(1, nvirt), 0))
            # seed template (unnormalized) and Frobenius normalization
            T = self._U_ov @ self._V_ov.T if r > 0 else _np.zeros((max(1, nocc), max(1, nvirt)))
            fnorm = _np.linalg.norm(T)
            self._Theta_hat = (T / fnorm) if fnorm > 1e-12 else _np.zeros_like(T)
            maxabs = _np.max(_np.abs(self._Theta_hat)) if self._Theta_hat.size > 0 else 0.0
            thr = self.tau_prune * maxabs
            self._mask_ov = _np.abs(self._Theta_hat) >= thr
        else:
            self._U_ov = _np.zeros((max(1, nocc), 0))
            self._V_ov = _np.zeros((max(1, nvirt), 0))
            self._Theta_hat = _np.zeros((max(1, nocc), max(1, nvirt)))
            self._mask_ov = _np.zeros_like(self._Theta_hat, dtype=bool)

        # Spatial kernel for ZZ and Fourier-lattice scaling (Toeplitz exponential)
        if nsp > 1 and self.R_J > 0:
            idx = _np.arange(nsp)
            D = _np.abs(idx[:, None] - idx[None, :])
            K_sp = _np.exp(-D / max(1e-6, self.kernel_scale_spatial))
            Uj, sj, Vhj = _np.linalg.svd(K_sp, full_matrices=False)
            if sj.size > 0:
                fracj = _np.cumsum(sj**2) / _np.sum(sj**2)
                rj = min(self.R_J, max(1, int(_np.searchsorted(fracj, 0.999) + 1)))
            else:
                rj = 0
            rj = min(rj, self.R_J)
            self._L = (Uj[:, :rj] * _np.sqrt(sj[:rj][None, :])) if rj > 0 else _np.zeros((nsp, 0))
            G = self._L @ self._L.T if rj > 0 else _np.zeros((nsp, nsp))
            fnormG = _np.linalg.norm(G)
            self._Gamma_hat = (G / fnormG) if fnormG > 1e-12 else _np.zeros_like(G)
            # prune pairs (use upper triangle only, exclude diagonal)
            if nsp > 1:
                off = _np.triu(_np.abs(self._Gamma_hat), k=1)
                maxabsG = _np.max(off) if off.size > 0 else 0.0
                thrG = self.tau_prune * maxabsG
                self._pairs_ZZ = [(p, q) for p in range(nsp) for q in range(p + 1, nsp) if _np.abs(self._Gamma_hat[p, q]) >= thrG]
            else:
                self._pairs_ZZ = []
        else:
            self._L = _np.zeros((max(1, nsp), 0))
            self._Gamma_hat = _np.zeros((max(1, nsp), max(1, nsp)))
            self._pairs_ZZ = []

        # Pair-hopping sine basis
        if self.R_pair > 0 and nsp > 1 and self._n_occ_spatial > 0 and self._n_virt_spatial > 0:
            p = _np.arange(1, nsp + 1)
            norm = _np.sqrt(2.0 / (nsp + 1))
            S = _np.stack([norm * _np.sin(_np.pi * (k + 1) * p / (nsp + 1)) for k in range(self.R_pair)], axis=1)
            self._S_pair = S  # (nsp, R_pair)
            # simple pruning mask on (occ,virt)
            So = S[: self._n_occ_spatial, :]
            Sv = S[self._n_occ_spatial :, :]
            base = _np.abs(So) @ _np.abs(Sv).T
            maxabsK = _np.max(base) if base.size > 0 else 0.0
            thrK = self.tau_prune * maxabsK
            self._mask_pair = base >= thrK
        else:
            self._S_pair = _np.zeros((max(1, nsp), 0))
            self._mask_pair = _np.zeros((max(1, self._n_occ_spatial), max(1, self._n_virt_spatial)), dtype=bool)

        # Fourier matrices for lattice XY round on nearest-neighbour edges j=0..nsp-2
        if self.M > 0 and nsp > 1:
            j = _np.arange(nsp - 1)  # edges (j, j+1)
            m = _np.arange(1, self.M + 1)
            arg = 2.0 * _np.pi * (j[:, None] * m[None, :]) / float(nsp)
            self._S_lat = _np.sin(arg)  # (nedges, M)
            self._C_lat = _np.cos(arg)  # (nedges, M)
        else:
            self._S_lat = _np.zeros((max(0, nsp - 1), 0))
            self._C_lat = _np.zeros((max(0, nsp - 1), 0))

    # ---------------- circuit ----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the SPJ-GC-SeedFourier-ovv ansatz.

        Parameter layout:
            [ c_XY_gc, c_ZZ_gc,
              for each layer l=1..L:
                a_r (R_ov), alpha_m (M), beta_m (M), d_oo (R_oo), e_vv (R_vv), c_pair (R_pair), b_t (R_J), eps (1)
            ]
        """
        qnp = qml.numpy

        # Hartree-Fock preparation: fill first N_elec spin orbitals
        occ_spin = int(min(self._n_elec, self.n_qubits))
        hf = qnp.zeros(self.n_qubits, dtype=int)
        if occ_spin > 0:
            if hasattr(hf, "at"):
                hf = hf.at[:occ_spin].set(1)
            else:
                hf = qnp.array([1] * occ_spin + [0] * (self.n_qubits - occ_spin), dtype=int)
        qml.BasisState(state=hf, wires=list(range(self.n_qubits)))

        nocc = self._n_occ_spatial
        nvirt = self._n_virt_spatial
        nsp = self._n_spatial
        nedges = max(0, nsp - 1)

        # global seed scalars
        t = 0
        c_XY_gc = params[t]; t += 1
        c_ZZ_gc = params[t]; t += 1

        # convert constants to qnp for differentiability
        Uov = qnp.array(self._U_ov)
        Vov = qnp.array(self._V_ov)
        Thetahat = qnp.array(self._Theta_hat)
        mask_ov = qnp.array(self._mask_ov)
        L = qnp.array(self._L)
        Gammahat = qnp.array(self._Gamma_hat)
        pairs_ZZ = list(self._pairs_ZZ)
        S_pair = qnp.array(self._S_pair)
        mask_pair = qnp.array(self._mask_pair)
        S_lat = qnp.array(self._S_lat)
        C_lat = qnp.array(self._C_lat)

        for _layer in range(self.n_layers):
            # unpack this layer's parameters
            a = params[t : t + self.R_ov]; t += self.R_ov
            alpha = params[t : t + self.M]; t += self.M
            beta = params[t : t + self.M]; t += self.M
            d_oo = params[t : t + self.R_oo]; t += self.R_oo
            e_vv = params[t : t + self.R_vv]; t += self.R_vv
            c_pair = params[t : t + self.R_pair]; t += self.R_pair
            b = params[t : t + self.R_J]; t += self.R_J
            eps = params[t]; t += 1

            # --- U_XY,ov: low-rank singles (alpha/beta tied) ---
            if self.R_ov > 0 and nocc > 0 and nvirt > 0:
                # Theta = sum_r a_r U[:,r] V[:,r]^T
                Theta = qnp.zeros((nocc, nvirt))
                for r in range(self.R_ov):
                    Theta = Theta + a[r] * qnp.tensordot(Uov[:, r], Vov[:, r], axes=0)
                for i in range(nocc):
                    for ja in range(nvirt):
                        if bool(mask_ov[i, ja]):
                            ia = self._n_occ_spatial + ja
                            ang = Theta[i, ja]
                            qml.SingleExcitation(phi=ang, wires=[self._wa(i), self._wa(ia)])
                            qml.SingleExcitation(phi=ang, wires=[self._wb(i), self._wb(ia)])

            # --- U_XY,lat: Fourier-Givens lattice round on same-spin nearest neighbours ---
            if self.M > 0 and nedges > 0:
                # angles per edge j: sum_m alpha_m sin + beta_m cos
                if self.M > 0:
                    phi_edges = S_lat @ alpha + C_lat @ beta  # (nedges,)
                else:
                    phi_edges = qnp.zeros((nedges,))
                for j in range(nedges):
                    ang = phi_edges[j]
                    qml.SingleExcitation(phi=ang, wires=[self._wa(j), self._wa(j + 1)])
                    qml.SingleExcitation(phi=ang, wires=[self._wb(j), self._wb(j + 1)])

            # --- Thin OO patch ---
            if self.R_oo > 0 and nocc > 1:
                for r in range(self.R_oo):
                    start = r % 2
                    for i in range(start, nocc - 1, 2):
                        ang = d_oo[r]
                        qml.SingleExcitation(phi=ang, wires=[self._wa(i), self._wa(i + 1)])
                        qml.SingleExcitation(phi=ang, wires=[self._wb(i), self._wb(i + 1)])

            # --- Thin VV patch ---
            if self.R_vv > 0 and nvirt > 1:
                for r in range(self.R_vv):
                    start = r % 2
                    for j in range(start, nvirt - 1, 2):
                        a0 = self._n_occ_spatial + j
                        a1 = a0 + 1
                        ang = e_vv[r]
                        qml.SingleExcitation(phi=ang, wires=[self._wa(a0), self._wa(a1)])
                        qml.SingleExcitation(phi=ang, wires=[self._wb(a0), self._wb(a1)])

            # --- Seniority-zero pair-hopping ---
            if self.R_pair > 0 and nocc > 0 and nvirt > 0:
                for i in range(nocc):
                    for ja in range(nvirt):
                        if bool(mask_pair[i, ja]):
                            ia = self._n_occ_spatial + ja
                            # kappa(i,a) = sum_k c_k s_k(i) s_k(a)
                            ang = qnp.dot(S_pair[i, :] * c_pair, S_pair[ia, :])
                            qml.DoubleExcitation(phi=ang, wires=[self._wa(i), self._wb(i), self._wa(ia), self._wb(ia)])

            # --- Low-rank ZZ Jastrow ---
            if self.R_J > 0 and len(pairs_ZZ) > 0:
                for (p, q) in pairs_ZZ:
                    ang = qnp.dot(L[p, :] * b, L[q, :])
                    qml.IsingZZ(phi=ang, wires=[self._wa(p), self._wa(q)])
                    qml.IsingZZ(phi=ang, wires=[self._wb(p), self._wb(q)])

            # --- Seeded commutator micro-layer (Frobenius-normalized templates) ---
            if not qnp.isclose(eps, 0.0):
                sX = eps * c_XY_gc
                sZ = eps * c_ZZ_gc
                # +XY
                if nocc > 0 and nvirt > 0:
                    for i in range(nocc):
                        for ja in range(nvirt):
                            if bool(mask_ov[i, ja]):
                                ia = self._n_occ_spatial + ja
                                ang = sX * Thetahat[i, ja]
                                qml.SingleExcitation(phi=ang, wires=[self._wa(i), self._wa(ia)])
                                qml.SingleExcitation(phi=ang, wires=[self._wb(i), self._wb(ia)])
                # +ZZ
                if len(pairs_ZZ) > 0:
                    for (p, q) in pairs_ZZ:
                        ang = sZ * Gammahat[p, q]
                        qml.IsingZZ(phi=ang, wires=[self._wa(p), self._wa(q)])
                        qml.IsingZZ(phi=ang, wires=[self._wb(p), self._wb(q)])
                # -XY
                if nocc > 0 and nvirt > 0:
                    for i in range(nocc):
                        for ja in range(nvirt):
                            if bool(mask_ov[i, ja]):
                                ia = self._n_occ_spatial + ja
                                ang = -sX * Thetahat[i, ja]
                                qml.SingleExcitation(phi=ang, wires=[self._wa(i), self._wa(ia)])
                                qml.SingleExcitation(phi=ang, wires=[self._wb(i), self._wb(ia)])
                # -ZZ
                if len(pairs_ZZ) > 0:
                    for (p, q) in pairs_ZZ:
                        ang = -sZ * Gammahat[p, q]
                        qml.IsingZZ(phi=ang, wires=[self._wa(p), self._wa(q)])
                        qml.IsingZZ(phi=ang, wires=[self._wb(p), self._wb(q)])

        # no measurements here; handled externally
