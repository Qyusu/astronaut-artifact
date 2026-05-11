from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import numpy as _np


class SPJ_GC_SeedEx_ovv_Refined(BaseVQEAnsatz):
    """SPJ-GC-SeedEx-ovv (refined) ansatz.

    Hardware-efficient, symmetry-aware ansatz featuring:
    - OV SingleExcitation Givens rotations in a low-rank shared-parameter form
    - Thin OO/VV Givens patches
    - Seniority-zero pair-hopping (DoubleExcitation)
    - Cross-spin exchange micro-layer with a shared angle per layer
    - ZZ Ising couplings in low-rank shared-parameter form
    - Seeded commutator micro-layer with spectral-norm-normalized templates and optional pruning

    The construction adapts automatically to the number of qubits and electrons via the
    Hamiltonian accessors, without requiring device connectivity assumptions.

    Args:
        device (BaseDevice): execution device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (metadata queried via allowed getters)
        n_layers (int, optional): number of ansatz layers. Defaults to 2.
        R_ov (int | None, optional): rank for OV low-rank mixing. If None, chosen automatically. Defaults to None.
        R_J (int | None, optional): rank for ZZ low-rank couplings. If None, chosen automatically. Defaults to None.
        R_pair (int | None, optional): rank for pair-hopping kernel. If None, chosen automatically. Defaults to None.
        R_oo (int, optional): rounds for OO Givens patch (shared angle per round). Defaults to 1.
        R_vv (int, optional): rounds for VV Givens patch (shared angle per round). Defaults to 1.
        tau_prune (float, optional): relative pruning threshold for template magnitudes. Defaults to 1e-3.
        exch_top_k (int | None, optional): number of spatial-orbital pairs for exchange micro-layer. If None, set automatically. Defaults to None.
        exch_ratio (float, optional): if exch_top_k is None, use min(max(1, floor(exch_ratio*N_spatial)), N_spatial-1). Defaults to 0.25.
        kernel_scale_ov (float, optional): length-scale for OV kernel. Defaults to 0.35.
        kernel_scale_spatial (float, optional): length-scale for spatial kernel (ZZ/exchange). Defaults to 1.25.
        retention_fraction (float, optional): SVD energy retention for auto-rank. Defaults to 0.9.
        seed (int, optional): random seed (kept for reproducibility though deterministic kernels are used). Defaults to 13.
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
        tau_prune: float = 1e-3,
        exch_top_k: int | None = None,
        exch_ratio: float = 0.25,
        kernel_scale_ov: float = 0.35,
        kernel_scale_spatial: float = 1.25,
        retention_fraction: float = 0.9,
        seed: int = 13,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # system metadata (use only allowed methods)
        self._n_spin = self.hamiltonian.get_spin_orbitals()
        self._n_elec = self.hamiltonian.get_electrons()
        self._n_spatial = max(1, self._n_spin // 2)
        self._n_occ_spatial = max(0, min(self._n_spatial, self._n_elec // 2))
        self._n_virt_spatial = max(0, self._n_spatial - self._n_occ_spatial)

        # hyperparameters
        self.n_layers = max(1, int(n_layers))
        self.R_oo = max(0, int(R_oo))
        self.R_vv = max(0, int(R_vv))
        self.tau_prune = float(tau_prune)
        self.exch_ratio = float(exch_ratio)
        self.kernel_scale_ov = float(kernel_scale_ov)
        self.kernel_scale_spatial = float(kernel_scale_spatial)
        self.retention_fraction = float(retention_fraction)
        self.seed = int(seed)

        # convenience: wire mapping (alpha, beta per spatial orbital)
        self._wa = lambda p: 2 * p
        self._wb = lambda p: 2 * p + 1

        # Ensure qubit/register consistency for BasisState preparation
        if self._n_spin != self.n_qubits:
            # If there's a mismatch, we still rely on device size n_qubits for state prep
            # and assume hamiltonian metadata refers to the same active space size
            self._n_spin = self.n_qubits
            self._n_spatial = max(1, self._n_spin // 2)
            self._n_occ_spatial = max(0, min(self._n_spatial, self._n_elec // 2))
            self._n_virt_spatial = max(0, self._n_spatial - self._n_occ_spatial)

        # automatic rank selection
        self.R_ov = self._auto_rank_ov(R_ov)
        self.R_J = self._auto_rank_J(R_J)
        self.R_pair = self._auto_rank_pair(R_pair)

        # exchange pair count
        if exch_top_k is None:
            self.exch_top_k = max(1, min(self._n_spatial - 1, int(self.exch_ratio * self._n_spatial)))
        else:
            self.exch_top_k = max(0, min(int(exch_top_k), max(0, self._n_spatial * (self._n_spatial - 1) // 2)))

        # Precompute deterministic kernels and low-rank factors/templates
        self._build_kernels_and_templates()

        # Parameter count: globals (c_XY_gc, c_ZZ_gc) + per-layer blocks
        per_layer = self.R_ov + self.R_oo + self.R_vv + self.R_pair + 1 + self.R_J + 1
        self.n_params = 2 + self.n_layers * per_layer

    # ------------------------ template utilities ------------------------
    def _auto_rank_ov(self, R_ov: int | None) -> int:
        if self._n_occ_spatial == 0 or self._n_virt_spatial == 0:
            return 0
        if R_ov is not None:
            return max(0, min(int(R_ov), min(self._n_occ_spatial, self._n_virt_spatial)))
        return max(1, min(4, min(self._n_occ_spatial, self._n_virt_spatial)))

    def _auto_rank_J(self, R_J: int | None) -> int:
        if self._n_spatial <= 1:
            return 0
        if R_J is not None:
            return max(0, min(int(R_J), self._n_spatial))
        return max(1, min(4, self._n_spatial))

    def _auto_rank_pair(self, R_pair: int | None) -> int:
        if self._n_occ_spatial == 0 or self._n_virt_spatial == 0:
            return 0
        if R_pair is not None:
            return max(0, min(int(R_pair), min(self._n_occ_spatial, self._n_virt_spatial)))
        return max(1, min(2, min(self._n_occ_spatial, self._n_virt_spatial)))

    def _build_kernels_and_templates(self) -> None:
        nocc = self._n_occ_spatial
        nvirt = self._n_virt_spatial
        nsp = self._n_spatial

        # OV kernel (nocc x nvirt): distance-based smooth kernel on rescaled coordinates
        if nocc > 0 and nvirt > 0 and self.R_ov > 0:
            x = _np.linspace(0.0, 1.0, num=max(2, nocc))
            y = _np.linspace(0.0, 1.0, num=max(2, nvirt))
            K_ov = _np.exp(-_np.abs(x[:, None] - y[None, :]) / max(1e-6, self.kernel_scale_ov))
            U, s, Vh = _np.linalg.svd(K_ov, full_matrices=False)
            r = min(self.R_ov, len(s))
            self._U_ov = (U[:, :r] * _np.sqrt(s[:r][None, :]))
            self._V_ov = (Vh[:r, :].T * _np.sqrt(s[:r][None, :]))
            # full-rank reconstructed template and spectral normalization
            M_ov = self._U_ov @ self._V_ov.T
            smax = s[0] if s.size > 0 else 1.0
            self._Theta_hat = (M_ov / max(1e-12, smax))
            maxabs = _np.max(_np.abs(self._Theta_hat)) if self._Theta_hat.size > 0 else 0.0
            thr = self.tau_prune * maxabs
            self._mask_ov = _np.abs(self._Theta_hat) >= thr
        else:
            self._U_ov = _np.zeros((max(1, nocc), 0))
            self._V_ov = _np.zeros((max(1, nvirt), 0))
            self._Theta_hat = _np.zeros((max(1, nocc), max(1, nvirt)))
            self._mask_ov = _np.zeros_like(self._Theta_hat, dtype=bool)

        # Spatial kernel (nsp x nsp) for ZZ/exchange (Toeplitz-like decaying with distance)
        if nsp > 1 and self.R_J > 0:
            idx = _np.arange(nsp)
            D = _np.abs(idx[:, None] - idx[None, :])
            K_sp = _np.exp(-D / max(1e-6, self.kernel_scale_spatial))
            Uj, sj, Vhj = _np.linalg.svd(K_sp, full_matrices=False)
            rj = min(self.R_J, len(sj))
            self._L = (Uj[:, :rj] * _np.sqrt(sj[:rj][None, :]))
            G = self._L @ self._L.T  # PSD
            smaxJ = sj[0] if sj.size > 0 else 1.0
            self._Gamma_hat = (G / max(1e-12, smaxJ))
            # Prune off-diagonal ZZ template entries
            maxabsG = _np.max(_np.abs(_np.triu(self._Gamma_hat, k=1))) if nsp > 1 else 0.0
            thrG = self.tau_prune * maxabsG
            mask = _np.abs(_np.triu(self._Gamma_hat, k=1)) >= thrG
            self._pairs_ZZ = [(p, q) for p in range(nsp) for q in range(p + 1, nsp) if mask[p, q]]
        else:
            self._L = _np.zeros((max(1, nsp), 0))
            self._Gamma_hat = _np.zeros((max(1, nsp), max(1, nsp)))
            self._pairs_ZZ = []

        # Pair-hopping sinusoidal basis on spatial orbitals
        if self.R_pair > 0 and nsp > 1 and self._n_occ_spatial > 0 and self._n_virt_spatial > 0:
            p = _np.arange(nsp) + 1  # 1..nsp for sine basis
            norm = _np.sqrt(2.0 / (nsp + 1))
            S = _np.stack([norm * _np.sin(_np.pi * (k + 1) * p / (nsp + 1)) for k in range(self.R_pair)], axis=1)
            self._S_pair = S  # shape (nsp, R_pair)
            # baseline kappa magnitude for pruning (occ-virt block)
            S_occ = S[: self._n_occ_spatial, :]
            S_virt = S[self._n_occ_spatial :, :]
            Kappa_base = _np.abs(S_occ) @ _np.abs(S_virt).T  # (nocc x nvirt)
            maxabsK = _np.max(Kappa_base) if Kappa_base.size > 0 else 0.0
            thrK = self.tau_prune * maxabsK
            self._mask_pair = Kappa_base >= thrK
        else:
            self._S_pair = _np.zeros((max(1, nsp), 0))
            self._mask_pair = _np.zeros((max(1, self._n_occ_spatial), max(1, self._n_virt_spatial)), dtype=bool)

        # Exchange pairs: rank by spatial kernel magnitude, choose top-k off-diagonal pairs
        if nsp > 1:
            idx = _np.arange(nsp)
            D = _np.abs(idx[:, None] - idx[None, :])
            K_ex = _np.exp(-D / max(1e-6, self.kernel_scale_spatial))
            pairs = [(p, q, K_ex[p, q]) for p in range(nsp) for q in range(p + 1, nsp)]
            pairs.sort(key=lambda x: float(x[2]), reverse=True)
            top = pairs[: max(0, self.exch_top_k)] if self.exch_top_k > 0 else []
            self._pairs_exch = [(p, q) for (p, q, _) in top]
        else:
            self._pairs_exch = []

    # ------------------------ circuit ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-GC-SeedEx-ovv (refined) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,).
                Layout:
                    [ c_XY_gc, c_ZZ_gc,
                      layer_1: a(R_ov), d_oo(R_oo), e_vv(R_vv), c_pair(R_pair), chi(1), b(R_J), eps(1),
                      ... repeated for n_layers ... ]
        """
        qnp = qml.numpy

        # Hartree-Fock state preparation: fill first N_elec spin orbitals
        hf = qnp.zeros(self.n_qubits, dtype=int)
        occ_spin = int(min(self._n_elec, self.n_qubits))
        if occ_spin > 0:
            hf = hf.at[:occ_spin].set(1) if hasattr(hf, "at") else qnp.hstack([qnp.ones(occ_spin, dtype=int), qnp.zeros(self.n_qubits - occ_spin, dtype=int)])
        qml.BasisState(state=hf, wires=list(range(self.n_qubits)))

        # short-hands
        nocc = self._n_occ_spatial
        nvirt = self._n_virt_spatial
        nsp = self._n_spatial

        # Global seed scalars for commutator reuse
        t = 0
        c_XY_gc = params[t]; t += 1
        c_ZZ_gc = params[t]; t += 1

        for _layer in range(self.n_layers):
            # Unpack this layer's parameters
            a = params[t : t + self.R_ov]; t += self.R_ov
            d_oo = params[t : t + self.R_oo]; t += self.R_oo
            e_vv = params[t : t + self.R_vv]; t += self.R_vv
            c_pair = params[t : t + self.R_pair]; t += self.R_pair
            chi = params[t]; t += 1
            b = params[t : t + self.R_J]; t += self.R_J
            eps = params[t]; t += 1

            # --- OV SingleExcitation layer (alpha/beta tied) ---
            if self.R_ov > 0 and nocc > 0 and nvirt > 0:
                # Theta(i,a) = sum_r a_r U[i,r] V[a,r]
                # Precomputed factors are numpy; cast to qnp arrays for safe autodiff with params
                U = qnp.array(self._U_ov)
                V = qnp.array(self._V_ov)
                # Compute OV angles
                # Theta = U @ (a * qnp.ones((1,)))  # broadcast a over columns via elementwise
                # The above is not correct; compute explicitly: (nocc x R) * diag(a) * (nvirt x R)^T
                # Implement as sum_r a_r U[:,r] V[:,r]^T
                Theta = qnp.zeros((nocc, nvirt))
                for r in range(self.R_ov):
                    Theta = Theta + a[r] * qnp.outer(U[:, r], V[:, r])
                mask_ov = qnp.array(self._mask_ov)
                for i in range(nocc):
                    for ja in range(nvirt):
                        if bool(mask_ov[i, ja]):
                            ia = self._n_occ_spatial + ja
                            # alpha channel
                            qml.SingleExcitation(phi=Theta[i, ja], wires=[self._wa(i), self._wa(ia)])
                            # beta channel
                            qml.SingleExcitation(phi=Theta[i, ja], wires=[self._wb(i), self._wb(ia)])

            # --- OO/VV thin Givens patches ---
            # OO patch: R_oo rounds of nearest-neighbor SingleExcitation with shared angles
            if self.R_oo > 0 and nocc > 1:
                for r in range(self.R_oo):
                    # even/odd staggering
                    start = r % 2
                    for i in range(start, nocc - 1, 2):
                        qml.SingleExcitation(phi=d_oo[r], wires=[self._wa(i), self._wa(i + 1)])
                        qml.SingleExcitation(phi=d_oo[r], wires=[self._wb(i), self._wb(i + 1)])
            # VV patch
            if self.R_vv > 0 and nvirt > 1:
                for r in range(self.R_vv):
                    start = r % 2
                    for j in range(start, nvirt - 1, 2):
                        a0 = self._n_occ_spatial + j
                        a1 = self._n_occ_spatial + j + 1
                        qml.SingleExcitation(phi=e_vv[r], wires=[self._wa(a0), self._wa(a1)])
                        qml.SingleExcitation(phi=e_vv[r], wires=[self._wb(a0), self._wb(a1)])

            # --- Seniority-zero pair-hopping DoubleExcitation ---
            if self.R_pair > 0 and nocc > 0 and nvirt > 0:
                S = qnp.array(self._S_pair)
                # kappa(i,a) = sum_k c_k s_k(i) s_k(a)
                mask_pair = qnp.array(self._mask_pair if not isinstance(self._mask_pair, tuple) else self._mask_pair[0])
                for i in range(nocc):
                    for ja in range(nvirt):
                        if bool(mask_pair[i, ja]):
                            ia = self._n_occ_spatial + ja
                            val = qnp.array(0.0)
                            for k in range(self.R_pair):
                                val = val + c_pair[k] * S[i, k] * S[ia, k]
                            # wires: [iα, iβ, aα, aβ]
                            qml.DoubleExcitation(phi=val, wires=[self._wa(i), self._wb(i), self._wa(ia), self._wb(ia)])

            # --- Cross-spin exchange micro-layer (shared angle chi) ---
            if len(self._pairs_exch) > 0 and not qml.math.allclose(chi, 0.0):
                for (p, q) in self._pairs_exch:
                    # S^+S^- + S^-S^+ surrogate via XY between cross-spin wires
                    qml.IsingXY(phi=chi, wires=[self._wa(p), self._wb(q)])
                    qml.IsingXY(phi=chi, wires=[self._wa(q), self._wb(p)])

            # --- ZZ Ising layer in low-rank shared-parameter form ---
            if self.R_J > 0 and len(self._pairs_ZZ) > 0:
                L = qnp.array(self._L)
                # gamma(p,q) = sum_t b_t L[p,t] L[q,t]
                for (p, q) in self._pairs_ZZ:
                    g = qnp.array(0.0)
                    for tJ in range(self.R_J):
                        g = g + b[tJ] * L[p, tJ] * L[q, tJ]
                    # apply identical ZZ on alpha-alpha and beta-beta
                    qml.IsingZZ(phi=g, wires=[self._wa(p), self._wa(q)])
                    qml.IsingZZ(phi=g, wires=[self._wb(p), self._wb(q)])

            # --- Seeded commutator micro-layer with spectral-norm-normalized templates ---
            if not qml.math.allclose(eps, 0.0):
                sX = eps * c_XY_gc
                sZ = eps * c_ZZ_gc
                # U_XY,ov(+)
                if nocc > 0 and nvirt > 0:
                    Th = qnp.array(self._Theta_hat)
                    mask_ov = qnp.array(self._mask_ov)
                    for i in range(nocc):
                        for ja in range(nvirt):
                            if bool(mask_ov[i, ja]):
                                ia = self._n_occ_spatial + ja
                                ang = sX * Th[i, ja]
                                qml.SingleExcitation(phi=ang, wires=[self._wa(i), self._wa(ia)])
                                qml.SingleExcitation(phi=ang, wires=[self._wb(i), self._wb(ia)])
                # U_ZZ(+)
                if len(self._pairs_ZZ) > 0:
                    Gh = qnp.array(self._Gamma_hat)
                    for (p, q) in self._pairs_ZZ:
                        ang = sZ * Gh[p, q]
                        qml.IsingZZ(phi=ang, wires=[self._wa(p), self._wa(q)])
                        qml.IsingZZ(phi=ang, wires=[self._wb(p), self._wb(q)])
                # U_XY,ov(-)
                if nocc > 0 and nvirt > 0:
                    Th = qnp.array(self._Theta_hat)
                    mask_ov = qnp.array(self._mask_ov)
                    for i in range(nocc):
                        for ja in range(nvirt):
                            if bool(mask_ov[i, ja]):
                                ia = self._n_occ_spatial + ja
                                ang = -sX * Th[i, ja]
                                qml.SingleExcitation(phi=ang, wires=[self._wa(i), self._wa(ia)])
                                qml.SingleExcitation(phi=ang, wires=[self._wb(i), self._wb(ia)])
                # U_ZZ(-)
                if len(self._pairs_ZZ) > 0:
                    Gh = qnp.array(self._Gamma_hat)
                    for (p, q) in self._pairs_ZZ:
                        ang = -sZ * Gh[p, q]
                        qml.IsingZZ(phi=ang, wires=[self._wa(p), self._wa(q)])
                        qml.IsingZZ(phi=ang, wires=[self._wb(p), self._wb(q)])

        # No measurements here; measurement is handled by the VQE driver.
