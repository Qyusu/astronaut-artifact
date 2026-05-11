from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# new imports can be added below this line if needed.
import numpy as np


class PFRAGDGAnsatz(BaseVQEAnsatz):
    """Pair‑First Rank‑Adaptive Geminal + Dual‑Gaussian with Irrep‑Blocked Jastrow (PF‑RAG‑DG).

    Layer order per macro-layer ℓ:
      U^(ℓ) = U_pair^(ℓ) · U_ZZ^(ℓ) · U_XY_A^(ℓ) · U_XY_B^(ℓ)

    Symmetry: particle number and Sz preserved; α/β spin channels are tied to favor S^2. Irrep
    blocking is emulated as a single symmetry block by default (no irrep info available via API),
    which keeps the ansatz independent of chemistry backends while retaining the block-tying spirit.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian (accessed strictly via allowed getters)
        L: number of macro-layers (default 2)
        R: rank for XY_A Gaussian features; if None, set to 2 (default)
        R_g: rank for geminal factorization; if None, chosen automatically in [2,4] to cover ≥95% energy
        M: number of XY_B filter features; if None, set to min(5, ceil(log2(N_spatial)))
        B: number of Jastrow bins; if None, set to min(4, ceil(sqrt(N_spatial)))
        s_top: number of sparse booster pairs; if None, set to min(6, N_spatial)
        include_sparse: include sparse seniority-zero micro-layer (default True)
        seed: RNG seed for tiny jitters in proxies (default 17)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        R: Optional[int] = None,
        R_g: Optional[int] = None,
        M: Optional[int] = None,
        B: Optional[int] = None,
        s_top: Optional[int] = None,
        include_sparse: bool = True,
        seed: Optional[int] = 17,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes from allowed getters only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        try:
            n_spin_orb = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            n_spin_orb = 0
        if n_spin_orb <= 0 or n_spin_orb > self.n_qubits:
            try:
                n_spin_orb = int(self.hamiltonian.get_spin_orbitals())
            except Exception:
                n_spin_orb = self.n_qubits
        n_spin_orb = min(n_spin_orb, self.n_qubits)
        self.n_spatial: int = max(1, n_spin_orb // 2)

        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_elec = 0
        if n_elec <= 0 or n_elec > n_spin_orb:
            try:
                n_elec = int(self.hamiltonian.get_electrons())
            except Exception:
                n_elec = min(n_spin_orb, (self.n_qubits // 2) * 2)
        self.n_elec: int = max(0, min(n_elec, self.n_qubits))

        # Hyperparameters with automatic defaults
        self.L: int = max(1, int(L))
        rng = np.random.default_rng(seed)

        # Proxy constructions (index-distance kernels; normalized & PSD) -------------------------
        # Spatial index distance matrix
        D = np.arange(self.n_spatial)
        idx_dist = np.abs(D[:, None] - D[None, :]).astype(float)
        # Base kernel ~ 1/(1+|p-q|) with tiny jitter to break degeneracy
        K = 1.0 / (1.0 + idx_dist)
        if self.n_spatial > 1:
            K += 1e-3 * rng.standard_normal((self.n_spatial, self.n_spatial))
        K = 0.5 * (K + K.T)

        # Make PSD via eigen cleanup
        evals, evecs = np.linalg.eigh(K)
        evals = np.clip(evals, 0.0, None)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]

        # Geminal proxy M_pair = |J-K| with Fermi-proximity weights (index-based ε proxy)
        # ε proxy centered at Fermi between HOMO and LUMO
        n_occ = max(0, min(self.n_spatial, self.n_elec // 2))
        eps_center = (n_occ - 0.5)  # HOMO-LUMO center in index
        eps_scale = 0.05  # Eh per spatial index (heuristic)
        eps = (np.arange(self.n_spatial) - eps_center) * eps_scale
        delta = 0.1
        tau = 0.02
        w = 1.0 / np.maximum(delta + np.abs(eps), tau)
        W = np.diag(w)
        M_pair = W @ np.abs(K) @ W  # emphasize near-Fermi pairs
        g_evals, g_evecs = np.linalg.eigh(0.5 * (M_pair + M_pair.T))
        g_evals = np.clip(g_evals, 0.0, None)
        g_order = np.argsort(g_evals)[::-1]
        g_evals = g_evals[g_order]
        g_evecs = g_evecs[:, g_order]

        # Auto-rank selector (≥95% trace energy), clipped to [2,4]
        def auto_rank(eigs: np.ndarray, rmin: int = 2, rmax: int = 4) -> int:
            if eigs.size == 0:
                return rmin
            total = float(np.sum(eigs))
            if total <= 0.0:
                return rmin
            s = 0.0
            k = 0
            for i, v in enumerate(eigs):
                s += float(v)
                if s / total >= 0.95:
                    k = i + 1
                    break
            k = max(rmin, min(rmax, k if k > 0 else rmin))
            k = min(k, eigs.size)
            return max(rmin, min(rmax, k))

        # Determine R, R_g, M, B, s_top -------------------------------------------
        self.R: int = 2 if R is None else max(1, int(R))
        if R_g is None:
            Rg_eff = auto_rank(g_evals, 2, 4)
        else:
            Rg_eff = max(1, int(R_g))
            Rg_eff = max(2, min(4, Rg_eff))
        self.R_g: int = min(Rg_eff, self.n_spatial)

        if M is None:
            if self.n_spatial <= 1:
                M_eff = 1
            else:
                M_eff = int(min(5, int(np.ceil(np.log2(self.n_spatial)))))
                M_eff = max(1, M_eff)
        else:
            M_eff = max(1, int(M))
        self.M: int = M_eff

        if B is None:
            B_eff = int(min(4, int(np.ceil(np.sqrt(self.n_spatial)))))
            B_eff = max(1, B_eff)
        else:
            B_eff = max(1, int(B))
        self.B: int = B_eff

        if s_top is None:
            s_eff = int(min(6, self.n_spatial))
        else:
            s_eff = max(0, int(s_top))
        self.s_top: int = s_eff
        self.include_sparse: bool = bool(include_sparse and (self.s_top > 0))

        # Feature bases ------------------------------------------------------------------------
        # XY_A modes from K (top-R eigenvectors)
        self.xyA_modes: np.ndarray = evecs[:, : self.R].copy()
        for k in range(self.R):
            nrm = np.linalg.norm(self.xyA_modes[:, k])
            if nrm > 0:
                self.xyA_modes[:, k] /= nrm

        # Shared geminal modes u_k from M_pair (top R_g eigenvectors)
        self.geminal_modes: np.ndarray = g_evecs[:, : self.R_g].copy()
        for k in range(self.R_g):
            nrm = np.linalg.norm(self.geminal_modes[:, k])
            if nrm > 0:
                self.geminal_modes[:, k] /= nrm

        # XY_B and ZZ feature banks using triangular basis over normalized distances & gaps
        def triangular(x: float, c: float, wdt: float) -> float:
            t = 1.0 - abs(x - c) / max(1e-12, wdt)
            return float(max(0.0, t))

        # Normalizers
        dmax_sp = float(max(1, self.n_spatial - 1))

        # Energy gap proxy between spatial orbitals (using eps above)
        # normalized to [0,1] by dividing by max gap
        if self.n_spatial > 1:
            gap_max = float(np.max(np.abs(eps[:, None] - eps[None, :])))
            gap_max = max(gap_max, 1e-12)
        else:
            gap_max = 1.0

        # XY_B features Ψ_m over spatial pairs (p,q)
        centers_M = np.linspace(0.0, 1.0, num=self.M)
        width_M = 1.0 / max(1, self.M - 1) if self.M > 1 else 1.0
        self.xyB_features: np.ndarray = np.zeros((self.M, self.n_spatial, self.n_spatial), dtype=float)
        for m in range(self.M):
            for p in range(self.n_spatial):
                for q in range(self.n_spatial):
                    if p == q:
                        continue
                    dn = abs(p - q) / dmax_sp
                    gn = abs(eps[p] - eps[q]) / gap_max
                    # blend distance and gap via simple average
                    x = 0.5 * (dn + gn)
                    self.xyB_features[m, p, q] = triangular(x, centers_M[m], width_M)

        # ZZ Jastrow features Φ_b over spin-orbital pairs (i,j)
        centers_B = np.linspace(0.0, 1.0, num=self.B)
        width_B = 1.0 / max(1, self.B - 1) if self.B > 1 else 1.0
        self.zz_features: np.ndarray = np.zeros((self.B, self.n_qubits, self.n_qubits), dtype=float)
        for b in range(self.B):
            for i in range(self.n_qubits):
                for j in range(self.n_qubits):
                    if i == j:
                        continue
                    pi, pj = i // 2, j // 2
                    dn = abs(pi - pj) / dmax_sp
                    gn = abs(eps[pi] - eps[pj]) / gap_max
                    x = 0.5 * (dn + gn)
                    self.zz_features[b, i, j] = triangular(x, centers_B[b], width_B)

        # Sparse booster: top s_top spatial pairs by M_pair magnitude
        all_pairs: List[Tuple[int, int]] = []
        scores: List[float] = []
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                all_pairs.append((p, q))
                scores.append(float(M_pair[p, q]))
        order_top = np.argsort(np.array(scores))[::-1]
        self.sparse_pairs: List[Tuple[int, int]] = [all_pairs[idx] for idx in order_top[: self.s_top]]

        # HF reference |HF> : fill first n_elec spin orbitals
        self.hf_state: np.ndarray = np.zeros(self.n_qubits, dtype=int)
        self.hf_state[: self.n_elec] = 1

        # FSN schedules (round-robin) -----------------------------------------------------------
        self.xy_steps_spatial: List[List[Tuple[int, int]]] = self._round_robin_spatial(self.n_spatial)
        self.pair_steps_spatial: List[List[Tuple[int, int]]] = self.xy_steps_spatial
        self.zz_steps_spin: List[List[Tuple[int, int]]] = self._round_robin_spin(self.n_qubits)

        # Parameter count per layer
        # geminal: 2*R_g, sparse: 2*s_top (optional), jastrow: B (single block), XY_A: R, XY_B: M
        per_layer = (2 * self.R_g) + self.B + self.R + self.M
        if self.include_sparse:
            per_layer += 2 * self.s_top
        self.n_params: int = int(self.L * per_layer)

    def _round_robin_spatial(self, n: int) -> List[List[Tuple[int, int]]]:
        steps: List[List[Tuple[int, int]]] = []
        if n < 2:
            return steps
        # Simple near-neighbor shifting that covers each pair at least once in O(n) steps
        for s in range(n - 1):
            used = set()
            layer: List[Tuple[int, int]] = []
            for p in range(n):
                q = (p + s + 1) % n
                a, b = (p, q) if p < q else (q, p)
                if a == b or (a, b) in used:
                    continue
                used.add((a, b))
                layer.append((a, b))
            steps.append(layer)
        return steps

    def _round_robin_spin(self, n: int) -> List[List[Tuple[int, int]]]:
        steps: List[List[Tuple[int, int]]] = []
        if n < 2:
            return steps
        for s in range(n - 1):
            used = set()
            layer: List[Tuple[int, int]] = []
            for i in range(n):
                j = (i + s + 1) % n
                a, b = (i, j) if i < j else (j, i)
                if a == b or (a, b) in used:
                    continue
                used.add((a, b))
                layer.append((a, b))
            steps.append(layer)
        return steps

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the PF-RAG-DG ansatz circuit.

        Flat parameter order per layer ℓ:
          [ s[0..R_g-1], t[0..R_g-1], optional rho[0..s_top-1], chi[0..s_top-1],
            gamma[0..B-1], betaA[0..R-1], betaB[0..M-1] ]
        """
        # HF reference
        qml.BasisState(state=self.hf_state, wires=list(range(self.n_qubits)))

        # Wire helpers (interleaved spin ordering assumed: pα=2p, pβ=2p+1)
        def w_alpha(p: int) -> int:
            return 2 * p

        def w_beta(p: int) -> int:
            return 2 * p + 1

        idx = 0
        for _layer in range(self.L):
            # Geminal parameters
            s_vec = params[idx : idx + self.R_g]
            idx += self.R_g
            t_vec = params[idx : idx + self.R_g]
            idx += self.R_g
            # Sparse
            if self.include_sparse:
                rho = params[idx : idx + self.s_top]
                idx += self.s_top
                chi = params[idx : idx + self.s_top]
                idx += self.s_top
            else:
                rho = None
                chi = None
            # Jastrow
            gamma = params[idx : idx + self.B]
            idx += self.B
            # XY_A and XY_B
            betaA = params[idx : idx + self.R]
            idx += self.R
            betaB = params[idx : idx + self.M]
            idx += self.M

            # 1) Pair-first AGP-inspired layer
            for step_pairs in self.pair_steps_spatial:
                for (p, q) in step_pairs:
                    # Effective kappa/lambda via shared modes
                    kappa = 0.0
                    lambd = 0.0
                    for k in range(self.R_g):
                        up = self.geminal_modes[p, k]
                        uq = self.geminal_modes[q, k]
                        kappa += s_vec[k] * up * uq
                        lambd += t_vec[k] * up * uq
                    # Clip
                    kappa = qml.numpy.clip(kappa, -qml.numpy.pi, qml.numpy.pi)
                    lambd = qml.numpy.clip(lambd, -qml.numpy.pi, qml.numpy.pi)

                    # Same-spin Gaussian mixing: exp[i kappa (XX+YY)/2]
                    # qml.IsingXY implements exp(i * phi/4 * (XX+YY)), so set phi = 2*kappa
                    qml.IsingXY(phi=2.0 * kappa, wires=[w_alpha(p), w_alpha(q)])
                    qml.IsingXY(phi=2.0 * kappa, wires=[w_beta(p), w_beta(q)])

                    # Spin-correlating ZZ block
                    pa, pb = w_alpha(p), w_beta(p)
                    qa, qb = w_alpha(q), w_beta(q)
                    # +ZpαZpβ and +ZqαZqβ => phi = -lambda/2
                    qml.IsingZZ(phi=-(lambd) / 2.0, wires=[pa, pb])
                    qml.IsingZZ(phi=-(lambd) / 2.0, wires=[qa, qb])
                    # -ZpαZqβ and -ZpβZqα => phi = +lambda/2
                    qml.IsingZZ(phi=(lambd) / 2.0, wires=[pa, qb])
                    qml.IsingZZ(phi=(lambd) / 2.0, wires=[pb, qa])

            # Optional sparse seniority-zero booster
            if self.include_sparse and self.s_top > 0:
                for r_idx, (p, q) in enumerate(self.sparse_pairs):
                    if r_idx >= self.s_top:
                        break
                    th = qml.numpy.clip(rho[r_idx], -qml.numpy.pi, qml.numpy.pi)
                    la = qml.numpy.clip(chi[r_idx], -qml.numpy.pi, qml.numpy.pi)
                    qml.IsingXY(phi=2.0 * th, wires=[w_alpha(p), w_alpha(q)])
                    qml.IsingXY(phi=2.0 * th, wires=[w_beta(p), w_beta(q)])
                    pa, pb = w_alpha(p), w_beta(p)
                    qa, qb = w_alpha(q), w_beta(q)
                    qml.IsingZZ(phi=-(la) / 2.0, wires=[pa, pb])
                    qml.IsingZZ(phi=-(la) / 2.0, wires=[qa, qb])
                    qml.IsingZZ(phi=(la) / 2.0, wires=[pa, qb])
                    qml.IsingZZ(phi=(la) / 2.0, wires=[pb, qa])

            # 2) Irrep-blocked (single block here) ZZ-Jastrow layer
            for step_pairs in self.zz_steps_spin:
                for (i, j) in step_pairs:
                    # phi(i,j) = sum_b gamma[b] * Phi_b(i,j)
                    phi_ij = 0.0
                    for b in range(self.B):
                        phi_ij += gamma[b] * self.zz_features[b, i, j]
                    phi_ij = qml.numpy.clip(phi_ij, -qml.numpy.pi, qml.numpy.pi)
                    # Target exp(i * phi ZZ /4) -> IsingZZ(phi = -phi/2)
                    qml.IsingZZ(phi=-(phi_ij) / 2.0, wires=[i, j])

            # 3) Compact Gaussian XY_A pass (same-spin)
            for step_pairs in self.xy_steps_spatial:
                for (p, q) in step_pairs:
                    thetaA = 0.0
                    for k in range(self.R):
                        thetaA += betaA[k] * self.xyA_modes[p, k] * self.xyA_modes[q, k]
                    thetaA = qml.numpy.clip(thetaA, -qml.numpy.pi, qml.numpy.pi)
                    qml.IsingXY(phi=2.0 * thetaA, wires=[w_alpha(p), w_alpha(q)])
                    qml.IsingXY(phi=2.0 * thetaA, wires=[w_beta(p), w_beta(q)])

            # 4) Feature-binned Gaussian XY_B pass (same-spin)
            for step_pairs in self.xy_steps_spatial:
                for (p, q) in step_pairs:
                    thetaB = 0.0
                    for m in range(self.M):
                        thetaB += betaB[m] * self.xyB_features[m, p, q]
                    thetaB = qml.numpy.clip(thetaB, -qml.numpy.pi, qml.numpy.pi)
                    qml.IsingXY(phi=2.0 * thetaB, wires=[w_alpha(p), w_alpha(q)])
                    qml.IsingXY(phi=2.0 * thetaB, wires=[w_beta(p), w_beta(q)])
        # End circuit
