from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# new imports can be added below this line if needed.
import numpy as np


class FGAGPJAnsatz(BaseVQEAnsatz):
    """Irrep-aware Filtered Gaussian + Low-Rank AGP-Pair + Jastrow (FG-AGP-J).

    This implementation follows the macro-layer structure:
    U^(ℓ) = U_XY_A^(ℓ) · U_pair^(ℓ) · U_ZZ^(ℓ) · U_XY_B^(ℓ), for ℓ=1..L.

    Notes:
    - Uses an HF reference state prepared as a computational basis state.
    - Uses automatic, mapping-agnostic feature construction from index-based proxies
      (distance on orbital indices) to remain device- and Hamiltonian-independent while
      staying faithful to the ansatz design.
    - Per-layer parameters: betaA (R), s (R_g), t (R_g), gamma (B), betaB (M),
      and optional sparse pair params rho, chi for s_top top spatial pairs.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only allowed getters are used)
        L (int, optional): number of macro-layers. Default 2
        R (int, optional): rank for XY_A Gaussian features. If None, chosen automatically in [2,4]. Default None
        R_g (int, optional): rank for AGP geminal factorization. If None, chosen automatically in [2,4]. Default None
        M (int, optional): number of filter-bank XY_B features. If None, set to min(6, ceil(log2(N_spatial))). Default None
        B (int, optional): number of Jastrow distance bins. If None, set to min(5, ceil(sqrt(N_spatial))). Default None
        s_top (int, optional): number of sparse top pairs. If None, set to min(8, N_spatial). Default None
        include_sparse (bool, optional): include sparse seniority-zero micro-layer. Default True
        seed (int, optional): random seed to break degeneracies in proxies. Default 13
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        R: int | None = None,
        R_g: int | None = None,
        M: int | None = None,
        B: int | None = None,
        s_top: int | None = None,
        include_sparse: bool = True,
        seed: int | None = 13,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes from allowed getters only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        # Prefer active spin orbitals when available; otherwise fallback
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

        # Electrons for HF reference
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_elec = 0
        if n_elec <= 0 or n_elec > n_spin_orb:
            try:
                n_elec = int(self.hamiltonian.get_electrons())
            except Exception:
                n_elec = min(n_spin_orb, self.n_qubits // 2 * 2)
        self.n_elec: int = max(0, min(n_elec, self.n_qubits))

        # Hyperparameters with data-driven defaults
        self.L: int = max(1, int(L))
        rng = np.random.default_rng(seed)

        # Proxies for features (index-distance based, symmetric, PSD)
        # Spatial proxy matrices (n_spatial x n_spatial)
        D = np.arange(self.n_spatial)
        idx_dist = np.abs(D[:, None] - D[None, :]).astype(float)
        # Base decaying kernel + small jitter
        K_proxy = 1.0 / (1.0 + idx_dist)
        if self.n_spatial > 1:
            K_proxy += 1e-3 * rng.standard_normal((self.n_spatial, self.n_spatial))
        K_proxy = 0.5 * (K_proxy + K_proxy.T)
        # Ensure PSD by projecting via eigendecomposition with non-negative eigenvalues
        w_xy, V_xy = np.linalg.eigh(K_proxy)
        w_xy = np.clip(w_xy, 0.0, None)
        # Sort by descending eigenvalues
        order_xy = np.argsort(w_xy)[::-1]
        w_xy = w_xy[order_xy]
        V_xy = V_xy[:, order_xy]

        # Geminal proxy M_pair (use same construction)
        M_pair = K_proxy.copy()
        w_g, U_g = np.linalg.eigh(M_pair)
        w_g = np.clip(w_g, 0.0, None)
        order_g = np.argsort(w_g)[::-1]
        w_g = w_g[order_g]
        U_g = U_g[:, order_g]

        # Auto-rank selection helpers
        def auto_rank(eigs: np.ndarray, r_min: int = 2, r_max: int = 4) -> int:
            if eigs.size == 0:
                return r_min
            total = float(np.sum(eigs))
            if total <= 0.0:
                return r_min
            csum = 0.0
            k = 0
            for idx, val in enumerate(eigs):
                csum += float(val)
                if csum / total >= 0.95:
                    k = idx + 1
                    break
            k = max(r_min, min(r_max, k if k > 0 else r_min))
            k = min(k, eigs.size)
            return max(r_min, min(r_max, k))

        # Determine ranks
        if R is None:
            R_eff = auto_rank(w_xy, r_min=2, r_max=4)
        else:
            R_eff = max(1, int(R))
            R_eff = max(2, min(4, R_eff))
            R_eff = min(R_eff, V_xy.shape[1])
        if R_g is None:
            Rg_eff = auto_rank(w_g, r_min=2, r_max=4)
        else:
            Rg_eff = max(1, int(R_g))
            Rg_eff = max(2, min(4, Rg_eff))
            Rg_eff = min(Rg_eff, U_g.shape[1])

        # Determine B and M
        if M is None:
            if self.n_spatial <= 1:
                M_eff = 1
            else:
                M_eff = int(np.minimum(6, int(np.ceil(np.log2(self.n_spatial)))))
                M_eff = max(1, M_eff)
        else:
            M_eff = max(1, int(M))
        if B is None:
            B_eff = int(np.minimum(5, int(np.ceil(np.sqrt(self.n_spatial)))))
            B_eff = max(1, B_eff)
        else:
            B_eff = max(1, int(B))

        if s_top is None:
            s_top_eff = int(np.minimum(8, self.n_spatial))
        else:
            s_top_eff = max(0, int(s_top))

        self.R: int = R_eff
        self.R_g: int = Rg_eff
        self.M: int = M_eff
        self.B: int = B_eff
        self.s_top: int = s_top_eff
        self.include_sparse: bool = bool(include_sparse and (self.s_top > 0))

        # Precompute feature bases
        # XY_A features W_k(u,v) = v_k(u) v_k(v), k=1..R
        self.xyA_modes: np.ndarray = V_xy[:, : self.R].copy()  # shape (n_spatial, R)
        # Normalize columns
        for k in range(self.R):
            norm = np.linalg.norm(self.xyA_modes[:, k])
            if norm > 0:
                self.xyA_modes[:, k] /= norm
        # AGP geminal modes u_k(p), k=1..R_g
        self.geminal_modes: np.ndarray = U_g[:, : self.R_g].copy()  # shape (n_spatial, R_g)
        for k in range(self.R_g):
            norm = np.linalg.norm(self.geminal_modes[:, k])
            if norm > 0:
                self.geminal_modes[:, k] /= norm

        # XY_B and ZZ feature banks using triangular functions over normalized index distance
        # centers in [0,1]
        def triangular_basis(x: float, c: float, w: float) -> float:
            t = 1.0 - abs(x - c) / max(1e-12, w)
            return float(max(0.0, t))

        if self.n_spatial > 1:
            dmax_sp = float(self.n_spatial - 1)
        else:
            dmax_sp = 1.0
        if self.n_qubits > 1:
            dmax_so = float((self.n_qubits // 2) - 1) if (self.n_qubits // 2) > 1 else 1.0
        else:
            dmax_so = 1.0

        # XY_B basis: M features over spatial pairs
        centers_M = np.linspace(0.0, 1.0, num=self.M)
        width_M = 1.0 / max(1, self.M - 1) if self.M > 1 else 1.0
        self.xyB_features: np.ndarray = np.zeros((self.M, self.n_spatial, self.n_spatial), dtype=float)
        for m in range(self.M):
            for p in range(self.n_spatial):
                for q in range(self.n_spatial):
                    if p == q:
                        self.xyB_features[m, p, q] = 0.0
                        continue
                    dn = abs(p - q) / dmax_sp
                    self.xyB_features[m, p, q] = triangular_basis(dn, centers_M[m], width_M)

        # ZZ Jastrow features: B features over spin-orbital pairs (i<j), symmetry shared
        centers_B = np.linspace(0.0, 1.0, num=self.B)
        width_B = 1.0 / max(1, self.B - 1) if self.B > 1 else 1.0
        self.zz_features: np.ndarray = np.zeros((self.B, self.n_qubits, self.n_qubits), dtype=float)
        for b in range(self.B):
            for i in range(self.n_qubits):
                for j in range(self.n_qubits):
                    if i == j:
                        self.zz_features[b, i, j] = 0.0
                        continue
                    # map spin-orbital index to spatial index (interleaved ordering assumed)
                    pi = i // 2
                    pj = j // 2
                    dn = abs(pi - pj) / max(1.0, float(self.n_spatial - 1))
                    self.zz_features[b, i, j] = triangular_basis(dn, centers_B[b], width_B)

        # Sparse top spatial pairs from M_pair (largest entries off-diagonal)
        pairs_all: List[Tuple[int, int]] = []
        scores: List[float] = []
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                pairs_all.append((p, q))
                scores.append(float(M_pair[p, q]))
        order_top = np.argsort(np.array(scores))[::-1]
        self.sparse_pairs: List[Tuple[int, int]] = [pairs_all[idx] for idx in order_top[: self.s_top]]

        # HF reference basis state (fill first n_elec spin orbitals)
        self.hf_state: np.ndarray = np.zeros(self.n_qubits, dtype=int)
        self.hf_state[: self.n_elec] = 1

        # FSN-like round-robin schedules (O(N) steps, all-to-all coverage)
        self.xy_steps_spatial: List[List[Tuple[int, int]]] = self._round_robin_spatial(self.n_spatial)
        self.pair_steps_spatial: List[List[Tuple[int, int]]] = self.xy_steps_spatial
        self.zz_steps_spin: List[List[Tuple[int, int]]] = self._round_robin_spin(self.n_qubits)

        # Count parameters per layer and in total
        per_layer = self.R + (2 * self.R_g) + self.B + self.M
        if self.include_sparse:
            per_layer += 2 * self.s_top
        self.n_params: int = int(self.L * per_layer)

    def _round_robin_spatial(self, n: int) -> List[List[Tuple[int, int]]]:
        # All unordered pairs (p,q), p != q, exactly once across (n-1) steps
        steps: List[List[Tuple[int, int]]] = []
        if n < 2:
            return steps
        for s in range(n - 1):
            seen = set()
            step: List[Tuple[int, int]] = []
            for p in range(n):
                q = (p + s + 1) % n
                a, b = (p, q) if p < q else (q, p)
                if a == b:
                    continue
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                step.append((a, b))
            steps.append(step)
        return steps

    def _round_robin_spin(self, n: int) -> List[List[Tuple[int, int]]]:
        # All unordered spin-orbital pairs across (n-1) steps
        steps: List[List[Tuple[int, int]]] = []
        if n < 2:
            return steps
        for s in range(n - 1):
            seen = set()
            step: List[Tuple[int, int]] = []
            for i in range(n):
                j = (i + s + 1) % n
                a, b = (i, j) if i < j else (j, i)
                if a == b:
                    continue
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                step.append((a, b))
            steps.append(step)
        return steps

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the FG-AGP-J ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Grouping per layer ℓ:
                  [betaA_R, s_Rg, t_Rg, gamma_B, betaB_M, optional rho_{s_top}, chi_{s_top}]
        """
        # 1) Prepare HF reference
        qml.BasisState(state=self.hf_state, wires=list(range(self.n_qubits)))

        # Helper lambdas for wire mapping
        def w_alpha(p: int) -> int:
            return 2 * p

        def w_beta(p: int) -> int:
            return 2 * p + 1

        # Parameter unpacking per layer
        idx = 0
        for _layer in range(self.L):
            # beta_A (R)
            betaA = params[idx : idx + self.R]
            idx += self.R
            # s (R_g) and t (R_g)
            sval = params[idx : idx + self.R_g]
            idx += self.R_g
            tval = params[idx : idx + self.R_g]
            idx += self.R_g
            # gamma (B)
            gamma = params[idx : idx + self.B]
            idx += self.B
            # beta_B (M)
            betaB = params[idx : idx + self.M]
            idx += self.M
            # optional sparse params
            if self.include_sparse:
                rho = params[idx : idx + self.s_top]
                idx += self.s_top
                chi = params[idx : idx + self.s_top]
                idx += self.s_top
            else:
                rho = None
                chi = None

            # 2) Irrep-aware FSN Gaussian XY_A pass (same-spin)
            # theta_A(p,q) = sum_k betaA[k] * v_k(p) * v_k(q)
            for step_pairs in self.xy_steps_spatial:
                for (p, q) in step_pairs:
                    # Compute theta_A
                    theta = 0.0
                    for k in range(self.R):
                        theta += betaA[k] * self.xyA_modes[p, k] * self.xyA_modes[q, k]
                    # Optional clipping for stability
                    theta = qml.numpy.clip(theta, -qml.numpy.pi, qml.numpy.pi)
                    # Apply to alpha and beta channels
                    wa, wb = w_alpha(p), w_alpha(q)
                    qml.IsingXX(phi=-theta, wires=[wa, wb])
                    qml.IsingYY(phi=-theta, wires=[wa, wb])
                    wa, wb = w_beta(p), w_beta(q)
                    qml.IsingXX(phi=-theta, wires=[wa, wb])
                    qml.IsingYY(phi=-theta, wires=[wa, wb])

            # 3) AGP-inspired singlet-pair layer U_pair
            # kappa(p,q) = sum_k s_k u_k(p) u_k(q)
            # lambda(p,q) = sum_k t_k u_k(p) u_k(q)
            for step_pairs in self.pair_steps_spatial:
                for (p, q) in step_pairs:
                    kappa = 0.0
                    lambd = 0.0
                    for k in range(self.R_g):
                        up = self.geminal_modes[p, k]
                        uq = self.geminal_modes[q, k]
                        kappa += sval[k] * up * uq
                        lambd += tval[k] * up * uq
                    # Clip angles
                    kappa = qml.numpy.clip(kappa, -qml.numpy.pi, qml.numpy.pi)
                    lambd = qml.numpy.clip(lambd, -qml.numpy.pi, qml.numpy.pi)

                    # Same-spin Gaussian mixing
                    wa, wb = w_alpha(p), w_alpha(q)
                    qml.IsingXX(phi=-kappa, wires=[wa, wb])
                    qml.IsingYY(phi=-kappa, wires=[wa, wb])
                    wa, wb = w_beta(p), w_beta(q)
                    qml.IsingXX(phi=-kappa, wires=[wa, wb])
                    qml.IsingYY(phi=-kappa, wires=[wa, wb])

                    # Spin-correlating ZZ block
                    pa, pb = w_alpha(p), w_beta(p)
                    qa, qb = w_alpha(q), w_beta(q)
                    # +ZpαZpβ, +ZqαZqβ, -ZpαZqβ, -ZpβZqα
                    qml.IsingZZ(phi=-(lambd) / 2.0, wires=[pa, pb])
                    qml.IsingZZ(phi=-(lambd) / 2.0, wires=[qa, qb])
                    qml.IsingZZ(phi=(lambd) / 2.0, wires=[pa, qb])
                    qml.IsingZZ(phi=(lambd) / 2.0, wires=[pb, qa])

            # Optional sparse seniority-zero micro-layer
            if self.include_sparse and self.s_top > 0:
                for r_idx, (p, q) in enumerate(self.sparse_pairs):
                    if r_idx >= self.s_top:
                        break
                    theta_r = rho[r_idx]
                    lambda_r = chi[r_idx]
                    theta_r = qml.numpy.clip(theta_r, -qml.numpy.pi, qml.numpy.pi)
                    lambda_r = qml.numpy.clip(lambda_r, -qml.numpy.pi, qml.numpy.pi)
                    # Same-spin XY
                    wa, wb = w_alpha(p), w_alpha(q)
                    qml.IsingXX(phi=-theta_r, wires=[wa, wb])
                    qml.IsingYY(phi=-theta_r, wires=[wa, wb])
                    wa, wb = w_beta(p), w_beta(q)
                    qml.IsingXX(phi=-theta_r, wires=[wa, wb])
                    qml.IsingYY(phi=-theta_r, wires=[wa, wb])
                    # ZZ spin-correlating
                    pa, pb = w_alpha(p), w_beta(p)
                    qa, qb = w_alpha(q), w_beta(q)
                    qml.IsingZZ(phi=-(lambda_r) / 2.0, wires=[pa, pb])
                    qml.IsingZZ(phi=-(lambda_r) / 2.0, wires=[qa, qb])
                    qml.IsingZZ(phi=(lambda_r) / 2.0, wires=[pa, qb])
                    qml.IsingZZ(phi=(lambda_r) / 2.0, wires=[pb, qa])

            # 4) Irrep-aware ZZ-Jastrow layer U_ZZ
            for step_pairs in self.zz_steps_spin:
                for (i, j) in step_pairs:
                    # phi(i,j) = sum_b gamma[b] * Phi_b(i,j)
                    phi_ij = 0.0
                    for b in range(self.B):
                        phi_ij += gamma[b] * self.zz_features[b, i, j]
                    phi_ij = qml.numpy.clip(phi_ij, -qml.numpy.pi, qml.numpy.pi)
                    # Target e^{i phi ZZ/4} -> IsingZZ(phi=-phi/2)
                    qml.IsingZZ(phi=-(phi_ij) / 2.0, wires=[i, j])

            # 5) Filter-bank FSN Gaussian XY_B pass
            for step_pairs in self.xy_steps_spatial:
                for (p, q) in step_pairs:
                    thetaB = 0.0
                    for m in range(self.M):
                        thetaB += betaB[m] * self.xyB_features[m, p, q]
                    thetaB = qml.numpy.clip(thetaB, -qml.numpy.pi, qml.numpy.pi)
                    wa, wb = w_alpha(p), w_alpha(q)
                    qml.IsingXX(phi=-thetaB, wires=[wa, wb])
                    qml.IsingYY(phi=-thetaB, wires=[wa, wb])
                    wa, wb = w_beta(p), w_beta(q)
                    qml.IsingXX(phi=-thetaB, wires=[wa, wb])
                    qml.IsingYY(phi=-thetaB, wires=[wa, wb])
        # End of circuit
