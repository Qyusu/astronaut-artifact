from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math


class PFDAHResComm(BaseVQEAnsatz):
    """Pair‑First + Density‑Assisted Hopping + Residualized Features + Commutator Sandwich (PF‑DAH‑ResComm).

    This ansatz constructs macro-layers with the order:
    U_XY_B,res · U_comm · U_XY_A · U_ZZ,res · U_DAH · U_pair, applied right-to-left to |HF>.

    Hyperparameters are auto-computed from Hamiltonian size and simple structural proxies so the
    ansatz is device- and system-size independent.

    Notes:
    - Only Hamiltonian getters listed in the specification are used.
    - HF state is prepared from electron count (spin-restricted filling by index order).
    - Auto features/modes are computed from index-distance kernels; irreps and Fock energies are
      not available from the provided API, so symmetry filtering is omitted but spin-tied parameters
      are enforced.

    Args:
        device (BaseDevice): QXMT device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        L (int, optional): number of macro-layers. Defaults to 2.
        R (Optional[int], optional): rank for XY_A modes (auto if None). Defaults to None.
        R_g (Optional[int], optional): geminal rank for pair layer (auto if None). Defaults to None.
        B_res (Optional[int], optional): number of residual ZZ features (auto if None). Defaults to None.
        M_res (Optional[int], optional): number of residual XY_B features (auto if None). Defaults to None.
        s_dah (Optional[int], optional): total selected pairs for DAH (auto if None). Defaults to None.
        G_dah (Optional[int], optional): number of DAH groups (auto if None). Defaults to None.
        trotter_steps (int, optional): Trotter steps for exp of composite ops in DAH sandwich approximation.
            Defaults to 1.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        R: Optional[int] = None,
        R_g: Optional[int] = None,
        B_res: Optional[int] = None,
        M_res: Optional[int] = None,
        s_dah: Optional[int] = None,
        G_dah: Optional[int] = None,
        trotter_steps: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orbitals // 2)

        # Electron count (prefer active if available/nonzero)
        active_e = self.hamiltonian.get_active_electrons()
        total_e = self.hamiltonian.get_electrons()
        self.n_electrons: int = active_e if (isinstance(active_e, int) and active_e > 0) else total_e
        if self.n_electrons is None or self.n_electrons < 0:
            self.n_electrons = 0
        self.n_electrons = int(min(self.n_electrons, self.n_spin_orbitals))

        # Defaults for hyperparameters derived from size
        # R, R_g within [2, 4] when possible
        self.L: int = max(1, int(L))
        self.R: Optional[int] = R
        self.R_g: Optional[int] = R_g
        # Feature counts
        if B_res is None:
            self.B_res: int = max(1, min(5, int(math.ceil(math.sqrt(self.n_spatial)))))
        else:
            self.B_res = max(1, int(B_res))
        if M_res is None:
            self.M_res: int = max(1, min(6, int(math.ceil(math.log2(self.n_spatial + 1)))))
        else:
            self.M_res = max(1, int(M_res))
        # DAH selections
        if s_dah is None:
            self.s_dah: int = max(0, min(6, self.n_spatial))
        else:
            self.s_dah = max(0, int(s_dah))
        if G_dah is None:
            self.G_dah: int = max(0, min(3, int(math.ceil(math.log2(self.n_spatial + 1)))))
        else:
            self.G_dah = max(0, int(G_dah))
        self.trotter_steps: int = max(1, int(trotter_steps))

        # Precompute indexing and helper structures
        self.alpha = 0
        self.beta = 1
        self._pairs: List[Tuple[int, int]] = [(p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)]
        self._pair_index: Dict[Tuple[int, int], int] = {pq: i for i, pq in enumerate(self._pairs)}

        # Build kernels and modes
        self._build_kernels_and_modes()
        self._build_dah_selection_and_groups()
        self._build_residual_features()
        self._build_commutator_matching()

        # Parameter layout per layer
        # s_k (R_g), t_k (R_g), DAH (G_dah), ZZ-res (B_res), XY_A (R), Comm (2), XY_B-res (M_res)
        R_eff = self.R if self.R is not None else self._R_auto
        Rg_eff = self.R_g if self.R_g is not None else self._Rg_auto
        self._R = R_eff
        self._Rg = Rg_eff
        self.layer_width: int = 2 * Rg_eff + self.G_dah + self.B_res + R_eff + 2 + self.M_res
        self.n_params = self.L * self.layer_width

    def _wire(self, p: int, spin: int) -> int:
        # spin: 0 -> alpha, 1 -> beta
        return 2 * p + spin

    def _build_kernels_and_modes(self) -> None:
        # Distance-based symmetric kernels as proxies
        N = self.n_spatial
        if N <= 1:
            # trivial system
            self._Rg_auto = 1
            self._R_auto = 1
            self._geminal_modes = [[1.0]]
            self._xy_modes = [[1.0]]
            return

        # Pair kernel for geminals: K_pair[p,q] = 1/(1+|p-q|)
        K_pair = [[0.0 for _ in range(N)] for __ in range(N)]
        for p in range(N):
            for q in range(N):
                if p == q:
                    K_pair[p][q] = 1.0
                else:
                    K_pair[p][q] = 1.0 / (1.0 + abs(p - q))
        # Hopping proxy for XY modes: F[p,q] = 1/|p-q| for p!=q, 0 on diag
        F = [[0.0 for _ in range(N)] for __ in range(N)]
        for p in range(N):
            for q in range(N):
                if p != q:
                    F[p][q] = 1.0 / float(abs(p - q))

        # Eigendecompositions (symmetric)
        import numpy as _np

        Kp = _np.array(K_pair, dtype=float)
        w_g, V_g = _np.linalg.eigh(Kp)
        idx_g = _np.argsort(w_g)[::-1]
        w_g = w_g[idx_g]
        V_g = V_g[:, idx_g]
        total_g = max(float(_np.sum(_np.abs(w_g))), 1e-12)
        # auto rank for geminals (2..4) covering >=95%
        Rg_auto = min(4, max(2, min(N, _np.searchsorted(_np.cumsum(_np.abs(w_g)) / total_g, 0.95) + 1)))
        self._Rg_auto = Rg_auto
        self._geminal_modes = V_g[:, :Rg_auto].T.tolist()  # list of modes, shape [Rg, N]

        Fm = _np.array(F, dtype=float)
        w_x, V_x = _np.linalg.eigh(Fm)
        idx_x = _np.argsort(w_x)[::-1]
        w_x = w_x[idx_x]
        V_x = V_x[:, idx_x]
        total_x = max(float(_np.sum(_np.abs(w_x))), 1e-12)
        # auto rank for XY A (2..4) covering >=95%
        R_auto = min(4, max(2, min(N, _np.searchsorted(_np.cumsum(_np.abs(w_x)) / total_x, 0.95) + 1)))
        self._R_auto = R_auto
        self._xy_modes = V_x[:, :R_auto].T.tolist()  # shape [R, N]

    def _build_dah_selection_and_groups(self) -> None:
        # Score pairs using kernel magnitude + near-Fermi weights by index distance to frontier
        N = self.n_spatial
        if N <= 1 or self.s_dah == 0 or len(self._pairs) == 0:
            self._dah_pairs: List[Tuple[int, int]] = []
            self._dah_groups: List[List[Tuple[int, int]]] = []
            return

        # Fermi index proxy
        occ_spatial = max(0, min(N, self.n_electrons // 2))
        fermi_center = max(0, occ_spatial - 1)
        delta = 0.1
        tau = 0.02
        w_p = [1.0 / max(delta + abs(p - fermi_center), tau) for p in range(N)]

        # geminal score proxy using K_pair ~ 1/(1+|p-q|)
        def kpair(p: int, q: int) -> float:
            return 1.0 / (1.0 + abs(p - q))

        scored = []
        for (p, q) in self._pairs:
            score = 0.5 * (abs(kpair(p, q)) + (w_p[p] * w_p[q]))
            scored.append(((p, q), score))
        scored.sort(key=lambda x: x[1], reverse=True)
        chosen = [pq for pq, _ in scored[: self.s_dah]]
        self._dah_pairs = chosen

        # Group by distance bins (G_dah groups)
        if self.G_dah <= 1:
            self._dah_groups = [chosen] if len(chosen) > 0 else []
            return
        # Create bins by distance
        dists = list(set([abs(p - q) for (p, q) in chosen]))
        dists.sort()
        if len(dists) == 0:
            self._dah_groups = [chosen]
            return
        # Assign groups by splitting sorted pairs into G_dah buckets by distance
        buckets: List[List[Tuple[int, int]]] = [[] for _ in range(self.G_dah)]
        for pq in chosen:
            d = abs(pq[0] - pq[1])
            # map distance rank to bucket
            idx = int((self.G_dah - 1) * (dists.index(d) / max(1, len(dists) - 1)))
            buckets[idx].append(pq)
        # Remove empty groups
        self._dah_groups = [grp for grp in buckets if len(grp) > 0]

    def _build_residual_features(self) -> None:
        # Build residualized ZZ features Phi' and XY_B features Psi' against geminal/XY_A spans
        import numpy as _np

        N = self.n_spatial
        P = len(self._pairs)
        if P == 0:
            self._Phi_res = _np.zeros((0, 0))
            self._Psi_res = _np.zeros((0, 0))
            return

        # Helper: build geminal outer-product columns G_k(p,q) = u_k(p) u_k(q)
        Gcols = []
        for uk in self._geminal_modes:
            col = _np.zeros(P)
            for idx, (p, q) in enumerate(self._pairs):
                col[idx] = float(uk[p] * uk[q])
            Gcols.append(col)
        G = _np.stack(Gcols, axis=1) if len(Gcols) > 0 else _np.zeros((P, 0))

        # Base distance-binned Gaussian features for ZZ and XY_B
        def gaussian_features(num: int) -> _np.ndarray:
            num_base = max(num, 1) + 2  # a couple extra for pruning
            max_d = max(1, N - 1)
            centers = _np.linspace(1, max_d, num_base)
            sigma = max(1.0, max_d / (2.5 * num_base))
            M = _np.zeros((P, num_base))
            for j, (p, q) in enumerate(self._pairs):
                d = abs(p - q)
                for b, c in enumerate(centers):
                    M[j, b] = math.exp(-0.5 * ((d - c) / sigma) ** 2)
            # normalize columns
            for b in range(M.shape[1]):
                nrm = _np.linalg.norm(M[:, b])
                if nrm > 1e-12:
                    M[:, b] /= nrm
            return M

        Phi_base = gaussian_features(self.B_res)
        Psi_base = gaussian_features(self.M_res)

        # Projector onto geminal span (for ZZ residualization)
        def proj_orth(M: _np.ndarray, Span: _np.ndarray) -> _np.ndarray:
            if Span.shape[1] == 0:
                return M.copy()
            S = Span
            StS = S.T @ S
            try:
                StS_inv = _np.linalg.pinv(StS)
            except Exception:
                StS_inv = _np.eye(StS.shape[0])
            Pspan = S @ (StS_inv @ S.T)
            R = ( _np.eye(P) - Pspan ) @ M
            # QR to orthonormalize and prune near-null
            Q, Rmat = _np.linalg.qr(R)
            # retain non-negligible columns
            keep = []
            for c in range(Q.shape[1]):
                if _np.linalg.norm(Q[:, c]) > 1e-6:
                    keep.append(c)
            if len(keep) == 0:
                return _np.zeros((P, 0))
            return Q[:, keep]

        Phi_res_full = proj_orth(Phi_base, G)

        # Build span of XY_A modes W_k(p,q) = w_k(p) w_k(q)
        Wcols = []
        for wk in self._xy_modes:
            col = _np.zeros(P)
            for idx, (p, q) in enumerate(self._pairs):
                col[idx] = float(wk[p] * wk[q])
            Wcols.append(col)
        Wspan = _np.stack(Wcols, axis=1) if len(Wcols) > 0 else _np.zeros((P, 0))
        Psi_res_full = proj_orth(Psi_base, Wspan)

        # Trim to requested counts (or as many as available)
        self._Phi_res = Phi_res_full[:, : self.B_res] if Phi_res_full.shape[1] > 0 else _np.zeros((P, 0))
        self._Psi_res = Psi_res_full[:, : self.M_res] if Psi_res_full.shape[1] > 0 else _np.zeros((P, 0))

    def _build_commutator_matching(self) -> None:
        # Perfect matching on spatial orbitals: (0,1), (2,3), ...
        pairs = []
        for p in range(0, self.n_spatial - 1, 2):
            pairs.append((p, p + 1))
        self._comm_pairs: List[Tuple[int, int]] = pairs

    def _prepare_hf(self) -> None:
        # Prepare Hartree-Fock reference |HF> by filling lowest orbitals by index
        ne = self.n_electrons
        for w in range(ne):
            if w < self.n_spin_orbitals:
                qml.X(wires=w)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PF‑DAH‑ResComm ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened parameters with shape (n_params,).
        """
        # Prepare reference state
        self._prepare_hf()

        if self.n_spatial <= 1:
            return

        # Helper lambdas for mapping features
        import numpy as _np

        P = len(self._pairs)
        # matrices
        Phi_res = self._Phi_res  # shape (P, B')
        Psi_res = self._Psi_res  # shape (P, M')
        Gmodes = _np.array(self._geminal_modes)  # (Rg, N)
        Wmodes = _np.array(self._xy_modes)  # (R, N)

        # Effective ranks
        Rg = self._Rg
        R = self._R

        # Index offset
        t = 0
        for _layer in range(self.L):
            # 1) Pair-first low-rank AGP layer
            #   s_k (Rg), t_k (Rg)
            s_k = [params[t + i] for i in range(Rg)]
            t += Rg
            tt_k = [params[t + i] for i in range(Rg)]
            t += Rg

            # precompute kappa_{pq} and lambda_{pq}
            kappa = [0.0 for _ in range(P)]
            lam = [0.0 for _ in range(P)]
            for idx, (p, q) in enumerate(self._pairs):
                # κ_{pq} = Σ_k s_k u_k(p)u_k(q)
                val_k = 0.0
                val_l = 0.0
                for k in range(Rg):
                    up = float(Gmodes[k, p])
                    uq = float(Gmodes[k, q])
                    val_k = val_k + s_k[k] * up * uq
                    val_l = val_l + tt_k[k] * up * uq
                kappa[idx] = val_k
                lam[idx] = val_l

            # Apply pair XY (spin-tied)
            for idx, (p, q) in enumerate(self._pairs):
                phi_xy = kappa[idx]
                for spin in (self.alpha, self.beta):
                    wp = self._wire(p, spin)
                    wq = self._wire(q, spin)
                    qml.IsingXY(phi=phi_xy, wires=(wp, wq))

            # Apply intra-pair ZZ Jastrow with spin-tying and sign structure
            for idx, (p, q) in enumerate(self._pairs):
                lam_pq = lam[idx]
                # exp[i λ/4 (ZpαZpβ + ZqαZqβ - ZpαZqβ - ZpβZqα)]
                # IsingZZ(phi) implements exp(-i phi/2 ZZ); set phi = -2 * coeff
                coeff = lam_pq / 4.0
                # + terms -> phi = -2*(+coeff) = -λ/2
                qml.IsingZZ(phi=-2.0 * coeff, wires=(self._wire(p, self.alpha), self._wire(p, self.beta)))
                qml.IsingZZ(phi=-2.0 * coeff, wires=(self._wire(q, self.alpha), self._wire(q, self.beta)))
                # - terms -> phi = -2*(-coeff) = +λ/2
                qml.IsingZZ(
                    phi=+2.0 * coeff,
                    wires=(self._wire(p, self.alpha), self._wire(q, self.beta)),
                )
                qml.IsingZZ(
                    phi=+2.0 * coeff,
                    wires=(self._wire(p, self.beta), self._wire(q, self.alpha)),
                )

            # 2) DAH micro-layer (sandwich approximation): for each group g share ξ_g
            # params: ξ_g for g in 1..G_dah
            xi_g = [params[t + i] for i in range(self.G_dah)] if self.G_dah > 0 else []
            t += self.G_dah
            for g, group in enumerate(self._dah_groups):
                if g >= len(xi_g):
                    break
                xi = xi_g[g]
                # Pre Z-phase: e^{i (xi/4) (Zpα+Zpβ+Zqα+Zqβ)} via RZ(-xi/2) per wire
                for (p, q) in group:
                    for spin in (self.alpha, self.beta):
                        qml.RZ(phi=-xi / 2.0, wires=self._wire(p, spin))
                        qml.RZ(phi=-xi / 2.0, wires=self._wire(q, spin))
                    # XY part on both spins with IsingXY(phi=2*xi) to realize exp(i xi (XX+YY)/2)
                    for spin in (self.alpha, self.beta):
                        qml.IsingXY(phi=2.0 * xi, wires=(self._wire(p, spin), self._wire(q, spin)))
                    # Post Z-phase inverse
                    for spin in (self.alpha, self.beta):
                        qml.RZ(phi=xi / 2.0, wires=self._wire(p, spin))
                        qml.RZ(phi=xi / 2.0, wires=self._wire(q, spin))

            # 3) Irrep-agnostic ZZ residualized features
            # params: gamma_b for b in 1..B_res
            gamma_b = [params[t + i] for i in range(self.B_res)] if self.B_res > 0 else []
            t += self.B_res
            if self.B_res > 0 and Phi_res.shape[1] > 0:
                # compute phi(p,q) for all pairs: Σ_b γ_b Φ'_b
                for idx, (p, q) in enumerate(self._pairs):
                    phi_pq = 0.0
                    for b in range(min(self.B_res, Phi_res.shape[1])):
                        phi_pq = phi_pq + gamma_b[b] * Phi_res[idx, b]
                    # Apply ZZ on all four spin combinations with same sign
                    coeff = phi_pq / 4.0
                    # phi_gate = -2*coeff = -phi_pq/2
                    phi_gate = -2.0 * coeff
                    qml.IsingZZ(phi=phi_gate, wires=(self._wire(p, self.alpha), self._wire(q, self.alpha)))
                    qml.IsingZZ(phi=phi_gate, wires=(self._wire(p, self.beta), self._wire(q, self.beta)))
                    qml.IsingZZ(phi=phi_gate, wires=(self._wire(p, self.alpha), self._wire(q, self.beta)))
                    qml.IsingZZ(phi=phi_gate, wires=(self._wire(p, self.beta), self._wire(q, self.alpha)))

            # 4) XY_A compact spectral pass
            # params: beta_k^A for k in 1..R
            betaA = [params[t + i] for i in range(R)]
            t += R
            # θ_A(p,q) = Σ_k β_k W_k(p)W_k(q); IsingXY phi = 2 θ_A
            for idx, (p, q) in enumerate(self._pairs):
                theta = 0.0
                for k in range(R):
                    theta = theta + betaA[k] * (Wmodes[k, p] * Wmodes[k, q])
                phi_xy = 2.0 * theta
                qml.IsingXY(phi=phi_xy, wires=(self._wire(p, self.alpha), self._wire(q, self.alpha)))
                qml.IsingXY(phi=phi_xy, wires=(self._wire(p, self.beta), self._wire(q, self.beta)))

            # 5) Commutator sandwich: e^{i a A} e^{i b B} e^{-i a A}
            a = params[t + 0]
            b = params[t + 1]
            t += 2
            # A = sum over (p,q) in matching of (Zpα+Zpβ)(Zqα+Zqβ)/4
            # e^{i a A}: per ZZ term coefficient a/4 -> IsingZZ phi = -a/2
            for (p, q) in self._comm_pairs:
                phi_zz = -a / 2.0
                qml.IsingZZ(phi=phi_zz, wires=(self._wire(p, self.alpha), self._wire(q, self.alpha)))
                qml.IsingZZ(phi=phi_zz, wires=(self._wire(p, self.alpha), self._wire(q, self.beta)))
                qml.IsingZZ(phi=phi_zz, wires=(self._wire(p, self.beta), self._wire(q, self.alpha)))
                qml.IsingZZ(phi=phi_zz, wires=(self._wire(p, self.beta), self._wire(q, self.beta)))
            # e^{i b B}: B has (XX+YY)/2 per same-spin pair in matching -> IsingXY phi = b
            for (p, q) in self._comm_pairs:
                qml.IsingXY(phi=b, wires=(self._wire(p, self.alpha), self._wire(q, self.alpha)))
                qml.IsingXY(phi=b, wires=(self._wire(p, self.beta), self._wire(q, self.beta)))
            # e^{-i a A}
            for (p, q) in self._comm_pairs:
                phi_zz = a / 2.0
                qml.IsingZZ(phi=phi_zz, wires=(self._wire(p, self.alpha), self._wire(q, self.alpha)))
                qml.IsingZZ(phi=phi_zz, wires=(self._wire(p, self.alpha), self._wire(q, self.beta)))
                qml.IsingZZ(phi=phi_zz, wires=(self._wire(p, self.beta), self._wire(q, self.alpha)))
                qml.IsingZZ(phi=phi_zz, wires=(self._wire(p, self.beta), self._wire(q, self.beta)))

            # 6) XY_B residual pass
            # params: beta_m^B for m in 1..M_res
            betaB = [params[t + i] for i in range(self.M_res)] if self.M_res > 0 else []
            t += self.M_res
            if self.M_res > 0 and Psi_res.shape[1] > 0:
                for idx, (p, q) in enumerate(self._pairs):
                    theta = 0.0
                    for m in range(min(self.M_res, Psi_res.shape[1])):
                        theta = theta + betaB[m] * Psi_res[idx, m]
                    phi_xy = 2.0 * theta
                    qml.IsingXY(phi=phi_xy, wires=(self._wire(p, self.alpha), self._wire(q, self.alpha)))
                    qml.IsingXY(phi=phi_xy, wires=(self._wire(p, self.beta), self._wire(q, self.beta)))

        # Ensure all parameters are consumed as designed
        # (The optimization driver is responsible for providing the correct length.)
        return
