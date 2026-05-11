from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math


class PFAltDAHEchoComm(BaseVQEAnsatz):
    """Pair‑First with Alternating‑Matching DAH and Echoed Commutator + Orthogonalized Feature Bank (PF‑AltDAH‑EchoComm).

    Macro-layer order (applied right-to-left to |HF>):
        U_XY_B,⊥ · U_comm(2) · U_XY_A · U_ZZ,⊥ · U_comm(1) · U_DAH(2) · U_DAH(1) · U_pair

    Size-independent with auto-computed modes/features from index-distance proxies.

    Args:
        device: quantum device wrapper
        hamiltonian: molecular Hamiltonian (use only allowed getters)
        L: number of macro-layers (default 2)
        R: rank for XY_A modes; if None, auto-select 2–4 via ≥95% spectrum (default None)
        R_g: geminal rank for pair layer; if None, auto-select 2–4 via ≥95% spectrum (default None)
        B_res: number of residual ZZ features; if None, auto B_res=min(5, ceil(sqrt(Nspat)))
        M_res: number of residual XY_B features; if None, auto M_res=min(6, ceil(log2(Nspat)))
        tie_echo: if True, tie commutator(2) parameters as a2 = -a1 and b2 = b1 (default True)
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
        tie_echo: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orbitals // 2)

        active_e = self.hamiltonian.get_active_electrons()
        total_e = self.hamiltonian.get_electrons()
        ne = active_e if (isinstance(active_e, int) and active_e > 0) else total_e
        if ne is None or ne < 0:
            ne = 0
        self.n_electrons: int = int(min(ne, self.n_spin_orbitals))

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.tie_echo: bool = bool(tie_echo)

        # Defaults depending on size
        if B_res is None:
            self.B_res: int = max(1, min(5, int(math.ceil(math.sqrt(self.n_spatial)))))
        else:
            self.B_res = max(1, int(B_res))
        if M_res is None:
            self.M_res: int = max(1, min(6, int(math.ceil(math.log2(self.n_spatial + 1)))))
        else:
            self.M_res = max(1, int(M_res))

        # Spin indices
        self.alpha = 0
        self.beta = 1

        # All spatial pairs
        self._pairs: List[Tuple[int, int]] = [(p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)]
        self._pair_index: Dict[Tuple[int, int], int] = {pq: i for i, pq in enumerate(self._pairs)}

        # Build modes, matchings, residual features
        self._build_kernels_and_modes()
        # finalize R, R_g after auto discovery
        self.R = int(R) if R is not None else self._R_auto
        self.R_g = int(R_g) if R_g is not None else self._Rg_auto

        self._build_matchings()
        self._build_residual_features()

        # Parameter accounting per layer
        # Order in params per layer: [s_k (Rg), t_k (Rg), xi1, a1, b1, xi2, gamma_b (B_res), betaA_k (R), (a2,b2 if untied), betaB_m (M_res)]
        extra_comm2 = 0 if self.tie_echo else 2
        self.layer_width: int = 2 * self.R_g + 1 + 2 + 1 + self.B_res + self.R + extra_comm2 + self.M_res
        self.n_params: int = self.L * self.layer_width

    def _wire(self, p: int, spin: int) -> int:
        return 2 * p + spin

    def _prepare_hf(self) -> None:
        # Spin-orbital filling by index
        for w in range(self.n_electrons):
            if w < self.n_spin_orbitals:
                qml.X(wires=w)

    def _build_kernels_and_modes(self) -> None:
        # Distance-based proxies to derive low-rank modes
        import numpy as _np

        N = self.n_spatial
        if N <= 1:
            self._Rg_auto = 1
            self._R_auto = 1
            self._geminal_modes = [[1.0]]
            self._xy_modes = [[1.0]]
            return

        # Symmetric positive kernels
        K_pair = _np.zeros((N, N), dtype=float)
        for p in range(N):
            for q in range(N):
                K_pair[p, q] = 1.0 / (1.0 + abs(p - q)) if p != q else 1.0
        F = _np.zeros((N, N), dtype=float)
        for p in range(N):
            for q in range(N):
                if p != q:
                    F[p, q] = 1.0 / float(abs(p - q))

        # Geminal modes from K_pair
        w_g, V_g = _np.linalg.eigh(K_pair)
        idx_g = _np.argsort(w_g)[::-1]
        w_g = w_g[idx_g]
        V_g = V_g[:, idx_g]
        cum_e = _np.cumsum(_np.abs(w_g))
        tot_e = max(float(cum_e[-1]), 1e-12)
        rank_g = _np.searchsorted(cum_e / tot_e, 0.95) + 1
        self._Rg_auto = int(min(4, max(2, min(N, rank_g))))
        self._geminal_modes = V_g[:, : self._Rg_auto].T.tolist()  # [Rg, N]

        # XY_A modes from F
        w_x, V_x = _np.linalg.eigh(F)
        idx_x = _np.argsort(w_x)[::-1]
        w_x = w_x[idx_x]
        V_x = V_x[:, idx_x]
        cum_x = _np.cumsum(_np.abs(w_x))
        tot_x = max(float(cum_x[-1]), 1e-12)
        rank_x = _np.searchsorted(cum_x / tot_x, 0.95) + 1
        self._R_auto = int(min(4, max(2, min(N, rank_x))))
        self._xy_modes = V_x[:, : self._R_auto].T.tolist()  # [R, N]

    def _pair_scores(self) -> List[Tuple[Tuple[int, int], float]]:
        # Score pairs using kernel magnitude + near-Fermi weights by index proximity
        N = self.n_spatial
        if N <= 1:
            return []
        occ_spatial = max(0, min(N, self.n_electrons // 2))
        fermi = max(0, occ_spatial - 1)
        delta = 0.1
        tau = 0.02
        w_p = [1.0 / max(delta + abs(p - fermi), tau) for p in range(N)]

        def kpair(p: int, q: int) -> float:
            return 1.0 / (1.0 + abs(p - q))

        scored: List[Tuple[Tuple[int, int], float]] = []
        for (p, q) in self._pairs:
            score = 0.5 * (kpair(p, q) + w_p[p] * w_p[q])
            scored.append(((p, q), float(score)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def _greedy_matching(self, scored_edges: List[Tuple[Tuple[int, int], float]], banned_vertices: Optional[set] = None) -> List[Tuple[int, int]]:
        matched: List[Tuple[int, int]] = []
        used = set(banned_vertices) if banned_vertices is not None else set()
        for (p, q), _ in scored_edges:
            if p in used or q in used:
                continue
            matched.append((p, q))
            used.add(p)
            used.add(q)
        return matched

    def _build_matchings(self) -> None:
        # Build two disjoint greedy maximum-weight matchings from the same score matrix
        scored = self._pair_scores()
        m1 = self._greedy_matching(scored, banned_vertices=set())
        used = set([v for edge in m1 for v in edge])
        m2 = self._greedy_matching(scored, banned_vertices=used)
        # store; can be empty
        self._match1: List[Tuple[int, int]] = m1
        self._match2: List[Tuple[int, int]] = m2

    def _build_residual_features(self) -> None:
        # Residualize ZZ features against geminal span and XY_B features against XY_A span
        import numpy as _np

        N = self.n_spatial
        P = len(self._pairs)
        if P == 0:
            self._Phi_res = _np.zeros((0, 0))
            self._Psi_res = _np.zeros((0, 0))
            return

        # Build geminal span G: columns u_k(p)u_k(q)
        Gcols = []
        for uk in self._geminal_modes:
            col = _np.zeros(P)
            for idx, (p, q) in enumerate(self._pairs):
                col[idx] = float(uk[p] * uk[q])
            Gcols.append(col)
        G = _np.stack(Gcols, axis=1) if len(Gcols) > 0 else _np.zeros((P, 0))

        # Build XY_A span W: columns w_k(p)w_k(q)
        Wcols = []
        for wk in self._xy_modes:
            col = _np.zeros(P)
            for idx, (p, q) in enumerate(self._pairs):
                col[idx] = float(wk[p] * wk[q])
            Wcols.append(col)
        W = _np.stack(Wcols, axis=1) if len(Wcols) > 0 else _np.zeros((P, 0))

        # Create Gaussian distance-binned base features
        def gaussian_features(num: int) -> _np.ndarray:
            num_base = max(num, 1) + 2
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

        def proj_orth(M: _np.ndarray, Span: _np.ndarray) -> _np.ndarray:
            if Span.shape[1] == 0:
                Q, _ = _np.linalg.qr(M)
                # prune near-zero columns
                keep = [i for i in range(Q.shape[1]) if _np.linalg.norm(Q[:, i]) > 1e-6]
                return Q[:, keep] if len(keep) > 0 else _np.zeros((M.shape[0], 0))
            S = Span
            StS = S.T @ S
            StS_inv = _np.linalg.pinv(StS)
            Pspan = S @ (StS_inv @ S.T)
            R = (_np.eye(M.shape[0]) - Pspan) @ M
            Q, _ = _np.linalg.qr(R)
            keep = [i for i in range(Q.shape[1]) if _np.linalg.norm(Q[:, i]) > 1e-6]
            return Q[:, keep] if len(keep) > 0 else _np.zeros((M.shape[0], 0))

        Phi_res_full = proj_orth(Phi_base, G)
        Psi_res_full = proj_orth(Psi_base, W)

        # Trim to requested sizes
        self._Phi_res = Phi_res_full[:, : self.B_res] if Phi_res_full.shape[1] > 0 else _np.zeros((P, 0))
        self._Psi_res = Psi_res_full[:, : self.M_res] if Psi_res_full.shape[1] > 0 else _np.zeros((P, 0))

    def _apply_pair_layer(self, s_k: List[float], t_k: List[float]) -> None:
        # κ_{pq} = Σ_k s_k u_k(p)u_k(q), λ_{pq} = Σ_k t_k u_k(p)u_k(q)
        import numpy as _np

        Gmodes = _np.array(self._geminal_modes)  # (Rg, N)
        Rg = self.R_g
        # Precompute kappa and lambda per spatial pair
        kappas: List[float] = []
        lambdas: List[float] = []
        for (p, q) in self._pairs:
            kp = 0.0
            lp = 0.0
            for k in range(Rg):
                u = float(Gmodes[k, p] * Gmodes[k, q])
                kp += s_k[k] * u
                lp += t_k[k] * u
            kappas.append(kp)
            lambdas.append(lp)

        # XY part (spin-tied): IsingXY with phi = 2*κ
        for (idx, (p, q)) in enumerate(self._pairs):
            phi_xy = 2.0 * kappas[idx]
            qml.IsingXY(phi=phi_xy, wires=(self._wire(p, self.alpha), self._wire(q, self.alpha)))
            qml.IsingXY(phi=phi_xy, wires=(self._wire(p, self.beta), self._wire(q, self.beta)))

        # ZZ Jastrow structured combo with λ
        for (idx, (p, q)) in enumerate(self._pairs):
            lam = lambdas[idx]
            coeff = lam / 4.0
            # + terms: (pα,pβ) and (qα,qβ)
            qml.IsingZZ(phi=-2.0 * coeff, wires=(self._wire(p, self.alpha), self._wire(p, self.beta)))
            qml.IsingZZ(phi=-2.0 * coeff, wires=(self._wire(q, self.alpha), self._wire(q, self.beta)))
            # - terms: (pα,qβ) and (pβ,qα)
            qml.IsingZZ(phi=+2.0 * coeff, wires=(self._wire(p, self.alpha), self._wire(q, self.beta)))
            qml.IsingZZ(phi=+2.0 * coeff, wires=(self._wire(p, self.beta), self._wire(q, self.alpha)))

    def _apply_dah_matching(self, matching: List[Tuple[int, int]], xi: float) -> None:
        # Trotterized density-assisted hopping: RZ phases around XY entangler
        for (p, q) in matching:
            for spin in (self.alpha, self.beta):
                qml.RZ(phi=-xi / 2.0, wires=self._wire(p, spin))
                qml.RZ(phi=-xi / 2.0, wires=self._wire(q, spin))
            for spin in (self.alpha, self.beta):
                qml.IsingXY(phi=2.0 * xi, wires=(self._wire(p, spin), self._wire(q, spin)))
            for spin in (self.alpha, self.beta):
                qml.RZ(phi=xi / 2.0, wires=self._wire(p, spin))
                qml.RZ(phi=xi / 2.0, wires=self._wire(q, spin))

    def _apply_commutator(self, matching: List[Tuple[int, int]], a: float, b: float) -> None:
        # e^{i a A} e^{i b B} e^{-i a A}
        # A term: (Zpα+Zpβ)(Zqα+Zqβ)/4 -> each ZZ with coeff a/4 so IsingZZ phi = -a/2
        for (p, q) in matching:
            phi_zz = -a / 2.0
            qml.IsingZZ(phi=phi_zz, wires=(self._wire(p, self.alpha), self._wire(q, self.alpha)))
            qml.IsingZZ(phi=phi_zz, wires=(self._wire(p, self.alpha), self._wire(q, self.beta)))
            qml.IsingZZ(phi=phi_zz, wires=(self._wire(p, self.beta), self._wire(q, self.alpha)))
            qml.IsingZZ(phi=phi_zz, wires=(self._wire(p, self.beta), self._wire(q, self.beta)))
        # B term: sum over same-spin XY with (XX+YY)/2 -> IsingXY phi = b
        for (p, q) in matching:
            qml.IsingXY(phi=b, wires=(self._wire(p, self.alpha), self._wire(q, self.alpha)))
            qml.IsingXY(phi=b, wires=(self._wire(p, self.beta), self._wire(q, self.beta)))
        # inverse A
        for (p, q) in matching:
            phi_zz = a / 2.0
            qml.IsingZZ(phi=phi_zz, wires=(self._wire(p, self.alpha), self._wire(q, self.alpha)))
            qml.IsingZZ(phi=phi_zz, wires=(self._wire(p, self.alpha), self._wire(q, self.beta)))
            qml.IsingZZ(phi=phi_zz, wires=(self._wire(p, self.beta), self._wire(q, self.alpha)))
            qml.IsingZZ(phi=phi_zz, wires=(self._wire(p, self.beta), self._wire(q, self.beta)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PF‑AltDAH‑EchoComm ansatz.

        Args:
            params (qml.numpy.ndarray): flattened parameters with shape (n_params,).
        """
        # Prepare HF reference
        self._prepare_hf()
        if self.n_spatial <= 1:
            return

        import numpy as _np
        P = len(self._pairs)
        # Use qml.numpy arrays in circuit to avoid NumPy/ArrayBox mixing warnings
        Phi_res = qml.numpy.array(self._Phi_res)  # (P, Br)
        Psi_res = qml.numpy.array(self._Psi_res)  # (P, Mr)
        Wmodes = qml.numpy.array(self._xy_modes)  # (R, N)

        t = 0
        for _layer in range(self.L):
            # Extract per-layer parameters according to layout
            s_k = [params[t + i] for i in range(self.R_g)]
            t += self.R_g
            t_k = [params[t + i] for i in range(self.R_g)]
            t += self.R_g
            xi1 = params[t]
            t += 1
            a1 = params[t]
            b1 = params[t + 1]
            t += 2
            xi2 = params[t]
            t += 1
            gamma_b = [params[t + i] for i in range(self.B_res)] if self.B_res > 0 else []
            t += self.B_res
            betaA = [params[t + i] for i in range(self.R)]
            t += self.R
            if self.tie_echo:
                a2 = -a1
                b2 = b1
            else:
                a2 = params[t]
                b2 = params[t + 1]
                t += 2
            betaB = [params[t + i] for i in range(self.M_res)] if self.M_res > 0 else []
            t += self.M_res

            # Apply blocks in the specified order (right-to-left reading):
            # 1) Pair-first AGP
            self._apply_pair_layer(s_k=s_k, t_k=t_k)
            # 2) DAH on matching 1
            if len(self._match1) > 0:
                self._apply_dah_matching(matching=self._match1, xi=xi1)
            # 3) Commutator sandwich on matching 1
            if len(self._match1) > 0:
                self._apply_commutator(matching=self._match1, a=a1, b=b1)
            # 4) DAH on matching 2
            if len(self._match2) > 0:
                self._apply_dah_matching(matching=self._match2, xi=xi2)
            # 5) ZZ residualized Jastrow over all pairs (spin-tied across all spin combos)
            if self.B_res > 0 and Phi_res.shape[1] > 0:
                for idx, (p, q) in enumerate(self._pairs):
                    phi_pq = 0.0
                    for b in range(min(self.B_res, int(Phi_res.shape[1]))):
                        phi_pq += gamma_b[b] * Phi_res[idx, b]
                    # desired: e^{i phi_pq Z_u Z_v / 4} => IsingZZ phi = -phi_pq/2
                    phi_gate = -0.5 * phi_pq
                    qml.IsingZZ(phi=phi_gate, wires=(self._wire(p, self.alpha), self._wire(q, self.alpha)))
                    qml.IsingZZ(phi=phi_gate, wires=(self._wire(p, self.beta), self._wire(q, self.beta)))
                    qml.IsingZZ(phi=phi_gate, wires=(self._wire(p, self.alpha), self._wire(q, self.beta)))
                    qml.IsingZZ(phi=phi_gate, wires=(self._wire(p, self.beta), self._wire(q, self.alpha)))
            # 6) XY_A compact spectral pass on same-spin pairs
            for (p, q) in self._pairs:
                theta = 0.0
                for k in range(self.R):
                    theta += betaA[k] * (Wmodes[k, p] * Wmodes[k, q])
                phi_xy = 2.0 * theta
                qml.IsingXY(phi=phi_xy, wires=(self._wire(p, self.alpha), self._wire(q, self.alpha)))
                qml.IsingXY(phi=phi_xy, wires=(self._wire(p, self.beta), self._wire(q, self.beta)))
            # 7) Echoed commutator on matching 2
            if len(self._match2) > 0:
                self._apply_commutator(matching=self._match2, a=a2, b=b2)
            # 8) XY_B residualized pass
            if self.M_res > 0 and Psi_res.shape[1] > 0:
                for idx, (p, q) in enumerate(self._pairs):
                    theta = 0.0
                    for m in range(min(self.M_res, int(Psi_res.shape[1]))):
                        theta += betaB[m] * Psi_res[idx, m]
                    phi_xy = 2.0 * theta
                    qml.IsingXY(phi=phi_xy, wires=(self._wire(p, self.alpha), self._wire(q, self.alpha)))
                    qml.IsingXY(phi=phi_xy, wires=(self._wire(p, self.beta), self._wire(q, self.beta)))

        return
