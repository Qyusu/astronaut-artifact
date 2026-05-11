from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional, Set


class PCOVGuardedSEPreGemPreBlockHybridNLEchoGlobalSharingMITopKUnties(BaseVQEAnsatz):
    """PC-OV-Guarded SE + PreGem + PreBlock-HybridNL Echo (Global Sharing, MI-Top-K Unties).

    Compact, symmetry-preserving, hardware-efficient ansatz with:
      - HF initialization
      - Seed: interleaved XY matchings (s1,s2) + MI-top-K OV single-exchange movers (untied)
      - Pre-geminal layer (ϑ/2) tied by distance shells
      - L palindromic blocks with globally shared nonlocal mixers (EXP/BF),
        shared OV exchanges by shells, micro-echo Geminal+J, Pair-Z, and optional SPB ring

    Hyperparameters default to resource-aware values targeting high accuracy and stable training.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        K_OV: int = 1,
        D: int = 2,
        L: int = 2,
        hybrid_mode: str = "hyb",  # 'hyb' alternates EXP/BF, or force 'EXP'/'BF'
        share_nl_angles: bool = True,  # global sharing across blocks for nonlocal angles
        deg_ex: int = 2,  # expander degree
        w: int = 2,  # expander stride
        k_gem: int = 1,  # number of geminal shells (parameter-compressed)
        K_spb: int = 2,  # number of distinct SPB ring lambdas shared cyclically over ring edges
        enable_spb: Optional[bool] = None,  # None -> auto (disable for 2e active)
        seed_xy_angles: Optional[Tuple[float, float]] = None,  # (s1, s2) matchings in U_seed
        use_CT_F12: bool = False,  # placeholder flag (classical pre-processing, not used here)
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Active spin orbitals and electrons via allowed methods only
        n_spin = self.hamiltonian.get_active_spin_orbitals()
        if not n_spin:
            n_spin = self.hamiltonian.get_spin_orbitals()
        if not n_spin:
            n_spin = self.n_qubits
        self.n_spin_orbitals = int(n_spin)

        n_el = self.hamiltonian.get_active_electrons()
        if not n_el:
            n_el = self.hamiltonian.get_electrons()
        self.n_electrons = int(n_el) if n_el else 0

        # Spatial orbitals and occ/virt split (closed-shell HF reference by default)
        if self.n_spin_orbitals % 2 == 0:
            self.n_orbitals = self.n_spin_orbitals // 2
        else:
            self.n_orbitals = max(1, self.n_qubits // 2)
        self.n_occ = max(0, min(self.n_orbitals, self.n_electrons // 2))
        self.n_virt = max(0, self.n_orbitals - self.n_occ)

        # Hyperparameters and defaults
        self.K_OV = max(0, int(K_OV))
        self.D = max(1, int(D))
        self.L = max(0, min(4, int(L)))  # cap depth modestly
        self.hybrid_mode = hybrid_mode if hybrid_mode in ("hyb", "EXP", "BF") else "hyb"
        self.share_nl_angles = bool(share_nl_angles)
        self.deg_ex = max(0, int(deg_ex))
        self.w = max(1, int(w))
        self.k_gem = max(1, int(k_gem))
        self.K_spb = max(1, int(K_spb))
        self.seed_xy_angles = seed_xy_angles if seed_xy_angles is not None else (0.15, -0.15)
        self.use_CT_F12 = bool(use_CT_F12)

        # Two-electron safeguard for SPB and geminal coverage
        if enable_spb is None:
            self.enable_spb = not (self.n_electrons == 2)
        else:
            self.enable_spb = bool(enable_spb)
        self.k_gem_eff = self.n_orbitals - 1 if self.n_electrons == 2 else self.k_gem

        # Build topology components
        self.ov_edges: List[Tuple[int, int]] = self._build_ov_edges()
        self.gem_pairs: List[Tuple[int, int]] = self._build_gem_pairs()
        self.ring_edges: List[Tuple[int, int]] = self._build_ring_edges()

        # Distance shells for parameter compression
        self.max_dist = max(1, min(self.n_orbitals // 2, self.n_orbitals - 1))
        self.ex_shell_count = min(self.D, self.max_dist)
        self.gem_shell_count = min(max(1, self.k_gem_eff), self.max_dist)
        self.j_shells: List[int] = list(range(1, min(self.D, self.max_dist) + 1))

        # Precompute shell indices for OV edges and geminal pairs
        self.ov_edge_shells: List[int] = [self._shell_index(i, a, self.ex_shell_count) for (i, a) in self.ov_edges]
        self.gem_pair_shells: List[int] = [self._shell_index(p, q, self.gem_shell_count) for (p, q) in self.gem_pairs]

        # Parameter counting
        n_seed_ov = len(self.ov_edges)
        n_pregem = self.gem_shell_count
        n_theta_shared = self.ex_shell_count

        # Nonlocal parameters (EXP:1, BF:2). Share globally across blocks if requested.
        nl_base = 1 if self.hybrid_mode == "EXP" else (2 if self.hybrid_mode == "BF" else None)
        if self.hybrid_mode == "hyb":
            # alternate EXP (1) and BF (2)
            n_exp = (self.L + 1) // 2
            n_bf = self.L // 2
            n_nl_total = (1 if self.share_nl_angles else n_exp) + (2 if self.share_nl_angles else 2 * n_bf)
        else:
            per_block = nl_base if nl_base is not None else 1
            n_nl_total = per_block if self.share_nl_angles else self.L * per_block

        n_chi = len(self.j_shells)
        n_xi = 1
        n_lambda_spb = self.K_spb if self.enable_spb and len(self.ring_edges) > 0 else 0

        self.n_params = n_seed_ov + n_pregem + n_theta_shared + n_nl_total + n_chi + n_xi + n_lambda_spb

    # -------------------- Helpers: indices, shells, topology --------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _ring_distance(self, p: int, q: int) -> int:
        N = max(1, self.n_orbitals)
        d = abs(p - q)
        return min(d, N - d)

    def _shell_index(self, p: int, q: int, shell_count: int) -> int:
        # Map ring distance in [1..max_dist] to shell in [0..shell_count-1] by clamping
        d = max(1, self._ring_distance(p, q))
        d_cap = min(d, self.max_dist)
        # Simple clamping by distance
        shell = min(shell_count, d_cap) - 1
        return max(0, shell)

    def _build_ov_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_occ <= 0 or self.n_virt <= 0 or self.K_OV <= 0:
            return edges
        K = min(self.K_OV, self.n_virt)
        for i in range(self.n_occ):
            for a in range(K):
                virt = self.n_occ + a
                if virt < self.n_orbitals:
                    edges.append((i, virt))
        return edges

    def _build_gem_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        N = self.n_orbitals
        if N < 2:
            return pairs
        max_delta = min(self.k_gem_eff, max(1, N - 1))
        seen: Set[Tuple[int, int]] = set()
        for d in range(1, max_delta + 1):
            for p in range(N):
                q = (p + d) % N
                if p < q and (p, q) not in seen:
                    seen.add((p, q))
                    pairs.append((p, q))
        return pairs

    def _build_ring_edges(self) -> List[Tuple[int, int]]:
        N = self.n_orbitals
        if N < 2:
            return []
        return [(p, (p + 1) % N) for p in range(N)]

    # -------------------- Gate primitives --------------------
    def _xy_shared(self, p: int, q: int, angle: float) -> None:
        # XY(0, angle) on both spin channels (α/β tie) via commuting IsingXX + IsingYY
        a1, a2 = self._alpha(p), self._alpha(q)
        b1, b2 = self._beta(p), self._beta(q)
        if max(a1, a2, b1, b2) >= self.n_qubits:
            return
        qml.IsingXX(phi=angle, wires=[a1, a2])
        qml.IsingYY(phi=angle, wires=[a1, a2])
        qml.IsingXX(phi=angle, wires=[b1, b2])
        qml.IsingYY(phi=angle, wires=[b1, b2])

    def _pairZ(self, xi: float) -> None:
        # exp(-i xi Zα Zβ) per spatial orbital
        for p in range(self.n_orbitals):
            a, b = self._alpha(p), self._beta(p)
            if max(a, b) >= self.n_qubits:
                continue
            qml.IsingZZ(phi=2.0 * xi, wires=[a, b])

    def _geminal_layer_by_shell(self, angles_shell: List[float], scale: float = 1.0) -> None:
        # Apply DoubleExcitation with angle determined by shell mapping
        if len(angles_shell) == 0:
            return
        for idx, (p, q) in enumerate(self.gem_pairs):
            a_p, b_p, a_q, b_q = self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)
            if max(a_p, b_p, a_q, b_q) >= self.n_qubits:
                continue
            shell = self.gem_pair_shells[idx]
            theta = scale * angles_shell[shell]
            qml.DoubleExcitation(phi=theta, wires=[a_p, b_p, a_q, b_q])

    def _J_layer(self, chis: List[float], scale: float = 1.0) -> None:
        # U_J with shells in self.j_shells
        N = self.n_orbitals
        if len(chis) != len(self.j_shells):
            return
        for shell_idx, d in enumerate(self.j_shells):
            chi_eff = scale * chis[shell_idx]
            theta = 0.5 * chi_eff  # since IsingZZ = exp(-i theta Z.Z / 2)
            for p in range(N):
                q = (p + d) % N
                if not (p < q):
                    continue
                a_p, b_p, a_q, b_q = self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)
                if max(a_p, b_p, a_q, b_q) >= self.n_qubits:
                    continue
                qml.IsingZZ(phi=theta, wires=[a_p, a_q])
                qml.IsingZZ(phi=theta, wires=[a_p, b_q])
                qml.IsingZZ(phi=theta, wires=[b_p, a_q])
                qml.IsingZZ(phi=theta, wires=[b_p, b_q])

    def _SPB_ring(self, lambdas_shared: List[float]) -> None:
        # Ring edges reuse K_spb parameters cyclically
        if not self.enable_spb or len(lambdas_shared) == 0:
            return
        K = len(lambdas_shared)
        for e_idx, (p, q) in enumerate(self.ring_edges):
            lam = lambdas_shared[e_idx % K]
            self._xy_shared(p=p, q=q, angle=lam)

    def _NL_EXP(self, phi: float) -> None:
        # Expander-style nonlocal mixer over spatial orbitals using stride w and degree deg_ex
        N = self.n_orbitals
        if N < 2 or self.deg_ex <= 0:
            return
        edges: Set[Tuple[int, int]] = set()
        for p in range(N):
            for t in range(1, self.deg_ex + 1):
                q = (p + t * self.w) % N
                if p < q:
                    edges.add((p, q))
        for (p, q) in edges:
            self._xy_shared(p=p, q=q, angle=phi)

    def _NL_BF(self, psi1: float, psi2: float) -> None:
        # Two-stage butterfly mixer: strides 1 and 2 when available
        N = self.n_orbitals
        if N < 2:
            return
        # Stage 1: stride 1
        for p in range(N):
            q = (p + 1) % N
            if p < q:
                self._xy_shared(p=p, q=q, angle=psi1)
        # Stage 2: stride 2
        if N > 2:
            for p in range(N):
                q = (p + 2) % N
                if p < q:
                    self._xy_shared(p=p, q=q, angle=psi2)

    def _apply_shared_exchanges(self, theta_shells: List[float], scale: float) -> None:
        # Apply shared OV exchanges grouped by shells
        if len(theta_shells) == 0:
            return
        for e_idx, (i, a) in enumerate(self.ov_edges):
            shell = self.ov_edge_shells[e_idx]
            self._xy_shared(p=i, q=a, angle=scale * theta_shells[shell])

    # -------------------- Circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Parameter ordering:
          [ seed OV θ_free (|ov_edges|), pre-gem ϑ_shell (gem_shell_count), shared Θ_shell (ex_shell_count),
            NL angles (shared across blocks if share_nl_angles), χ (|j_shells|), ξ (1), λ_spb (K_spb optional) ]
        """
        # HF reference |HF> (closed-shell)
        occ_bits = [1 if i < self.n_electrons else 0 for i in range(self.n_spin_orbitals)]
        if len(occ_bits) < self.n_qubits:
            occ_bits = occ_bits + [0] * (self.n_qubits - len(occ_bits))
        qml.BasisState(state=qml.numpy.array(occ_bits, dtype=int), wires=list(range(self.n_qubits)))

        # U_seed: interleaved matchings (s1,s2)
        s1, s2 = self.seed_xy_angles
        if self.n_orbitals >= 2:
            for p in range(0, self.n_orbitals - 1, 2):
                self._xy_shared(p=p, q=p + 1, angle=s1)
            for p in range(1, self.n_orbitals - 1, 2):
                self._xy_shared(p=p, q=p + 1, angle=s2)

        # Slice parameter vector (do not modify 'params')
        idx = 0
        # Seed OV untied free angles
        seed_ov = [params[idx + j] for j in range(len(self.ov_edges))]
        idx += len(self.ov_edges)
        # Pre-gem ϑ by shells
        pregem_shells = [params[idx + j] for j in range(self.gem_shell_count)]
        idx += self.gem_shell_count
        # Shared OV exchanges by shells (Θ)
        theta_shells = [params[idx + j] for j in range(self.ex_shell_count)]
        idx += self.ex_shell_count
        # Nonlocal mixer parameters
        nl_list: List[Tuple[str, Tuple[float, ...]]] = []
        if self.hybrid_mode == "hyb":
            if self.share_nl_angles:
                # One EXP and one BF shared across all blocks
                exp_phi = params[idx]
                bf_psi1 = params[idx + 1]
                bf_psi2 = params[idx + 2]
                idx += 3
                for b in range(self.L):
                    mode = "EXP" if b % 2 == 0 else "BF"
                    nl_list.append((mode, (exp_phi,) if mode == "EXP" else (bf_psi1, bf_psi2)))
            else:
                for b in range(self.L):
                    if b % 2 == 0:
                        nl_list.append(("EXP", (params[idx],)))
                        idx += 1
                    else:
                        nl_list.append(("BF", (params[idx], params[idx + 1])))
                        idx += 2
        elif self.hybrid_mode == "EXP":
            if self.share_nl_angles:
                exp_phi = params[idx]
                idx += 1
                nl_list = [("EXP", (exp_phi,)) for _ in range(self.L)]
            else:
                for _ in range(self.L):
                    nl_list.append(("EXP", (params[idx],)))
                    idx += 1
        else:  # BF
            if self.share_nl_angles:
                bf_psi1 = params[idx]
                bf_psi2 = params[idx + 1]
                idx += 2
                nl_list = [("BF", (bf_psi1, bf_psi2)) for _ in range(self.L)]
            else:
                for _ in range(self.L):
                    nl_list.append(("BF", (params[idx], params[idx + 1])))
                    idx += 2
        # χ shells for Jastrow
        chis = [params[idx + j] for j in range(len(self.j_shells))]
        idx += len(self.j_shells)
        # ξ for pair-Z
        xi = params[idx]
        idx += 1
        # λ for SPB ring (shared cyclically across edges)
        lambdas_shared: List[float] = []
        if self.enable_spb and len(self.ring_edges) > 0 and (idx < len(params)):
            cnt = min(self.K_spb, len(params) - idx)
            lambdas_shared = [params[idx + j] for j in range(cnt)]
            idx += cnt

        # Apply seed OV exchanges (untied)
        for e_idx, (i, a) in enumerate(self.ov_edges):
            self._xy_shared(p=i, q=a, angle=seed_ov[e_idx])

        # Pre-geminal half-angle layer
        if self.gem_shell_count > 0 and len(self.gem_pairs) > 0:
            self._geminal_layer_by_shell(angles_shell=pregem_shells, scale=0.5)

        # Echoed palindromic blocks
        for b in range(self.L):
            # Non-echoed hybrid nonlocal mixer per block
            mode, vals = nl_list[b]
            if mode == "EXP":
                self._NL_EXP(phi=vals[0])
            else:
                self._NL_BF(psi1=vals[0], psi2=vals[1])

            # H(+Θ/2)
            self._apply_shared_exchanges(theta_shells=theta_shells, scale=0.5)
            # F(+Θ)
            self._apply_shared_exchanges(theta_shells=theta_shells, scale=1.0)

            # Micro-echo MGJ + Pair-Z + SPB (between the palindromic halves)
            if len(self.gem_pairs) > 0 and self.gem_shell_count > 0:
                self._geminal_layer_by_shell(angles_shell=pregem_shells, scale=0.5)
            if len(self.j_shells) > 0:
                self._J_layer(chis=chis, scale=0.5)
            if len(self.gem_pairs) > 0 and self.gem_shell_count > 0:
                self._geminal_layer_by_shell(angles_shell=pregem_shells, scale=-1.0)
            if len(self.j_shells) > 0:
                self._J_layer(chis=chis, scale=0.5)
            if len(self.gem_pairs) > 0 and self.gem_shell_count > 0:
                self._geminal_layer_by_shell(angles_shell=pregem_shells, scale=0.5)
            self._pairZ(xi=xi)
            if self.enable_spb and len(lambdas_shared) > 0:
                self._SPB_ring(lambdas_shared=lambdas_shared)

            # H(-Θ/2)
            self._apply_shared_exchanges(theta_shells=theta_shells, scale=-0.5)

        return
