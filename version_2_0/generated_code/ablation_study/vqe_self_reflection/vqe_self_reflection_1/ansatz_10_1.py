from typing import List, Tuple, Optional, Set, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OVGuardedSEPreGemPreBlockHybridNLEchoRingSPBGJMicroEchoFinalRefinement(BaseVQEAnsatz):
    """OV-Guarded SE + PreGem + PreBlock-HybridNL Echo with Ring-SPB and GJ Micro-Echo (final-refinement).

    Hardware-efficient, symmetry-preserving ansatz implementing:
      - HF state preparation (reference)
      - Seed OV-guarded shared-exchange excitations
      - Pre-geminal pair rotations
      - L echoed palindromic blocks with hybrid non-local mixers (EXP/BF), micro-echoed Geminal+J, pair-Z,
        and ring spin-preserving block (SPB)

    The topology adapts automatically to the number of qubits and electron count. Hyperparameters
    are bounded and have resource-aware defaults.

    Args:
        device (BaseDevice): backend device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (active space aware)
        K_OV (int, optional): Number of virtual orbitals per occupied in OV seed/shared excitations. Default 1.
        k_gem (int, optional): Geminal ring distance coverage (neighbors). Default 1.
        deg_ex (int, optional): Degree for expander non-local mixer. Default 2.
        w (int, optional): Stride for expander mixer. Default 2.
        D (int, optional): Butterfly/log mixer depth and J-shell cap. Default 2.
        L (int, optional): Number of echoed blocks. Default 2.
        hybrid_mode (str, optional): 'hyb' alternates EXP/BF per block, or force 'EXP'/'BF'. Default 'hyb'.
        enable_spb (bool|None, optional): Enable Ring-SPB. If None, auto; disabled for 2-electron actives. Default None.
        seed_xy_angles (tuple[float,float]|None, optional): Fixed even/odd XY angles in U_seed. Default (0.15, -0.15).

    Notes:
        - Trainable parameters are provided via the 'params' argument of circuit(). Initialization of those
          values is handled by the optimizer outside this class.
        - This ansatz assumes spin-orbital qubit ordering grouped by spatial orbitals (p_alpha=2*p, p_beta=2*p+1).
          It remains well-defined for any even number of qubits; safeguards avoid invalid operations.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        K_OV: int = 1,
        k_gem: int = 1,
        deg_ex: int = 2,
        w: int = 2,
        D: int = 2,
        L: int = 2,
        hybrid_mode: str = "hyb",
        enable_spb: Optional[bool] = None,
        seed_xy_angles: Optional[Tuple[float, float]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Spin-orbital and electron counts via allowed accessors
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

        # Spatial orbitals (assume 2 spin orbitals per spatial orbital when possible)
        if self.n_spin_orbitals % 2 == 0:
            self.n_orbitals = self.n_spin_orbitals // 2
        else:
            # Fallback: treat each qubit as its own "orbital" without spin pairing
            self.n_orbitals = self.n_qubits // 2

        # Occupied/virtual estimates from electrons (active space aware)
        self.n_occ = max(0, min(self.n_orbitals, self.n_electrons // 2))
        self.n_virt = max(0, self.n_orbitals - self.n_occ)

        # Hyperparameters with bounds
        self.K_OV = max(0, int(K_OV))
        self.k_gem = max(0, int(k_gem))
        self.deg_ex = max(0, int(deg_ex))
        self.w = max(1, int(w))
        self.D = max(0, int(D))
        self.L = max(0, min(3, int(L)))  # cap to 3 as per idea (1–3)
        self.hybrid_mode = hybrid_mode if hybrid_mode in ("hyb", "EXP", "BF") else "hyb"
        self.seed_xy_angles = seed_xy_angles if seed_xy_angles is not None else (0.15, -0.15)

        # Two-electron safeguard and SPB enablement
        if enable_spb is None:
            self.enable_spb = not (self.n_electrons == 2)
        else:
            self.enable_spb = bool(enable_spb)

        # If two active electrons, expand geminal coverage as safeguard
        if self.n_electrons == 2:
            self.k_gem_eff = max(1, self.n_orbitals - 1)
        else:
            self.k_gem_eff = min(self.k_gem, max(0, self.n_orbitals - 1))

        # Build topology primitives
        self.ov_edges: List[Tuple[int, int]] = self._build_ov_edges()
        self.gem_pairs: List[Tuple[int, int]] = self._build_gem_pairs()
        self.ring_edges: List[Tuple[int, int]] = self._build_ring_edges()
        self.j_shells: List[int] = self._build_j_shells()

        # Parameter counting
        n_seed = len(self.ov_edges)  # OV free angles
        n_pre_gem = len(self.gem_pairs)  # ϑ for pre-gem shared with micro-echo
        n_theta_shared = len(self.ov_edges)  # shared exchange angles used in echoed blocks
        n_chi = len(self.j_shells)  # J-shell couplings
        n_xi = 1  # pair-Z
        n_lambda_spb = len(self.ring_edges) if self.enable_spb else 0  # SPB ring angles

        # Non-local per-block parameter count
        if self.hybrid_mode == "EXP":
            n_nl_per_block = 1
        elif self.hybrid_mode == "BF":
            n_nl_per_block = 2
        else:
            # hyb: alternate EXP, BF, EXP, ...
            n_exp_blocks = (self.L + 1) // 2
            n_bf_blocks = self.L // 2
            n_nl_total = n_exp_blocks * 1 + n_bf_blocks * 2
            n_nl_per_block = None  # handled as total below
        if self.hybrid_mode in ("EXP", "BF"):
            n_nl_total = self.L * n_nl_per_block

        self.n_params = (
            n_seed
            + n_pre_gem
            + n_theta_shared
            + n_nl_total
            + n_chi
            + n_xi
            + n_lambda_spb
        )

    # -------------------- Helper topology builders --------------------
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
        if N < 2 or self.k_gem_eff <= 0:
            return pairs
        seen: Set[Tuple[int, int]] = set()
        max_delta = min(self.k_gem_eff, max(1, N - 1))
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

    def _build_j_shells(self) -> List[int]:
        N = self.n_orbitals
        if N < 2 or self.D <= 0:
            return []
        max_shell = min(self.D, max(1, N // 2))
        return list(range(1, max_shell + 1))

    # -------------------- Wire mapping helpers --------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    # -------------------- Gate primitives --------------------
    def _shared_exchange_xy(self, p: int, q: int, angle: float) -> None:
        # Approximate XY exchange via IsingXX+IsingYY on each spin channel
        a1, a2 = self._alpha(p), self._alpha(q)
        b1, b2 = self._beta(p), self._beta(q)
        if max(a1, a2, b1, b2) >= self.n_qubits:
            return
        qml.IsingXX(phi=angle, wires=[a1, a2])
        qml.IsingYY(phi=angle, wires=[a1, a2])
        qml.IsingXX(phi=angle, wires=[b1, b2])
        qml.IsingYY(phi=angle, wires=[b1, b2])

    def _pairZ(self, xi: float) -> None:
        # exp(-i xi Z_a Z_b) = IsingZZ(theta=2*xi)
        for p in range(self.n_orbitals):
            a, b = self._alpha(p), self._beta(p)
            if max(a, b) >= self.n_qubits:
                continue
            qml.IsingZZ(phi=2.0 * xi, wires=[a, b])

    def _geminal_layer(self, angles: List[float], scale: float = 1.0) -> None:
        # Singlet pair transfer between spatial orbitals using DoubleExcitation
        # angles list corresponds to self.gem_pairs order
        for (idx, (p, q)) in enumerate(self.gem_pairs):
            a_p, b_p = self._alpha(p), self._beta(p)
            a_q, b_q = self._alpha(q), self._beta(q)
            if max(a_p, b_p, a_q, b_q) >= self.n_qubits:
                continue
            theta = scale * angles[idx]
            qml.DoubleExcitation(phi=theta, wires=[a_p, b_p, a_q, b_q])

    def _J_layer(self, chis: List[float], scale: float = 1.0) -> None:
        # U_J = ∏ exp(-i (chi_d/4) (Zpα+Zpβ)(Zqα+Zqβ))
        # Implement with 4 IsingZZ per (p,q), each IsingZZ(theta=chi_eff/2)
        N = self.n_orbitals
        for shell_idx, d in enumerate(self.j_shells):
            chi_eff = scale * chis[shell_idx]
            theta = 0.5 * chi_eff
            for p in range(N):
                q = (p + d) % N
                if not (p < q):
                    continue
                a_p, b_p = self._alpha(p), self._beta(p)
                a_q, b_q = self._alpha(q), self._beta(q)
                if max(a_p, b_p, a_q, b_q) >= self.n_qubits:
                    continue
                qml.IsingZZ(phi=theta, wires=[a_p, a_q])
                qml.IsingZZ(phi=theta, wires=[a_p, b_q])
                qml.IsingZZ(phi=theta, wires=[b_p, a_q])
                qml.IsingZZ(phi=theta, wires=[b_p, b_q])

    def _SPB_ring(self, lambdas: List[float]) -> None:
        if not self.enable_spb:
            return
        for (edge_idx, (p, q)) in enumerate(self.ring_edges):
            lam = lambdas[edge_idx]
            self._shared_exchange_xy(p=p, q=q, angle=lam)

    def _NL_EXP(self, phi: float) -> None:
        # Expander-style mixer using stride w and degree deg_ex on spatial graph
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
            self._shared_exchange_xy(p=p, q=q, angle=phi)

    def _NL_BF(self, psi1: float, psi2: float) -> None:
        # Butterfly-style two-stage mixer; apply strides 1 and 2 (or available)
        N = self.n_orbitals
        if N < 2:
            return
        # Stage 1: stride 1
        edges1: Set[Tuple[int, int]] = set((p, (p + 1) % N) for p in range(N) if p < (p + 1) % N)
        for (p, q) in edges1:
            self._shared_exchange_xy(p=p, q=q, angle=psi1)
        # Stage 2: stride 2 (if distinct)
        if N > 2:
            edges2: Set[Tuple[int, int]] = set((p, (p + 2) % N) for p in range(N) if p < (p + 2) % N)
            for (p, q) in edges2:
                self._shared_exchange_xy(p=p, q=q, angle=psi2)

    # -------------------- Circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OV-Guarded SE + PreGem + HybridNL Echo ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of length self.n_params.
                Ordering:
                  [ OV-seed (|ov_edges|), pre-gem ϑ (|gem_pairs|), shared Θ (|ov_edges|),
                    NL block params (sum over blocks), χ shells (|j_shells|), ξ (1), λ_spb (|ring_edges| optional) ]
        """
        # 0) Hartree-Fock reference state
        occ_bits = [1 if i < self.n_electrons else 0 for i in range(self.n_spin_orbitals)]
        # If device has more qubits than spin orbitals reported, pad with zeros
        if len(occ_bits) < self.n_qubits:
            occ_bits = occ_bits + [0] * (self.n_qubits - len(occ_bits))
        qml.BasisState(state=qml.numpy.array(occ_bits, dtype=int), wires=list(range(self.n_qubits)))

        # 1) U_seed: fixed even/odd XY matchings per spin channel (hardware-efficient warm-start)
        s1, s2 = self.seed_xy_angles
        # even matchings on spatial ring for both spins
        for p in range(0, max(0, self.n_orbitals - 1), 2):
            q = (p + 1) % max(1, self.n_orbitals)
            if self.n_orbitals >= 2:
                self._shared_exchange_xy(p=p, q=q, angle=s1)
        # odd matchings
        for p in range(1, max(0, self.n_orbitals - 1), 2):
            q = (p + 1) % max(1, self.n_orbitals)
            if self.n_orbitals >= 2:
                self._shared_exchange_xy(p=p, q=q, angle=s2)

        # Extract and cache parameter slices (do not modify 'params')
        idx = 0
        # OV seed free angles
        ov_free = [params[idx + j] for j in range(len(self.ov_edges))]
        idx += len(self.ov_edges)
        # Pre-gem angles (also reused by micro-echo)
        gem_angles = [params[idx + j] for j in range(len(self.gem_pairs))]
        idx += len(self.gem_pairs)
        # Shared exchange angles used in echoed blocks
        theta_shared = [params[idx + j] for j in range(len(self.ov_edges))]
        idx += len(self.ov_edges)
        # Non-local block parameters per block
        nl_params: List[Tuple[str, Tuple[float, ...]]] = []
        if self.hybrid_mode == "EXP":
            for _ in range(self.L):
                nl_params.append(("EXP", (params[idx],)))
                idx += 1
        elif self.hybrid_mode == "BF":
            for _ in range(self.L):
                nl_params.append(("BF", (params[idx], params[idx + 1])))
                idx += 2
        else:  # hyb: alternate EXP, BF, EXP, ...
            for b in range(self.L):
                if b % 2 == 0:
                    nl_params.append(("EXP", (params[idx],)))
                    idx += 1
                else:
                    nl_params.append(("BF", (params[idx], params[idx + 1])))
                    idx += 2
        # χ shells
        chis = [params[idx + j] for j in range(len(self.j_shells))]
        idx += len(self.j_shells)
        # ξ pair-Z
        xi = params[idx]
        idx += 1
        # λ for SPB ring (if enabled)
        lambdas = []
        if self.enable_spb:
            lambdas = [params[idx + j] for j in range(len(self.ring_edges))]
            idx += len(self.ring_edges)
        # Done slicing

        # 2) U_seed: OV-guarded shared exchange excitations (α/β tied)
        for e_idx, (i, a) in enumerate(self.ov_edges):
            self._shared_exchange_xy(p=i, q=a, angle=ov_free[e_idx])

        # 3) U_gem^{pre}(ϑ/2)
        if len(self.gem_pairs) > 0:
            self._geminal_layer(angles=gem_angles, scale=0.5)

        # 4) Echoed palindromic blocks (L times)
        for b in range(self.L):
            # H(+Θ/2)
            for t_idx, (i, a) in enumerate(self.ov_edges):
                self._shared_exchange_xy(p=i, q=a, angle=0.5 * theta_shared[t_idx])

            # U_NL^{hyb,(b)}
            mode, vals = nl_params[b]
            if mode == "EXP":
                self._NL_EXP(phi=vals[0])
            else:
                self._NL_BF(psi1=vals[0], psi2=vals[1])

            # F(+Θ)
            for t_idx, (i, a) in enumerate(self.ov_edges):
                self._shared_exchange_xy(p=i, q=a, angle=theta_shared[t_idx])

            # U_MGJ micro-echo: gem(ϑ/2) · J(χ/2) · gem(-ϑ) · J(χ/2) · gem(ϑ/2)
            if len(self.gem_pairs) > 0:
                self._geminal_layer(angles=gem_angles, scale=0.5)
            if len(self.j_shells) > 0:
                self._J_layer(chis=chis, scale=0.5)
            if len(self.gem_pairs) > 0:
                self._geminal_layer(angles=gem_angles, scale=-1.0)
            if len(self.j_shells) > 0:
                self._J_layer(chis=chis, scale=0.5)
            if len(self.gem_pairs) > 0:
                self._geminal_layer(angles=gem_angles, scale=0.5)

            # U_pairZ(ξ)
            self._pairZ(xi=xi)

            # U_SPB^{ring}
            if self.enable_spb and len(self.ring_edges) > 0:
                self._SPB_ring(lambdas=lambdas)

            # H(-Θ/2)
            for t_idx, (i, a) in enumerate(self.ov_edges):
                self._shared_exchange_xy(p=i, q=a, angle=-0.5 * theta_shared[t_idx])

        # No measurements here (handled by VQE driver)
        return
