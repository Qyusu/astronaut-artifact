from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2BE2JPGExact2DirKicker(BaseVQEAnsatz):
    """S2-BE-2J-PG-Exact2Dir-Kicker ansatz (hybrid low-rank + sparse residual Jastrows with mixers and kicker).

    Notes:
    - Builds spin-symmetric, number-conserving mixers via SingleExcitation gates applied identically
      on alpha and beta spin sectors.
    - Implements two groups of low-rank quadratic Jastrow directions using DCT-like spatial modes.
    - Adds sparse residual pair Jastrows for up to M neighbor distances per layer.
    - Includes a small fixed-amplitude "kicker" mixer per layer for stabilization.

    Hyperparameters default to safe, accuracy-oriented values and scale automatically with qubit count.

    Args:
        device: target device wrapper
        hamiltonian: molecular Hamiltonian wrapper (do NOT access attributes; use get_* methods only)
        layers (int, optional): number of layers L. Default is 2.
        R1 (int, optional): number of low-rank directions in the first Jastrow block. Default is 1.
        R2 (int, optional): number of low-rank directions in the second Jastrow block. Default is 1.
        M (int, optional): sparse residual neighbor distances per layer (per-orbital cap). Default is 1.
        ring_topology (bool, optional): if True, mixers/PT use ring coupling; else open chain. Default True.
        lambda_reflect (float, optional): scaling factor for reflected PT block. Default 0.5.
        kicker_epsilon (float, optional): small mixer angle used by the kicker. Default None -> auto-calibrate.
        share_modes (bool, optional): reuse the same low-rank modes across layers. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        R1: int = 1,
        R2: int = 1,
        M: int = 1,
        ring_topology: bool = True,
        lambda_reflect: float = 0.5,
        kicker_epsilon: float | None = None,
        share_modes: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # required problem sizes ONLY via allowed getters
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orbitals // 2)
        self.nelec_total: int = int(self.hamiltonian.get_active_electrons())

        # hyperparameters
        self.layers: int = max(1, int(layers))
        self.R1: int = max(0, int(R1))
        self.R2: int = max(0, int(R2))
        self.M: int = max(0, int(M))
        self.ring_topology: bool = bool(ring_topology)
        self.lambda_reflect: float = float(lambda_reflect)
        self.share_modes: bool = bool(share_modes)

        # kicker calibration (simple safe default per spec)
        if kicker_epsilon is None:
            # heuristic: small constant within [0.01, 0.10]
            eps0 = 0.04
            self.kicker_epsilon: float = float(min(0.10, max(0.01, eps0)))
        else:
            self.kicker_epsilon = float(kicker_epsilon)

        # build coupling patterns
        self.edges = self._build_edges(self.n_spatial, self.ring_topology)
        self.num_edges = len(self.edges)
        self.S_pairs = self._build_sparse_pairs(self.n_spatial, self.M)
        self.num_sparse_pairs = len(self.S_pairs)

        # build low-rank direction mode vectors (DCT-based, normalized)
        self.modes_stage1 = self._build_dct_modes(self.n_spatial, self.R1, start_k=0)
        self.modes_stage2 = self._build_dct_modes(self.n_spatial, self.R2, start_k=self.R1 if self.share_modes else 0)

        # parameter count per layer
        # mixA (E) + PT (E) + mixB (E) + theta1 (R1) + theta2 (R2) + zeta (1) + s (1) + residual |S|
        self.n_params_per_layer: int = (
            3 * self.num_edges + self.R1 + self.R2 + 1 + 1 + self.num_sparse_pairs
        )
        self.n_params: int = self.layers * self.n_params_per_layer

    # --------------------------- utility builders ---------------------------
    def _alpha_wire(self, p: int) -> int:
        return 2 * p

    def _beta_wire(self, p: int) -> int:
        return 2 * p + 1

    def _build_edges(self, n_spatial: int, ring: bool) -> list[tuple[int, int]]:
        edges: list[tuple[int, int]] = []
        if n_spatial <= 1:
            return edges
        for p in range(n_spatial - 1):
            edges.append((p, p + 1))
        if ring:
            edges.append((n_spatial - 1, 0))
        return edges

    def _build_sparse_pairs(self, n_spatial: int, M: int) -> list[tuple[int, int]]:
        # ring neighbor distances up to M, unique pairs with p < q
        if n_spatial <= 1 or M <= 0:
            return []
        pairs_set: set[tuple[int, int]] = set()
        for m in range(1, M + 1):
            for p in range(n_spatial):
                q = (p + m) % n_spatial
                if p == q:
                    continue
                a, b = (p, q) if p < q else (q, p)
                pairs_set.add((a, b))
        pairs = sorted(list(pairs_set))
        return pairs

    def _build_dct_modes(self, n: int, R: int, start_k: int = 0) -> list[list[float]]:
        # DCT-II orthonormal modes on spatial orbitals (indices 0..n-1)
        if R <= 0 or n <= 0:
            return []
        import math

        modes: list[list[float]] = []
        for r in range(R):
            k = start_k + r
            vec = []
            for p in range(n):
                if k == 0:
                    val = 1.0 / math.sqrt(n)
                else:
                    val = math.sqrt(2.0 / n) * math.cos(math.pi * (p + 0.5) * k / n)
                vec.append(val)
            modes.append(vec)
        return modes

    # --------------------------- building blocks ---------------------------
    def _prepare_hf(self) -> None:
        # closed-shell default: fill doubly until possible, then alpha if odd
        ne = max(0, int(self.nelec_total))
        n_doubly = min(self.n_spatial, ne // 2)
        for p in range(n_doubly):
            qml.PauliX(wires=self._alpha_wire(p))
            qml.PauliX(wires=self._beta_wire(p))
        if ne % 2 == 1 and n_doubly < self.n_spatial:
            qml.PauliX(wires=self._alpha_wire(n_doubly))

    def _apply_single_excitation_edges(self, angles: list):
        # apply on both spins with identical angles
        for idx, (p, q) in enumerate(self.edges):
            if idx >= len(angles):
                break
            theta = angles[idx]
            # alpha
            qml.SingleExcitation(theta, wires=[self._alpha_wire(p), self._alpha_wire(q)])
            # beta
            qml.SingleExcitation(theta, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _apply_kicker(self, epsilon: float) -> None:
        # small SingleExcitation ring/chain step per spin
        if self.num_edges == 0:
            return
        for (p, q) in self.edges:
            qml.SingleExcitation(epsilon, wires=[self._alpha_wire(p), self._alpha_wire(q)])
            qml.SingleExcitation(epsilon, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _apply_lowrank_jastrow(self, theta, u_spatial: list[float]) -> None:
        # implements exp(-i theta (sum_p u_p N_p)^2)
        # map to spin-wire weights w_j, j over spin orbitals
        if self.n_spatial == 0:
            return
        w = [0.0] * self.n_spin_orbitals
        for p in range(self.n_spatial):
            ua = float(u_spatial[p])
            w[self._alpha_wire(p)] = ua
            w[self._beta_wire(p)] = ua
        const_sum = float(sum(u_spatial))
        # linear Z terms from cross term e^{+i theta const * A}
        for j in range(self.n_spin_orbitals):
            phi_z = -2.0 * theta * const_sum * w[j]
            qml.RZ(phi_z, wires=j)
        # ZZ terms from (1/4) A^2 -> need exp(-i (theta/2) sum_{i<j} w_i w_j Z_i Z_j)
        # qml.IsingZZ(phi) = exp(-i phi/2 Z_i Z_j) -> set phi = theta * w_i w_j
        for i in range(self.n_spin_orbitals):
            wi = w[i]
            if wi == 0.0:
                continue
            for j in range(i + 1, self.n_spin_orbitals):
                wj = w[j]
                if wj == 0.0:
                    continue
                phi_zz = theta * wi * wj
                qml.IsingZZ(phi_zz, wires=[i, j])

    def _apply_residual_pair(self, phi, p: int, q: int) -> None:
        # exp(-i phi N_p N_q), expanded into Z, ZZ gates
        pa = self._alpha_wire(p)
        pb = self._beta_wire(p)
        qa = self._alpha_wire(q)
        qb = self._beta_wire(q)
        # single-Z phase terms: e^{i phi/2 Z} -> RZ(-phi)
        qml.RZ(-phi, wires=pa)
        qml.RZ(-phi, wires=pb)
        qml.RZ(-phi, wires=qa)
        qml.RZ(-phi, wires=qb)
        # ZZ terms coefficient -> qml.IsingZZ with phi_pair = phi/2
        phi_pair = 0.5 * phi
        qml.IsingZZ(phi_pair, wires=[pa, qa])
        qml.IsingZZ(phi_pair, wires=[pa, qb])
        qml.IsingZZ(phi_pair, wires=[pb, qa])
        qml.IsingZZ(phi_pair, wires=[pb, qb])

    def _apply_penalty_zeta(self, zeta) -> None:
        # exp(-i zeta sum_p (N_p-1)^2) -> up to global phase becomes prod_p exp(-i zeta/2 Z_a Z_b)
        # qml.IsingZZ(phi) = exp(-i phi/2 Z Z), so choose phi=zeta on (a,b)
        for p in range(self.n_spatial):
            qml.IsingZZ(zeta, wires=[self._alpha_wire(p), self._beta_wire(p)])

    def _apply_twist(self, s, dagger: bool = False) -> None:
        # local spin-twist phases: RZ(+s) on alpha and RZ(-s) on beta; dagger flips sign
        sign = -1.0 if dagger else 1.0
        for p in range(self.n_spatial):
            qml.RZ(sign * s, wires=self._alpha_wire(p))
            qml.RZ(-sign * s, wires=self._beta_wire(p))

    # ------------------------------ circuit ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
        """
        # prepare reference HF state
        self._prepare_hf()

        # unpack and apply layer by layer
        idx = 0
        for _layer in range(self.layers):
            # mixA
            betaA = []
            for _ in range(self.num_edges):
                if idx < len(params):
                    betaA.append(params[idx])
                idx += 1
            if betaA:
                self._apply_single_excitation_edges(betaA)

            # kicker (fixed small epsilon)
            if self.kicker_epsilon != 0.0:
                self._apply_kicker(self.kicker_epsilon)

            # PT (+kappa)
            kappa = []
            for _ in range(self.num_edges):
                if idx < len(params):
                    kappa.append(params[idx])
                idx += 1
            if kappa:
                self._apply_single_excitation_edges(kappa)

            # Stage A low-rank Jastrows
            for r in range(self.R1):
                theta1 = 0.0
                if idx < len(params):
                    theta1 = params[idx]
                idx += 1
                if r < len(self.modes_stage1):
                    self._apply_lowrank_jastrow(theta1, self.modes_stage1[r])

            # PT reflected (-lambda * kappa)
            if kappa and self.lambda_reflect != 0.0:
                kappa_reflected = [-(self.lambda_reflect) * a for a in kappa]
                self._apply_single_excitation_edges(kappa_reflected)

            # mixB
            betaB = []
            for _ in range(self.num_edges):
                if idx < len(params):
                    betaB.append(params[idx])
                idx += 1
            if betaB:
                self._apply_single_excitation_edges(betaB)

            # penalty zeta
            zeta = 0.0
            if idx < len(params):
                zeta = params[idx]
            idx += 1
            self._apply_penalty_zeta(zeta)

            # twist
            s_twist = 0.0
            if idx < len(params):
                s_twist = params[idx]
            idx += 1
            self._apply_twist(s_twist, dagger=False)

            # Stage B: second low-rank directions
            for r in range(self.R2):
                theta2 = 0.0
                if idx < len(params):
                    theta2 = params[idx]
                idx += 1
                if r < len(self.modes_stage2):
                    self._apply_lowrank_jastrow(theta2, self.modes_stage2[r])

            # Sparse residual pairs
            for _pair in range(self.num_sparse_pairs):
                phi = 0.0
                if idx < len(params):
                    phi = params[idx]
                idx += 1
                if _pair < len(self.S_pairs):
                    p, q = self.S_pairs[_pair]
                    self._apply_residual_pair(phi, p, q)

            # twist dagger
            self._apply_twist(s_twist, dagger=True)

        # n_params is enforced by __init__; params is expected to be of that length
        return None
