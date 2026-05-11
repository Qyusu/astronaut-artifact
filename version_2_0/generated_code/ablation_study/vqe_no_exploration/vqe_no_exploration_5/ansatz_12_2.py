from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class S2BE2JPGHybridCRU2(BaseVQEAnsatz):
    """S2-BE-2J-PG-HybridCRU2 ansatz (device/shot-aware hybrid low-rank + sparse Jastrow with mixers).

    Design summary:
    - Two Jastrow blocks (low-rank directions via DCT modes) plus sparse residual N_p N_q pairs.
    - Spin-symmetric, number-conserving mixers (SingleExcitation on alpha/beta in lockstep).
    - Auto-mode selects a high-accuracy configuration within simple device/shot/qubit budgets.

    Args:
        device: target quantum device wrapper
        hamiltonian: MolecularHamiltonian wrapper (use only provided getters)
        layers (int, optional): number of layers L. Default 3 (accuracy-oriented).
        R1 (int, optional): base low-rank directions for Jastrow block 1. Default 2.
        R2 (int, optional): base low-rank directions for Jastrow block 2. Default 1.
        M (int, optional): residual neighbor distance cap per orbital. Default 2.
        ring_topology (bool, optional): ring edges for mixers/selection if True, else open chain. Default True.
        auto_mode (bool, optional): enable simple device/shot-aware selection of (R1,R2,M). Default True.
        max_two_qubit_per_layer (int | None, optional): soft cap for 2-qubit gates/layer. Default None (auto).
        qubit_device_budget (int | None, optional): available device qubits for feasibility checks. Default None.
        swap_buffer_qubits (int, optional): reserved routing qubits in budget. Default 0.
        p_2q (float, optional): device two-qubit gate infidelity used for cost proxy. Default 3e-3.
        p_1q (float, optional): device one-qubit gate infidelity used for cost proxy. Default 3e-4.
        D_coh_layers (float, optional): coherence depth scale in 2q-layer equivalents. Default 500.0.
        w_depth (float, optional): weight for depth loss in cost proxy. Default 1.0.
        w_gate (float, optional): weight for gate loss in cost proxy. Default 1.0.
        eps_energy (float, optional): target energy precision (Ha) for shot penalty estimate. Default 5e-4.
        eta_shot (float, optional): shot penalty scaling. Default 1e-6.
        alpha_gates (float, optional): scale for raw 2q gate count in cost proxy. Default 1e-3.
        c_var (float, optional): variance proxy constant to estimate shots. Default 1.0.
        share_modes (bool, optional): reuse Stage-1 modes in Stage-2 offset when possible. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        R1: int = 2,
        R2: int = 1,
        M: int = 2,
        ring_topology: bool = True,
        auto_mode: bool = True,
        max_two_qubit_per_layer: int | None = None,
        qubit_device_budget: int | None = None,
        swap_buffer_qubits: int = 0,
        p_2q: float = 3e-3,
        p_1q: float = 3e-4,
        D_coh_layers: float = 500.0,
        w_depth: float = 1.0,
        w_gate: float = 1.0,
        eps_energy: float = 5e-4,
        eta_shot: float = 1e-6,
        alpha_gates: float = 1e-3,
        c_var: float = 1.0,
        share_modes: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # problem sizes (only via allowed getters)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orbitals // 2)
        self.nelec_total: int = int(self.hamiltonian.get_active_electrons())

        # hyperparameters
        self.layers = max(1, int(layers))
        self.base_R1 = max(0, int(R1))
        self.base_R2 = max(0, int(R2))
        self.base_M = max(0, int(M))
        self.ring_topology = bool(ring_topology)
        self.auto_mode = bool(auto_mode)
        self.share_modes = bool(share_modes)

        # device/shot cost parameters
        self.p_2q = float(p_2q)
        self.p_1q = float(p_1q)
        self.D_coh_layers = float(D_coh_layers)
        self.w_depth = float(w_depth)
        self.w_gate = float(w_gate)
        self.eps_energy = float(eps_energy)
        self.eta_shot = float(eta_shot)
        self.alpha_gates = float(alpha_gates)
        self.c_var = float(c_var)

        # budgets
        self.max_two_qubit_per_layer = None if max_two_qubit_per_layer is None else int(max_two_qubit_per_layer)
        self.qubit_device_budget = None if qubit_device_budget is None else int(qubit_device_budget)
        self.swap_buffer_qubits = int(swap_buffer_qubits)

        # connectivity and selections
        self.edges = self._build_edges(self.n_spatial, self.ring_topology)
        self.num_edges = len(self.edges)

        # choose configuration under auto-mode
        conf = self._select_configuration()
        self.R1 = conf["R1"]
        self.R2 = conf["R2"]
        self.M = conf["M"]

        # build residual pairs and low-rank modes for chosen configuration
        self.S_pairs = self._build_sparse_pairs(self.n_spatial, self.M)
        self.num_sparse_pairs = len(self.S_pairs)
        self.modes_stage1 = self._build_dct_modes(self.n_spatial, self.R1, start_k=0)
        self.modes_stage2 = self._build_dct_modes(
            self.n_spatial, self.R2, start_k=(self.R1 if self.share_modes else 0)
        )

        # parameter layout per layer (documented order):
        # [ mixA (num_edges), J1 thetas (R1), mixB (num_edges), J2 thetas (R2), zeta (1), residual pair phis (|S|) ]
        self.n_params_per_layer = self.num_edges + self.R1 + self.num_edges + self.R2 + 1 + self.num_sparse_pairs
        self.n_params = self.layers * self.n_params_per_layer

    # --------------------------- configuration helpers ---------------------------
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
        if n_spatial <= 1 or M <= 0:
            return []
        pairs: set[tuple[int, int]] = set()
        for m in range(1, M + 1):
            for p in range(n_spatial):
                q = (p + m) % n_spatial
                if p == q:
                    continue
                a, b = (p, q) if p < q else (q, p)
                pairs.add((a, b))
        return sorted(pairs)

    def _build_dct_modes(self, n: int, R: int, start_k: int = 0) -> list[list[float]]:
        if R <= 0 or n <= 0:
            return []
        modes: list[list[float]] = []
        for r in range(R):
            k = start_k + r
            vec: list[float] = []
            for p in range(n):
                if k == 0:
                    val = 1.0 / math.sqrt(n)
                else:
                    val = math.sqrt(2.0 / n) * math.cos(math.pi * (p + 0.5) * k / n)
                vec.append(val)
            modes.append(vec)
        return modes

    def _alpha_wire(self, p: int) -> int:
        return 2 * p

    def _beta_wire(self, p: int) -> int:
        return 2 * p + 1

    def _estimate_layer_cost(self, R1: int, R2: int, M: int) -> dict:
        # approximate counts for decision proxy
        nso = self.n_spin_orbitals
        # mixers: two SingleExcitations per edge (alpha+beta). Treat each as 2 CNOT-equivalents.
        twoq_mix_per_block = 2 * self.num_edges * 2
        # low-rank Jastrow ZZ pairs per direction ~ nso*(nso-1)/2
        twoq_j_per_dir = nso * (nso - 1) // 2
        twoq_j = (R1 + R2) * twoq_j_per_dir
        # residual pairs: each spatial pair -> 4 ZZ
        twoq_res = 4 * len(self._build_sparse_pairs(self.n_spatial, M))
        twoq_total = twoq_mix_per_block * 2 + twoq_j + twoq_res
        # depth proxy ~ mixers + R1 + R2 + residual shells
        depth = 2 + R1 + R2 + max(1, M)
        # gate-loss proxy
        g_loss = twoq_total * self.p_2q
        f_loss = 1.0 - math.exp(-depth / max(1e-9, self.D_coh_layers))
        L_mode = self.w_depth * f_loss + self.w_gate * g_loss
        # shot estimate (variance proxy scaled by #ZZ terms)
        var_proxy = self.c_var * (twoq_j + twoq_res + twoq_mix_per_block)
        s_energy = var_proxy / max(1e-16, self.eps_energy**2)
        shot_pen = self.eta_shot * s_energy
        C_err = self.alpha_gates * twoq_total + L_mode + shot_pen
        return {
            "twoq": twoq_total,
            "depth": depth,
            "L_mode": L_mode,
            "shot_pen": shot_pen,
            "C_err": C_err,
        }

    def _qubit_feasible(self, extra_ancillas: int) -> bool:
        if self.qubit_device_budget is None:
            return True
        needed = self.n_qubits + int(self.swap_buffer_qubits) + int(extra_ancillas)
        return needed <= self.qubit_device_budget

    def _select_configuration(self) -> dict:
        # candidate configs ordered by nominal accuracy
        cand = [
            {"R1": max(0, self.base_R1), "R2": max(0, self.base_R2), "M": max(0, self.base_M)},
            {"R1": max(0, self.base_R1), "R2": max(0, self.base_R2 - 1), "M": max(0, self.base_M)},
            {"R1": max(0, self.base_R1 - 1), "R2": max(0, self.base_R2), "M": max(0, self.base_M)},
            {"R1": max(0, self.base_R1 - 1), "R2": 0, "M": max(1, self.base_M - 1)},
            {"R1": 1 if self.base_R1 > 0 else 0, "R2": 0, "M": max(1, min(1, self.base_M))},
        ]
        # simple ancilla proxy for feasibility (ripple-like -> ~1)
        ancilla_proxy = 1
        best = None
        best_cost = float("inf")
        for cfg in cand:
            # qubit feasibility (conservative)
            if not self._qubit_feasible(extra_ancillas=ancilla_proxy):
                continue
            cost = self._estimate_layer_cost(cfg["R1"], cfg["R2"], cfg["M"]) if self.auto_mode else self._estimate_layer_cost(self.base_R1, self.base_R2, self.base_M)
            if self.max_two_qubit_per_layer is not None and cost["twoq"] > self.max_two_qubit_per_layer:
                continue
            if cost["C_err"] < best_cost:
                best_cost = cost["C_err"]
                best = cfg
            if not self.auto_mode:
                break
        if best is None:
            # fallback minimal config
            best = {"R1": min(1, self.base_R1), "R2": 0, "M": min(1, self.base_M) if self.base_M > 0 else 0}
        return best

    # --------------------------- building blocks ---------------------------
    def _prepare_hf(self) -> None:
        # closed-shell reference filling
        ne = max(0, int(self.nelec_total))
        n_doubly = min(self.n_spatial, ne // 2)
        for p in range(n_doubly):
            qml.PauliX(wires=self._alpha_wire(p))
            qml.PauliX(wires=self._beta_wire(p))
        if ne % 2 == 1 and n_doubly < self.n_spatial:
            qml.PauliX(wires=self._alpha_wire(n_doubly))

        
    def _apply_single_excitation_edges(self, angles: list[float]) -> None:
        for idx, (p, q) in enumerate(self.edges):
            if idx >= len(angles):
                break
            theta = angles[idx]
            qml.SingleExcitation(phi=theta, wires=[self._alpha_wire(p), self._alpha_wire(q)])
            qml.SingleExcitation(phi=theta, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _apply_lowrank_jastrow(self, theta: float, u_spatial: list[float]) -> None:
        if self.n_spatial == 0:
            return
        # build weights on spin orbitals
        w = [0.0] * self.n_spin_orbitals
        for p in range(self.n_spatial):
            w[self._alpha_wire(p)] = float(u_spatial[p])
            w[self._beta_wire(p)] = float(u_spatial[p])
        const_sum = float(sum(u_spatial))
        # linear Z terms: exp(i theta * const_sum * sum_j w_j Z_j) -> RZ(-2*...)
        for j in range(self.n_spin_orbitals):
            amp = -2.0 * theta * const_sum * w[j]
            qml.RZ(phi=amp, wires=j)
        # pair ZZ terms: IsingZZ with phi = theta * w_i * w_j
        for i in range(self.n_spin_orbitals):
            wi = w[i]
            if wi == 0.0:
                continue
            for j in range(i + 1, self.n_spin_orbitals):
                wj = w[j]
                if wj == 0.0:
                    continue
                phi_zz = theta * wi * wj
                qml.IsingZZ(phi=phi_zz, wires=[i, j])

    def _apply_residual_pair(self, phi: float, p: int, q: int) -> None:
        pa, pb = self._alpha_wire(p), self._beta_wire(p)
        qa, qb = self._alpha_wire(q), self._beta_wire(q)
        # single-Z components: RZ(-phi)
        qml.RZ(phi=-phi, wires=pa)
        qml.RZ(phi=-phi, wires=pb)
        qml.RZ(phi=-phi, wires=qa)
        qml.RZ(phi=-phi, wires=qb)
        # ZZ components: IsingZZ(phi_pair) with phi_pair = phi/2
        phi_pair = 0.5 * phi
        qml.IsingZZ(phi=phi_pair, wires=[pa, qa])
        qml.IsingZZ(phi=phi_pair, wires=[pa, qb])
        qml.IsingZZ(phi=phi_pair, wires=[pb, qa])
        qml.IsingZZ(phi=phi_pair, wires=[pb, qb])

    def _apply_penalty_zeta(self, zeta: float) -> None:
        # on-site pairing penalty: exp(-i zeta (N_p-1)^2) -> IsingZZ between (alpha,beta) with phi=zeta
        for p in range(self.n_spatial):
            qml.IsingZZ(phi=zeta, wires=[self._alpha_wire(p), self._beta_wire(p)])

    # ------------------------------ circuit ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Parameter order per layer:
        [ mixA (num_edges), J1 thetas (R1), mixB (num_edges), J2 thetas (R2), zeta (1), residual phis (|S|) ]
        """
        self._prepare_hf()

        idx = 0
        for _L in range(self.layers):
            # mixA
            betaA = []
            for _ in range(self.num_edges):
                if idx < len(params):
                    betaA.append(params[idx])
                idx += 1
            if betaA:
                self._apply_single_excitation_edges(betaA)

            # Jastrow block 1 (low-rank)
            for r in range(self.R1):
                theta1 = 0.0
                if idx < len(params):
                    theta1 = params[idx]
                idx += 1
                if r < len(self.modes_stage1):
                    self._apply_lowrank_jastrow(theta=theta1, u_spatial=self.modes_stage1[r])

            # mixB
            betaB = []
            for _ in range(self.num_edges):
                if idx < len(params):
                    betaB.append(params[idx])
                idx += 1
            if betaB:
                self._apply_single_excitation_edges(betaB)

            # Jastrow block 2 (low-rank)
            for r in range(self.R2):
                theta2 = 0.0
                if idx < len(params):
                    theta2 = params[idx]
                idx += 1
                if r < len(self.modes_stage2):
                    self._apply_lowrank_jastrow(theta=theta2, u_spatial=self.modes_stage2[r])

            # penalty zeta
            zeta = 0.0
            if idx < len(params):
                zeta = params[idx]
            idx += 1
            self._apply_penalty_zeta(zeta=zeta)

            # residual sparse pairs
            for k in range(self.num_sparse_pairs):
                phi = 0.0
                if idx < len(params):
                    phi = params[idx]
                idx += 1
                if k < len(self.S_pairs):
                    p, q = self.S_pairs[k]
                    self._apply_residual_pair(phi=phi, p=p, q=q)

        return None
