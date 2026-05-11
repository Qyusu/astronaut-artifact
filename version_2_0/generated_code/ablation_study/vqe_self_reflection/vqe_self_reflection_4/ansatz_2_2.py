from typing import List, Tuple, Optional, cast
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class OffsetEchoCASBrickworkLowOverheadPairHoppingAnsatz(BaseVQEAnsatz):
    """Offset-Echo CAS with Distance-Tied Brickwork and Low-Overhead Pair-Hopping
    (orbital-rotation dressing, topology pruning and layerwise Pareto selection)

    Fixed, number- and spin-conserving ansatz with:
    - Optional orbital-rotation dressing via sparse Givens on CAS + near-env
    - Distance-tied brickwork (Fiedler-ordered CAS chain)
    - Layer-1 non-echoed Exchange/Jastrow, then off-centered echoed micro-layers
    - Compact singlet pair-hopping
    - Sparse CAS–environment bridges with grouped parameters

    The structure is precomputed from the MolecularHamiltonian via allowed getters only.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian
        l_total: total micro-layers (>=1), includes the first non-echoed layer. Default 2
        d_max: max neighbor degree per CAS spatial orbital for E_CAS sparsification. Default 3
        d_orb: degree cap for orbital-rotation edges per CAS orbital. Default 2
        n_env_orb: number of near-environment orbitals per CAS orbital for orbital-rotation scope. Default 2
        prune_ratio: fraction of E_CAS edges kept after ranking (0<prune_ratio<=1). Default 1.0
        include_d2: force include distance class d=2 in brickwork. Default False
        auto_include_d2: automatically include d=2 if nearest-neighbor weight fraction f1<0.4. Default True
        s_theta: off-echo scaling for exchange angles in echoed layers (0.6..0.9 recommended). Default 0.85
        s_lambda: off-echo scaling for jastrow angles in echoed layers (0.6..0.9 recommended). Default 0.85
        k_pair_max: cap on number of pair-hopping geminals. Default 4
        bridges_on: enable CAS–environment bridges. Default True
        g_bridge: number of parameter groups for bridge angles (phi and mu each grouped). Default 3
        use_orbital_rotation_gates: if True, implement U_orb with qml.OrbitalRotation gates; if False, skip.
            Default True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        l_total: int = 2,
        d_max: int = 3,
        d_orb: int = 2,
        n_env_orb: int = 2,
        prune_ratio: float = 1.0,
        include_d2: bool = False,
        auto_include_d2: bool = True,
        s_theta: float = 0.85,
        s_lambda: float = 0.85,
        k_pair_max: int = 4,
        bridges_on: bool = True,
        g_bridge: int = 3,
        use_orbital_rotation_gates: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed accessors only
        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        try:
            n_so = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            n_so = 0
        if n_so <= 0:
            n_so = int(self.hamiltonian.get_spin_orbitals())
        if n_so <= 0:
            n_so = self.n_qubits
        self.n_spin_orbitals = n_so
        self.n_spatial_orbitals = max(1, self.n_spin_orbitals // 2)

        try:
            n_el = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_el = 0
        if n_el <= 0:
            n_el = int(self.hamiltonian.get_electrons())
        self.n_electrons = n_el

        try:
            n_act_orb = int(self.hamiltonian.get_active_orbitals())
        except Exception:
            n_act_orb = 0
        if n_act_orb <= 0:
            n_act_orb = min(16, max(4, math.ceil(0.6 * self.n_spatial_orbitals)))
            n_act_orb = min(n_act_orb, self.n_spatial_orbitals)
        self.m_cas = max(1, min(n_act_orb, self.n_spatial_orbitals))

        # Hyperparameters
        self.l_total = max(1, int(l_total))
        self.d_max = max(1, int(d_max))
        self.d_orb = max(0, int(d_orb))
        self.n_env_orb = max(0, int(n_env_orb))
        self.prune_ratio = float(max(0.0, min(1.0, prune_ratio))) if prune_ratio > 0 else 1.0
        self.include_d2 = bool(include_d2)
        self.auto_include_d2 = bool(auto_include_d2)
        self.s_theta = float(s_theta)
        self.s_lambda = float(s_lambda)
        self.k_pair_max = max(0, int(k_pair_max))
        self.bridges_on = bool(bridges_on)
        self.g_bridge = max(1, int(g_bridge))
        self.use_orbital_rotation_gates = bool(use_orbital_rotation_gates)

        # Precompute topology
        self._prepare_topology()

        # Parameter count
        n_orb = len(self.edges_orb) if self.use_orbital_rotation_gates else 0
        n_brick = self.brick_param_count
        n_edges = len(self.edges_cas)
        n_echo_layers = max(0, self.l_total - 1)
        n_pair = len(self.pair_geminals)
        n_bridge_groups = 2 * self.g_bridge if (self.bridges_on and len(self.bridge_edges) > 0) else 0

        self.n_params = (
            n_orb
            + n_brick
            + 2 * n_edges  # layer-1: exchange + jastrow
            + n_echo_layers * 2 * n_edges  # echoed layers (forward angles reused in echo)
            + n_pair
            + n_bridge_groups
        )

    # -------------------- index helpers --------------------
    @staticmethod
    def _alpha(p: int) -> int:
        return 2 * p

    @staticmethod
    def _beta(p: int) -> int:
        return 2 * p + 1

    # -------------------- topology construction --------------------
    def _weights_matrix(self, m: int) -> np.ndarray:
        # Practical surrogate: stronger near-neighbour coupling
        W = np.zeros((m, m), dtype=float)
        for i in range(m):
            for j in range(i + 1, m):
                W[i, j] = 1.0 / (1.0 + abs(i - j))
                W[j, i] = W[i, j]
        return W

    @staticmethod
    def _fiedler_order(W: np.ndarray) -> List[int]:
        m = W.shape[0]
        if m <= 2:
            return list(range(m))
        D = np.diag(W.sum(axis=1))
        L = D - W
        # Eigen-decomposition of symmetric Laplacian
        vals, vecs = np.linalg.eigh(L)
        # Second smallest eigenvalue/vector
        idx = np.argsort(vals)
        fiedler_vec = vecs[:, idx[1]] if len(idx) > 1 else np.arange(m)
        order = list(np.argsort(fiedler_vec))
        return order

    def _prepare_topology(self) -> None:
        # CAS and environment spatial indices
        self.cas_orbs: List[int] = list(range(self.m_cas))
        self.env_orbs: List[int] = list(range(self.m_cas, self.n_spatial_orbitals))

        # Build weight matrix and Fiedler order for CAS
        W = self._weights_matrix(self.m_cas)
        order = self._fiedler_order(W)
        self.cas_order: List[int] = order

        # Diagnostic f1 (nearest-neighbour weight fraction in the order)
        denom = np.sum(np.triu(W, k=1)) + 1e-12
        nn_sum = 0.0
        for k in range(len(order) - 1):
            i, j = order[k], order[k + 1]
            nn_sum += W[i, j]
        f1 = float(nn_sum / denom)

        # Auto-adjustments
        use_d2 = self.include_d2 or (self.auto_include_d2 and (f1 < 0.4))
        if f1 < 0.4 and self.d_max < 4:
            self.d_max = 4
        self.use_d2 = use_d2

        # Orbital-rotation edges E_orb (CAS neighbors + near env), degree-capped
        self.edges_orb: List[Tuple[int, int]] = []
        if self.d_orb > 0 and (self.use_orbital_rotation_gates):
            deg = {p: 0 for p in self.cas_orbs}
            # CAS-CAS neighbours along Fiedler order
            for k in range(len(order) - 1):
                p, q = order[k], order[k + 1]
                if deg[p] < self.d_orb and deg[q] < self.d_orb:
                    self.edges_orb.append((p, q))
                    deg[p] += 1
                    deg[q] += 1
            # CAS with near-env
            if self.n_env_orb > 0 and len(self.env_orbs) > 0:
                near_env = self.env_orbs[: self.n_env_orb]
                for p in order:
                    for e in near_env:
                        if deg[p] < self.d_orb:
                            self.edges_orb.append((p, e))
                            deg[p] += 1
                        else:
                            break

        # Brickwork parameter count: d=1 has two tied angles (even-odd, odd-even); d=2 adds one
        self.brick_param_count = 2 + (1 if self.use_d2 else 0)

        # E_CAS edges with degree cap and optional pruning
        ranked_pairs: List[Tuple[int, int, float]] = []
        for i in range(self.m_cas):
            for j in range(i + 1, self.m_cas):
                ranked_pairs.append((i, j, W[i, j]))
        ranked_pairs.sort(key=lambda x: x[2], reverse=True)
        deg_ec = {p: 0 for p in self.cas_orbs}
        edges: List[Tuple[int, int]] = []
        for (i, j, _) in ranked_pairs:
            if deg_ec[i] < self.d_max and deg_ec[j] < self.d_max:
                edges.append((i, j))
                deg_ec[i] += 1
                deg_ec[j] += 1
        keep = max(0, int(math.floor(self.prune_ratio * len(edges)))) if len(edges) > 0 else 0
        self.edges_cas: List[Tuple[int, int]] = edges[:keep] if keep > 0 else edges

        # Pair-hopping geminals (occ->virt within CAS primarily)
        self.pair_geminals: List[Tuple[int, int]] = []
        occ_spatial = min(self.n_electrons // 2, self.n_spatial_orbitals)
        occ_cas = list(range(min(occ_spatial, self.m_cas)))
        virt_cas = list(range(min(occ_spatial, self.m_cas), self.m_cas))
        k_pair_target = min(self.k_pair_max, max(0, math.ceil(self.m_cas / 3)))
        for i in reversed(occ_cas):
            for a in virt_cas:
                if len(self.pair_geminals) < k_pair_target:
                    self.pair_geminals.append((i, a))
        # If short, augment with env virtuals
        if len(self.pair_geminals) < k_pair_target:
            need = k_pair_target - len(self.pair_geminals)
            added = 0
            for i in reversed(occ_cas):
                for a in self.env_orbs:
                    if added >= need:
                        break
                    self.pair_geminals.append((i, a))
                    added += 1
                if added >= need:
                    break

        # CAS–Env bridges (sparse, grouped)
        self.bridge_edges: List[Tuple[int, int]] = []
        self.bridge_groups: List[int] = []
        if self.bridges_on and len(self.env_orbs) > 0 and len(self.cas_orbs) > 0:
            cap = min(2 * self.m_cas, len(self.cas_orbs) * len(self.env_orbs))
            # simple ranking by proximity of indices (as surrogate)
            pairs: List[Tuple[int, int]] = []
            for p in self.cas_orbs:
                for e in self.env_orbs:
                    pairs.append((p, e))
            # sort by |e - p| ascending (surrogate for strong coupling)
            pairs.sort(key=lambda pe: abs(pe[1] - pe[0]))
            self.bridge_edges = pairs[:cap]
            for idx, _ in enumerate(self.bridge_edges):
                self.bridge_groups.append(idx % self.g_bridge)

    # -------------------- gate primitives --------------------
    def _apply_xy_exchange(self, theta: float, p: int, q: int) -> None:
        # qml.IsingXY implements exp(+i phi/4 (XX+YY)); choose phi = -2*theta
        phi = -2.0 * theta
        qml.IsingXY(phi=phi, wires=[self._alpha(p), self._alpha(q)])
        qml.IsingXY(phi=phi, wires=[self._beta(p), self._beta(q)])

    def _apply_jastrow(self, lam: float, p: int, q: int) -> None:
        # Implement exp(-i lam/4 (Zpα+Zpβ)(Zqα+Zqβ)) via 4 IsingZZ each with phi = lam/2
        zphi = lam / 2.0
        qml.IsingZZ(phi=zphi, wires=[self._alpha(p), self._alpha(q)])
        qml.IsingZZ(phi=zphi, wires=[self._alpha(p), self._beta(q)])
        qml.IsingZZ(phi=zphi, wires=[self._beta(p), self._alpha(q)])
        qml.IsingZZ(phi=zphi, wires=[self._beta(p), self._beta(q)])

    def _apply_orbital_rotation(self, alpha: float, p: int, q: int) -> None:
        qml.OrbitalRotation(phi=alpha, wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)])

    def _apply_brickwork_d1(self, theta1: float, theta2: float) -> None:
        # even-odd along Fiedler order
        for idx in range(0, len(self.cas_order) - 1, 2):
            p = self.cas_order[idx]
            q = self.cas_order[idx + 1]
            self._apply_xy_exchange(theta=theta1, p=p, q=q)
        # odd-even
        for idx in range(1, len(self.cas_order) - 1, 2):
            p = self.cas_order[idx]
            q = self.cas_order[idx + 1]
            self._apply_xy_exchange(theta=theta2, p=p, q=q)

    def _apply_brickwork_d2(self, theta: float) -> None:
        if len(self.cas_order) < 3:
            return
        for idx in range(0, len(self.cas_order) - 2):
            p = self.cas_order[idx]
            q = self.cas_order[idx + 2]
            self._apply_xy_exchange(theta=theta, p=p, q=q)

    # -------------------- circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Ansatz circuit. Parameters are consumed in a fixed order as computed in __init__.
        No measurements here.
        """
        # Prepare RHF reference state in interleaved spin ordering
        occ_spatial = min(self.n_electrons // 2, self.n_spatial_orbitals)
        occ_bits = np.zeros(self.n_qubits, dtype=int)
        for s in range(occ_spatial):
            a = self._alpha(s)
            b = self._beta(s)
            if a < self.n_qubits:
                occ_bits[a] = 1
            if b < self.n_qubits:
                occ_bits[b] = 1
        qml.BasisState(state=qml.numpy.array(occ_bits, requires_grad=False), wires=list(range(self.n_qubits)))

        t = 0

        # 1) Orbital-rotation dressing (optional)
        if self.use_orbital_rotation_gates:
            for (p, q) in self.edges_orb:
                self._apply_orbital_rotation(alpha=params[t], p=p, q=q)
                t += 1

        # 2) Brickwork Givens (distance-tied)
        # d=1 two sublayers
        if self.brick_param_count >= 2:
            theta1 = params[t]
            theta2 = params[t + 1]
            t += 2
            self._apply_brickwork_d1(theta1=theta1, theta2=theta2)
        # optional d=2 single parameter
        if self.brick_param_count == 3:
            theta_d2 = params[t]
            t += 1
            self._apply_brickwork_d2(theta=theta_d2)

        # 3) Layer-1 non-echoed exchange and Jastrow over E_CAS
        for (p, q) in self.edges_cas:
            self._apply_xy_exchange(theta=params[t], p=p, q=q)
            t += 1
        for (p, q) in self.edges_cas:
            self._apply_jastrow(lam=params[t], p=p, q=q)
            t += 1

        # 4) Off-centered echoed micro-layers ℓ=2..L_total
        for _ in range(max(0, self.l_total - 1)):
            # Store angles to reuse in echo with scaling
            thetas_layer: List[float] = []
            lambdas_layer: List[float] = []
            # forward exchange
            for (p, q) in self.edges_cas:
                theta_val = params[t]
                thetas_layer.append(theta_val)
                self._apply_xy_exchange(theta=theta_val, p=p, q=q)
                t += 1
            # forward jastrow
            for (p, q) in self.edges_cas:
                lam_val = params[t]
                lambdas_layer.append(lam_val)
                self._apply_jastrow(lam=lam_val, p=p, q=q)
                t += 1
            # echo (inverse with off-centered scaling)
            for idx, (p, q) in enumerate(self.edges_cas):
                self._apply_xy_exchange(theta=-(self.s_theta * thetas_layer[idx]), p=p, q=q)
            for idx, (p, q) in enumerate(self.edges_cas):
                self._apply_jastrow(lam=-(self.s_lambda * lambdas_layer[idx]), p=p, q=q)

        # 5) Compact singlet pair-hopping
        for (i, a) in self.pair_geminals:
            qml.DoubleExcitation(phi=params[t], wires=[self._alpha(i), self._beta(i), self._alpha(a), self._beta(a)])
            t += 1

        # 6) Sparse CAS–Env bridges (grouped parameters)
        if self.bridges_on and len(self.bridge_edges) > 0:
            # group-wise phi, then mu
            phi_by_group: List[float] = []
            for _ in range(self.g_bridge):
                phi_by_group.append(params[t])
                t += 1
            mu_by_group: List[float] = []
            for _ in range(self.g_bridge):
                mu_by_group.append(params[t])
                t += 1
            for (edge, g) in zip(self.bridge_edges, self.bridge_groups):
                p, e = edge
                self._apply_xy_exchange(theta=phi_by_group[g], p=p, q=e)
                self._apply_jastrow(lam=mu_by_group[g], p=p, q=e)
        # end of circuit
