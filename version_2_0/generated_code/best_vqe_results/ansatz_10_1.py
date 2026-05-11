from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import warnings
from typing import Any

# Suppress NumPy 2.0 __array_wrap__ deprecation warnings from upstream libraries
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message="__array_wrap__ must accept context and return_scalar arguments",
)


class SAGARAJBondPiK2PalUT(BaseVQEAnsatz):
    """SAGA-RAJ-Bond-π-K2-Pal-UT ansatz (mapping-cost-aware skeleton, polar-reparam factors).

    This implementation adapts to the Hamiltonian's number of qubits and electrons.
    It prepares an HF reference and applies L layers composed of:
      - per-qubit RZ phases
      - number-conserving mixers on occupied and virtual sub-registers
      - matched occ→vir single-excitation ring
      - bond and pi coupling blocks
      - a low-rank factor block with polar reparameterization (smooth, soft-gated)
      - a ZZ Jastrow block
      - near/far occ-centered couplings
      - echoed occ/vir mixers

    Continuous factor columns are implemented via polar decomposition with softplus scaling and sigmoid gates.

    Hyperparameters have robust defaults.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        r_max: int = 3,
        k2_degree: int = 2,
        use_polar: bool = True,
        delta_polar: float = 1e-8,
        epsilon_scale: float = 1e-6,
        soft_gate_init_seeded: float = 3.0,
        soft_gate_init_extra: float = -4.0,
        beta_init: float = 0.2,
        include_jastrow: bool = True,
        include_pairmatch: bool = True,
        include_pi: bool = True,
        include_bonds: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        # Register sizes
        self.n_qubits = self.hamiltonian.get_n_qubits()
        # Active electrons (fallback to total electrons if zero or greater than n_qubits)
        ne_act = int(self.hamiltonian.get_active_electrons())
        if ne_act <= 0 or ne_act > self.n_qubits:
            ne_act = int(self.hamiltonian.get_electrons())
        self.n_elec = max(0, min(self.n_qubits, ne_act))

        # Hyperparameters
        self.layers = max(1, int(layers))
        self.r_max = max(1, int(r_max))
        self.k2_degree = max(1, int(k2_degree))
        self.use_polar = bool(use_polar)
        self.delta_polar = float(delta_polar)
        self.epsilon_scale = float(epsilon_scale)
        self.soft_gate_init_seeded = float(soft_gate_init_seeded)
        self.soft_gate_init_extra = float(soft_gate_init_extra)
        self.beta_init = float(beta_init)
        self.include_jastrow = bool(include_jastrow)
        self.include_pairmatch = bool(include_pairmatch)
        self.include_pi = bool(include_pi)
        self.include_bonds = bool(include_bonds)

        # Partition into occupied and virtual indices for HF reference
        self.occ_wires = list(range(self.n_elec))
        self.vir_wires = list(range(self.n_elec, self.n_qubits))
        self.n_occ = len(self.occ_wires)
        self.n_vir = len(self.vir_wires)

        # Sets used across layers (size-adaptive, geometry-agnostic defaults)
        # Matched occ->vir pairs (pair up to min(n_occ, n_vir))
        n_match = min(self.n_occ, self.n_vir)
        self.match_pairs: List[Tuple[int, int]] = [
            (self.occ_wires[p], self.vir_wires[p]) for p in range(n_match)
        ]
        # Bond edges: disjoint nearest-neighbor pairs (even-odd)
        self.bond_edges: List[Tuple[int, int]] = [
            (2 * k, 2 * k + 1) for k in range(self.n_qubits // 2)
        ]
        # Pi edges: second neighbors along line
        self.pi_edges: List[Tuple[int, int]] = [
            (i, i + 2) for i in range(max(0, self.n_qubits - 2)) if i + 2 < self.n_qubits
        ]
        # Graph G (degree up to k2 on linear topology). Base with nearest neighbors
        base_chain = [(i, i + 1) for i in range(max(0, self.n_qubits - 1)) if i + 1 < self.n_qubits]
        if self.k2_degree <= 1 or self.n_qubits < 2:
            self.G_edges = base_chain
        else:
            # Add next-nearest as needed up to degree 2
            nn2 = [(i, i + 2) for i in range(max(0, self.n_qubits - 2)) if i + 2 < self.n_qubits]
            if self.k2_degree >= 2:
                self.G_edges = base_chain + nn2
            else:
                self.G_edges = base_chain
        # T edges for ZZ reuse G by default
        self.T_edges = list(self.G_edges)

        # Near/Far sets for each occupied p
        self.near_map = {}
        self.far_map = {}
        for p in self.occ_wires:
            near = []
            far = []
            for q in (p - 1, p + 1):
                if 0 <= q < self.n_qubits and q != p:
                    near.append(q)
            for q in (p - 2, p + 2):
                if 0 <= q < self.n_qubits and q != p:
                    far.append(q)
            self.near_map[p] = near
            self.far_map[p] = far
        self.w_near = 1.0
        self.w_far = 0.5

        # Count parameters per layer
        n = self.n_qubits
        b_count = len(self.bond_edges) if self.include_bonds else 0
        n_match_count = len(self.match_pairs) if self.include_pairmatch else 0
        pi_count = 1 if self.include_pi and len(self.pi_edges) > 0 else 0  # shared angle
        factor_count = n * self.r_max + 3 * self.r_max + self.r_max  # A (n*r) + beta(r) + rho(r) + gamma_k(r)
        jastrow_count = 1 if self.include_jastrow and len(self.T_edges) > 0 else 0
        nearfar_count = self.n_occ + 2  # g_p per occ + gamma_near + gamma_far
        # RZ per wire + gamma_occ + gamma_vir + match + bonds + pi + factor + jastrow + near/far
        per_layer = n + 2 + n_match_count + b_count + pi_count + factor_count + jastrow_count + nearfar_count
        self.n_params = self.layers * per_layer

    def _sigmoid(self, x):
        return 1.0 / (1.0 + qml.numpy.exp(-x))

    def _softplus(self, x):
        return qml.numpy.log1p(qml.numpy.exp(x))

    def _polar_U(self, A, delta):
        # Thin polar for A (n x r). U = A (A^T A + delta I)^{-1/2}
        qnp = qml.numpy
        r = A.shape[1]
        AtA = qnp.matmul(A.T, A)
        G = AtA + delta * qnp.eye(r)
        # symmetric eigendecomposition
        evals, evecs = qnp.linalg.eigh(G)
        inv_sqrt = evecs @ qnp.diag(1.0 / qnp.sqrt(evals)) @ evecs.T
        U = A @ inv_sqrt
        return U

    def _apply_occ_vir_mixers(self, gamma_occ: Any, gamma_vir: Any) -> None:
        # Mix occupied neighbors
        if self.n_occ >= 2:
            for i in range(self.n_occ - 1):
                qml.SingleExcitation(phi=gamma_occ, wires=[self.occ_wires[i], self.occ_wires[i + 1]])
        # Mix virtual neighbors
        if self.n_vir >= 2:
            for i in range(self.n_vir - 1):
                qml.SingleExcitation(phi=gamma_vir, wires=[self.vir_wires[i], self.vir_wires[i + 1]])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA-RAJ-Bond-π-K2-Pal-UT ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Note: do not reassign or modify 'params'.
        """
        qnp = qml.numpy
        # 1) HF reference state (X on occupied wires)
        for w in self.occ_wires:
            qml.PauliX(wires=w)

        # Unpack per-layer parameter segments
        n = self.n_qubits
        b_edges = self.bond_edges if self.include_bonds else []
        match_pairs = self.match_pairs if self.include_pairmatch else []
        pi_edges = self.pi_edges if self.include_pi else []
        G_edges = self.G_edges
        T_edges = self.T_edges if self.include_jastrow else []

        idx = 0
        for _ in range(self.layers):
            # Per-wire RZ phases
            phis = params[idx : idx + n]
            idx += n
            for w in range(n):
                qml.RZ(phi=phis[w], wires=w)

            # Occ/Vir mixers (half before, half after echo) - we pass half angles here and later
            gamma_occ_half = 0.5 * params[idx]
            gamma_vir_half = 0.5 * params[idx + 1]
            idx += 2
            self._apply_occ_vir_mixers(gamma_occ=gamma_occ_half, gamma_vir=gamma_vir_half)

            # Matched occ→vir excitations
            for (p, q) in match_pairs:
                theta_p = params[idx]
                idx += 1
                qml.SingleExcitation(phi=theta_p, wires=[p, q])

            # Bond block
            for (u, v) in b_edges:
                theta_b = params[idx]
                idx += 1
                qml.SingleExcitation(phi=theta_b, wires=[u, v])

            # Pi block (shared angle per layer)
            if len(pi_edges) > 0:
                gamma_pi = params[idx]
                idx += 1
                for (u, v) in pi_edges:
                    qml.SingleExcitation(phi=gamma_pi, wires=[u, v])

            # Low-rank factor block with polar reparam
            # A (n x r), beta (r), rho (r), gamma_k (r)
            r = self.r_max
            A_flat = params[idx : idx + n * r]
            idx += n * r
            A = qnp.reshape(A_flat, (n, r))
            beta = params[idx : idx + r]
            idx += r
            rho = params[idx : idx + r]
            idx += r
            gamma_k = params[idx : idx + r]
            idx += r

            if self.use_polar:
                U = self._polar_U(A=A, delta=self.delta_polar)
            else:
                # QR fallback with small smoothing on sign via tanh; keep it simple
                # A = Q R, take Q columns
                Q, R = qnp.linalg.qr(A)
                # Smooth sign correction on diag(R)
                s = qnp.tanh(qnp.clip(qnp.diag(R), -1e6, 1e6) / 1e-6)
                U = Q * s

            # Softplus scales and sigmoid gates
            gam = self._softplus(beta)
            gam_norm = gam / (qnp.mean(gam) + self.epsilon_scale)
            alpha_gate = self._sigmoid(rho)
            # s_eff columns: n x r
            s_eff = U * (gam_norm * alpha_gate)

            # Apply factorized angles on edges in G
            # angle(u,v) = sum_k gamma_k * s_eff[u,k] * s_eff[v,k]
            # Vectorized compute per edge
            for (u, v) in G_edges:
                suv = qnp.sum(gamma_k * s_eff[u, :] * s_eff[v, :])
                qml.SingleExcitation(phi=suv, wires=[u, v])

            # ZZ Jastrow on T
            if len(T_edges) > 0:
                zeta = params[idx]
                idx += 1
                for (u, v) in T_edges:
                    qml.IsingZZ(theta=zeta, wires=[u, v])

            # Near/Far occ-centered couplings
            # g_p per occupied + shared gamma_near, gamma_far
            g_p = params[idx : idx + self.n_occ]
            idx += self.n_occ
            gamma_near = params[idx]
            gamma_far = params[idx + 1]
            idx += 2
            for j, p in enumerate(self.occ_wires):
                gp = g_p[j]
                if self.near_map[p]:
                    for q in self.near_map[p]:
                        qml.SingleExcitation(phi=gp * gamma_near * self.w_near, wires=[p, q])
                if self.far_map[p]:
                    for q in self.far_map[p]:
                        qml.SingleExcitation(phi=gp * gamma_far * self.w_far, wires=[p, q])

            # Echoed occ/vir mixers (second half)
            self._apply_occ_vir_mixers(gamma_occ=gamma_occ_half, gamma_vir=gamma_vir_half)

        # End of ansatz (no measurements here)
        return None
