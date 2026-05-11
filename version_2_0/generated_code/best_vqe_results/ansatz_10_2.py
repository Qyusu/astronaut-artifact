from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress NumPy 2.0 __array_wrap__ deprecation warnings from autograd wrappers
warnings.filterwarnings(
    "ignore", category=DeprecationWarning, message=r".*__array_wrap__.*return_scalar.*"
)


class SAGARAJGBondK2PalUT(BaseVQEAnsatz):
    """SAGA-RAJ-GG-Bond-K2-Pal-UT ansatz (symmetry-secure, robustified, compilation-prescriptive).

    Hardware- and size-adaptive, JW (spin-interleaved) oriented, with polar-reparameterized
    factor columns and soft gating. Builds blocks per layer:
      - per-qubit RZ phases
      - number-conserving mixers on occupied/virtual sub-registers (echoed)
      - backbone SingleExcitation ring (shared angle)
      - bond-local pair block (FermionicDoubleExcitation on spatial-neighbor pairs)
      - factorized pair-generator block using polar reparameterization on spatial graph G (K2)
      - ZZ Jastrow (shared angle)

    Defaults target stable, accurate runs out-of-the-box.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        r_max: int = 2,
        k2_degree: int = 2,
        use_polar: bool = True,
        delta_polar: float = 1e-8,
        epsilon_scale: float = 1e-6,
        include_backbone: bool = True,
        include_bonds: bool = True,
        include_jastrow: bool = True,
        mapping_mode: str = "jw",
        tau_reuse: float = 0.85,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Register sizes
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.layers = max(1, int(layers))
        self.r_max = max(1, int(r_max))
        self.k2_degree = max(1, int(k2_degree))
        self.use_polar = bool(use_polar)
        self.delta_polar = float(delta_polar)
        self.epsilon_scale = float(epsilon_scale)
        self.include_backbone = bool(include_backbone)
        self.include_bonds = bool(include_bonds)
        self.include_jastrow = bool(include_jastrow)
        self.mapping_mode = mapping_mode.lower()  # 'jw' (default) or 'bk'
        self.tau_reuse = float(tau_reuse)

        # Electron count (active if provided), cap to available qubits
        ne_act = int(self.hamiltonian.get_active_electrons())
        if ne_act <= 0 or ne_act > self.n_qubits:
            ne_act = int(self.hamiltonian.get_electrons())
        self.n_elec = max(0, min(self.n_qubits, ne_act))

        # Spin-orbital interpretation (spin-interleaved assumed): spatial orbitals count
        self.n_spatial = max(1, self.n_qubits // 2)

        # HF reference partition
        self.occ_wires = list(range(self.n_elec))
        self.vir_wires = list(range(self.n_elec, self.n_qubits))
        self.n_occ = len(self.occ_wires)
        self.n_vir = len(self.vir_wires)

        # Helper to map spatial orbital index -> (up, down) spin wires under spin-interleaved order
        # up = 2*p, down = 2*p+1 (bounds-checked in circuit)

        # Backbone edges on qubit chain
        self.backbone_edges: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(max(0, self.n_qubits - 1)) if i + 1 < self.n_qubits
        ]

        # Bond edges on spatial chain: disjoint even-odd neighbor pairs
        self.bond_edges_spatial: List[Tuple[int, int]] = [
            (p, p + 1) for p in range(0, max(0, self.n_spatial - 1), 2) if p + 1 < self.n_spatial
        ]

        # Graph G over spatial orbitals with degree up to k2 (nearest + next-nearest)
        G1 = [(p, p + 1) for p in range(max(0, self.n_spatial - 1)) if p + 1 < self.n_spatial]
        if self.k2_degree >= 2:
            G2 = [(p, p + 2) for p in range(max(0, self.n_spatial - 2)) if p + 2 < self.n_spatial]
        else:
            G2 = []
        self.G_edges_spatial: List[Tuple[int, int]] = G1 + G2

        # ZZ Jastrow edges on qubit chain
        self.T_edges_qubit: List[Tuple[int, int]] = list(self.backbone_edges)

        # Parameter count per layer
        n = self.n_qubits
        r = self.r_max
        bonds_count = len(self.bond_edges_spatial) if self.include_bonds else 0
        backbone_count = 1 if self.include_backbone and len(self.backbone_edges) > 0 else 0
        jastrow_count = 1 if self.include_jastrow and len(self.T_edges_qubit) > 0 else 0
        factor_count = self.n_spatial * r + 3 * r  # A(n_sp*r) + beta(r) + rho(r) + gamma_k(r)
        per_layer = n + 2 + backbone_count + bonds_count + factor_count + jastrow_count
        self.n_params = self.layers * per_layer

    def _sigmoid(self, x):
        return 1.0 / (1.0 + qml.numpy.exp(-x))

    def _softplus(self, x):
        return qml.numpy.log1p(qml.numpy.exp(x))

    def _polar_U(self, A, delta):
        # Thin polar factor: U = A (A^T A + delta I)^{-1/2}
        qnp = qml.numpy
        r = A.shape[1]
        AtA = qnp.matmul(A.T, A)
        G = AtA + delta * qnp.eye(r)
        evals, evecs = qnp.linalg.eigh(G)
        inv_sqrt = evecs @ qnp.diag(1.0 / qnp.sqrt(evals)) @ evecs.T
        return A @ inv_sqrt

    def _apply_occ_vir_mixers(self, gamma_occ, gamma_vir) -> None:
        # Mix within occupied sub-register
        if self.n_occ >= 2:
            for i in range(self.n_occ - 1):
                qml.SingleExcitation(phi=gamma_occ, wires=[self.occ_wires[i], self.occ_wires[i + 1]])
        # Mix within virtual sub-register
        if self.n_vir >= 2:
            for i in range(self.n_vir - 1):
                qml.SingleExcitation(phi=gamma_vir, wires=[self.vir_wires[i], self.vir_wires[i + 1]])

    def _sp_wires(self, p: int) -> Tuple[int, int]:
        up = 2 * p
        down = up + 1
        return up, down

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA-RAJ-GG-Bond-K2-Pal-UT ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
        """
        qnp = qml.numpy

        # HF reference (fill lowest n_elec spin orbitals)
        for w in self.occ_wires:
            qml.PauliX(wires=w)

        n = self.n_qubits
        r = self.r_max
        idx = 0

        for _ in range(self.layers):
            # Per-qubit phases
            phis = params[idx : idx + n]
            idx += n
            for w in range(n):
                qml.RZ(phi=phis[w], wires=w)

            # Echoed mixers: apply half before and half after blocks
            gamma_occ_half = 0.5 * params[idx]
            gamma_vir_half = 0.5 * params[idx + 1]
            idx += 2
            self._apply_occ_vir_mixers(gamma_occ=gamma_occ_half, gamma_vir=gamma_vir_half)

            # Backbone block (shared angle)
            if self.include_backbone and len(self.backbone_edges) > 0:
                theta_back = params[idx]
                idx += 1
                for (u, v) in self.backbone_edges:
                    qml.SingleExcitation(phi=theta_back, wires=[u, v])

            # Bond-local pair block (spatial even-odd neighbors)
            if self.include_bonds:
                for (p, q) in self.bond_edges_spatial:
                    theta_b = params[idx]
                    idx += 1
                    pu, pd = self._sp_wires(p)
                    qu, qd = self._sp_wires(q)
                    if qu < n and qd < n and pu < n and pd < n:
                        qml.FermionicDoubleExcitation(
                            weight=theta_b, wires1=[pu, pd], wires2=[qu, qd]
                        )

            # Factorized pair-generator block with polar reparam
            # A (n_spatial x r), beta(r), rho(r), gamma_k(r)
            A_flat = params[idx : idx + self.n_spatial * r]
            idx += self.n_spatial * r
            A = qnp.reshape(A_flat, (self.n_spatial, r))
            beta = params[idx : idx + r]
            idx += r
            rho = params[idx : idx + r]
            idx += r
            gamma_k = params[idx : idx + r]
            idx += r

            if self.use_polar:
                U = self._polar_U(A=A, delta=self.delta_polar)
            else:
                # QR fallback
                Q, _ = qnp.linalg.qr(A)
                U = Q

            gam = self._softplus(beta)
            gam_norm = gam / (qnp.mean(gam) + self.epsilon_scale)
            alpha_gate = self._sigmoid(rho)
            s_eff = U * (gam_norm * alpha_gate)

            for (p, q) in self.G_edges_spatial:
                pu, pd = self._sp_wires(p)
                qu, qd = self._sp_wires(q)
                if qu < n and qd < n and pu < n and pd < n:
                    angle = qnp.sum(gamma_k * s_eff[p, :] * s_eff[q, :])
                    qml.FermionicDoubleExcitation(
                        weight=angle, wires1=[pu, pd], wires2=[qu, qd]
                    )

            # ZZ Jastrow (shared)
            if self.include_jastrow and len(self.T_edges_qubit) > 0:
                zeta = params[idx]
                idx += 1
                for (u, v) in self.T_edges_qubit:
                    qml.IsingZZ(phi=zeta, wires=[u, v])

            # Echoed mixers (second half)
            self._apply_occ_vir_mixers(gamma_occ=gamma_occ_half, gamma_vir=gamma_vir_half)

        return None
