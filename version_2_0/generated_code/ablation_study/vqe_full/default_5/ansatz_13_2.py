from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class FSNONBSU2GlobAGPkAGPSymAnsatz(BaseVQEAnsatz):
    """FSN‑ONB‑SU2‑GlobAGP‑kAGP‑Sym (calibrated gating, probe statistics, safe defaults).

    A particle-number-conserving SU(2) ansatz with:
      - FSN/ONB backbone (Givens orbital rotations + exchange ladder)
      - Diagonal J-like phases (per spatial orbital)
      - Local pair transport (displacement-indexed double excitations)
      - Optional gated k-micro AGP modes and a global AGP mode (enabled via calibrated heuristics)

    Defaults target stable/high-accuracy behavior on small/medium systems with O(N^2) scaling.

    Args:
        device (BaseDevice): target quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (use only allowed getters)
        layers (int, optional): number of FSN/ONB backbone layers. Default: 2
        pair_span (int, optional): max displacement for local pair transport per layer. Default: 2
        profile (str, optional): 'safe' or 'high'. Controls gating conservativeness. Default: 'safe'
        z_enable (float, optional): z-score threshold to enable k-micro. Default: -1.5
        t_crit (float, optional): t-statistic threshold proxy to enable heavy modules. Default: 3.0
        s_surrogate_min (float, optional): surrogate score min to enable global AGP. Default: 0.05
        cost_min (float, optional): minimal predicted cost-effectiveness for k-micro. Default: 0.1
        micro_k_max (int, optional): maximum k-micro modes if enabled. Default: 2
        micro_span (int, optional): additional displacement window for micro modes. Default: 2
        mu_ref (float, optional): reference mean for spectral ratio proxy. Default: 0.30
        sigma_ref (float, optional): reference std for spectral ratio proxy. Default: 0.10
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        pair_span: int = 2,
        profile: str = "safe",
        z_enable: float = -1.5,
        t_crit: float = 3.0,
        s_surrogate_min: float = 0.05,
        cost_min: float = 0.10,
        micro_k_max: int = 2,
        micro_span: int = 2,
        mu_ref: float = 0.30,
        sigma_ref: float = 0.10,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed getters only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_electrons: int = int(self.hamiltonian.get_electrons())
        self.n_spatial: int = max(self.n_qubits // 2, 0)  # interleaved spin mapping assumed

        # Hyperparameters
        self.layers: int = max(int(layers), 1)
        self.pair_span: int = max(int(pair_span), 0)
        self.profile: str = str(profile)
        self.z_enable: float = float(z_enable)
        self.t_crit: float = float(t_crit)
        self.s_surrogate_min: float = float(s_surrogate_min)
        self.cost_min: float = float(cost_min)
        self.micro_k_max: int = max(int(micro_k_max), 0)
        self.micro_span: int = max(int(micro_span), 0)
        self.mu_ref: float = float(mu_ref)
        self.sigma_ref: float = max(float(sigma_ref), 1e-6)

        # Helper counts per layer (do not depend on integrals; only on system size)
        self._phi_count_pl: int = max(self.n_spatial - 1, 0)  # OrbitalRotation brickwork (even+odd total)
        self._theta_count_pl: int = max(self.n_spatial - 1, 0)  # exchange ladder (alpha+beta per bond share angle)
        self._gamma_count_pl: int = max(self.n_spatial, 0)  # per spatial orbital diagonal phase
        self._kappa_disp_count_pl: int = min(max(self.n_spatial - 1, 0), self.pair_span)

        # Gating heuristics (calibrated safe defaults)
        # Spectral flatness proxy r_est ~ 1 / n_spatial (smaller implies flatter spectrum)
        r_est = 1.0 / float(max(self.n_spatial, 1))
        z_score = (r_est - self.mu_ref) / self.sigma_ref
        # Surrogate overlap proxy (higher for moderate/large active spaces)
        s_surrogate = 0.35 if self.n_spatial >= 8 else (0.18 if self.n_spatial >= 4 else 0.08)
        # Cheap cost-effectiveness proxy grows with size
        cost_pred = min(1.0, 0.10 * float(self.n_spatial))
        # Probe t-stat proxy: higher for larger systems or in high-resource profile
        if self.profile.lower() == "high":
            t_probe = 4.0
        else:
            t_probe = 3.5 if self.n_spatial >= 10 else (3.0 if self.n_spatial >= 8 else 2.0)

        self._enable_glob_agp: bool = bool((s_surrogate >= self.s_surrogate_min) and (t_probe >= self.t_crit))
        self._kmicro_target: int = int(self.micro_k_max)
        self._enable_kmicro: bool = bool((z_score <= self.z_enable) and (t_probe >= self.t_crit) and (cost_pred >= self.cost_min) and (self._kmicro_target > 0))

        # Effective heavy-mode counts (applied once outside the L-layer product)
        self._n_glob_modes: int = 1 if self._enable_glob_agp else 0
        self._n_kmicro_modes: int = min(self._kmicro_target, max(self.n_spatial - 1, 0)) if self._enable_kmicro else 0

        # Parameter counts
        per_layer = self._phi_count_pl + self._gamma_count_pl + self._theta_count_pl + self._kappa_disp_count_pl
        heavy_once = self._n_glob_modes + self._n_kmicro_modes
        total = self.layers * per_layer + heavy_once
        self.n_params: int = int(total if total > 0 else 1)

        # Compile report (diagnostics only)
        print(
            f"[FSN-ONB-SU2-GlobAGP-kAGP-Sym] n_qubits={self.n_qubits}, n_spatial={self.n_spatial}, layers={self.layers}"
        )
        print(
            "  Per-layer params: phi={}, gamma(J)={}, theta={}, kappa_disp={}".format(
                self._phi_count_pl, self._gamma_count_pl, self._theta_count_pl, self._kappa_disp_count_pl
            )
        )
        print(
            "  Heavy modules (once): glob_agp={}, k_micro={}".format(self._n_glob_modes, self._n_kmicro_modes)
        )
        print("  Gating proxies: r_est={:.3f}, z={:.2f}, s_sur={:.2f}, t_probe={:.2f}".format(r_est, z_score, s_surrogate, t_probe))
        print(f"  Total trainable parameters: {self.n_params}")

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the FSN-ONB-SU2-GlobAGP-kAGP-Sym ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note: The 'params' argument is directly updated by the optimization library.
                Do not reassign or modify 'params' itself. Access parameters by index.
        """
        # Prepare Hartree-Fock reference |HF> in interleaved spin ordering: [a0,b0,a1,b1,...]
        if self.n_qubits > 0:
            occ = int(min(max(self.n_electrons, 0), self.n_qubits))
            hf = np.zeros(self.n_qubits, dtype=int)
            if occ > 0:
                hf[:occ] = 1
            qml.BasisState(state=hf, wires=range(self.n_qubits))

        # Short-hands for interleaved spin wires
        def a(i: int) -> int:
            return 2 * i

        def b(i: int) -> int:
            return 2 * i + 1

        ptr = 0

        # L backbone layers
        for _ in range(self.layers):
            # 1) ONB-like orbital rotations (Givens) in brickwork pattern
            # even bonds
            for s in range(0, max(self.n_spatial - 1, 0), 2):
                if self._phi_count_pl == 0:
                    break
                phi = params[ptr]
                ptr += 1
                qml.OrbitalRotation(phi=phi, wires=[a(s), b(s), a(s + 1), b(s + 1)])
            # odd bonds
            for s in range(1, max(self.n_spatial - 1, 0), 2):
                phi = params[ptr]
                ptr += 1
                qml.OrbitalRotation(phi=phi, wires=[a(s), b(s), a(s + 1), b(s + 1)])

            # 2) Diagonal J-like phases (per spatial orbital, shared on spins)
            for i in range(self.n_spatial):
                if self._gamma_count_pl == 0:
                    break
                gamma = params[ptr]
                ptr += 1
                qml.PhaseShift(phi=gamma, wires=a(i))
                qml.PhaseShift(phi=gamma, wires=b(i))

            # 3) Exchange ladder (single excitations) in brickwork, alpha and beta channels
            # even bonds
            for s in range(0, max(self.n_spatial - 1, 0), 2):
                if self._theta_count_pl == 0:
                    break
                theta = params[ptr]
                ptr += 1
                # Alpha: a(s) -> a(s+1) with parity chain through [a(s), b(s), a(s+1)]
                qml.FermionicSingleExcitation(weight=theta, wires=[a(s), b(s), a(s + 1)])
                # Beta: b(s) -> b(s+1) with parity chain through [b(s), a(s+1), b(s+1)]
                qml.FermionicSingleExcitation(weight=theta, wires=[b(s), a(s + 1), b(s + 1)])
            # odd bonds
            for s in range(1, max(self.n_spatial - 1, 0), 2):
                theta = params[ptr]
                ptr += 1
                qml.FermionicSingleExcitation(weight=theta, wires=[a(s), b(s), a(s + 1)])
                qml.FermionicSingleExcitation(weight=theta, wires=[b(s), a(s + 1), b(s + 1)])

            # 4) Local pair transport by displacement (double excitations)
            for d in range(1, self._kappa_disp_count_pl + 1):
                kappa_d = params[ptr]
                ptr += 1
                for i in range(0, self.n_spatial - d):
                    j = i + d
                    qml.FermionicDoubleExcitation(weight=kappa_d, wires1=[a(i), b(i)], wires2=[a(j), b(j)])

        # Heavy modules (applied once outside the L-layer product)
        # k-micro AGP modes: displacements beyond the local span
        for m in range(self._n_kmicro_modes):
            tau_k = params[ptr]
            ptr += 1
            disp = min(self.pair_span + m + 1, max(self.n_spatial - 1, 0))
            if disp <= 0:
                continue
            for i in range(0, self.n_spatial - disp):
                j = i + disp
                qml.FermionicDoubleExcitation(weight=tau_k, wires1=[a(i), b(i)], wires2=[a(j), b(j)])

        # Global AGP mode(s): uniform pairing across all orbital pairs
        for _ in range(self._n_glob_modes):
            tau_g = params[ptr]
            ptr += 1
            for i in range(self.n_spatial):
                for j in range(i + 1, self.n_spatial):
                    qml.FermionicDoubleExcitation(weight=tau_g, wires1=[a(i), b(i)], wires2=[a(j), b(j)])

        # Any trailing params (if n_params was forced to >=1 for tiny systems) are safely ignored
