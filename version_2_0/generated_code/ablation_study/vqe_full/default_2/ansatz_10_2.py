from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ASMSFMkG3XJv3(BaseVQEAnsatz):
    """ASMS-FM-κG3-XJ (v3): measurement-frugal, ensemble-hardened mini-sandwich ansatz.

    Gate structure per layer b:
      - For each distance d in distances:
          Pre exchange with harmonic modulation in site index i
          Jastrow n_i n_{i+d} with harmonic modulation
          Post exchange (unmodulated)
      - Global short-range mixers: d=1 (alpha1), d=2 (alpha2)
      - κ-tied geminal at d=3 with angle κ·alpha2
      - Sparsified occupied-virtual (OV) exchange mixer on both spins

    Parameter layout per layer (in the listed order):
      For each d in distances:
        [theta_pre_d, a_d, b_d, gamma_d, c_d, d_d, theta_post_d]  -> 7 params per distance
      Then global mixers: [alpha1, alpha2]                        -> 2 params
      Then OV edges (ov_edges * ov_groups of them):
        for each edge e: [theta_ov_e, phi_ov_e]                   -> 2 params per OV edge

    Args:
        device (BaseDevice): device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (use only allowed getters)
        layers (int, optional): number of ASMS blocks. Default: 2
        distances (tuple[int, ...] | None, optional): neighbor set D.
            If None, set to (1,2,3) when n_spatial>=4 else (1,2). Default: None
        kappa (float, optional): geminal tie factor for d=3, uses κ·alpha2. Default: 0.75
        use_harmonic_mod (bool, optional): enable harmonic modulation on pre-exchange and Jastrow.
            Default: True
        ov_edges (int, optional): number of OV edges per group per layer. Default: 3
        ov_groups (int, optional): number of OV groups K. Default: 2
        hf_prep (str, optional): HF preparation method: 'x' (PauliX flips) or 'basis'. Default: 'x'
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        distances: tuple[int, ...] | None = None,
        kappa: float = 0.75,
        use_harmonic_mod: bool = True,
        ov_edges: int = 3,
        ov_groups: int = 2,
        hf_prep: str = "x",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes (via allowed getters only)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        ne_active = self.hamiltonian.get_active_electrons()
        ne_total = self.hamiltonian.get_electrons()
        self.n_electrons = ne_active if isinstance(ne_active, int) and ne_active > 0 else ne_total
        if not isinstance(self.n_electrons, int) or self.n_electrons < 0:
            self.n_electrons = 0
        self.n_electrons = min(self.n_electrons, self.n_qubits)

        # Derived counts
        self.n_spatial = max(0, self.n_qubits // 2)

        # Hyperparameters
        self.layers = max(1, int(layers))
        if distances is None:
            self.distances = (1, 2, 3) if self.n_spatial >= 4 else (1, 2)
        else:
            self.distances = tuple(sorted({int(d) for d in distances if int(d) >= 1})) or (1,)
        self.kappa = float(kappa)
        self.use_harmonic_mod = bool(use_harmonic_mod)
        self.ov_edges = max(0, int(ov_edges))
        self.ov_groups = max(1, int(ov_groups))
        self.hf_prep = "x" if hf_prep not in ("x", "basis") else hf_prep

        # Parameter counting per layer
        per_d = 7  # theta_pre, a, b, gamma, c, d, theta_post
        per_layer = per_d * len(self.distances) + 2 + 2 * (self.ov_edges * self.ov_groups)
        self.n_params = self.layers * per_layer

    # ------------------------ internal helpers ------------------------
    def _xy_exchange(self, angle: float, w0: int, w1: int) -> None:
        """Applies an XY-like exchange exp(-i angle/2 (XX+YY)) via commuting Ising rotations."""
        qml.IsingXX(phi=angle, wires=[w0, w1])
        qml.IsingYY(phi=angle, wires=[w0, w1])

    def _jastrow_pair(self, gamma: float, w0: int, w1: int) -> None:
        """Applies exp(-i gamma n_{w0} n_{w1}) as phase on |11>."""
        if gamma != 0.0:
            qml.ControlledPhaseShift(phi=-gamma, wires=[w0, w1])

    def _apply_exchange_block(self, d: int, angle: float) -> None:
        """Apply XY exchange on both spins for distance d with two-color scheduling."""
        if self.n_spatial < 1:
            return
        for color in (0, 1):
            for i in range(color, max(0, self.n_spatial - d), 2):
                j = i + d
                a_i, a_j = 2 * i, 2 * j
                b_i, b_j = 2 * i + 1, 2 * j + 1
                if a_j < self.n_qubits:
                    self._xy_exchange(angle=angle, w0=a_i, w1=a_j)
                if b_j < self.n_qubits:
                    self._xy_exchange(angle=angle, w0=b_i, w1=b_j)

    def _apply_sandwich(self, d: int, theta_pre: float, a: float, b: float, gamma: float, c: float, dmod: float, theta_post: float) -> None:
        """Exchange–Jastrow–Exchange sandwich for distance d with harmonic modulation on site index i."""
        if self.n_spatial < 1:
            return
        N = max(1, self.n_spatial)
        # Pre exchange with harmonic modulation
        for color in (0, 1):
            for i in range(color, max(0, self.n_spatial - d), 2):
                j = i + d
                ang = theta_pre
                if self.use_harmonic_mod:
                    ang = theta_pre + a * qml.numpy.cos(2.0 * qml.numpy.pi * i / N) + b * qml.numpy.sin(2.0 * qml.numpy.pi * i / N)
                a_i, a_j = 2 * i, 2 * j
                b_i, b_j = 2 * i + 1, 2 * j + 1
                if a_j < self.n_qubits:
                    self._xy_exchange(angle=ang, w0=a_i, w1=a_j)
                if b_j < self.n_qubits:
                    self._xy_exchange(angle=ang, w0=b_i, w1=b_j)
        # Jastrow with harmonic modulation (apply same gamma_i to all spin combinations to emulate n_i n_j)
        for color in (0, 1):
            for i in range(color, max(0, self.n_spatial - d), 2):
                j = i + d
                g = gamma
                if self.use_harmonic_mod:
                    g = gamma + c * qml.numpy.cos(2.0 * qml.numpy.pi * i / N) + dmod * qml.numpy.sin(2.0 * qml.numpy.pi * i / N)
                a_i, a_j = 2 * i, 2 * j
                b_i, b_j = 2 * i + 1, 2 * j + 1
                if a_j < self.n_qubits:
                    self._jastrow_pair(gamma=g, w0=a_i, w1=a_j)
                if b_j < self.n_qubits:
                    self._jastrow_pair(gamma=g, w0=b_i, w1=b_j)
                # cross-spin contributions to approximate (n_{i,α}+n_{i,β})(n_{j,α}+n_{j,β})
                if a_j < self.n_qubits:
                    self._jastrow_pair(gamma=g, w0=a_i, w1=b_j)
                if b_j < self.n_qubits:
                    self._jastrow_pair(gamma=g, w0=b_i, w1=a_j)
        # Post exchange (unmodulated)
        self._apply_exchange_block(d=d, angle=theta_post)

    def _apply_ov_exch(self, theta: float, phi: float, o_sp: int, v_sp: int) -> None:
        """Two-parameter OV exchange on both spins with small phase skew (RZ) + XY."""
        # alpha spin
        wa, wb = 2 * o_sp, 2 * v_sp
        if wb < self.n_qubits:
            qml.RZ(phi=phi, wires=wa)
            qml.RZ(phi=-phi, wires=wb)
            self._xy_exchange(angle=theta, w0=wa, w1=wb)
        # beta spin
        wa, wb = 2 * o_sp + 1, 2 * v_sp + 1
        if wb < self.n_qubits:
            qml.RZ(phi=phi, wires=wa)
            qml.RZ(phi=-phi, wires=wb)
            self._xy_exchange(angle=theta, w0=wa, w1=wb)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """ASMS-FM-κG3-XJ (v3) circuit definition.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Optimizer updates this directly.
        """
        # HF preparation
        if self.n_electrons > 0:
            if self.hf_prep == "basis":
                import pennylane.numpy as np
                bitstr = np.zeros((self.n_qubits,), dtype=int)
                bitstr[: self.n_electrons] = 1
                qml.BasisState(state=bitstr, wires=range(self.n_qubits))
            else:
                for w in range(min(self.n_electrons, self.n_qubits)):
                    qml.PauliX(wires=w)

        p = 0

        # Occupied/virtual split for OV edges (spatial)
        occ_sp = max(0, min(self.n_spatial, self.n_electrons // 2))
        virt_sp = max(0, self.n_spatial - occ_sp)
        v_start = occ_sp

        # Precompute reserved OV edge slots per layer
        ov_per_layer = self.ov_edges * self.ov_groups

        for _ in range(self.layers):
            # Distance-resolved sandwich blocks
            for d in self.distances:
                theta_pre_d = params[p]; p += 1
                a_d = params[p]; p += 1
                b_d = params[p]; p += 1
                gamma_d = params[p]; p += 1
                c_d = params[p]; p += 1
                d_d = params[p]; p += 1
                theta_post_d = params[p]; p += 1
                self._apply_sandwich(
                    d=d,
                    theta_pre=theta_pre_d,
                    a=a_d,
                    b=b_d,
                    gamma=gamma_d,
                    c=c_d,
                    dmod=d_d,
                    theta_post=theta_post_d,
                )

            # Global short-range mixers
            alpha1 = params[p]; p += 1
            alpha2 = params[p]; p += 1
            self._apply_exchange_block(d=1, angle=alpha1)
            if self.n_spatial >= 3:
                self._apply_exchange_block(d=2, angle=alpha2)

            # κ-tied geminal at d=3
            if self.n_spatial >= 4:
                self._apply_exchange_block(d=3, angle=self.kappa * alpha2)

            # Build OV candidate list for this layer (deterministic sparse mapping)
            ov_candidates = []
            if occ_sp > 0 and virt_sp > 0:
                for g in range(self.ov_groups):
                    for e in range(min(self.ov_edges, occ_sp)):
                        o_sp = e
                        v_sp = v_start + ((e + g) % max(1, virt_sp))
                        if v_sp < self.n_spatial:
                            ov_candidates.append((o_sp, v_sp))
            # Apply OV mixers; still consume params if fewer candidates exist
            for e in range(ov_per_layer):
                theta_ov = params[p]; p += 1
                phi_ov = params[p]; p += 1
                if e < len(ov_candidates):
                    o_sp, v_sp = ov_candidates[e]
                    self._apply_ov_exch(theta=theta_ov, phi=phi_ov, o_sp=o_sp, v_sp=v_sp)

        # End of circuit (no measurements here).
