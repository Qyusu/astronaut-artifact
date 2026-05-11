from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ASMSFMkG3eX(BaseVQEAnsatz):
    """ASMS-FM-κG3-eX ansatz (compiler-friendly symmetry, ancilla-aware, adaptive-ready).

    The circuit implements per-distance exchange "sandwich" layers with short-range
    parity-aligned modulation, a κ-tied d=3 geminal tied to the d=2 exchange strength,
    Jastrow (density-density) terms, and a sparsified occupied-virtual (OV) exchange mixer.

    Defaults are chosen to provide good accuracy on small/medium active spaces while
    remaining device- and qubit-count agnostic.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (use only allowed getters)
        layers (int, optional): number of ASMS blocks B. Defaults to 2.
        distances (tuple[int, ...], optional): set D of neighbor distances for the
            exchange-Jastrow-exchange sandwich. Defaults to (1, 2).
        kappa (float, optional): κ that ties the d=3 geminal to α2 as κ·α2. Defaults to 0.75.
        symmetry_mode (str, optional): graded symmetry mode, one of {"mode1","mode2","mode3"}.
            Only parameter-tying (mode1) is realized at circuit level here. Defaults to "mode1".
        parity_modulation (bool, optional): enable two-color (-1)^i pre-angle modulation.
            Defaults to True.
        ov_edges (int, optional): number of OV edges per layer for the sparsified mixer.
            Parameters are reserved even if fewer edges are available. Defaults to 2.
        ov_groups (int, optional): number of OV groups (K). Defaults to 1.
        hf_prep (str, optional): Hartree–Fock preparation method: "x" flips (PauliX) the first
            ne electrons; "basis" uses BasisState. Defaults to "x".

    Notes:
        - No measurements are performed in this circuit. The VQE driver handles expectations.
        - Parameter vector layout per layer b is:
            for each d in distances: [theta_pre_d, delta_d, gamma_d, theta_post_d]
            then [alpha1, alpha2]
            then for each OV edge e in range(ov_edges * ov_groups): [theta_ov_e, phi_ov_e]
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        distances: tuple[int, ...] = (1, 2),
        kappa: float = 0.75,
        symmetry_mode: str = "mode1",
        parity_modulation: bool = True,
        ov_edges: int = 2,
        ov_groups: int = 1,
        hf_prep: str = "x",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes (via allowed getters only)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        # Use active electrons if available; otherwise fall back to total electrons
        ne_active = self.hamiltonian.get_active_electrons()
        ne_total = self.hamiltonian.get_electrons()
        self.n_electrons = ne_active if isinstance(ne_active, int) and ne_active > 0 else ne_total
        if not isinstance(self.n_electrons, int) or self.n_electrons < 0:
            self.n_electrons = 0
        self.n_electrons = min(self.n_electrons, self.n_qubits)

        # Hyperparameters
        self.layers = max(1, int(layers))
        self.distances = tuple(int(d) for d in distances if int(d) >= 1)
        if len(self.distances) == 0:
            self.distances = (1,)
        self.kappa = float(kappa)
        self.symmetry_mode = str(symmetry_mode)
        self.parity_modulation = bool(parity_modulation)
        self.ov_edges = max(0, int(ov_edges))
        self.ov_groups = max(1, int(ov_groups))
        self.hf_prep = "x" if hf_prep not in ("x", "basis") else hf_prep

        # Parameter counting: per layer we have
        #   4 * len(D)  (theta_pre_d, delta_d, gamma_d, theta_post_d)
        # + 2           (alpha1, alpha2)
        # + 2 * (ov_edges * ov_groups) (theta_ov, phi_ov per OV edge)
        per_layer = 4 * len(self.distances) + 2 + 2 * (self.ov_edges * self.ov_groups)
        self.n_params = self.layers * per_layer

        # Derived sizes
        self.n_spatial = self.n_qubits // 2  # assume interleaved spin-orbitals: (α_i, β_i)

    # ------------------------ internal helpers ------------------------
    def _xy_exchange(self, angle: float, w0: int, w1: int) -> None:
        """Applies exp(-i angle/2 (XX + YY)) via commuting Ising rotations."""
        qml.IsingXX(phi=angle, wires=[w0, w1])
        qml.IsingYY(phi=angle, wires=[w0, w1])

    def _jastrow(self, gamma: float, w0: int, w1: int) -> None:
        """Applies exp(-i gamma n_w0 n_w1) as a controlled phase on |11>."""
        if gamma != 0.0:
            qml.ControlledPhaseShift(phi=-gamma, wires=[w0, w1])

    def _apply_pairwise(self, angle: float, d: int) -> None:
        """Apply XY exchange on same-spin pairs at distance d with two-color scheduling."""
        if self.n_spatial < 1:
            return
        # Even color first, then odd to preserve cancellations where possible
        for color in (0, 1):
            for i in range(color, max(0, self.n_spatial - d), 2):
                j = i + d
                wa_a = 2 * i
                wb_a = 2 * j
                wa_b = 2 * i + 1
                wb_b = 2 * j + 1
                if wb_a < self.n_qubits:
                    self._xy_exchange(angle=angle, w0=wa_a, w1=wb_a)
                if wb_b < self.n_qubits:
                    self._xy_exchange(angle=angle, w0=wa_b, w1=wb_b)

    def _apply_sandwich(self, d: int, theta_pre: float, delta: float, gamma: float, theta_post: float) -> None:
        """Apply the exchange–Jastrow–exchange sandwich for distance d with optional parity modulation."""
        if self.n_spatial < 1:
            return
        # Pre: possibly modulated by (-1)^i
        for color in (0, 1):
            for i in range(color, max(0, self.n_spatial - d), 2):
                j = i + d
                wa_a, wb_a = 2 * i, 2 * j
                wa_b, wb_b = 2 * i + 1, 2 * j + 1
                pre_angle = theta_pre + (delta * ((-1.0) ** i) if self.parity_modulation else 0.0)
                if wb_a < self.n_qubits:
                    self._xy_exchange(angle=pre_angle, w0=wa_a, w1=wb_a)
                if wb_b < self.n_qubits:
                    self._xy_exchange(angle=pre_angle, w0=wa_b, w1=wb_b)
        # Jastrow density-density (same-spin pairs)
        for color in (0, 1):
            for i in range(color, max(0, self.n_spatial - d), 2):
                j = i + d
                wa_a, wb_a = 2 * i, 2 * j
                wa_b, wb_b = 2 * i + 1, 2 * j + 1
                if wb_a < self.n_qubits:
                    self._jastrow(gamma=gamma, w0=wa_a, w1=wb_a)
                if wb_b < self.n_qubits:
                    self._jastrow(gamma=gamma, w0=wa_b, w1=wb_b)
        # Post exchange (unmodulated)
        self._apply_pairwise(angle=theta_post, d=d)

    def _apply_ov_mixer(self, theta: float, phi: float, o: int, v: int) -> None:
        """Two-parameter OV exchange gate on both spins: RZ phase skew + XY exchange."""
        # alpha spin
        wa = 2 * o
        wb = 2 * v
        if wb < self.n_qubits:
            qml.RZ(phi=phi, wires=wa)
            qml.RZ(phi=-phi, wires=wb)
            self._xy_exchange(angle=theta, w0=wa, w1=wb)
        # beta spin
        wa = 2 * o + 1
        wb = 2 * v + 1
        if wb < self.n_qubits:
            qml.RZ(phi=phi, wires=wa)
            qml.RZ(phi=-phi, wires=wb)
            self._xy_exchange(angle=theta, w0=wa, w1=wb)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ASMS-FM-κG3-eX ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Updated directly by the optimizer.
        """
        # Hartree–Fock state preparation
        if self.n_electrons > 0:
            if self.hf_prep == "basis":
                import pennylane.numpy as np  # local import to avoid hard dependency at module import time
                bitstr = np.zeros((self.n_qubits,), dtype=int)
                bitstr[: self.n_electrons] = 1
                qml.BasisState(state=bitstr, wires=range(self.n_qubits))
            else:
                for w in range(min(self.n_electrons, self.n_qubits)):
                    qml.PauliX(wires=w)

        # Parameter pointer
        p = 0

        # Occupied/virtual split (spatial)
        occ_sp = max(0, min(self.n_spatial, self.n_electrons // 2))
        virt_sp = max(0, self.n_spatial - occ_sp)

        # Build candidate OV edge list (o in occupied, v in virtual)
        ov_candidates: list[tuple[int, int]] = []
        if occ_sp > 0 and virt_sp > 0:
            # simple, locality-friendly sparse pattern
            v_base = occ_sp  # first virtual spatial index
            for g in range(self.ov_groups):
                for o in range(min(occ_sp, self.ov_edges)):
                    v = v_base + ((o + g) % max(1, virt_sp))
                    if v < self.n_spatial:
                        ov_candidates.append((o, v))
        # Ensure we have at most the reserved number per layer
        ov_per_layer_reserved = self.ov_edges * self.ov_groups
        ov_candidates = ov_candidates[: ov_per_layer_reserved]

        # Layered structure
        for _ in range(self.layers):
            # Distance-resolved sandwich blocks
            for d in self.distances:
                theta_pre = params[p]; p += 1
                delta_d = params[p]; p += 1
                gamma_d = params[p]; p += 1
                theta_post = params[p]; p += 1
                self._apply_sandwich(d=d, theta_pre=theta_pre, delta=delta_d, gamma=gamma_d, theta_post=theta_post)

            # Short-range OV-like mixers (α1 for d=1, α2 for d=2)
            alpha1 = params[p]; p += 1
            alpha2 = params[p]; p += 1
            self._apply_pairwise(angle=alpha1, d=1)
            self._apply_pairwise(angle=alpha2, d=2)

            # κ-tied geminal at d=3
            if self.n_spatial >= 4:
                self._apply_pairwise(angle=self.kappa * alpha2, d=3)

            # Sparsified OV mixers; consume reserved params even if fewer edges are applicable
            for e in range(ov_per_layer_reserved):
                theta_ov = params[p]; p += 1
                phi_ov = params[p]; p += 1
                if e < len(ov_candidates):
                    o, v = ov_candidates[e]
                    self._apply_ov_mixer(theta=theta_ov, phi=phi_ov, o=o, v=v)
                # else: parameters are unused for very small systems; kept for shape consistency

        # End of circuit. No measurements here.
