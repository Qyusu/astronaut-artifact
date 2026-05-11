from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TwinPDCR2SAGLRJv3(BaseVQEAnsatz):
    """TwinPD-CR2-SAG-LRJ-v3 ansatz.

    Hardware-efficient, symmetry-preserving (N and S_z) circuit with smooth continuous masks.

    Layers (in order):
        - PD(1): spin-adapted particle-conserving local excitations (nearest-neighbour spatial pairs)
        - UG^{SA,loc}: spin-adapted local XY entanglers + per-orbital Z phases
        - UG^{SA,nonloc}: spin-adapted nonlocal XY entanglers (step = nonlocal_step)
        - PD(2): same structure as PD(1)
        - U_J^{LR}: long-range Jastrow (ZZ) within same spin sector (R' rounds)
        - U_J^{res}: residual on-site Jastrow (ZZ between alpha/beta of the same spatial orbital)

    Masking: an effective gate angle is theta_eff = sigmoid(logit/t_mask) * theta.

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* methods are used)
        t_mask (float, optional): temperature for smooth mask sigmoid. Default 0.1.
        include_nonlocal (bool, optional): include nonlocal spin-adapted XY layer. Default True.
        include_residual_jastrow (bool, optional): include on-site residual Jastrow ZZ. Default True.
        r_prime (int or None, optional): number of LR-J rounds. If None, defaults to 2. Default None.
        nonlocal_step (int, optional): spatial separation for nonlocal XY pairs. Default 2.
        k_pd1 (int, optional): number of repeated local PD layers before UG. Default 1.
        k_pd2 (int, optional): number of repeated local PD layers after UG. Default 1.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        t_mask: float = 0.1,
        include_nonlocal: bool = True,
        include_residual_jastrow: bool = True,
        r_prime: int | None = None,
        nonlocal_step: int = 2,
        k_pd1: int = 1,
        k_pd2: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        # Align spin-orbital count with available device wires to avoid out-of-range wires
        try:
            n_spin_orb_int = int(n_spin_orb) if n_spin_orb is not None else self.n_qubits
        except Exception:
            n_spin_orb_int = self.n_qubits
        if n_spin_orb_int <= 0:
            n_spin_orb_int = self.n_qubits
        self.n_spin_orbitals: int = min(n_spin_orb_int, self.n_qubits)
        self.n_spatial: int = self.n_spin_orbitals // 2

        # hyperparameters
        self.t_mask: float = float(t_mask)
        self.include_nonlocal: bool = bool(include_nonlocal)
        self.include_residual_jastrow: bool = bool(include_residual_jastrow)
        self.r_prime: int = int(2 if r_prime is None else r_prime)
        self.nonlocal_step: int = int(max(1, nonlocal_step))
        self.k_pd1: int = int(max(0, k_pd1))
        self.k_pd2: int = int(max(0, k_pd2))

        # precompute pair lists on spatial orbitals
        self.local_pairs: list[tuple[int, int]] = []
        if self.n_spatial >= 2:
            self.local_pairs = [(s, s + 1) for s in range(self.n_spatial - 1)]

        self.nonlocal_pairs: list[tuple[int, int]] = []
        if self.include_nonlocal and self.n_spatial >= self.nonlocal_step + 1:
            step = self.nonlocal_step
            self.nonlocal_pairs = [(i, i + step) for i in range(self.n_spatial - step)]

        # counts for parameter slots (each slot has angle + mask-logit)
        n_pd1_slots = self.k_pd1 * len(self.local_pairs)
        n_ug_loc_xy_slots = len(self.local_pairs)
        n_orbital_phase_slots = self.n_spatial
        n_ug_nonloc_xy_slots = len(self.nonlocal_pairs) if self.include_nonlocal else 0
        n_pd2_slots = self.k_pd2 * len(self.local_pairs)
        n_lrj_slots = self.r_prime
        n_residual_onsite_slots = self.n_spatial if self.include_residual_jastrow else 0

        # each slot contributes 2 params (angle + mask)
        self.n_params: int = 2 * (
            n_pd1_slots
            + n_ug_loc_xy_slots
            + n_orbital_phase_slots
            + n_ug_nonloc_xy_slots
            + n_pd2_slots
            + n_lrj_slots
            + n_residual_onsite_slots
        )

        # store segment sizes for parsing
        self._seg_sizes = dict(
            pd1=n_pd1_slots,
            ug_loc_xy=n_ug_loc_xy_slots,
            orbital_phase=n_orbital_phase_slots,
            ug_nonloc_xy=n_ug_nonloc_xy_slots,
            pd2=n_pd2_slots,
            lrj=n_lrj_slots,
            onsite=n_residual_onsite_slots,
        )

    def _alpha(self, s: int) -> int:
        return s

    def _beta(self, s: int) -> int:
        return s + self.n_spatial

    def _sigmoid(self, x):
        return 1.0 / (1.0 + qml.numpy.exp(-x))

    def _mask_angle(self, theta, logit):
        return self._sigmoid(logit / self.t_mask) * theta

    def _parse_params(self, params: qml.numpy.ndarray) -> list[tuple[float, float]]:
        # returns list of (angle, mask_logit) in circuit order
        pairs: list[tuple[float, float]] = []
        p = 0
        total_slots = sum(self._seg_sizes.values())
        expected = 2 * total_slots
        _ = params.shape  # access to ensure tensor-ness
        for key in ("pd1", "ug_loc_xy", "orbital_phase", "ug_nonloc_xy", "pd2", "lrj", "onsite"):
            count = self._seg_sizes[key]
            for _i in range(count):
                angle = params[p]
                logit = params[p + 1]
                pairs.append((angle, logit))
                p += 2
        return pairs

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the TwinPD-CR2-SAG-LRJ-v3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Prepare Hartree-Fock reference |HF>
        nelec = int(self.hamiltonian.get_electrons())
        hf = qml.numpy.zeros(self.n_qubits, dtype=int)
        if nelec > 0:
            hf = qml.numpy.array([1] * min(nelec, self.n_qubits) + [0] * max(0, self.n_qubits - nelec), dtype=int)
        qml.BasisState(state=hf, wires=list(range(self.n_qubits)))

        # helper aliases
        def a(s: int) -> int:
            return self._alpha(s)

        def b(s: int) -> int:
            return self._beta(s)

        # unpack in circuit order
        slot_vals = self._parse_params(params)
        it = iter(slot_vals)

        # PD(1): k_pd1 repetitions of local spin-adapted SingleExcitation on spatial nearest neighbours
        for _rep in range(self.k_pd1):
            for (p, q) in self.local_pairs:
                angle, logit = next(it)
                eff = self._mask_angle(angle, logit)
                if self.n_spatial > 0:
                    qml.SingleExcitation(phi=eff, wires=[a(p), a(q)])
                    qml.SingleExcitation(phi=eff, wires=[b(p), b(q)])

        # UG^{SA,loc}: local XY entanglers + per-orbital Z phases
        for (p, q) in self.local_pairs:
            angle, logit = next(it)
            eff = self._mask_angle(angle, logit)
            qml.IsingXY(phi=eff, wires=[a(p), a(q)])
            qml.IsingXY(phi=eff, wires=[b(p), b(q)])
        for s in range(self.n_spatial):
            angle, logit = next(it)
            eff = self._mask_angle(angle, logit)
            qml.RZ(phi=eff, wires=a(s))
            qml.RZ(phi=eff, wires=b(s))

        # UG^{SA,nonloc}: step-separated XY entanglers
        for (p, q) in self.nonlocal_pairs:
            angle, logit = next(it)
            eff = self._mask_angle(angle, logit)
            qml.IsingXY(phi=eff, wires=[a(p), a(q)])
            qml.IsingXY(phi=eff, wires=[b(p), b(q)])

        # PD(2): k_pd2 repetitions of local spin-adapted SingleExcitation
        for _rep in range(self.k_pd2):
            for (p, q) in self.local_pairs:
                angle, logit = next(it)
                eff = self._mask_angle(angle, logit)
                if self.n_spatial > 0:
                    qml.SingleExcitation(phi=eff, wires=[a(p), a(q)])
                    qml.SingleExcitation(phi=eff, wires=[b(p), b(q)])

        # U_J^{LR}: long-range ZZ within same spin sector, repeated r_prime rounds
        # Each round has a single shared parameter (masked) applied to all spatial pairs i<j
        for _r in range(self.r_prime):
            angle, logit = next(it)
            eff = self._mask_angle(angle, logit)
            for i in range(self.n_spatial):
                for j in range(i + 1, self.n_spatial):
                    qml.IsingZZ(phi=eff, wires=[a(i), a(j)])
                    qml.IsingZZ(phi=eff, wires=[b(i), b(j)])

        # U_J^{res}: on-site ZZ between alpha/beta of same spatial orbital
        if self.include_residual_jastrow:
            for s in range(self.n_spatial):
                angle, logit = next(it)
                eff = self._mask_angle(angle, logit)
                qml.IsingZZ(phi=eff, wires=[a(s), b(s)])
        # end of circuit
