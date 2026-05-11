from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TwinPDGROUPR2SAGLRJv3(BaseVQEAnsatz):
    """TwinPD-GROUP-R2-SAG-LRJ-v3 ansatz.

    Structure (spin-adapted, N and S_z preserving):
      - PD(1) grouped: per local spatial pair, two channels (primary + residual) with masks
      - SA local XY entanglers + per-orbital Z phases
      - SA nonlocal (range-2 by default) XY entanglers
      - PD(2) grouped: same as PD(1)
      - Long-range Jastrow (ZZ) repeated r_prime rounds within each spin sector
      - Residual on-site Jastrow ZZ between alpha/beta of the same spatial orbital

    Smooth continuous masks m = sigmoid(logit / t_mask), angles used as m*theta.

    Args:
        device (BaseDevice): backend device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (accessed via get_* methods only)
        t_mask (float): temperature for smooth mask gating. Default 0.1.
        include_nonlocal (bool): include range-2 SA XY entanglers. Default True.
        include_residual_jastrow (bool): include on-site ZZ per spatial orbital. Default True.
        r_prime (int | None): number of LR-J rounds; if None, set to 2. Default None.
        nonlocal_step (int): spatial separation for nonlocal XY (R2 when 2). Default 2.
        k_pd1 (int): repetitions of PD(1). Default 1.
        k_pd2 (int): repetitions of PD(2). Default 1.
        # Measurement-aware and preprocessing defaults (stored for external pipelines)
        lambda_meas (float): measurement-cost weight in grouping score. Default 0.05.
        pipeline_threshold_contexts (int): threshold to switch to shadows. Default 200.
        shots_total (int): default total shots per energy+grad eval (external). Default 10000.
        pilot_shots_min (int): minimal pilot shots per context (external). Default 20.
        rsvd_p (int): randomized SVD oversampling. Default 10.
        rsvd_q (int): randomized SVD power iterations. Default 1.
        activation_tau (float): activation threshold for corrective DOFs (external). Default 5e-3.
        activation_deltaE (float): energy improvement threshold (external). Default 1e-4.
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
        # extra defaults (stored, not used inside circuit)
        lambda_meas: float = 0.05,
        pipeline_threshold_contexts: int = 200,
        shots_total: int = 10000,
        pilot_shots_min: int = 20,
        rsvd_p: int = 10,
        rsvd_q: int = 1,
        activation_tau: float = 5e-3,
        activation_deltaE: float = 1e-4,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # device wires and system sizes
        try:
            self.wires = list(getattr(self.device, "wires", []))  # type: ignore[attr-defined]
        except Exception:
            self.wires = []
        if not self.wires:
            # fallback to consecutive integer wires based on Hamiltonian if device doesn't expose wires
            self.wires = list(range(int(self.hamiltonian.get_n_qubits())))
        self.n_qubits: int = len(self.wires)

        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        if n_spin_orb is None or int(n_spin_orb) == 0:
            n_spin_orb = self.n_qubits
        self.n_spin_orbitals: int = int(min(int(n_spin_orb), self.n_qubits))
        self.n_spatial: int = self.n_spin_orbitals // 2

        # hyperparameters
        self.t_mask: float = float(t_mask)
        self.include_nonlocal: bool = bool(include_nonlocal)
        self.include_residual_jastrow: bool = bool(include_residual_jastrow)
        self.r_prime: int = int(2 if r_prime is None else r_prime)
        self.nonlocal_step: int = int(max(1, nonlocal_step))
        self.k_pd1: int = int(max(0, k_pd1))
        self.k_pd2: int = int(max(0, k_pd2))

        # store measurement/preproc-related defaults (for external pipelines)
        self.lambda_meas: float = float(lambda_meas)
        self.pipeline_threshold_contexts: int = int(pipeline_threshold_contexts)
        self.shots_total: int = int(shots_total)
        self.pilot_shots_min: int = int(pilot_shots_min)
        self.rsvd_p: int = int(rsvd_p)
        self.rsvd_q: int = int(rsvd_q)
        self.activation_tau: float = float(activation_tau)
        self.activation_deltaE: float = float(activation_deltaE)

        # pair topology (spatial indices)
        self.local_pairs: list[tuple[int, int]] = []
        if self.n_spatial >= 2:
            self.local_pairs = [(s, s + 1) for s in range(self.n_spatial - 1)]

        self.nonlocal_pairs: list[tuple[int, int]] = []
        if self.include_nonlocal and self.n_spatial >= self.nonlocal_step + 1:
            step = self.nonlocal_step
            self.nonlocal_pairs = [(i, i + step) for i in range(self.n_spatial - step)]

        # parameter slot accounting (each slot => angle + mask-logit)
        pd_channels_per_pair = 2  # (eta primary, xi residual)
        n_pd1_slots = self.k_pd1 * len(self.local_pairs) * pd_channels_per_pair
        n_ug_loc_xy_slots = len(self.local_pairs)
        n_orbital_phase_slots = self.n_spatial
        n_ug_nonloc_xy_slots = len(self.nonlocal_pairs) if self.include_nonlocal else 0
        n_pd2_slots = self.k_pd2 * len(self.local_pairs) * pd_channels_per_pair
        n_lrj_slots = self.r_prime
        n_residual_onsite_slots = self.n_spatial if self.include_residual_jastrow else 0

        self._seg_sizes = dict(
            pd1=n_pd1_slots,
            ug_loc_xy=n_ug_loc_xy_slots,
            orbital_phase=n_orbital_phase_slots,
            ug_nonloc_xy=n_ug_nonloc_xy_slots,
            pd2=n_pd2_slots,
            lrj=n_lrj_slots,
            onsite=n_residual_onsite_slots,
        )

        self.n_params = 2 * (
            n_pd1_slots
            + n_ug_loc_xy_slots
            + n_orbital_phase_slots
            + n_ug_nonloc_xy_slots
            + n_pd2_slots
            + n_lrj_slots
            + n_residual_onsite_slots
        )

    # wire helpers (alpha/beta spin split)
    def _alpha(self, s: int):
        return self.wires[s]

    def _beta(self, s: int):
        return self.wires[s + self.n_spatial]

    # mask utilities
    def _sigmoid(self, x):
        return 1.0 / (1.0 + qml.numpy.exp(-x))

    def _mask_angle(self, theta, logit):
        return self._sigmoid(logit / self.t_mask) * theta

    def _parse_params(self, params: qml.numpy.ndarray) -> list[tuple[float, float]]:
        slots: list[tuple[float, float]] = []
        p = 0
        for key in ("pd1", "ug_loc_xy", "orbital_phase", "ug_nonloc_xy", "pd2", "lrj", "onsite"):
            cnt = self._seg_sizes[key]
            for _ in range(cnt):
                angle = params[p]
                logit = params[p + 1]
                slots.append((angle, logit))
                p += 2
        return slots

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,), do not reassign.
        """
        # Hartree–Fock initialization
        nelec = int(self.hamiltonian.get_electrons())
        hf = qml.numpy.zeros(self.n_qubits, dtype=int)
        if nelec > 0:
            occ = min(nelec, self.n_qubits)
            hf = qml.numpy.array([1] * occ + [0] * (self.n_qubits - occ), dtype=int)
        qml.BasisState(hf, wires=self.wires)

        # short-hands
        def a(s: int):
            return self._alpha(s)

        def b(s: int):
            return self._beta(s)

        slots = self._parse_params(params)
        it = iter(slots)

        # PD(1): k_pd1 repeats, per local pair two channels (primary SingleExcitation + residual XY)
        for _rep in range(self.k_pd1):
            for (p_idx, q_idx) in self.local_pairs:
                # primary (eta): SingleExcitation on each spin channel
                ang, logit = next(it)
                eff = self._mask_angle(ang, logit)
                qml.SingleExcitation(eff, wires=[a(p_idx), a(q_idx)])
                qml.SingleExcitation(eff, wires=[b(p_idx), b(q_idx)])
                # residual (xi): XY on each spin channel (orthogonal-ish direction)
                ang, logit = next(it)
                eff = self._mask_angle(ang, logit)
                qml.IsingXY(eff, wires=[a(p_idx), a(q_idx)])
                qml.IsingXY(eff, wires=[b(p_idx), b(q_idx)])

        # SA local XY entanglers
        for (p_idx, q_idx) in self.local_pairs:
            ang, logit = next(it)
            eff = self._mask_angle(ang, logit)
            qml.IsingXY(eff, wires=[a(p_idx), a(q_idx)])
            qml.IsingXY(eff, wires=[b(p_idx), b(q_idx)])
        # per-orbital phases
        for s in range(self.n_spatial):
            ang, logit = next(it)
            eff = self._mask_angle(ang, logit)
            qml.RZ(eff, wires=a(s))
            qml.RZ(eff, wires=b(s))

        # SA nonlocal XY (range = nonlocal_step)
        for (p_idx, q_idx) in self.nonlocal_pairs:
            ang, logit = next(it)
            eff = self._mask_angle(ang, logit)
            qml.IsingXY(eff, wires=[a(p_idx), a(q_idx)])
            qml.IsingXY(eff, wires=[b(p_idx), b(q_idx)])

        # PD(2): k_pd2 repeats, same channels
        for _rep in range(self.k_pd2):
            for (p_idx, q_idx) in self.local_pairs:
                ang, logit = next(it)
                eff = self._mask_angle(ang, logit)
                qml.SingleExcitation(eff, wires=[a(p_idx), a(q_idx)])
                qml.SingleExcitation(eff, wires=[b(p_idx), b(q_idx)])
                ang, logit = next(it)
                eff = self._mask_angle(ang, logit)
                qml.IsingXY(eff, wires=[a(p_idx), a(q_idx)])
                qml.IsingXY(eff, wires=[b(p_idx), b(q_idx)])

        # Long-range Jastrow within spin sectors: r_prime rounds, shared angle per round
        for _r in range(self.r_prime):
            ang, logit = next(it)
            eff = self._mask_angle(ang, logit)
            for i in range(self.n_spatial):
                for j in range(i + 1, self.n_spatial):
                    qml.IsingZZ(eff, wires=[a(i), a(j)])
                    qml.IsingZZ(eff, wires=[b(i), b(j)])

        # Residual on-site Jastrow ZZ (alpha-beta within same spatial orbital)
        if self.include_residual_jastrow:
            for s in range(self.n_spatial):
                ang, logit = next(it)
                eff = self._mask_angle(ang, logit)
                qml.IsingZZ(eff, wires=[a(s), b(s)])
        # end of circuit
