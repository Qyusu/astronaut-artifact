from typing import cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TwinPD_R2_SAG_LRJ_v1_2(BaseVQEAnsatz):
    """TwinPD-R2-SAG-LRJ v1.2 ansatz.

    Design (order of unitaries):
        |Psi> = U_PD^(1)  U_G^{SA,loc}  U_G^{SA,R2}  U_PD^(2)  U_J^{LR}  U_J^{res}  |HF>

    Implementation notes:
    - Spin-adapted Gaussian (SAG) blocks are realized with SingleExcitation on alpha/beta simultaneously.
    - Pairwise-Dimer (PD) layers: disjoint matchings per round, single shared angle per round.
    - Low-rank Jastrow (LRJ): rank-R' number-number couplings using fixed sinusoidal mode vectors.
    - Residual graph Jastrow: nearest-neighbor number-number couplings on spatial orbital graph.
    - Interleaved spin-wire convention assumed: wire( p, alpha ) = 2*p, wire( p, beta ) = 2*p+1.
    - Hartree–Fock state |HF> prepared from the electron count.

    Hyperparameters are auto-scaled with system size and have safe defaults validated by the v1.2 study.

    Args:
        device (BaseDevice): execution device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        s (int | None): number of disjoint edges per PD round (auto if None)
        K1 (int | None): number of PD rounds in the first PD block (auto if None)
        K2 (int | None): number of PD rounds in the second PD block (auto if None)
        d_loc (int): repeats of local SAG (nearest-neighbor) rotations
        d_r2 (int): repeats of range-2 SAG rotations
        rank_lrj (int | None): rank R' of the low-rank Jastrow (auto if None)
        use_residual (bool): enable residual Jastrow block
        use_mode_scalars (bool): enable per-mode on-site Z phases in SAG
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        s: int | None = None,
        K1: int | None = None,
        K2: int | None = None,
        d_loc: int = 2,
        d_r2: int = 1,
        rank_lrj: int | None = None,
        use_residual: bool = True,
        use_mode_scalars: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_active_spin_orbitals()
        if not isinstance(n_spin_orb, int) or n_spin_orb <= 0:
            n_spin_orb = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orb = int(n_spin_orb)
        self.n_spatial: int = self.n_spin_orb // 2

        # Hyperparameters (auto defaults per v1.2 recommendations)
        # s: sparsification per PD round (cap by available disjoint NN pairs)
        max_pairs_per_round = max(1, self.n_spatial // 2)
        self.s = min(6, max_pairs_per_round) if s is None else int(min(s, max_pairs_per_round))
        # PD rounds
        auto_K = max(1, math.ceil(self.n_spatial / 6))
        self.K1 = int(auto_K if K1 is None else max(1, K1))
        self.K2 = int(auto_K if K2 is None else max(1, K2))
        # SAG depths
        self.d_loc = int(max(1, d_loc))
        self.d_r2 = int(max(0, d_r2))
        # LR Jastrow rank
        if rank_lrj is None:
            self.rank_lrj = 2 if self.n_spatial >= 2 else 1
        else:
            self.rank_lrj = int(max(1, rank_lrj))
        self.use_residual = bool(use_residual)
        self.use_mode_scalars = bool(use_mode_scalars)

        # Precompute HF reference bitstring (fill lowest spin orbitals)
        ne_act = self.hamiltonian.get_active_electrons()
        if not isinstance(ne_act, int) or ne_act <= 0:
            ne_act = self.hamiltonian.get_electrons()
        self.n_elec = int(ne_act)
        self.hf_state = qml.numpy.zeros(self.n_qubits, dtype=int)
        self.hf_state[: min(self.n_elec, self.n_qubits)] = 1

        # Precompute graph structures (spatial indices)
        self.edges_loc = [(i, i + 1) for i in range(self.n_spatial - 1)]
        self.edges_r2 = [(i, i + 2) for i in range(self.n_spatial - 2)] if self.n_spatial >= 3 else []
        self.edges_residual = list(self.edges_loc)

        # PD disjoint edge schedules per round (alternate even/odd NN matchings)
        def matching(offset: int) -> list[tuple[int, int]]:
            start = offset % 2
            pairs: list[tuple[int, int]] = []
            j = start
            while j + 1 < self.n_spatial:
                pairs.append((j, j + 1))
                j += 2
            return pairs[: self.s]

        self.pd_edges_1 = [matching(r) for r in range(self.K1)]
        self.pd_edges_2 = [matching(r + 1) for r in range(self.K2)]

        # Low-rank Jastrow mode vectors v_rp (fixed, sinusoidal for coverage)
        # v_r[p] = sin((r+1) * pi * (p + 0.5) / N)
        self.v_modes = []
        if self.n_spatial > 0:
            for r in range(self.rank_lrj):
                vec = [
                    math.sin((r + 1) * math.pi * (p + 0.5) / max(1, self.n_spatial))
                    for p in range(self.n_spatial)
                ]
                # Normalize modes to unit l2 (stability)
                norm = math.sqrt(sum(x * x for x in vec)) or 1.0
                self.v_modes.append([x / norm for x in vec])

        # Parameter layout and total count
        # PD1: K1
        n_pd1 = self.K1
        # SAG loc: one param per edge
        n_sag_loc = len(self.edges_loc)
        # SAG R2: one param per edge
        n_sag_r2 = len(self.edges_r2)
        # per-mode scalars: one per spatial orbital (optional; if disabled count 0)
        n_mode_scalars = self.n_spatial if self.use_mode_scalars else 0
        # PD2: K2
        n_pd2 = self.K2
        # LR Jastrow: rank parameters a_r
        n_lrj = self.rank_lrj
        # Residual Jastrow: one per residual edge
        n_res = len(self.edges_residual) if self.use_residual else 0

        self.sizes = {
            "pd1": n_pd1,
            "sag_loc": n_sag_loc,
            "sag_r2": n_sag_r2,
            "mode_scalars": n_mode_scalars,
            "pd2": n_pd2,
            "lrj": n_lrj,
            "res": n_res,
        }
        self.n_params = sum(self.sizes.values())

    # ----------------- helper indexing -----------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _split_params(self, params: qml.numpy.ndarray) -> dict[str, qml.numpy.ndarray]:
        i = 0
        out: dict[str, qml.numpy.ndarray] = {}
        for key in [
            "pd1",
            "sag_loc",
            "sag_r2",
            "mode_scalars",
            "pd2",
            "lrj",
            "res",
        ]:
            n = self.sizes[key]
            if n > 0:
                out[key] = params[i : i + n]
            else:
                out[key] = qml.numpy.array([])
            i += n
        return out

    # ----------------- main circuit -----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the TwinPD-R2-SAG-LRJ v1.2 ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        # Prepare Hartree–Fock reference state
        qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        parts = self._split_params(params)

        # 1) PD block 1: K1 rounds, each round uses shared angle for its disjoint pairs
        for r, angle in enumerate(parts["pd1"]):
            for (p, q) in self.pd_edges_1[r]:
                # spin-adapted two-mode excitation applied to alpha and beta
                qml.SingleExcitation(phi=angle, wires=[self._alpha(p), self._alpha(q)])
                qml.SingleExcitation(phi=angle, wires=[self._beta(p), self._beta(q)])

        # 2) Spin-adapted Gaussian (local)
        for _ in range(self.d_loc):
            for e_idx, (p, q) in enumerate(self.edges_loc):
                phi = parts["sag_loc"][e_idx]
                qml.SingleExcitation(phi=phi, wires=[self._alpha(p), self._alpha(q)])
                qml.SingleExcitation(phi=phi, wires=[self._beta(p), self._beta(q)])

        # 3) Spin-adapted Gaussian (range-2)
        if self.d_r2 > 0 and len(self.edges_r2) > 0:
            for _ in range(self.d_r2):
                for e_idx, (p, q) in enumerate(self.edges_r2):
                    phi = parts["sag_r2"][e_idx]
                    qml.SingleExcitation(phi=phi, wires=[self._alpha(p), self._alpha(q)])
                    qml.SingleExcitation(phi=phi, wires=[self._beta(p), self._beta(q)])

        # 4) Per-mode scalars (on-site Z phases equally on alpha and beta)
        if self.use_mode_scalars and self.n_spatial > 0:
            for p, lam in enumerate(parts["mode_scalars"]):
                qml.RZ(phi=lam, wires=self._alpha(p))
                qml.RZ(phi=lam, wires=self._beta(p))

        # 5) PD block 2
        for r, angle in enumerate(parts["pd2"]):
            for (p, q) in self.pd_edges_2[r]:
                qml.SingleExcitation(phi=angle, wires=[self._alpha(p), self._alpha(q)])
                qml.SingleExcitation(phi=angle, wires=[self._beta(p), self._beta(q)])

        # 6) Low-rank Jastrow: U = prod_r exp{-i a_r (sum_p v_rp (n_pa + n_pb))^2}
        # Implement via ZZ couplings across spin combinations and same-orbital ZZ; include single-Z phases approx.
        for r, a_r in enumerate(parts["lrj"]):
            if self.n_spatial == 0:
                continue
            v = self.v_modes[r]
            # Cross-orbital couplings p < q
            for p in range(self.n_spatial):
                for q_ in range(p + 1, self.n_spatial):
                    coeff = a_r * v[p] * v[q_]
                    phi_zz = coeff / 2.0  # IsingZZ(phi) = exp(-i phi/2 Z Z) -> phi = 2*gamma, gamma = coeff/4
                    # four spin combinations
                    qml.IsingZZ(phi_zz, wires=[self._alpha(p), self._alpha(q_)])
                    qml.IsingZZ(phi_zz, wires=[self._alpha(p), self._beta(q_)])
                    qml.IsingZZ(phi_zz, wires=[self._beta(p), self._alpha(q_)])
                    qml.IsingZZ(phi_zz, wires=[self._beta(p), self._beta(q_)])
            # Same-orbital coupling (n_pa + n_pb)^2 = n_pa + n_pb + 2 n_pa n_pb
            for p in range(self.n_spatial):
                coeff_pp = a_r * v[p] * v[p]
                # ZZ on (alpha,beta) with phi = a_r * v_p^2
                qml.IsingZZ(coeff_pp, wires=[self._alpha(p), self._beta(p)])
                # Single-Z phases approximating one-body n terms (global phase ignored)
                qml.RZ(phi=-coeff_pp, wires=self._alpha(p))
                qml.RZ(phi=-coeff_pp, wires=self._beta(p))

        # 7) Residual graph Jastrow: nearest-neighbor number-number
        if self.use_residual and len(self.edges_residual) > 0:
            for e_idx, (p, q) in enumerate(self.edges_residual):
                delta = parts["res"][e_idx]
                phi_zz = delta / 2.0
                qml.IsingZZ(phi_zz, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingZZ(phi_zz, wires=[self._alpha(p), self._beta(q)])
                qml.IsingZZ(phi_zz, wires=[self._beta(p), self._alpha(q)])
                qml.IsingZZ(phi_zz, wires=[self._beta(p), self._beta(q)])
