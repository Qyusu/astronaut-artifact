from typing import cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings as _warnings

# Suppress known DeprecationWarnings related to NumPy's future __array_wrap__ signature
_warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class TwinPD_Interleave_SAG_LR2GJ_v1_2(BaseVQEAnsatz):
    """TwinPD‑Interleave‑SAG‑LR2GJ (mapping‑aware, symmetry‑clarified v1.2).

    Circuit (fixed order):
        |Psi> = U_PD^(1)  U_G^{SA,loc}  U_PD^(2)  U_G^{SA,R2}  U_J^{LR}  U_J^{res}  |HF>

    Design choices:
    - Spin-adapted orbital operations with interleaved spin wires: a(p)=2p, b(p)=2p+1.
    - PD rounds (commuting, disjoint NN matchings), one shared angle per round.
    - SAG local: SingleExcitation on nearest neighbors, repeated d_loc times.
    - SAG range-2: SingleExcitation on |p-q|=2 pairs, repeated d_r2 times.
    - LR Jastrow (rank R'=2 by default) built from fixed sinusoidal mode vectors v_r.
    - Residual graph Jastrow on NN spatial edges (4 ZZ couplings per spatial edge across spins).
    - HF reference prepared from the active electron count.

    Hyperparameters are auto-scaled with system size and set to conservative defaults for accuracy.

    Args:
        device (BaseDevice): Execution device
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian
        s (int | None): Disjoint PD pairs per round (spatial granularity). Auto if None.
        K1 (int | None): PD(1) rounds. Auto if None.
        K2 (int | None): PD(2) rounds. Auto if None.
        d_loc (int): Repeats of local SAG layer.
        d_r2 (int): Repeats of range-2 SAG layer.
        rank_lr (int | None): Rank of low-rank Jastrow (R'). Auto if None.
        use_residual (bool): Enable residual graph Jastrow.
        use_mode_scalars (bool): Add on-site spin-summed Z phases within the SAG blocks.
        periodic (bool): If True, treat the spatial chain as a ring for NN edges.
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
        rank_lr: int | None = None,
        use_residual: bool = True,
        use_mode_scalars: bool = True,
        periodic: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_so = self.hamiltonian.get_active_spin_orbitals()
        if not isinstance(n_so, int) or n_so <= 0:
            n_so = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orb = int(n_so)
        self.n_spatial = max(0, self.n_spin_orb // 2)

        # Hyperparameters (mapping-aware defaults)
        max_pairs = max(1, self.n_spatial // 2)
        self.s = min(6, max_pairs) if s is None else int(min(max(1, s), max_pairs))
        auto_K = max(1, math.ceil(self.n_spatial / 6))
        self.K1 = int(auto_K if K1 is None else max(1, K1))
        self.K2 = int(auto_K if K2 is None else max(1, K2))
        self.d_loc = int(max(1, d_loc))
        self.d_r2 = int(max(0, d_r2))
        if rank_lr is None:
            self.rank_lr = 2 if self.n_spatial >= 2 else 1
        else:
            self.rank_lr = int(max(1, rank_lr))
        self.use_residual = bool(use_residual)
        self.use_mode_scalars = bool(use_mode_scalars)
        self.periodic = bool(periodic)

        # HF state from electron count
        ne = self.hamiltonian.get_active_electrons()
        if not isinstance(ne, int) or ne <= 0:
            ne = self.hamiltonian.get_electrons()
        self.n_elec = int(max(0, ne))
        self.hf_state = qml.numpy.zeros(self.n_qubits, dtype=int)
        self.hf_state[: min(self.n_elec, self.n_qubits)] = 1

        # Spatial edges
        self.edges_loc: list[tuple[int, int]] = []
        for i in range(self.n_spatial - 1):
            self.edges_loc.append((i, i + 1))
        if self.periodic and self.n_spatial > 2:
            self.edges_loc.append((self.n_spatial - 1, 0))
        self.edges_r2: list[tuple[int, int]] = []
        for i in range(self.n_spatial):
            j = (i + 2) % self.n_spatial if self.periodic and self.n_spatial > 2 else i + 2
            if j < self.n_spatial:
                self.edges_r2.append((i, j))
        # Residual graph (NN by default)
        self.edges_residual = list(self.edges_loc)

        # PD disjoint matchings per round (alternate even/odd starts)
        def matching(round_offset: int) -> list[tuple[int, int]]:
            start = round_offset % 2
            pairs: list[tuple[int, int]] = []
            j = start
            used: set[int] = set()
            # Linear sweep (NN) with optional final wrap handled separately for PD to keep disjointness
            while j + 1 < self.n_spatial:
                if j not in used and (j + 1) not in used:
                    pairs.append((j, j + 1))
                    used.add(j)
                    used.add(j + 1)
                j += 2
            return pairs[: self.s]

        self.pd_edges_1: list[list[tuple[int, int]]] = [matching(r) for r in range(self.K1)]
        self.pd_edges_2: list[list[tuple[int, int]]] = [matching(r + 1) for r in range(self.K2)]

        # Low-rank Jastrow mode vectors (fixed sinusoidal, normalized)
        self.v_modes: list[list[float]] = []
        if self.n_spatial > 0:
            for r in range(self.rank_lr):
                vec = [
                    math.sin((r + 1) * math.pi * (p + 0.5) / self.n_spatial)
                    for p in range(self.n_spatial)
                ]
                norm = math.sqrt(sum(x * x for x in vec)) or 1.0
                self.v_modes.append([x / norm for x in vec])

        # Parameter bookkeeping
        n_pd1 = self.K1
        n_sag_loc = len(self.edges_loc)
        n_pd2 = self.K2
        n_sag_r2 = len(self.edges_r2)
        n_mode_sc = self.n_spatial if self.use_mode_scalars else 0
        n_lr = self.rank_lr
        n_res = len(self.edges_residual) if self.use_residual else 0

        self.sizes = {
            "pd1": n_pd1,
            "sag_loc": n_sag_loc,
            "pd2": n_pd2,
            "sag_r2": n_sag_r2,
            "mode_sc": n_mode_sc,
            "lr": n_lr,
            "res": n_res,
        }
        self.n_params = sum(self.sizes.values())

    # ---------- helpers ----------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _split(self, params: qml.numpy.ndarray) -> dict[str, qml.numpy.ndarray]:
        i = 0
        out: dict[str, qml.numpy.ndarray] = {}
        for key in ["pd1", "sag_loc", "pd2", "sag_r2", "mode_sc", "lr", "res"]:
            n = self.sizes[key]
            if n > 0:
                out[key] = params[i : i + n]
            else:
                out[key] = qml.numpy.array([])
            i += n
        return out

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """TwinPD‑Interleave‑SAG‑LR2GJ v1.2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,)
        """
        # HF reference
        qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        p = self._split(params)

        # PD(1)
        for r, angle in enumerate(p["pd1"]):
            for (i, j) in self.pd_edges_1[r]:
                qml.SingleExcitation(phi=angle, wires=[self._alpha(i), self._alpha(j)])
                qml.SingleExcitation(phi=angle, wires=[self._beta(i), self._beta(j)])

        # SAG local (nearest neighbors), repeated d_loc
        for _ in range(self.d_loc):
            for e_idx, (i, j) in enumerate(self.edges_loc):
                phi = p["sag_loc"][e_idx]
                qml.SingleExcitation(phi=phi, wires=[self._alpha(i), self._alpha(j)])
                qml.SingleExcitation(phi=phi, wires=[self._beta(i), self._beta(j)])
            if self.use_mode_scalars:
                for orb_idx in range(self.n_spatial):
                    lam = p["mode_sc"][orb_idx] if p["mode_sc"].size > 0 else 0.0
                    qml.RZ(phi=lam, wires=self._alpha(orb_idx))
                    qml.RZ(phi=lam, wires=self._beta(orb_idx))

        # PD(2)
        for r, angle in enumerate(p["pd2"]):
            for (i, j) in self.pd_edges_2[r]:
                qml.SingleExcitation(phi=angle, wires=[self._alpha(i), self._alpha(j)])
                qml.SingleExcitation(phi=angle, wires=[self._beta(i), self._beta(j)])

        # SAG range-2
        if self.d_r2 > 0 and len(self.edges_r2) > 0:
            for _ in range(self.d_r2):
                for e_idx, (i, j) in enumerate(self.edges_r2):
                    phi = p["sag_r2"][e_idx]
                    qml.SingleExcitation(phi=phi, wires=[self._alpha(i), self._alpha(j)])
                    qml.SingleExcitation(phi=phi, wires=[self._beta(i), self._beta(j)])

        # Low-rank Jastrow: exp{-i a_r (sum_p v_rp (n_pa+n_pb))^2}
        # Implemented via ZZ couplings plus one-body Z phases (up to global phase).
        for r, a_r in enumerate(p["lr"]):
            if self.n_spatial == 0:
                continue
            v = self.v_modes[r]
            # two-body cross-orbital terms
            for i in range(self.n_spatial):
                for j in range(i + 1, self.n_spatial):
                    theta = a_r * v[i] * v[j]
                    phi_zz = theta / 2.0
                    qml.IsingZZ(phi=phi_zz, wires=[self._alpha(i), self._alpha(j)])
                    qml.IsingZZ(phi=phi_zz, wires=[self._alpha(i), self._beta(j)])
                    qml.IsingZZ(phi=phi_zz, wires=[self._beta(i), self._alpha(j)])
                    qml.IsingZZ(phi=phi_zz, wires=[self._beta(i), self._beta(j)])
            # same-orbital piece ~ (n_pa + n_pb) + 2 n_pa n_pb
            for i in range(self.n_spatial):
                theta_pp = a_r * v[i] * v[i]
                qml.IsingZZ(phi=theta_pp, wires=[self._alpha(i), self._beta(i)])
                qml.RZ(phi=-theta_pp, wires=self._alpha(i))
                qml.RZ(phi=-theta_pp, wires=self._beta(i))

        # Residual graph Jastrow on NN spatial edges
        if self.use_residual and len(self.edges_residual) > 0:
            for e_idx, (i, j) in enumerate(self.edges_residual):
                delta = p["res"][e_idx]
                phi_zz = delta / 2.0
                qml.IsingZZ(phi=phi_zz, wires=[self._alpha(i), self._alpha(j)])
                qml.IsingZZ(phi=phi_zz, wires=[self._alpha(i), self._beta(j)])
                qml.IsingZZ(phi=phi_zz, wires=[self._beta(i), self._alpha(j)])
                qml.IsingZZ(phi=phi_zz, wires=[self._beta(i), self._beta(j)])
