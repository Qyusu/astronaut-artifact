from typing import List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import warnings

# suppress NumPy 2.0 __array_wrap__ deprecation warnings
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments*",
    category=DeprecationWarning,
)
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments*",
    category=FutureWarning,
)


class S2SigmaPiUG1J_MDSeed_Rank1SigmaPi_LREchoBooster(BaseVQEAnsatz):
    """S2-σπ-UG1-J + MD-Seed + Rank-1 σ↔π + LR Echo Booster (device-adaptive)

    Spin-tied fermionic exchanges (with optional strict Z-chain enforcement),
    low-rank diagonal Jastrow layers, MD seeding, a rank-1 σ↔π exchange layer,
    and a two-distance-bin LR echo booster. Independent of the number of qubits.

    Args:
        device: backend wrapper
        hamiltonian: MolecularHamiltonian
        md_seed_edges (Optional[int]): number of occupied-virtual seed links (auto if None)
        enable_md_seed (bool): include MD-seeding block
        ug1_groups (int): number of tied-parameter groups for nearest-neighbor UG1
        include_nn_jastrow (bool): add tied Jastrow on nearest-neighbor spatial pairs
        rank1_sigpi (bool): include rank-1 σ↔π exchange layer (even→odd pairs)
        enforce_strict (bool): if True uses FermionicSingleExcitation (with Z chains);
            if False, uses local XX/YY (depth-reduced, approximate)
        rho (float): echo factor for LR booster (0<=rho<=1)
        kappa_max (float): clamp for |kappa| in booster
        lambda_max (float): clamp for |lambda| in booster
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        md_seed_edges: Optional[int] = None,
        enable_md_seed: bool = True,
        ug1_groups: int = 1,
        include_nn_jastrow: bool = True,
        rank1_sigpi: bool = True,
        enforce_strict: bool = True,
        rho: float = 0.6,
        kappa_max: float = 0.3,
        lambda_max: float = 0.2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # register sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.m_spatial: int = max(1, self.n_qubits // 2)

        # electrons (prefer active if available)
        ne_act = self.hamiltonian.get_active_electrons()
        if isinstance(ne_act, int) and ne_act > 0:
            self.n_electrons = ne_act
        else:
            ne_tot = self.hamiltonian.get_electrons()
            self.n_electrons = int(ne_tot) if isinstance(ne_tot, int) else min(self.n_qubits, 2 * self.m_spatial)
        self.n_electrons = max(0, min(self.n_electrons, self.n_qubits))

        # hyperparameters
        self.enable_md_seed = bool(enable_md_seed)
        self.ug1_groups = max(1, int(ug1_groups))
        self.include_nn_jastrow = bool(include_nn_jastrow)
        self.rank1_sigpi = bool(rank1_sigpi)
        self.enforce_strict = bool(enforce_strict)
        self.rho = float(rho)
        self.kappa_max = float(kappa_max)
        self.lambda_max = float(lambda_max)

        # HF partition
        self.n_occ_spatial = max(0, min(self.m_spatial, self.n_electrons // 2))
        self.n_virt_spatial = max(0, self.m_spatial - self.n_occ_spatial)

        # MD seed edges (occupied-virtual near Fermi)
        if md_seed_edges is None:
            md_auto = max(1, min(2, self.n_occ_spatial, self.n_virt_spatial))
        else:
            md_auto = max(0, min(int(md_seed_edges), min(self.n_occ_spatial, self.n_virt_spatial)))
        self.md_edges: List[Tuple[int, int]] = []
        for k in range(md_auto):
            i = self.n_occ_spatial - 1 - k
            a = self.n_occ_spatial + k
            if 0 <= i < self.m_spatial and 0 <= a < self.m_spatial and i < a:
                self.md_edges.append((i, a))

        # UG1 nearest-neighbor edges
        self.nn_edges: List[Tuple[int, int]] = [(p, p + 1) for p in range(self.m_spatial - 1)]

        # Rank-1 σ↔π edges (even→odd neighboring pairs subset)
        self.sigpi_edges: List[Tuple[int, int]] = [(p, p + 1) for p in range(0, self.m_spatial - 1, 2)]

        # LR booster distance bins
        self.mid_pairs: List[Tuple[int, int]] = []  # |p-q| in {2,3}
        self.far_pairs: List[Tuple[int, int]] = []  # |p-q| >= 4
        for p in range(self.m_spatial):
            for q in range(p + 1, self.m_spatial):
                d = q - p
                if 2 <= d <= 3:
                    self.mid_pairs.append((p, q))
                elif d >= 4:
                    self.far_pairs.append((p, q))

        # parameter indexing layout
        self.param_index = {}
        offset = 0

        # MD seed params
        if self.enable_md_seed and len(self.md_edges) > 0:
            n_md = len(self.md_edges)
            self.param_index["theta_seed"] = slice(offset, offset + n_md)  # XY
            offset += n_md
            self.param_index["phi_seed"] = slice(offset, offset + n_md)  # on-site ZZ (both sites)
            offset += n_md
        else:
            self.param_index["theta_seed"] = slice(offset, offset)
            self.param_index["phi_seed"] = slice(offset, offset)

        # UG1 tied groups
        n_nn = len(self.nn_edges)
        if n_nn > 0:
            g = min(self.ug1_groups, n_nn)
            self.ug1_groups = g
            self.param_index["Theta_ug1"] = slice(offset, offset + g)
            offset += g
        else:
            self.param_index["Theta_ug1"] = slice(offset, offset)

        # Nearest-neighbor Jastrow
        if self.include_nn_jastrow and n_nn > 0:
            self.param_index["lambda_nn"] = offset
            offset += 1
        else:
            self.param_index["lambda_nn"] = None

        # Rank-1 σ↔π scalar
        if self.rank1_sigpi and len(self.sigpi_edges) > 0:
            self.param_index["vartheta_sigpi"] = offset
            offset += 1
        else:
            self.param_index["vartheta_sigpi"] = None

        # LR echo booster scalars
        have_boost = (len(self.mid_pairs) + len(self.far_pairs)) > 0
        if have_boost:
            self.param_index["kappa_mid"] = offset
            offset += 1
            self.param_index["lambda_mid"] = offset
            offset += 1
            self.param_index["kappa_far"] = offset
            offset += 1
            self.param_index["lambda_far"] = offset
            offset += 1
        else:
            self.param_index["kappa_mid"] = None
            self.param_index["lambda_mid"] = None
            self.param_index["kappa_far"] = None
            self.param_index["lambda_far"] = None

        # expose parameter count (>=1 to satisfy interface)
        self.n_params = offset if offset > 0 else 1

    # ---------- helpers ----------
    @staticmethod
    def _spin_wires(p: int) -> Tuple[int, int]:
        return 2 * p, 2 * p + 1

    @staticmethod
    def _path(i: int, j: int) -> List[int]:
        return list(range(i, j + 1)) if i <= j else list(range(i, j - 1, -1))

    def _apply_xy_spin_tied_strict(self, theta: float, p: int, q: int) -> None:
        # exp(-i theta/2 (XZX + YZY)) via FermionicSingleExcitation on full wire interval
        up_p, dn_p = 2 * p, 2 * p + 1
        up_q, dn_q = 2 * q, 2 * q + 1
        qml.FermionicSingleExcitation(weight=theta, wires=self._path(up_p, up_q))
        qml.FermionicSingleExcitation(weight=theta, wires=self._path(dn_p, dn_q))

    def _apply_xy_spin_tied_local(self, theta: float, p: int, q: int) -> None:
        # approximate local exchange using XX+YY without parity strings
        up_p, dn_p = 2 * p, 2 * p + 1
        up_q, dn_q = 2 * q, 2 * q + 1
        qml.IsingXX(phi=theta, wires=[up_p, up_q])
        qml.IsingYY(phi=theta, wires=[up_p, up_q])
        qml.IsingXX(phi=theta, wires=[dn_p, dn_q])
        qml.IsingYY(phi=theta, wires=[dn_p, dn_q])

    @staticmethod
    def _apply_onsite_pair(phi: float, p: int) -> None:
        up_p, dn_p = 2 * p, 2 * p + 1
        qml.IsingZZ(phi=phi, wires=[up_p, dn_p])

    @staticmethod
    def _apply_jastrow_pair(lmbd: float, p: int, q: int) -> None:
        # e^{-i lambda n̄_p n̄_q} implemented exactly via spin-orbital decomposition
        up_p, dn_p = 2 * p, 2 * p + 1
        up_q, dn_q = 2 * q, 2 * q + 1
        pairs = [(up_p, up_q), (up_p, dn_q), (dn_p, up_q), (dn_p, dn_q)]
        for i, j in pairs:
            qml.RZ(phi=-lmbd / 2.0, wires=i)
            qml.RZ(phi=-lmbd / 2.0, wires=j)
            qml.IsingZZ(phi=lmbd / 2.0, wires=[i, j])

    def _clip(self, x: float, b: float):
        # interface-agnostic clipping for scalars/0-D tensors
        return qml.math.clip(x, -b, b)

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,).
        """
        # HF reference: occupy the lowest n_electrons spin orbitals
        for w in range(self.n_electrons):
            qml.PauliX(wires=w)

        apply_xy = self._apply_xy_spin_tied_strict if self.enforce_strict else self._apply_xy_spin_tied_local

        # MD-Seed: XY on (i,a) with on-site ZZ at i and a
        if self.enable_md_seed and len(self.md_edges) > 0:
            th_s = self.param_index["theta_seed"]
            ph_s = self.param_index["phi_seed"]
            for k, (p, q) in enumerate(self.md_edges):
                theta_k = params[th_s][k] if th_s.stop > th_s.start else 0.0
                phi_k = params[ph_s][k] if ph_s.stop > ph_s.start else 0.0
                apply_xy(theta=theta_k, p=p, q=q)
                self._apply_onsite_pair(phi=phi_k, p=p)
                self._apply_onsite_pair(phi=phi_k, p=q)

        # UG1: nearest-neighbor, grouped/tied
        if len(self.nn_edges) > 0:
            gslice = self.param_index["Theta_ug1"]
            g = gslice.stop - gslice.start
            if g > 0:
                # partition edges into g groups (contiguous blocks)
                n_edges = len(self.nn_edges)
                for idx, (p, q) in enumerate(self.nn_edges):
                    grp = (idx * g) // n_edges
                    theta_g = params[gslice][grp]
                    apply_xy(theta=theta_g, p=p, q=q)

        # Nearest-neighbor diagonal Jastrow
        if self.include_nn_jastrow and self.param_index["lambda_nn"] is not None and len(self.nn_edges) > 0:
            lam_nn = params[self.param_index["lambda_nn"]]
            for (p, q) in self.nn_edges:
                self._apply_jastrow_pair(lmbd=lam_nn, p=p, q=q)

        # Rank-1 σ↔π exchange
        if self.rank1_sigpi and self.param_index["vartheta_sigpi"] is not None and len(self.sigpi_edges) > 0:
            vartheta = params[self.param_index["vartheta_sigpi"]]
            for (p, q) in self.sigpi_edges:
                apply_xy(theta=vartheta, p=p, q=q)

        # LR Echo Booster: mid and far bins
        # Use FermionicSingleExcitation-based pre/post XY with echo rho, and Jastrow in the middle
        if (len(self.mid_pairs) + len(self.far_pairs)) > 0:
            # mid bin
            if self.param_index["kappa_mid"] is not None and len(self.mid_pairs) > 0:
                kappa_m = self._clip(params[self.param_index["kappa_mid"]], self.kappa_max)
                lambda_m = self._clip(params[self.param_index["lambda_mid"]], self.lambda_max)
                pre_theta = 0.5 * kappa_m
                post_theta = -0.5 * self.rho * kappa_m
                for (p, q) in self.mid_pairs:
                    apply_xy(theta=pre_theta, p=p, q=q)
                    self._apply_jastrow_pair(lmbd=lambda_m, p=p, q=q)
                    apply_xy(theta=post_theta, p=p, q=q)
            # far bin
            if self.param_index["kappa_far"] is not None and len(self.far_pairs) > 0:
                kappa_f = self._clip(params[self.param_index["kappa_far"]], self.kappa_max)
                lambda_f = self._clip(params[self.param_index["lambda_far"]], self.lambda_max)
                pre_theta = 0.5 * kappa_f
                post_theta = -0.5 * self.rho * kappa_f
                for (p, q) in self.far_pairs:
                    apply_xy(theta=pre_theta, p=p, q=q)
                    self._apply_jastrow_pair(lmbd=lambda_f, p=p, q=q)
                    apply_xy(theta=post_theta, p=p, q=q)

        return
