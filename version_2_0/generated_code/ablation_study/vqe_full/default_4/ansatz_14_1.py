from typing import List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class S2UG1J_MDSeed_AutoRank1UG2_LREchoBoosterV3(BaseVQEAnsatz):
    """S2‑UG1‑J + MD‑Seed + Auto Rank‑1 UG2 + LR‑Echo Booster v3

    Spin-adapted, number-conserving ansatz with:
      - MD seeding (spin-tied XY exchange + on-site ZZ pairs),
      - UG1 spin-tied Givens layer (nearest-neighbor XY for both spins),
      - Low-rank Jastrow mode(s) (diagonal, pairwise implementation),
      - Optional rank-1 UG2 (single scalar applied to a chosen edge set),
      - LR-Echo booster across distance bins d∈{2..3, >=4} with clamped kappa/lambda.

    Defaults are conservative and symmetry-preserving.

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian
        md_seed_edges (Optional[int]): number of occupied-virtual seed edges. Default set adaptively.
        enable_md_seed (bool): enable MD seeding block. Default True.
        enable_rank1_ug2 (bool): enable rank-1 UG2 block. Default True.
        rank1_topology (str): edge set for rank-1 UG2: 'n2' (second-neighbors) or 'chain'. Default 'n2'.
        r_jastrow (int): number of low-rank Jastrow modes. Default 1.
        u_modes (Optional[List[List[float]]]): weights per mode (shape r×m). If None, auto-set.
        booster_enable (bool): enable LR-echo booster. Default True.
        rho_mid (float): echo factor for mid-distance bin (2..3). Default 0.6.
        rho_far (float): echo factor for far-distance bin (>=4). Default 0.6.
        kappa_max (float): clamp for |kappa_d|. Default 0.3.
        lambda_max (float): clamp for |lambda_d|. Default 0.5.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        md_seed_edges: Optional[int] = None,
        enable_md_seed: bool = True,
        enable_rank1_ug2: bool = True,
        rank1_topology: str = "n2",
        r_jastrow: int = 1,
        u_modes: Optional[List[List[float]]] = None,
        booster_enable: bool = True,
        rho_mid: float = 0.6,
        rho_far: float = 0.6,
        kappa_max: float = 0.3,
        lambda_max: float = 0.5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # register / system sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # assume spin-orbital mapping, 2 per spatial orbital
        self.m_spatial: int = max(1, self.n_qubits // 2)

        # electrons for HF reference
        ne_act = self.hamiltonian.get_active_electrons()
        if isinstance(ne_act, int) and ne_act > 0:
            self.n_electrons = ne_act
        else:
            self.n_electrons = self.hamiltonian.get_electrons()
        if not isinstance(self.n_electrons, int):
            self.n_electrons = min(self.n_qubits, self.m_spatial * 2)
        self.n_electrons = max(0, min(self.n_electrons, self.n_qubits))

        # hyperparameters
        self.enable_md_seed = enable_md_seed
        self.enable_rank1_ug2 = enable_rank1_ug2
        self.rank1_topology = rank1_topology if rank1_topology in ("n2", "chain") else "n2"
        self.r_jastrow = max(0, int(r_jastrow))
        self.booster_enable = booster_enable
        self.rho_mid = float(rho_mid)
        self.rho_far = float(rho_far)
        self.kappa_max = float(kappa_max)
        self.lambda_max = float(lambda_max)

        # occupied/virtual partition (Hartree–Fock-like)
        self.n_occ_spatial = max(0, min(self.m_spatial, self.n_electrons // 2))
        self.n_virt_spatial = max(0, self.m_spatial - self.n_occ_spatial)

        # MD seed edges (occupied-virtual pairs near the Fermi surface)
        if md_seed_edges is None:
            auto_md = max(1, min(2, self.n_occ_spatial, self.n_virt_spatial))
        else:
            auto_md = max(0, min(int(md_seed_edges), min(self.n_occ_spatial, self.n_virt_spatial)))
        self.md_edges: List[Tuple[int, int]] = []
        for k in range(auto_md):
            i_p = self.n_occ_spatial - 1 - k
            a_p = self.n_occ_spatial + k
            if 0 <= i_p < self.m_spatial and 0 <= a_p < self.m_spatial and i_p < a_p:
                self.md_edges.append((i_p, a_p))

        # UG1 edges (nearest-neighbor along spatial chain)
        self.g1_edges: List[Tuple[int, int]] = [(p, p + 1) for p in range(self.m_spatial - 1)]

        # Rank-1 UG2 edges
        if self.rank1_topology == "n2":
            self.rank1_edges: List[Tuple[int, int]] = [(p, p + 2) for p in range(self.m_spatial - 2)]
        else:  # 'chain'
            self.rank1_edges = list(self.g1_edges)

        # Jastrow mode weights
        if self.r_jastrow > 0 and u_modes is not None:
            # validate and trim/extend per m_spatial
            self.u_modes: List[List[float]] = []
            for t in range(min(len(u_modes), self.r_jastrow)):
                vec = list(u_modes[t])
                if len(vec) < self.m_spatial:
                    # pad with last value
                    if len(vec) == 0:
                        vec = [1.0] * self.m_spatial
                    else:
                        vec = vec + [vec[-1]] * (self.m_spatial - len(vec))
                elif len(vec) > self.m_spatial:
                    vec = vec[: self.m_spatial]
                self.u_modes.append(vec)
            # if fewer provided than r_jastrow, fill remaining with defaults
            while len(self.u_modes) < self.r_jastrow:
                self.u_modes.append(self._default_u_mode(len(self.u_modes)))
        else:
            self.u_modes = [self._default_u_mode(t) for t in range(self.r_jastrow)]

        # Distance bins for LR-echo booster
        self.mid_pairs: List[Tuple[int, int]] = []  # |p-q| in {2,3}
        self.far_pairs: List[Tuple[int, int]] = []  # |p-q| >= 4
        if self.booster_enable:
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

        # MD seed parameters: theta_seed (XY) + phi_seed (on-site ZZ)
        if self.enable_md_seed and len(self.md_edges) > 0:
            n_md = len(self.md_edges)
            self.param_index["theta_seed"] = slice(offset, offset + n_md)
            offset += n_md
            self.param_index["phi_seed"] = slice(offset, offset + n_md)
            offset += n_md
        else:
            self.param_index["theta_seed"] = slice(offset, offset)
            self.param_index["phi_seed"] = slice(offset, offset)

        # UG1 parameters: one per nearest-neighbor edge
        n_g1 = len(self.g1_edges)
        if n_g1 > 0:
            self.param_index["theta_g1"] = slice(offset, offset + n_g1)
            offset += n_g1
        else:
            self.param_index["theta_g1"] = slice(offset, offset)

        # Rank-1 UG2 parameter: single scalar
        if self.enable_rank1_ug2 and len(self.rank1_edges) > 0:
            self.param_index["vartheta_rank1"] = offset
            offset += 1
        else:
            self.param_index["vartheta_rank1"] = None

        # Low-rank Jastrow alphas: one per mode
        if self.r_jastrow > 0:
            self.param_index["alpha_modes"] = slice(offset, offset + self.r_jastrow)
            offset += self.r_jastrow
        else:
            self.param_index["alpha_modes"] = slice(offset, offset)

        # Booster parameters: kappa/lambda for mid and far bins
        if self.booster_enable and (len(self.mid_pairs) + len(self.far_pairs) > 0):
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

        # expose number of trainable parameters
        self.n_params = offset if offset > 0 else 1  # at least 1 to satisfy interface

    def _default_u_mode(self, t: int) -> List[float]:
        """Construct a conservative default u vector for mode t.
        Mode 0: nearly uniform; higher modes: mild linear ramps.
        """
        m = self.m_spatial
        if m <= 0:
            return []
        if t == 0:
            vec = [1.0 for _ in range(m)]
        else:
            # linear ramp centered, small slope
            slope = 0.2 / max(1, m - 1)
            vec = [1.0 + slope * (i - (m - 1) / 2.0) for i in range(m)]
        # L2 normalize for stability
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    @staticmethod
    def _spin_wires(p: int) -> Tuple[int, int]:
        return 2 * p, 2 * p + 1

    @staticmethod
    def _apply_xy_spin_tied(theta, p: int, q: int) -> None:
        # exp(-i theta/2 (XX+YY)) via commuting IsingXX and IsingYY with same parameter
        up_p, dn_p = 2 * p, 2 * p + 1
        up_q, dn_q = 2 * q, 2 * q + 1
        qml.IsingXX(phi=theta, wires=[up_p, up_q])
        qml.IsingYY(phi=theta, wires=[up_p, up_q])
        qml.IsingXX(phi=theta, wires=[dn_p, dn_q])
        qml.IsingYY(phi=theta, wires=[dn_p, dn_q])

    @staticmethod
    def _apply_onsite_pair_phi(phi, p: int) -> None:
        # e^{-i phi/2 Z_{p↑} Z_{p↓}}
        up_p, dn_p = 2 * p, 2 * p + 1
        qml.IsingZZ(phi=phi, wires=[up_p, dn_p])

    @staticmethod
    def _apply_jastrow_pair_nbar(lam, p: int, q: int) -> None:
        # Implement e^{-i lam n̄_p n̄_q} exactly via spin-orbital decomposition
        up_p, dn_p = 2 * p, 2 * p + 1
        up_q, dn_q = 2 * q, 2 * q + 1
        pairs = [(up_p, up_q), (up_p, dn_q), (dn_p, up_q), (dn_p, dn_q)]
        for i, j in pairs:
            # local Z phases from (I - Z_i)/2 (I - Z_j)/2 expansion
            qml.RZ(phi=-lam / 2.0, wires=i)
            qml.RZ(phi=-lam / 2.0, wires=j)
            # entangling ZZ phase
            qml.IsingZZ(phi=lam / 2.0, wires=[i, j])

    def _apply_lowrank_jastrow_mode(self, alpha, u: List[float]) -> None:
        # Implement U = exp(-i (sum_i w_i n_i)^2) with w_{pσ} = alpha * u_p
        if self.m_spatial == 0:
            return
        w_spin = [alpha * u[p // 2] for p in range(2 * self.m_spatial)]
        # single-qubit terms from n_i^2
        for i in range(2 * self.m_spatial):
            c = w_spin[i] * w_spin[i]
            # e^{-i c n_i} -> RZ(-c) up to global phase
            qml.RZ(phi=-c, wires=i)
        # pairwise terms 2 w_i w_j n_i n_j
        for i in range(2 * self.m_spatial):
            for j in range(i + 1, 2 * self.m_spatial):
                c = 2.0 * w_spin[i] * w_spin[j]
                # local Z terms accumulate
                qml.RZ(phi=-c / 2.0, wires=i)
                qml.RZ(phi=-c / 2.0, wires=j)
                # ZZ entangling
                qml.IsingZZ(phi=c / 2.0, wires=[i, j])

    def _clip(self, x, bound: float):
        # differentiable clipping compatible with autodiff backends
        return qml.numpy.clip(x, -bound, bound)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,).
                Access parameters by index or slices; do not reassign 'params'.
        """
        # 0) Prepare HF reference by occupying the lowest n_electrons spin orbitals
        for w in range(self.n_electrons):
            qml.PauliX(wires=w)

        # keep a running view of indices
        # MD-Seed block
        if self.enable_md_seed and len(self.md_edges) > 0:
            th_slice = self.param_index["theta_seed"]
            ph_slice = self.param_index["phi_seed"]
            for k, (p, q) in enumerate(self.md_edges):
                theta_k = params[th_slice][k]
                phi_k = params[ph_slice][k]
                # XY exchange (spin-tied)
                self._apply_xy_spin_tied(theta=theta_k, p=p, q=q)
                # On-site pair ZZ on both sites
                self._apply_onsite_pair_phi(phi=phi_k, p=p)
                self._apply_onsite_pair_phi(phi=phi_k, p=q)

        # UG1: spin-tied nearest-neighbor Givens (XY)
        if len(self.g1_edges) > 0:
            g1_slice = self.param_index["theta_g1"]
            for k, (p, q) in enumerate(self.g1_edges):
                theta_k = params[g1_slice][k]
                self._apply_xy_spin_tied(theta=theta_k, p=p, q=q)

        # Low-rank Jastrow modes
        if self.r_jastrow > 0:
            a_slice = self.param_index["alpha_modes"]
            for t in range(self.r_jastrow):
                alpha_t = params[a_slice][t]
                self._apply_lowrank_jastrow_mode(alpha=alpha_t, u=self.u_modes[t])

        # Rank-1 UG2 (single scalar across selected edges)
        if self.enable_rank1_ug2 and len(self.rank1_edges) > 0 and self.param_index["vartheta_rank1"] is not None:
            vartheta = params[self.param_index["vartheta_rank1"]]
            for (p, q) in self.rank1_edges:
                self._apply_xy_spin_tied(theta=vartheta, p=p, q=q)

        # LR-Echo Booster blocks by distance bins
        if self.booster_enable and (len(self.mid_pairs) + len(self.far_pairs) > 0):
            # mid bin
            if len(self.mid_pairs) > 0 and self.param_index["kappa_mid"] is not None:
                kappa_m = self._clip(params[self.param_index["kappa_mid"]], self.kappa_max)
                lambda_m = self._clip(params[self.param_index["lambda_mid"]], self.lambda_max)
                rho_m = self.rho_mid
                # echo: exp(-i (kappa/4) Sum XY) · exp(-i lambda Sum n̄ n̄) · exp(+i (rho kappa/4) Sum XY)
                # implement per pair trotter step
                xy_pre = 0.5 * kappa_m  # theta for XY block (since exp(-i theta/2 (XX+YY)) and we need kappa/4)
                xy_post = -0.5 * rho_m * kappa_m
                for (p, q) in self.mid_pairs:
                    self._apply_xy_spin_tied(theta=xy_pre, p=p, q=q)
                    self._apply_jastrow_pair_nbar(lam=lambda_m, p=p, q=q)
                    self._apply_xy_spin_tied(theta=xy_post, p=p, q=q)
            # far bin
            if len(self.far_pairs) > 0 and self.param_index["kappa_far"] is not None:
                kappa_f = self._clip(params[self.param_index["kappa_far"]], self.kappa_max)
                lambda_f = self._clip(params[self.param_index["lambda_far"]], self.lambda_max)
                rho_f = self.rho_far
                xy_pre = 0.5 * kappa_f
                xy_post = -0.5 * rho_f * kappa_f
                for (p, q) in self.far_pairs:
                    self._apply_xy_spin_tied(theta=xy_pre, p=p, q=q)
                    self._apply_jastrow_pair_nbar(lam=lambda_f, p=p, q=q)
                    self._apply_xy_spin_tied(theta=xy_post, p=p, q=q)
        return
