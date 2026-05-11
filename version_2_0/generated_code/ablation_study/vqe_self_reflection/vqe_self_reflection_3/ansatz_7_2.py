from typing import Dict, List, Optional, Tuple, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane.numpy as pnp
import numpy as np


class EchoCoreOVmsTreePairPairEchoAXY2(BaseVQEAnsatz):
    """EchoCore-OVms-TreePair (Pair‑Echo+AXY2):
    Echoed Edge‑Local XY and Echoed Pair First Pass, Multiscale OV and Tree Pair Boosters,
    then Anisotropic Screened Layers (refined).

    Notes:
    - Number/Sz conservation via spin-locked Single/Double excitations.
    - Echoed XY and Pair blocks in first pass using ZZ phase pre/post.
    - OV multi-scale uses one global angle per dyadic depth (independent of qubit count).
    - Later AXY2 layers implemented with spin-anisotropic SingleExcitation parameters per distance bin.
    - Jastrow blocks are distance-binned IsingZZ terms.

    The number of trainable parameters depends only on hyperparameters (bins, depths, layers),
    not on the number of qubits, satisfying size-independence.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        # First-pass (echo) distance bins
        D_xy1: int = 2,
        D_pair1: int = 1,
        # Later layers bins/depths (kept constant to be size-independent)
        D_xy: int = 2,
        D_pair: int = 1,
        D_max: int = 3,
        # OV multi-scale depth (global, per depth one parameter)
        D_ov: int = 2,
        # Pair tree booster depth (levels) independent of system size
        L_tree: int = 1,
        # Spin wire ordering
        spin_order: str = "interleaved",
        # Gaussian preconditioning
        pre_givens_depth: int = 1,
        gaussian_prep_strength: float = 0.12,
        # Echo toggles
        use_echo_xy_first: bool = True,
        use_echo_pair_first: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Basic checks/derivations
        if self.n_qubits < 1:
            raise ValueError("Hamiltonian requires at least one qubit.")

        self.spin_order: str = spin_order if spin_order in ("interleaved", "block") else "interleaved"
        self.N_spat: int = max(1, self.n_qubits // 2)

        # Electrons (active preferred)
        e_active: int = self.hamiltonian.get_active_electrons()
        if e_active <= 0:
            e_active = self.hamiltonian.get_electrons()
        self.n_elec: int = max(0, int(e_active))

        # Balanced alpha/beta occupancy estimate
        n_alpha_occ = (self.n_elec + 1) // 2
        n_beta_occ = self.n_elec // 2
        self.n_occ_pairs: int = min(self.N_spat, n_alpha_occ, n_beta_occ)
        self.n_virt: int = max(0, self.N_spat - self.n_occ_pairs)

        # Hyperparameters (kept constant by default to ensure size-independence)
        self.L: int = max(1, int(L))
        self.D_xy1: int = max(0, int(D_xy1))
        self.D_pair1: int = max(0, int(D_pair1))
        self.D_xy: int = max(0, int(D_xy))
        self.D_pair: int = max(0, int(D_pair))
        self.D_max: int = max(0, int(D_max))
        self.D_ov: int = max(0, int(D_ov))
        self.L_tree: int = max(0, int(L_tree))

        self.pre_givens_depth: int = max(0, int(pre_givens_depth))
        self.gaussian_prep_strength: float = float(gaussian_prep_strength)
        self.use_echo_xy_first: bool = bool(use_echo_xy_first)
        self.use_echo_pair_first: bool = bool(use_echo_pair_first)

        # Precompute index layout (size-independent)
        self._index_map: Dict[str, Tuple[int, int]] = {}
        self._layer_index_map: List[Dict[str, Tuple[int, int]]] = []
        start = 0

        # OV multi-scale: one global angle per dyadic depth
        self._index_map["ov_ms"] = (start, self.D_ov)
        start += self.D_ov

        # XY-echo first pass: for each distance bin, two parameters (theta, alpha_echo)
        self._index_map["xy_echo_theta"] = (start, self.D_xy1)
        start += self.D_xy1
        self._index_map["xy_echo_alpha"] = (start, self.D_xy1)
        start += self.D_xy1

        # Pair-echo first pass: for each distance bin, two parameters (phi, zeta_echo)
        self._index_map["pair_echo_phi"] = (start, self.D_pair1)
        start += self.D_pair1
        self._index_map["pair_echo_zeta"] = (start, self.D_pair1)
        start += self.D_pair1

        # Pair tree booster: one parameter per level
        self._index_map["pair_tree"] = (start, self.L_tree)
        start += self.L_tree

        # Jastrow layer 1: one parameter per distance bin
        self._index_map["j1"] = (start, self.D_max)
        start += self.D_max

        # Subsequent layers 2..L
        for _ in range(max(0, self.L - 1)):
            layer_map: Dict[str, Tuple[int, int]] = {}
            # AXY2: spin-anisotropic (alpha and beta parameters) per distance bin
            layer_map["axy2_alpha"] = (start, self.D_xy)
            start += self.D_xy
            layer_map["axy2_beta"] = (start, self.D_xy)
            start += self.D_xy
            # pair(l): one parameter per distance bin
            layer_map["pair"] = (start, self.D_pair)
            start += self.D_pair
            # Jastrow(l): one parameter per distance bin
            layer_map["j"] = (start, self.D_max)
            start += self.D_max
            self._layer_index_map.append(layer_map)

        self.n_params: int = start

    # -------------- wire helpers --------------
    def _alpha_wire(self, s: int) -> int:
        return 2 * s if self.spin_order == "interleaved" else s

    def _beta_wire(self, s: int) -> int:
        return 2 * s + 1 if self.spin_order == "interleaved" else s + self.N_spat

    # -------------- primitive blocks --------------
    def _xy_echo_pair(self, theta: float, alpha_echo, p: int, q: int) -> None:
        # Apply echoed XY (implemented with SingleExcitation) per spin channel
        a_p, a_q = self._alpha_wire(p), self._alpha_wire(q)
        b_p, b_q = self._beta_wire(p), self._beta_wire(q)
        if self.use_echo_xy_first:
            qml.IsingZZ(phi=alpha_echo, wires=[a_p, a_q])
            qml.IsingZZ(phi=alpha_echo, wires=[b_p, b_q])
            qml.SingleExcitation(phi=theta, wires=[a_p, a_q])
            qml.SingleExcitation(phi=theta, wires=[b_p, b_q])
            qml.IsingZZ(phi=-alpha_echo, wires=[a_p, a_q])
            qml.IsingZZ(phi=-alpha_echo, wires=[b_p, b_q])
        else:
            qml.SingleExcitation(phi=theta, wires=[a_p, a_q])
            qml.SingleExcitation(phi=theta, wires=[b_p, b_q])

    def _pair_echo_block(self, phi, zeta_echo, p: int, q: int) -> None:
        # Seniority-zero pair hop with echo phases on spatial ZZ (alpha and beta)
        a_p, b_p = self._alpha_wire(p), self._beta_wire(p)
        a_q, b_q = self._alpha_wire(q), self._beta_wire(q)
        if self.use_echo_pair_first:
            qml.IsingZZ(phi=zeta_echo, wires=[a_p, a_q])
            qml.IsingZZ(phi=zeta_echo, wires=[b_p, b_q])
            qml.FermionicDoubleExcitation(weight=phi, wires1=[a_q, b_q], wires2=[a_p, b_p])
            qml.IsingZZ(phi=-zeta_echo, wires=[a_p, a_q])
            qml.IsingZZ(phi=-zeta_echo, wires=[b_p, b_q])
        else:
            qml.FermionicDoubleExcitation(weight=phi, wires1=[a_q, b_q], wires2=[a_p, b_p])

    def _ov_ms_block(self, theta_depth, depth: int, occ_idx: List[int], virt_idx: List[int]) -> None:
        # Apply OV couplings for a given dyadic depth with a single tied angle across all occupied indices
        if len(occ_idx) == 0 or len(virt_idx) == 0:
            return
        stride = 1 << depth
        V = len(virt_idx)
        for k, i in enumerate(occ_idx):
            a = virt_idx[(k + stride) % V]
            qml.SingleExcitation(phi=theta_depth, wires=[self._alpha_wire(i), self._alpha_wire(a)])
            qml.SingleExcitation(phi=theta_depth, wires=[self._beta_wire(i), self._beta_wire(a)])

    def _pair_tree_level(self, zeta_level, level: int, occ_idx: List[int], virt_idx: List[int]) -> None:
        if len(occ_idx) == 0 or len(virt_idx) == 0:
            return
        stride = 1 << level
        V = len(virt_idx)
        for k, i in enumerate(occ_idx):
            a = virt_idx[(k + stride) % V]
            qml.FermionicDoubleExcitation(
                weight=zeta_level,
                wires1=[self._alpha_wire(i), self._beta_wire(i)],
                wires2=[self._alpha_wire(a), self._beta_wire(a)],
            )

    def _jastrow_bin(self, phi, r: int) -> None:
        if r <= 0:
            return
        for p in range(0, max(0, self.N_spat - r)):
            q = p + r
            qml.IsingZZ(phi=phi, wires=[self._alpha_wire(p), self._alpha_wire(q)])
            qml.IsingZZ(phi=phi, wires=[self._beta_wire(p), self._beta_wire(q)])

    # -------------- main circuit --------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the EchoCore-OVms-TreePair (Pair‑Echo+AXY2) ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
        """
        # HF reference |HF>
        hf = np.zeros(self.n_qubits, dtype=int)
        if self.n_elec > 0:
            fill = min(self.n_elec, self.n_qubits)
            hf[:fill] = 1
        qml.BasisState(state=hf, wires=list(range(self.n_qubits)))

        # Gaussian preconditioning: fixed small OrbitalRotation layers between neighboring spatial orbitals
        if self.N_spat >= 2 and self.pre_givens_depth > 0:
            for d in range(self.pre_givens_depth):
                angle = float(self.gaussian_prep_strength) * (0.8 ** d)
                for s in range(self.N_spat - 1):
                    qml.OrbitalRotation(
                        phi=angle,
                        wires=[
                            self._alpha_wire(s),
                            self._beta_wire(s),
                            self._alpha_wire(s + 1),
                            self._beta_wire(s + 1),
                        ],
                    )

        # Occupied/virtual index sets
        occ_idx = list(range(self.n_occ_pairs))
        virt_idx = list(range(self.n_occ_pairs, self.N_spat)) if self.n_virt > 0 else []

        # OV multi-scale (global per depth)
        start, count = self._index_map["ov_ms"]
        for d in range(count):
            theta_d = params[start + d]
            self._ov_ms_block(theta_depth=theta_d, depth=d, occ_idx=occ_idx, virt_idx=virt_idx)

        # First-pass XY-echo (distance-binned)
        start_t, cnt_t = self._index_map["xy_echo_theta"]
        start_a, cnt_a = self._index_map["xy_echo_alpha"]
        for b in range(min(cnt_t, cnt_a)):
            theta_b = params[start_t + b]
            alpha_b = params[start_a + b]
            r = b + 1
            for p in range(0, max(0, self.N_spat - r)):
                q = p + r
                self._xy_echo_pair(theta=theta_b, alpha_echo=alpha_b, p=p, q=q)

        # First-pass Pair-echo (distance-binned on spatial orbitals)
        start_p, cnt_p = self._index_map["pair_echo_phi"]
        start_z, cnt_z = self._index_map["pair_echo_zeta"]
        if len(occ_idx) > 0 and len(virt_idx) > 0:
            for b in range(min(cnt_p, cnt_z)):
                phi_b = params[start_p + b]
                zeta_b = params[start_z + b]
                r = b + 1
                for i in occ_idx:
                    a = virt_idx[(i + r - 1) % len(virt_idx)]
                    self._pair_echo_block(phi=phi_b, zeta_echo=zeta_b, p=i, q=a)

        # Pair tree booster
        start_tree, cnt_tree = self._index_map["pair_tree"]
        for level in range(cnt_tree):
            zeta_lvl = params[start_tree + level]
            self._pair_tree_level(zeta_level=zeta_lvl, level=level, occ_idx=occ_idx, virt_idx=virt_idx)

        # Jastrow layer 1
        start_j1, cnt_j1 = self._index_map["j1"]
        for b in range(cnt_j1):
            phi_b = params[start_j1 + b]
            r = b + 1
            self._jastrow_bin(phi=phi_b, r=r)

        # Subsequent layers l = 2..L
        for layer_map in self._layer_index_map:
            # AXY2: spin-anisotropic SingleExcitations per distance bin
            sa, cnt_sa = layer_map["axy2_alpha"]
            sb, cnt_sb = layer_map["axy2_beta"]
            for b in range(min(cnt_sa, cnt_sb)):
                theta_a = params[sa + b]
                theta_b = params[sb + b]
                r = b + 1
                for p in range(0, max(0, self.N_spat - r)):
                    q = p + r
                    # alpha-channel
                    qml.SingleExcitation(phi=theta_a, wires=[self._alpha_wire(p), self._alpha_wire(q)])
                    # beta-channel
                    qml.SingleExcitation(phi=theta_b, wires=[self._beta_wire(p), self._beta_wire(q)])

            # pair(l): distance-binned double excitations from occ to virt
            sp, cnt_sp = layer_map["pair"]
            if len(occ_idx) > 0 and len(virt_idx) > 0:
                for b in range(cnt_sp):
                    phi_b = params[sp + b]
                    r = b + 1
                    for i in occ_idx:
                        a = virt_idx[(i + r - 1) % len(virt_idx)]
                        qml.FermionicDoubleExcitation(
                            weight=phi_b,
                            wires1=[self._alpha_wire(i), self._beta_wire(i)],
                            wires2=[self._alpha_wire(a), self._beta_wire(a)],
                        )

            # Jastrow(l)
            sj, cnt_sj = layer_map["j"]
            for b in range(cnt_sj):
                phi_b = params[sj + b]
                r = b + 1
                self._jastrow_bin(phi=phi_b, r=r)
