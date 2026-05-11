from typing import List, Tuple, Dict, Optional, cast

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane.numpy as pnp


class EPD_DB_XY2_Mix_PE2_BLEDsplit_gVIC(BaseVQEAnsatz):
    """EPD-DB-XY2-Mix-PE2+BLEDsplit+gVIC ansatz.

    Twisted EPD Dual-Backbone with Two-Color XY Relaxations, Pure-XY Mixer (with 2-scalar Phase Echo),
    Split Backbone-Local Echo Densities, and Sparse Global VIC.

    Hyperparameters default to values designed for good accuracy across typical small molecules.

    Args:
        device: Quantum device wrapper
        hamiltonian: MolecularHamiltonian
        layers (int, optional): Number of layers L. Default 2
        rho_mix (float, optional): Mixer edge density multiplier. Default 2.0
        rho_vic (float, optional): VIC density fraction. Default 0.55
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        rho_mix: float = 2.0,
        rho_vic: float = 0.55,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes strictly via allowed getters
        n_qubits = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
        if n_spin_orb is None or n_spin_orb == 0:
            n_spin_orb = self.hamiltonian.get_spin_orbitals()
        if n_spin_orb is None or n_spin_orb == 0:
            n_spin_orb = n_qubits
        self.n_qubits = int(n_qubits)
        self.n_spin_orb = int(n_spin_orb)
        self.n_orb = self.n_spin_orb // 2

        ne_act = self.hamiltonian.get_active_electrons()
        if ne_act is None or ne_act == 0:
            ne_act = self.hamiltonian.get_electrons()
        self.n_electrons = int(ne_act)
        self.n_occ = max(0, min(self.n_orb, self.n_electrons // 2))
        self.n_vir = max(0, self.n_orb - self.n_occ)

        # Hyperparameters (O(1))
        self.L = int(max(1, layers))
        self.rho_mix = float(max(0.0, rho_mix))
        self.rho_vic = float(max(0.0, min(1.0, rho_vic)))

        # Build index maps and sparse structures
        self.occ_orbs = list(range(self.n_occ))
        self.vir_orbs = list(range(self.n_occ, self.n_orb))

        # Dual disjoint backbones q1(p), q2(p) (greedy round-robin; disjoint if possible)
        self.backbone_q1: Dict[int, int] = {}
        self.backbone_q2: Dict[int, int] = {}

        vir_list1 = self.vir_orbs.copy()
        vir_list2 = (self.vir_orbs[1:] + self.vir_orbs[:1]) if len(self.vir_orbs) > 0 else []
        if len(vir_list1) == 0:
            vir_list1 = [self.n_occ] if self.n_orb > self.n_occ else []
        if len(vir_list2) == 0:
            vir_list2 = vir_list1.copy()

        ptr1 = 0
        ptr2 = 0
        used1 = set()
        used2 = set()
        for p in self.occ_orbs:
            q1 = vir_list1[ptr1 % len(vir_list1)]
            ptr1 += 1
            # ensure at least first pass unique if possible
            if q1 in used1 and len(used1) < len(vir_list1):
                # find next unused
                for cand in vir_list1:
                    if cand not in used1:
                        q1 = cand
                        break
            used1.add(q1)
            self.backbone_q1[p] = q1

            q2 = vir_list2[ptr2 % len(vir_list2)]
            ptr2 += 1
            # try avoid collision with q1
            if (q2 == q1) and (len(vir_list2) > 1):
                q2 = vir_list2[ptr2 % len(vir_list2)]
                ptr2 += 1
            if q2 in used2 and len(used2) < len(vir_list2):
                for cand in vir_list2:
                    if cand not in used2 and cand != q1:
                        q2 = cand
                        break
            used2.add(q2)
            self.backbone_q2[p] = q2

        # Mixer edge set E_ov (include backbones; fill to K by heuristic weights)
        def pair_weight(p: int, q: int) -> float:
            # Heuristic MP2-like weight proxy (index proximity to Fermi surfaces)
            # favor q near n_occ + p (vertical alignment)
            return 1.0 / (1.0 + abs(q - (self.n_occ + (p % max(1, self.n_vir)))))

        backbone_edges = {(p, self.backbone_q1[p]) for p in self.occ_orbs} | {
            (p, self.backbone_q2[p]) for p in self.occ_orbs
        }

        all_pairs: List[Tuple[int, int]] = [(p, q) for p in self.occ_orbs for q in self.vir_orbs]
        # Rank by weight (desc)
        all_pairs_sorted = sorted(all_pairs, key=lambda e: pair_weight(e[0], e[1]), reverse=True)

        K_target = max(2 * len(self.occ_orbs), int(math.ceil(self.rho_mix * len(self.occ_orbs))))
        K_target = min(K_target, len(all_pairs))

        E_ov_set = set(backbone_edges)
        for e in all_pairs_sorted:
            if len(E_ov_set) >= K_target:
                break
            E_ov_set.add(e)
        self.E_ov: List[Tuple[int, int]] = sorted(list(E_ov_set))

        # Endpoints for phase echo
        self.occ_end = sorted(list({p for (p, _) in self.E_ov}))
        self.vir_end = sorted(list({q for (_, q) in self.E_ov}))

        # Two-color intra-space matchings for occ/vir
        def two_color_matchings(indices: List[int]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
            if len(indices) < 2:
                return [], []
            c1 = []  # color-1 adjacent pairs: (0,1),(2,3),...
            c2 = []  # color-2 staggered pairs: (1,2),(3,4),...
            for k in range(0, len(indices) - 1, 2):
                c1.append((indices[k], indices[k + 1]))
            for k in range(1, len(indices) - 1, 2):
                c2.append((indices[k], indices[k + 1]))
            return c1, c2

        self.M_occ_1, self.M_occ_2 = two_color_matchings(self.occ_orbs)
        self.M_vir_1, self.M_vir_2 = two_color_matchings(self.vir_orbs)

        # Sparse global VIC selection: choose top ceil(rho_vic*|occ|) p's (heuristic ordering)
        self.K_vic = int(math.ceil(self.rho_vic * len(self.occ_orbs)))
        self.P_vic = self.occ_orbs[: self.K_vic]

        # Parameter accounting per layer
        self.per_layer_alpha_count = len(self.E_ov)
        self.per_layer_param_count = (
            4  # gammas
            + 2 * len(self.occ_orbs)  # chi_p, theta_p
            + 2  # phi_even_offset, phi_odd_offset
            + 1  # eta_back2
            + self.per_layer_alpha_count  # alpha_pq for mixer edges
            + 1  # zeta
            + 2  # delta_occ, delta_vir
            + 1  # psi_vv
            + 1  # eta_back1
        )
        self.n_params = self.L * self.per_layer_param_count

        # Suggested initial parameter vector (deterministic, small angles per design)
        self.initial_params = self._build_initial_params()

    def _wire(self, orb: int, spin: int) -> int:
        # Interleaved spin-orbital mapping: (alpha,beta) per spatial orbital
        return 2 * orb + (spin & 1)

    def _apply_xy_both(self, i_orb: int, j_orb: int, theta: float) -> None:
        # U_XY_pair: exp[-i (theta/2)(XX+YY)] via IsingXX+IsingYY
        for s in (0, 1):
            w1 = self._wire(i_orb, s)
            w2 = self._wire(j_orb, s)
            qml.IsingXX(phi=theta, wires=[w1, w2])
            qml.IsingYY(phi=theta, wires=[w1, w2])

    def _apply_txy_both(self, i_orb: int, j_orb: int, theta: float, phi_twist: float) -> None:
        # U_TXY_pair: exp[-i (theta/2)(cos(phi) XX + sin(phi) YY)]
        c = qml.numpy.cos(phi_twist)
        s = qml.numpy.sin(phi_twist)
        for sp in (0, 1):
            w1 = self._wire(i_orb, sp)
            w2 = self._wire(j_orb, sp)
            qml.IsingXX(phi=theta * c, wires=[w1, w2])
            qml.IsingYY(phi=theta * s, wires=[w1, w2])

    def _apply_rzz_same_spin_both(self, i_orb: int, j_orb: int, kappa: float) -> None:
        for sp in (0, 1):
            w1 = self._wire(i_orb, sp)
            w2 = self._wire(j_orb, sp)
            qml.IsingZZ(phi=kappa, wires=[w1, w2])

    def _build_initial_params(self) -> np.ndarray:
        if self.n_params == 0:
            return pnp.zeros(0, dtype=float)
        vals: List[float] = []
        # Heuristic weights for mixer init
        def w_pair(p: int, q: int) -> float:
            return 1.0 / (1.0 + abs(q - (self.n_occ + (p % max(1, self.n_vir)))))

        for _ in range(self.L):
            # gammas occ/vir two-color
            vals.extend([0.05, 0.05, 0.05, 0.05])
            # chi_p and theta_p per occupied
            vals.extend([0.04] * len(self.occ_orbs))
            vals.extend([0.04] * len(self.occ_orbs))
            # phi_even/odd offsets around pi/4 -> offset initial 0.0
            vals.extend([0.0, 0.0])
            # eta_back2
            vals.append(0.05)
            # mixer alphas per edge
            for (p, q) in self.E_ov:
                a = 0.06 * w_pair(p, q)
                vals.append(float(min(0.1, max(0.0, a))))
            # zeta (micro-Jastrow)
            vals.append(0.02)
            # deltas
            vals.extend([0.02, 0.02])
            # psi_vv (global VIC)
            vals.append(0.02)
            # eta_back1
            vals.append(0.05)
        return pnp.array(vals, dtype=float)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EPD-DB-XY2-Mix-PE2+BLEDsplit+gVIC ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        # Prepare HF reference state |HF> by flipping occupied spin-orbitals
        for p in self.occ_orbs:
            for sp in (0, 1):
                w = self._wire(p, sp)
                qml.PauliX(wires=w)

        if self.n_params == 0:
            return

        ptr = 0
        for _layer in range(self.L):
            # Unpack per-layer parameters
            gamma_occ1 = params[ptr]
            ptr += 1
            gamma_occ2 = params[ptr]
            ptr += 1
            gamma_vir1 = params[ptr]
            ptr += 1
            gamma_vir2 = params[ptr]
            ptr += 1

            chi_slice = params[ptr : ptr + len(self.occ_orbs)]
            ptr += len(self.occ_orbs)
            theta_slice = params[ptr : ptr + len(self.occ_orbs)]
            ptr += len(self.occ_orbs)

            phi_even_offset = params[ptr]
            ptr += 1
            phi_odd_offset = params[ptr]
            ptr += 1

            eta_back2 = params[ptr]
            ptr += 1

            alpha_slice = params[ptr : ptr + self.per_layer_alpha_count]
            ptr += self.per_layer_alpha_count

            zeta = params[ptr]
            ptr += 1
            delta_occ = params[ptr]
            ptr += 1
            delta_vir = params[ptr]
            ptr += 1
            psi_vv = params[ptr]
            ptr += 1
            eta_back1 = params[ptr]
            ptr += 1

            # Twists: pi/4 + offset
            phi_even = qml.numpy.pi / 4.0 + phi_even_offset
            phi_odd = qml.numpy.pi / 4.0 + phi_odd_offset

            # 1) Two-color XY intra-space relaxations
            for (i, j) in self.M_occ_1:
                self._apply_xy_both(i, j, gamma_occ1)
            for (i, j) in self.M_occ_2:
                self._apply_xy_both(i, j, gamma_occ2)
            for (u, v) in self.M_vir_1:
                self._apply_xy_both(u, v, gamma_vir1)
            for (u, v) in self.M_vir_2:
                self._apply_xy_both(u, v, gamma_vir2)

            # 2) Backbone M^(2): EPD then BLED-wrapped singles
            for idx_p, p in enumerate(self.occ_orbs):
                q2 = self.backbone_q2[p]
                chi_p = chi_slice[idx_p]
                theta_p = theta_slice[idx_p]
                phi_p = phi_even if (p % 2 == 0) else phi_odd

                # EPD: RZZ(pα,pβ; chi/2) and RZZ(qα,qβ; chi/2)
                qml.IsingZZ(phi=chi_p / 2.0, wires=[self._wire(p, 0), self._wire(p, 1)])
                qml.IsingZZ(phi=chi_p / 2.0, wires=[self._wire(q2, 0), self._wire(q2, 1)])
                # TXY with fixed theta_c = pi/4
                self._apply_txy_both(p, q2, theta=qml.numpy.pi / 4.0, phi_twist=phi_p)
                # inverse couplers
                qml.IsingZZ(phi=-chi_p / 2.0, wires=[self._wire(p, 0), self._wire(p, 1)])
                qml.IsingZZ(phi=-chi_p / 2.0, wires=[self._wire(q2, 0), self._wire(q2, 1)])

                # BLED-wrapped singles on same-spin pairs
                self._apply_rzz_same_spin_both(p, q2, kappa=eta_back2 / 2.0)
                self._apply_txy_both(p, q2, theta=theta_p, phi_twist=phi_p)
                self._apply_rzz_same_spin_both(p, q2, kappa=-eta_back2 / 2.0)

            # 3) Mixer with echoes (pure XY)
            # Phase pre-echo
            for k in self.occ_end:
                for sp in (0, 1):
                    qml.RZ(phi=delta_occ / 2.0, wires=self._wire(k, sp))
            for k in self.vir_end:
                for sp in (0, 1):
                    qml.RZ(phi=delta_vir / 2.0, wires=self._wire(k, sp))

            # Micro-Jastrow pre-echo
            for (p, q) in self.E_ov:
                self._apply_rzz_same_spin_both(p, q, kappa=zeta)

            # Mixer XY with per-edge alphas
            for idx_e, (p, q) in enumerate(self.E_ov):
                alpha_pq = alpha_slice[idx_e]
                self._apply_xy_both(p, q, theta=alpha_pq)

            # Micro-Jastrow post-echo
            for (p, q) in self.E_ov:
                self._apply_rzz_same_spin_both(p, q, kappa=-zeta)

            # Phase post-echo
            for k in self.occ_end:
                for sp in (0, 1):
                    qml.RZ(phi=-delta_occ / 2.0, wires=self._wire(k, sp))
            for k in self.vir_end:
                for sp in (0, 1):
                    qml.RZ(phi=-delta_vir / 2.0, wires=self._wire(k, sp))

            # 4) Sparse non-echoed VIC (global angle)
            for p in self.P_vic:
                q1 = self.backbone_q1[p]
                q2 = self.backbone_q2[p]
                self._apply_xy_both(q1, q2, theta=psi_vv)

            # 5) Backbone M^(1): EPD then BLED-wrapped singles
            for idx_p, p in enumerate(self.occ_orbs):
                q1 = self.backbone_q1[p]
                chi_p = chi_slice[idx_p]
                theta_p = theta_slice[idx_p]
                phi_p = phi_even if (p % 2 == 0) else phi_odd

                # EPD
                qml.IsingZZ(phi=chi_p / 2.0, wires=[self._wire(p, 0), self._wire(p, 1)])
                qml.IsingZZ(phi=chi_p / 2.0, wires=[self._wire(q1, 0), self._wire(q1, 1)])
                self._apply_txy_both(p, q1, theta=qml.numpy.pi / 4.0, phi_twist=phi_p)
                qml.IsingZZ(phi=-chi_p / 2.0, wires=[self._wire(p, 0), self._wire(p, 1)])
                qml.IsingZZ(phi=-chi_p / 2.0, wires=[self._wire(q1, 0), self._wire(q1, 1)])

                # BLED-wrapped singles
                self._apply_rzz_same_spin_both(p, q1, kappa=eta_back1 / 2.0)
                self._apply_txy_both(p, q1, theta=theta_p, phi_twist=phi_p)
                self._apply_rzz_same_spin_both(p, q1, kappa=-eta_back1 / 2.0)
