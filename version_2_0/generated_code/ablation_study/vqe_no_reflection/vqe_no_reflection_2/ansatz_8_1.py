from typing import cast, Dict, List, Optional, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class EPDDBMixPE2TCVR(BaseVQEAnsatz):
    """EPD-DB-Mix-PE2+TCVR: Trainable-Coupler Twisted EPD Dual-Backbone with Two-Color Relaxations,
    Per-Edge Mixer, and Irrep-Binned Virtual Interference.

    This ansatz conserves particle number and spin by applying identical operations to
    alpha/beta spins per spatial orbital and uses only number-conserving XY/TXY and ZZ gates.

    Hyperparameters default to values aimed at high accuracy while keeping O(N) scaling per layer.

    Args:
        device: Backend device (provided by framework)
        hamiltonian: MolecularHamiltonian (ONLY get_* methods are accessed)
        n_layers: number of layers L
        rho_mix: mixer density factor; K = round(rho_mix * n_occ)
        n_irrep_bins: number of virtual-orbital bins for virtual interference (None -> auto)
        enable_virtual_interference: toggle VIC sub-block
        seed: optional seed to make construction deterministic (affects heuristics only)
        mp2_weights: optional external weights w[p,q] over (occ,vir) spatial orbitals; if None, a
            distance-based heuristic is used. Shape should be (n_occ, n_vir) when provided.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        rho_mix: float = 2.0,
        n_irrep_bins: Optional[int] = None,
        enable_virtual_interference: bool = True,
        seed: Optional[int] = None,
        mp2_weights: Optional[List[List[float]]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core problem sizes (strictly via allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_orb: int = self.hamiltonian.get_active_orbitals()
        n_elec: int = self.hamiltonian.get_active_electrons()
        # Closed-shell assumption for mapping to spin orbitals
        self.n_occ: int = max(0, int(n_elec // 2))
        self.n_vir: int = max(0, int(n_orb - self.n_occ))
        self.n_orb: int = n_orb

        # Hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.rho_mix: float = float(rho_mix)
        self.enable_virtual_interference: bool = bool(enable_virtual_interference)
        self.rng = None
        if seed is not None:
            try:
                import random

                self.rng = random.Random(int(seed))
            except Exception:
                self.rng = None

        # Orbital index sets (spatial)
        self.occ_orbs: List[int] = list(range(self.n_occ))
        self.vir_orbs: List[int] = list(range(self.n_occ, self.n_orb))

        # Safety check for wire budget: expect 2 * n_orb <= n_qubits
        # We still build assuming standard interleaved mapping: (i,alpha)->2*i, (i,beta)->2*i+1
        # All indexing trimmed to available qubits if necessary (no-op if consistent mapping)
        self.max_wire = min(self.n_qubits - 1, 2 * self.n_orb - 1) if self.n_qubits > 0 else -1

        # Build heuristic MP2-like weights if none are provided
        self.w_ov: List[Tuple[int, int, float]] = []  # list of (p_occ, q_vir, weight)
        if self.n_occ > 0 and self.n_vir > 0:
            if mp2_weights is not None:
                # Use provided weights: shape [n_occ][n_vir]
                for pi, p in enumerate(self.occ_orbs):
                    for qi, q in enumerate(self.vir_orbs):
                        w = float(mp2_weights[pi][qi])
                        self.w_ov.append((p, q, w))
            else:
                # Heuristic: larger weights for nearer-in-index orbitals; monotone decay
                for pi, p in enumerate(self.occ_orbs):
                    for qi, q in enumerate(self.vir_orbs):
                        d = abs((q) - (p)) + 1
                        w = 1.0 / float(d)
                        self.w_ov.append((p, q, w))
        else:
            self.w_ov = []

        # Greedy disjoint-q construction for two backbones M^(1), M^(2)
        # For each p in occ, select q1, then q2 with unused virtual endpoints
        self.q1_of_p: Dict[int, Optional[int]] = {p: None for p in self.occ_orbs}
        self.q2_of_p: Dict[int, Optional[int]] = {p: None for p in self.occ_orbs}
        # Build matching 1
        used_q1: set = set()
        for (p, q, _) in sorted(self.w_ov, key=lambda x: x[2], reverse=True):
            if self.q1_of_p[p] is None and q not in used_q1:
                self.q1_of_p[p] = q
                used_q1.add(q)
        # Build matching 2 (allow reusing p but not q1)
        used_q2: set = set(used_q1)
        for (p, q, _) in sorted(self.w_ov, key=lambda x: x[2], reverse=True):
            if self.q2_of_p[p] is None and q not in used_q2:
                self.q2_of_p[p] = q
                used_q2.add(q)

        # Mixer edges: top-K by weight
        K_target = int(round(self.rho_mix * max(1, self.n_occ)))
        K_cap = max(0, min(K_target, len(self.w_ov)))
        self.mixer_edges: List[Tuple[int, int]] = [
            (p, q) for (p, q, _) in sorted(self.w_ov, key=lambda x: x[2], reverse=True)[:K_cap]
        ]

        # Endpoints for phase echo
        occ_end: set = set()
        vir_end: set = set()
        for p in self.occ_orbs:
            if self.q1_of_p[p] is not None:
                occ_end.add(p)
                vir_end.add(self.q1_of_p[p])
            if self.q2_of_p[p] is not None:
                occ_end.add(p)
                vir_end.add(self.q2_of_p[p])
        for (p, q) in self.mixer_edges:
            occ_end.add(p)
            vir_end.add(q)
        self.occ_endpoints: List[int] = sorted(list(occ_end))
        self.vir_endpoints: List[int] = sorted(list(vir_end))

        # Two-color intra-space relaxations: disjoint matchings within occ and vir
        # Matching A: (0,1),(2,3),...
        # Matching B: (1,2),(3,4),...
        def make_matchings(indices: List[int]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
            m1: List[Tuple[int, int]] = []
            m2: List[Tuple[int, int]] = []
            for i in range(0, len(indices) - 1, 2):
                m1.append((indices[i], indices[i + 1]))
            for i in range(1, len(indices) - 1, 2):
                m2.append((indices[i], indices[i + 1]))
            return m1, m2

        self.occ_m1, self.occ_m2 = make_matchings(self.occ_orbs)
        self.vir_m1, self.vir_m2 = make_matchings(self.vir_orbs)

        # Virtual-interference irrep-like binning over virtual orbitals
        if n_irrep_bins is None:
            self.n_irrep_bins: int = max(1, min(4, self.n_vir)) if self.n_vir > 0 else 0
        else:
            self.n_irrep_bins = max(0, int(n_irrep_bins)) if self.n_vir > 0 else 0

        # Binning rule: bin(q) = (q - n_occ) % n_irrep_bins (only virtuals are binned)
        self.vic_buckets: Dict[int, List[int]] = {r: [] for r in range(self.n_irrep_bins)}
        if self.enable_virtual_interference and self.n_irrep_bins > 0:
            for p in self.occ_orbs:
                q1 = self.q1_of_p[p]
                q2 = self.q2_of_p[p]
                if q1 is None or q2 is None:
                    continue
                r1 = (q1 - self.n_occ) % self.n_irrep_bins
                r2 = (q2 - self.n_occ) % self.n_irrep_bins
                if r1 == r2:
                    self.vic_buckets[r1].append(p)
        else:
            self.vic_buckets = {}

        # Parameter accounting per layer
        # 4 (gammas) + 2 (phi_even, phi_odd) + 1 (kappa offset) + 1 (zeta) + 2 (deltas)
        # + 2*n_occ (chi_p, theta_p) + K (alpha_pq) + n_bins (psi_r)
        self.K: int = len(self.mixer_edges)
        self.n_bins: int = self.n_irrep_bins if (self.enable_virtual_interference and self.n_irrep_bins > 0) else 0
        self.n_params_per_layer: int = (
            4 + 2 + 1 + 1 + 2 + 2 * self.n_occ + self.K + self.n_bins
        )
        self.n_params: int = self.n_layers * self.n_params_per_layer

    # ---------------------------- Utility mapping helpers ----------------------------
    def _w_alpha(self, i: int) -> int:
        return int(min(max(0, 2 * i), self.max_wire))

    def _w_beta(self, i: int) -> int:
        return int(min(max(0, 2 * i + 1), self.max_wire))

    def _U_XY_pair(self, i: int, j: int, theta: float) -> None:
        # Implements exp(-i theta/2 (XX+YY)) using commuting IsingXX/YY
        qml.IsingXX(phi=theta, wires=[self._w_alpha(i), self._w_alpha(j)])
        qml.IsingYY(phi=theta, wires=[self._w_alpha(i), self._w_alpha(j)])
        qml.IsingXX(phi=theta, wires=[self._w_beta(i), self._w_beta(j)])
        qml.IsingYY(phi=theta, wires=[self._w_beta(i), self._w_beta(j)])

    def _U_TXY_pair(self, i: int, j: int, theta: float, phi: float) -> None:
        # Implements exp(-i theta/2 (cos(phi) XX + sin(phi) YY))
        c = qml.numpy.cos(phi)
        s = qml.numpy.sin(phi)
        qml.IsingXX(phi=theta * c, wires=[self._w_alpha(i), self._w_alpha(j)])
        qml.IsingYY(phi=theta * s, wires=[self._w_alpha(i), self._w_alpha(j)])
        qml.IsingXX(phi=theta * c, wires=[self._w_beta(i), self._w_beta(j)])
        qml.IsingYY(phi=theta * s, wires=[self._w_beta(i), self._w_beta(j)])

    def _RZZ_ab(self, i: int, kappa: float) -> None:
        # RZZ between alpha and beta of the same spatial orbital i
        qml.IsingZZ(phi=kappa, wires=[self._w_alpha(i), self._w_beta(i)])

    def _RZZ_sigma_sigma(self, i: int, j: int, kappa: float) -> None:
        # RZZ between same-spin orbitals of two spatial orbitals
        qml.IsingZZ(phi=kappa, wires=[self._w_alpha(i), self._w_alpha(j)])
        qml.IsingZZ(phi=kappa, wires=[self._w_beta(i), self._w_beta(j)])

    def _RZ_both_spins(self, i: int, phi: float) -> None:
        qml.RZ(phi=phi, wires=self._w_alpha(i))
        qml.RZ(phi=phi, wires=self._w_beta(i))

    def _twisted_EPD_then_single(self, p: int, q: int, chi_p: float, theta_c: float, theta_p: float, phi_twist: float) -> None:
        # Twisted EPD
        self._RZZ_ab(p, kappa=chi_p / 2.0)
        self._RZZ_ab(q, kappa=chi_p / 2.0)
        self._U_TXY_pair(p, q, theta=theta_c, phi=phi_twist)
        self._RZZ_ab(p, kappa=-chi_p / 2.0)
        self._RZZ_ab(q, kappa=-chi_p / 2.0)
        # Follow-up singles-like TXY
        self._U_TXY_pair(p, q, theta=theta_p, phi=phi_twist)

    # ---------------------------- Circuit definition ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EPD-DB-Mix-PE2+TCVR ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,).
        """
        # Prepare RHF |HF> by populating occupied spin orbitals
        for p in self.occ_orbs:
            qml.PauliX(wires=self._w_alpha(p))
            qml.PauliX(wires=self._w_beta(p))

        # Parameter cursor
        t = 0

        # Iterate layers
        for _L in range(self.n_layers):
            # Scalars
            gamma_occ_1 = params[t]; t += 1
            gamma_occ_2 = params[t]; t += 1
            gamma_vir_1 = params[t]; t += 1
            gamma_vir_2 = params[t]; t += 1
            phi_even = params[t]; t += 1
            phi_odd = params[t]; t += 1
            kappa_offset = params[t]; t += 1
            zeta = params[t]; t += 1
            delta_occ = params[t]; t += 1
            delta_vir = params[t]; t += 1

            # Per-occupied orbital parameters
            chi_list: List[float] = []
            theta_list: List[float] = []
            for _ in range(self.n_occ):
                chi_list.append(params[t]); t += 1
            for _ in range(self.n_occ):
                theta_list.append(params[t]); t += 1

            # Mixer per-edge parameters
            alpha_list: List[float] = []
            for _ in range(self.K):
                alpha_list.append(params[t]); t += 1

            # Virtual interference shared per bin
            psi_bins: List[float] = []
            for _ in range(self.n_bins):
                psi_bins.append(params[t]); t += 1

            theta_c = qml.numpy.pi / 4.0 + kappa_offset

            # 1) Two-color intra-space relaxations
            if len(self.occ_m1) > 0 and gamma_occ_1 is not None:
                for (i, j) in self.occ_m1:
                    self._U_XY_pair(i, j, theta=gamma_occ_1)
            if len(self.occ_m2) > 0 and gamma_occ_2 is not None:
                for (i, j) in self.occ_m2:
                    self._U_XY_pair(i, j, theta=gamma_occ_2)
            if len(self.vir_m1) > 0 and gamma_vir_1 is not None:
                for (u, v) in self.vir_m1:
                    self._U_XY_pair(u, v, theta=gamma_vir_1)
            if len(self.vir_m2) > 0 and gamma_vir_2 is not None:
                for (u, v) in self.vir_m2:
                    self._U_XY_pair(u, v, theta=gamma_vir_2)

            # Helper to select twist by occupied index parity
            def phi_for_p(p_idx: int) -> float:
                # p_idx here is spatial orbital index; parity based on its position in occ_orbs
                # Map to 0..n_occ-1 position
                try:
                    pos = self.occ_orbs.index(p_idx)
                except ValueError:
                    pos = 0
                return phi_even if (pos % 2 == 0) else phi_odd

            # 2) Backbone M^(2)
            for pos, p in enumerate(self.occ_orbs):
                q2 = self.q2_of_p[p]
                if q2 is None:
                    continue
                chi_p = chi_list[pos] if pos < len(chi_list) else 0.0
                theta_p = theta_list[pos] if pos < len(theta_list) else 0.0
                self._twisted_EPD_then_single(p, q2, chi_p=chi_p, theta_c=theta_c, theta_p=theta_p, phi_twist=phi_for_p(p))

            # 3) Mix+Echo (phase + micro-Jastrow + per-edge mixer + echoes)
            # Phase pre-echo
            for k in self.occ_endpoints:
                self._RZ_both_spins(k, phi=delta_occ / 2.0)
            for k in self.vir_endpoints:
                self._RZ_both_spins(k, phi=delta_vir / 2.0)
            # Micro-Jastrow pre
            for (p, q) in self.mixer_edges:
                self._RZZ_sigma_sigma(p, q, kappa=zeta / 2.0)
            # Mixer
            for e_idx, (p, q) in enumerate(self.mixer_edges):
                alpha = alpha_list[e_idx] if e_idx < len(alpha_list) else 0.0
                self._U_XY_pair(p, q, theta=alpha)
            # Micro-Jastrow post
            for (p, q) in reversed(self.mixer_edges):
                self._RZZ_sigma_sigma(p, q, kappa=-zeta / 2.0)
            # Phase post-echo
            for k in self.vir_endpoints:
                self._RZ_both_spins(k, phi=-delta_vir / 2.0)
            for k in self.occ_endpoints:
                self._RZ_both_spins(k, phi=-delta_occ / 2.0)

            # 4) Virtual-interference couplers (per-bin shared angles)
            if self.enable_virtual_interference and self.n_bins > 0:
                for r in range(self.n_bins):
                    psi = psi_bins[r]
                    bucket_ps = self.vic_buckets.get(r, [])
                    if len(bucket_ps) == 0:
                        continue
                    for p in bucket_ps:
                        q1 = self.q1_of_p[p]
                        q2 = self.q2_of_p[p]
                        if q1 is None or q2 is None:
                            continue
                        self._U_XY_pair(q1, q2, theta=psi)

            # 5) Backbone M^(1)
            for pos, p in enumerate(self.occ_orbs):
                q1 = self.q1_of_p[p]
                if q1 is None:
                    continue
                chi_p = chi_list[pos] if pos < len(chi_list) else 0.0
                theta_p = theta_list[pos] if pos < len(theta_list) else 0.0
                self._twisted_EPD_then_single(p, q1, chi_p=chi_p, theta_c=theta_c, theta_p=theta_p, phi_twist=phi_for_p(p))

        # End of circuit
