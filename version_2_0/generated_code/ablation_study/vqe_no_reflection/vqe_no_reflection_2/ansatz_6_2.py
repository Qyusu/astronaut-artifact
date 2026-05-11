from typing import cast, List, Dict, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class A1EPDDBOPEMInterleavedAnsatz(BaseVQEAnsatz):
    """A1-EPD-DB-OPEM-Interleaved: Interleaved A1-projected singles within twisted EPD backbones and echoed mixer.

    Automatic O(N) ansatz built from HF partition. A1 singles are split into two half-angles
    and interleaved around the echoed mixer.

    Hyperparameters (with defaults)
    - L (int): number of layers, default 2
    - rho_mix (float): mixer edge density K = rho_mix * |occ|, default 2.0 (1–3 recommended)
    - t (int): A1 superposition width per occupied orbital, default 2 (1–3)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        rho_mix: float = 2.0,
        t: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.rho_mix: float = float(rho_mix) if rho_mix > 0 else 2.0
        self.t: int = max(1, int(t))

        # Spin-orbital structure: 2 wires per spatial orbital (alpha=2k, beta=2k+1)
        self.n_spatial_orb: int = self.n_qubits // 2

        # RHF closed-shell partition from total electrons
        nelec_total = int(self.hamiltonian.get_electrons())
        self.n_occ: int = min(self.n_spatial_orb, nelec_total // 2)
        self.n_vir: int = max(0, self.n_spatial_orb - self.n_occ)

        # Sets of spatial orbital indices
        self.occ: List[int] = list(range(self.n_occ))
        self.vir: List[int] = list(range(self.n_occ, self.n_spatial_orb))

        # Disjoint matchings for occ/vir relaxations
        self.occ_pairs: List[Tuple[int, int]] = [
            (self.occ[i], self.occ[i + 1]) for i in range(0, max(0, len(self.occ) - 1), 2)
        ]
        self.vir_pairs: List[Tuple[int, int]] = [
            (self.vir[i], self.vir[i + 1]) for i in range(0, max(0, len(self.vir) - 1), 2)
        ]

        # MP2-like edge weights heuristic (no integrals available): w_{pq} = 1/(1+|q-p|)
        self.edge_weights: Dict[Tuple[int, int], float] = {}
        for p in self.occ:
            for q in self.vir:
                self.edge_weights[(p, q)] = 1.0 / (1.0 + abs(q - p)) if self.n_vir > 0 else 0.0

        all_edges_sorted: List[Tuple[int, int]] = sorted(
            list(self.edge_weights.keys()), key=lambda e: self.edge_weights[e], reverse=True
        )

        # Greedy construction of two near-disjoint backbones
        def build_matching(avoid_qs: set) -> Tuple[Dict[int, int], set]:
            assigned: Dict[int, int] = {p: None for p in self.occ}  # type: ignore
            used_q = set(avoid_qs)
            for (p, q) in all_edges_sorted:
                if assigned[p] is None and q not in used_q:
                    assigned[p] = q
                    used_q.add(q)
            for p in self.occ:
                if assigned[p] is None:
                    # prefer best q not used, else allow duplicate best
                    best_q, best_w = None, -1.0
                    for (pp, qq) in all_edges_sorted:
                        if pp == p and qq not in used_q and self.edge_weights[(pp, qq)] > best_w:
                            best_q, best_w = qq, self.edge_weights[(pp, qq)]
                    if best_q is None:
                        for (pp, qq) in all_edges_sorted:
                            if pp == p:
                                best_q = qq
                                break
                    assigned[p] = best_q if best_q is not None else (self.vir[0] if self.n_vir > 0 else p)
                    used_q.add(assigned[p])
            return assigned, used_q

        self.bb1_map, bb1_used_q = build_matching(set())
        self.bb2_map, _ = build_matching(bb1_used_q)

        # Mixer edges: top-K by weight, K = rho_mix * |occ|
        total_edges = len(all_edges_sorted)
        K = int(max(0, math.floor(self.rho_mix * self.n_occ)))
        if self.n_vir == 0 or total_edges == 0:
            self.mixer_edges: List[Tuple[int, int]] = []
        else:
            K = max(1, min(K, total_edges))
            self.mixer_edges = all_edges_sorted[:K]

        # A1 targets: top-t virtuals per occupied
        self.a1_targets: Dict[int, List[int]] = {}
        for p in self.occ:
            cand = [q for (pp, q) in all_edges_sorted if pp == p]
            if len(cand) == 0:
                self.a1_targets[p] = ([min(p + 1, self.n_spatial_orb - 1)] * self.t) if self.n_spatial_orb > 0 else []
            else:
                lst = cand[: max(1, self.t)]
                while len(lst) < self.t:
                    lst.append(lst[-1])
                self.a1_targets[p] = lst

        # Parameter accounting per layer
        self.per_layer_sizes = {
            "gamma_occ": 1,
            "gamma_vir": 1,
            "theta_c": 1,
            "phi_even": 1,
            "phi_odd": 1,
            "zeta": 1,
            "delta_k": self.n_spatial_orb,
            "chi_p": self.n_occ,
            "theta_p": self.n_occ,
            "alpha_pq": len(self.mixer_edges),
            "tau_p": self.n_occ,
        }
        per_layer_total = sum(self.per_layer_sizes.values())
        self.n_params = self.L * per_layer_total

    # ---- helpers ----
    @staticmethod
    def _alpha_wire(k: int) -> int:
        return 2 * k

    @staticmethod
    def _beta_wire(k: int) -> int:
        return 2 * k + 1

    @staticmethod
    def _apply_XY_pair(i: int, j: int, theta: float) -> None:
        # U_XY = exp[-i (theta/2)(XX+YY)]
        qml.IsingXX(phi=theta, wires=[i, j])
        qml.IsingYY(phi=theta, wires=[i, j])

    @staticmethod
    def _apply_TXY_pair(i: int, j: int, theta: float, phi: float) -> None:
        # U_TXY = exp[-i (theta/2)(cos(phi)XX + sin(phi)YY)]
        c = qml.math.cos(phi)
        s = qml.math.sin(phi)
        qml.IsingXX(phi=theta * c, wires=[i, j])
        qml.IsingYY(phi=theta * s, wires=[i, j])

    def _twisted_EPD_block(self, p: int, q: int, chi: float, theta_c: float, phi_s: float, theta_p: float) -> None:
        # Pre-twist ZZ on (pα,pβ) and (qα,qβ)
        qml.IsingZZ(phi=chi / 2.0, wires=[self._alpha_wire(p), self._beta_wire(p)])
        qml.IsingZZ(phi=chi / 2.0, wires=[self._alpha_wire(q), self._beta_wire(q)])
        # Central TXY on α and β
        self._apply_TXY_pair(self._alpha_wire(p), self._alpha_wire(q), theta=theta_c, phi=phi_s)
        self._apply_TXY_pair(self._beta_wire(p), self._beta_wire(q), theta=theta_c, phi=phi_s)
        # Post-twist inverse
        qml.IsingZZ(phi=-chi / 2.0, wires=[self._alpha_wire(p), self._beta_wire(p)])
        qml.IsingZZ(phi=-chi / 2.0, wires=[self._alpha_wire(q), self._beta_wire(q)])
        # Per-p TXY on α and β
        self._apply_TXY_pair(self._alpha_wire(p), self._alpha_wire(q), theta=theta_p, phi=phi_s)
        self._apply_TXY_pair(self._beta_wire(p), self._beta_wire(q), theta=theta_p, phi=phi_s)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the interleaved A1-EPD-DB-OPEM ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
        """
        # Prepare |HF> reference (fill occupied α/β)
        for p in self.occ:
            if 2 * p < self.n_qubits:
                qml.PauliX(wires=self._alpha_wire(p))
            if 2 * p + 1 < self.n_qubits:
                qml.PauliX(wires=self._beta_wire(p))

        idx = 0
        for _layer in range(self.L):
            gamma_occ = params[idx]; idx += 1
            gamma_vir = params[idx]; idx += 1
            theta_c = params[idx]; idx += 1
            phi_even = params[idx]; idx += 1
            phi_odd = params[idx]; idx += 1
            zeta = params[idx]; idx += 1

            delta_list = params[idx : idx + self.per_layer_sizes["delta_k"]]
            idx += self.per_layer_sizes["delta_k"]

            chi_list = params[idx : idx + self.per_layer_sizes["chi_p"]]
            idx += self.per_layer_sizes["chi_p"]

            theta_p_list = params[idx : idx + self.per_layer_sizes["theta_p"]]
            idx += self.per_layer_sizes["theta_p"]

            alpha_edge_list = params[idx : idx + self.per_layer_sizes["alpha_pq"]]
            idx += self.per_layer_sizes["alpha_pq"]

            tau_list = params[idx : idx + self.per_layer_sizes["tau_p"]]
            idx += self.per_layer_sizes["tau_p"]

            # 1) Intra-space relaxations
            if self.occ_pairs:
                for (i_sp, j_sp) in self.occ_pairs:
                    self._apply_XY_pair(self._alpha_wire(i_sp), self._alpha_wire(j_sp), theta=gamma_occ)
                    self._apply_XY_pair(self._beta_wire(i_sp), self._beta_wire(j_sp), theta=gamma_occ)
            if self.vir_pairs:
                for (u_sp, v_sp) in self.vir_pairs:
                    self._apply_XY_pair(self._alpha_wire(u_sp), self._alpha_wire(v_sp), theta=gamma_vir)
                    self._apply_XY_pair(self._beta_wire(u_sp), self._beta_wire(v_sp), theta=gamma_vir)

            # 2) Backbone M^(1): twisted EPD + per-p TXY
            for i_occ, p in enumerate(self.occ):
                q1 = self.bb1_map[p]
                chi_p = chi_list[i_occ] if i_occ < len(chi_list) else 0.0
                theta_p = theta_p_list[i_occ] if i_occ < len(theta_p_list) else 0.0
                phi_s = phi_even if (p % 2 == 0) else phi_odd
                self._twisted_EPD_block(p=p, q=q1, chi=chi_p, theta_c=theta_c, phi_s=phi_s, theta_p=theta_p)

            # 3) First half A1 superposition (τ/2)
            c_norm = 1.0 / math.sqrt(max(1, self.t))
            for i_occ, p in enumerate(self.occ):
                tau_p = tau_list[i_occ] if i_occ < len(tau_list) else 0.0
                q_targets = self.a1_targets.get(p, [])
                for r in range(min(self.t, len(q_targets))):
                    q = q_targets[r]
                    theta_eff = (tau_p * c_norm) / 2.0
                    self._apply_XY_pair(self._alpha_wire(p), self._alpha_wire(q), theta=theta_eff)
                    self._apply_XY_pair(self._beta_wire(p), self._beta_wire(q), theta=theta_eff)

            # 4) Echoed mixer with orbital-phase echo
            # Pre orbital-phase echo
            for k in range(self.n_spatial_orb):
                if 2 * k + 1 >= self.n_qubits:
                    continue
                dk = delta_list[k] if k < len(delta_list) else 0.0
                qml.RZ(phi=dk / 2.0, wires=self._alpha_wire(k))
                qml.RZ(phi=dk / 2.0, wires=self._beta_wire(k))
            # Pre micro-Jastrow
            for (p, q) in self.mixer_edges:
                qml.IsingZZ(phi=zeta / 2.0, wires=[self._alpha_wire(p), self._alpha_wire(q)])
                qml.IsingZZ(phi=zeta / 2.0, wires=[self._beta_wire(p), self._beta_wire(q)])
            # Mixer (per-edge XY)
            for e_idx, (p, q) in enumerate(self.mixer_edges):
                alpha_e = alpha_edge_list[e_idx]
                self._apply_XY_pair(self._alpha_wire(p), self._alpha_wire(q), theta=alpha_e)
                self._apply_XY_pair(self._beta_wire(p), self._beta_wire(q), theta=alpha_e)
            # Post micro-Jastrow
            for (p, q) in self.mixer_edges:
                qml.IsingZZ(phi=-zeta / 2.0, wires=[self._alpha_wire(p), self._alpha_wire(q)])
                qml.IsingZZ(phi=-zeta / 2.0, wires=[self._beta_wire(p), self._beta_wire(q)])
            # Post orbital-phase echo
            for k in range(self.n_spatial_orb):
                if 2 * k + 1 >= self.n_qubits:
                    continue
                dk = delta_list[k] if k < len(delta_list) else 0.0
                qml.RZ(phi=-dk / 2.0, wires=self._alpha_wire(k))
                qml.RZ(phi=-dk / 2.0, wires=self._beta_wire(k))

            # 5) Second half A1 superposition (τ/2)
            for i_occ, p in enumerate(self.occ):
                tau_p = tau_list[i_occ] if i_occ < len(tau_list) else 0.0
                q_targets = self.a1_targets.get(p, [])
                for r in range(min(self.t, len(q_targets))):
                    q = q_targets[r]
                    theta_eff = (tau_p * c_norm) / 2.0
                    self._apply_XY_pair(self._alpha_wire(p), self._alpha_wire(q), theta=theta_eff)
                    self._apply_XY_pair(self._beta_wire(p), self._beta_wire(q), theta=theta_eff)

            # 6) Backbone M^(2): twisted EPD + per-p TXY (shared params)
            for i_occ, p in enumerate(self.occ):
                q2 = self.bb2_map[p]
                chi_p = chi_list[i_occ] if i_occ < len(chi_list) else 0.0
                theta_p = theta_p_list[i_occ] if i_occ < len(theta_p_list) else 0.0
                phi_s = phi_even if (p % 2 == 0) else phi_odd
                self._twisted_EPD_block(p=p, q=q2, chi=chi_p, theta_c=theta_c, phi_s=phi_s, theta_p=theta_p)
