from typing import cast, List, Dict, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class A1EPDDBOPEMAnsatz(BaseVQEAnsatz):
    """A1-EPD-DB-OPEM: A1-Projected Twisted EPD Dual-Backbone with Orbital-Phase Echo and Per-Edge Mixer.

    Automatic, symmetry-preserving, O(N)-parameter ansatz constructed from HF partition.

    Hyperparameters
    - L (int): number of layers, default 2
    - rho_mix (float): mixer edge density multiplier K = rho_mix * |occ|, default 2.0 (range 1–3)
    - t (int): width of A1 singles superposition per occupied orbital, default 2 (range 1–3)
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

        # Hyperparameters with safe defaults
        self.L: int = max(1, int(L))
        self.rho_mix: float = float(rho_mix) if rho_mix > 0 else 2.0
        self.t: int = max(1, int(t))

        # Spin-orbital structure inferred from number of qubits (alpha/beta per spatial orbital)
        # Map spatial orbital k -> wires (2*k -> alpha, 2*k+1 -> beta)
        self.n_spatial_orb: int = self.n_qubits // 2

        # RHF partition (closed shell): number of occupied spatial orbitals
        nelec_total = int(self.hamiltonian.get_electrons())
        self.n_occ: int = min(self.n_spatial_orb, nelec_total // 2)
        self.n_vir: int = max(0, self.n_spatial_orb - self.n_occ)

        # Spatial orbital index sets
        self.occ: List[int] = list(range(self.n_occ))
        self.vir: List[int] = list(range(self.n_occ, self.n_spatial_orb))

        # Intra-space disjoint matchings (pairs) for relaxations
        self.occ_pairs: List[Tuple[int, int]] = [
            (self.occ[i], self.occ[i + 1]) for i in range(0, max(0, len(self.occ) - 1), 2)
        ]
        self.vir_pairs: List[Tuple[int, int]] = [
            (self.vir[i], self.vir[i + 1]) for i in range(0, max(0, len(self.vir) - 1), 2)
        ]

        # Build MP2-like proxy weights w_{pq} for edges (p in occ, q in vir)
        # Without integrals, use proximity heuristic: w_{pq} = 1 / (1 + |q - p|)
        self.edge_weights: Dict[Tuple[int, int], float] = {}
        for p in self.occ:
            for q in self.vir:
                self.edge_weights[(p, q)] = 1.0 / (1.0 + abs(q - p)) if self.n_vir > 0 else 0.0

        # Sorted edge list by descending weight
        all_edges_sorted: List[Tuple[int, int]] = sorted(
            list(self.edge_weights.keys()), key=lambda e: self.edge_weights[e], reverse=True
        )

        # Helper to build a near-disjoint matching p->q using greedy selection
        def build_matching(avoid_qs: set) -> Tuple[Dict[int, int], set]:
            assigned: Dict[int, int] = {p: None for p in self.occ}  # type: ignore
            used_q = set(avoid_qs)
            # Greedy on weights
            for (p, q) in all_edges_sorted:
                if p in assigned and assigned[p] is None and q not in used_q:
                    assigned[p] = q
                    used_q.add(q)
            # Fill any remaining p with best available (allow duplicates if needed)
            for p in self.occ:
                if assigned[p] is None:
                    # best q not used
                    best_q = None
                    best_w = -1.0
                    for (pp, qq) in all_edges_sorted:
                        if pp == p and qq not in used_q:
                            w = self.edge_weights[(pp, qq)]
                            if w > best_w:
                                best_w, best_q = w, qq
                    if best_q is None:
                        # allow duplicates; pick absolute best for p
                        for (pp, qq) in all_edges_sorted:
                            if pp == p:
                                best_q = qq
                                break
                    assigned[p] = best_q if best_q is not None else (self.vir[0] if self.n_vir > 0 else p)
                    used_q.add(assigned[p])
            return assigned, used_q

        # Backbone matchings M^(1), M^(2) aiming for disjoint q-usage
        self.bb1_map, bb1_used_q = build_matching(set())
        self.bb2_map, _ = build_matching(bb1_used_q)

        # Mixer edges: top-K by weight with K = rho_mix * |occ|
        total_edges = len(all_edges_sorted)
        K = int(max(0, math.floor(self.rho_mix * self.n_occ)))
        if self.n_vir == 0 or total_edges == 0:
            self.mixer_edges: List[Tuple[int, int]] = []
        else:
            K = max(1, min(K, total_edges))
            self.mixer_edges = all_edges_sorted[:K]

        # A1 singles superposition targets: for each p, pick top-t virtuals
        self.a1_targets: Dict[int, List[int]] = {}
        for p in self.occ:
            # collect candidate qs sorted by weight
            candidates = [q for (pp, q) in all_edges_sorted if pp == p]
            if len(candidates) == 0:
                # fallback when no virtuals; point to nearest spatial (wrap) to keep structure
                fallback_qs = [min(p + 1, self.n_spatial_orb - 1)] * self.t if self.n_spatial_orb > 0 else []
                self.a1_targets[p] = fallback_qs
            else:
                lst = candidates[: max(1, self.t)]
                # pad if needed
                while len(lst) < self.t:
                    lst.append(lst[-1])
                self.a1_targets[p] = lst

        # Precompute sizes per layer for parameter counting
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

        per_layer_total = (
            self.per_layer_sizes["gamma_occ"]
            + self.per_layer_sizes["gamma_vir"]
            + self.per_layer_sizes["theta_c"]
            + self.per_layer_sizes["phi_even"]
            + self.per_layer_sizes["phi_odd"]
            + self.per_layer_sizes["zeta"]
            + self.per_layer_sizes["delta_k"]
            + self.per_layer_sizes["chi_p"]
            + self.per_layer_sizes["theta_p"]
            + self.per_layer_sizes["alpha_pq"]
            + self.per_layer_sizes["tau_p"]
        )
        self.n_params = self.L * per_layer_total

    # ---- internal helpers ----
    @staticmethod
    def _alpha_wire(k: int) -> int:
        return 2 * k

    @staticmethod
    def _beta_wire(k: int) -> int:
        return 2 * k + 1

    @staticmethod
    def _apply_XY_pair(i: int, j: int, theta: float) -> None:
        # U_XY_pair = exp[-i (theta/2) (XX + YY)] = IsingXX(theta) * IsingYY(theta)
        qml.IsingXX(phi=theta, wires=[i, j])
        qml.IsingYY(phi=theta, wires=[i, j])

    @staticmethod
    def _apply_TXY_pair(i: int, j: int, theta: float, phi: float) -> None:
        # U_TXY_pair = exp[-i (theta/2)(cos(phi) XX + sin(phi) YY)]
        c = qml.math.cos(phi)
        s = qml.math.sin(phi)
        qml.IsingXX(phi=theta * c, wires=[i, j])
        qml.IsingYY(phi=theta * s, wires=[i, j])

    def _twisted_EPD_block(self, p: int, q: int, chi: float, theta_c: float, phi_s: float, theta_p: float) -> None:
        # pre-twist RZZ on (pα,pβ) and (qα,qβ)
        qml.IsingZZ(phi=chi / 2.0, wires=[self._alpha_wire(p), self._beta_wire(p)])
        qml.IsingZZ(phi=chi / 2.0, wires=[self._alpha_wire(q), self._beta_wire(q)])
        # central TXY with common angle theta_c and phase phi_s, applied on α and β
        self._apply_TXY_pair(self._alpha_wire(p), self._alpha_wire(q), theta=theta_c, phi=phi_s)
        self._apply_TXY_pair(self._beta_wire(p), self._beta_wire(q), theta=theta_c, phi=phi_s)
        # post-twist inverse
        qml.IsingZZ(phi=-chi / 2.0, wires=[self._alpha_wire(p), self._beta_wire(p)])
        qml.IsingZZ(phi=-chi / 2.0, wires=[self._alpha_wire(q), self._beta_wire(q)])
        # per-p TXY
        self._apply_TXY_pair(self._alpha_wire(p), self._alpha_wire(q), theta=theta_p, phi=phi_s)
        self._apply_TXY_pair(self._beta_wire(p), self._beta_wire(q), theta=theta_p, phi=phi_s)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the A1-EPD-DB-OPEM ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with shape (n_params,).
                Do not reassign 'params'. Access by index only.
        """
        # Prepare RHF reference |HF> by setting occupied spin-orbitals to |1>
        for p in self.occ:
            if 2 * p < self.n_qubits:
                qml.PauliX(wires=self._alpha_wire(p))
            if 2 * p + 1 < self.n_qubits:
                qml.PauliX(wires=self._beta_wire(p))

        # Parameter pointer
        idx = 0

        # Layered circuit
        for _layer in range(self.L):
            # Scalars
            gamma_occ = params[idx]
            idx += 1
            gamma_vir = params[idx]
            idx += 1
            theta_c = params[idx]
            idx += 1
            phi_even = params[idx]
            idx += 1
            phi_odd = params[idx]
            idx += 1
            zeta = params[idx]
            idx += 1

            # Orbital-phase deltas per spatial orbital
            delta_list = params[idx : idx + self.per_layer_sizes["delta_k"]]
            idx += self.per_layer_sizes["delta_k"]

            # Per-occupied parameters: chi_p, theta_p, tau_p
            chi_list = params[idx : idx + self.per_layer_sizes["chi_p"]]
            idx += self.per_layer_sizes["chi_p"]

            theta_p_list = params[idx : idx + self.per_layer_sizes["theta_p"]]
            idx += self.per_layer_sizes["theta_p"]

            # Per-edge mixer alphas (ordered as self.mixer_edges)
            alpha_edge_list = params[idx : idx + self.per_layer_sizes["alpha_pq"]]
            idx += self.per_layer_sizes["alpha_pq"]

            tau_list = params[idx : idx + self.per_layer_sizes["tau_p"]]
            idx += self.per_layer_sizes["tau_p"]

            # 1) Intra-space relaxations (XY pair on disjoint matchings)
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

            # 3) Orbital-phase echo + micro-Jastrow echo + per-edge mixer
            # Pre orbital-phase echo
            for k in range(self.n_spatial_orb):
                if 2 * k + 1 >= self.n_qubits:
                    continue
                dk = delta_list[k] if k < len(delta_list) else 0.0
                qml.RZ(phi=dk / 2.0, wires=self._alpha_wire(k))
                qml.RZ(phi=dk / 2.0, wires=self._beta_wire(k))
            # Pre micro-Jastrow echo
            for (p, q) in self.mixer_edges:
                qml.IsingZZ(phi=zeta / 2.0, wires=[self._alpha_wire(p), self._alpha_wire(q)])
                qml.IsingZZ(phi=zeta / 2.0, wires=[self._beta_wire(p), self._beta_wire(q)])
            # Per-edge mixer
            for e_idx, (p, q) in enumerate(self.mixer_edges):
                alpha_e = alpha_edge_list[e_idx]
                self._apply_XY_pair(self._alpha_wire(p), self._alpha_wire(q), theta=alpha_e)
                self._apply_XY_pair(self._beta_wire(p), self._beta_wire(q), theta=alpha_e)
            # Post micro-Jastrow echo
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

            # 4) A1-projected singles superposition
            if self.t > 0 and self.n_occ > 0 and self.n_vir >= 0:
                # Equal normalized weights c_{pr} = 1/sqrt(t)
                c_norm = 1.0 / math.sqrt(max(1, self.t))
                for i_occ, p in enumerate(self.occ):
                    tau_p = tau_list[i_occ] if i_occ < len(tau_list) else 0.0
                    q_targets = self.a1_targets.get(p, [])
                    for r in range(min(self.t, len(q_targets))):
                        q = q_targets[r]
                        theta_eff = tau_p * c_norm
                        self._apply_XY_pair(self._alpha_wire(p), self._alpha_wire(q), theta=theta_eff)
                        self._apply_XY_pair(self._beta_wire(p), self._beta_wire(q), theta=theta_eff)

            # 5) Backbone M^(2): repeat twisted EPD + per-p TXY (shares params)
            for i_occ, p in enumerate(self.occ):
                q2 = self.bb2_map[p]
                chi_p = chi_list[i_occ] if i_occ < len(chi_list) else 0.0
                theta_p = theta_p_list[i_occ] if i_occ < len(theta_p_list) else 0.0
                phi_s = phi_even if (p % 2 == 0) else phi_odd
                self._twisted_EPD_block(p=p, q=q2, chi=chi_p, theta_c=theta_c, phi_s=phi_s, theta_p=theta_p)
