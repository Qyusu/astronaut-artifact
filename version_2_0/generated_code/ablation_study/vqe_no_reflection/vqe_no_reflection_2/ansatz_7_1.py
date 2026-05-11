from typing import cast, Dict, List, Optional, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import numpy as np


class EPDDBMixPE2(BaseVQEAnsatz):
    """EPD-DB-Mix-PE2: Twisted Echoed Pair-Double Dual-Backbone with Per-Edge Mixer and Two-Scalar Phase Echo

    This ansatz constructs, per layer, dual disjoint backbones between occupied and virtual spatial orbitals,
    a per-edge XY mixer with micro-Jastrow and two-scalar orbital-phase echo, and intra-space XY relaxations.
    Gates conserve particle number and spin and act identically on alpha/beta spin sectors.

    Hyperparameters are chemistry-aware but require only electron/spin-orbital counts from the hamiltonian.

    Args:
        device (BaseDevice): backend device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* methods are used)
        n_layers (int, optional): number of repeated layers. Defaults to 2.
        rho_mix (float, optional): mixer edge density multiplier (K = round(rho_mix * n_occ)). Defaults to 2.0.
        weight_mode (str, optional): edge weight heuristic. One of {"distance"}. Defaults to "distance".
        weight_eta (float, optional): exponent for distance-based weights w ~ 1/(|q-p|+1)^eta. Defaults to 2.0.
        enforce_disjoint_backbones (bool, optional): enforce disjoint matching in each backbone where possible. Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        rho_mix: float = 2.0,
        weight_mode: str = "distance",
        weight_eta: float = 2.0,
        enforce_disjoint_backbones: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spatial: int = max(1, self.n_qubits // 2)
        self.n_elec: int = max(0, self.hamiltonian.get_active_electrons())
        # RHF closed-shell assumption for reference state; robust fallback if odd electron count
        self.n_occ_spatial: int = min(self.n_spatial, self.n_elec // 2)

        # layer/hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.rho_mix: float = max(0.0, float(rho_mix))
        self.weight_mode: str = weight_mode
        self.weight_eta: float = float(weight_eta)
        self.enforce_disjoint_backbones: bool = bool(enforce_disjoint_backbones)

        # fixed constant for EPD gadget
        self.theta_c: float = math.pi / 4.0

        # Construct orbital sets and weighted edge lists (spatial orbitals)
        self.occ_list: List[int] = list(range(self.n_occ_spatial))
        self.vir_list: List[int] = list(range(self.n_occ_spatial, self.n_spatial))

        # weights and edges (p in occ, q in vir)
        self.all_edges: List[Tuple[int, int]] = []
        self.edge_weight: Dict[Tuple[int, int], float] = {}
        for p in self.occ_list:
            for q in self.vir_list:
                w = self._edge_weight(p, q)
                self.all_edges.append((p, q))
                self.edge_weight[(p, q)] = w

        # Mixer edges: top-K by weight
        K_target = int(round(self.rho_mix * len(self.occ_list)))
        K_max = len(self.all_edges)
        K = max(0, min(K_target, K_max))
        sorted_edges = sorted(self.all_edges, key=lambda e: self.edge_weight[e], reverse=True)
        self.eov_edges: List[Tuple[int, int]] = sorted_edges[:K]

        # Backbones: two greedy maximum-weight matchings (prefer disjoint when possible)
        self.backbone1: Dict[int, int] = self._greedy_matching(self.occ_list, self.vir_list, used_q=set())
        used_q1 = set(self.backbone1.values()) if self.enforce_disjoint_backbones else set()
        self.backbone2: Dict[int, int] = self._greedy_matching(self.occ_list, self.vir_list, used_q=used_q1)

        # Endpoint sets for phase echo
        occ_endpoints = set(self.backbone1.keys()) | set(self.backbone2.keys()) | {p for (p, _) in self.eov_edges}
        vir_endpoints = set(self.backbone1.values()) | set(self.backbone2.values()) | {q for (_, q) in self.eov_edges}
        self.occ_endpoints: List[int] = sorted(occ_endpoints)
        self.vir_endpoints: List[int] = sorted(vir_endpoints)

        # Intra-space disjoint matchings (spatial indices)
        self.occ_relax_pairs: List[Tuple[int, int]] = self._pair_matching(self.occ_list)
        self.vir_relax_pairs: List[Tuple[int, int]] = self._pair_matching(self.vir_list)

        # Parameter accounting: per layer we have
        #  - gamma_occ, gamma_vir  (2)
        #  - zeta                   (1)
        #  - delta_occ, delta_vir  (2)
        #  - phi_even, phi_odd     (2)
        #  - chi_p for each occ p  (|occ|)
        #  - theta_p for each occ p(|occ|)
        #  - alpha_{pq} for each mixer edge (|Eov|)
        self.n_occ: int = len(self.occ_list)
        self.n_eov: int = len(self.eov_edges)
        self.n_params_per_layer: int = 7 + 2 * self.n_occ + self.n_eov
        self.n_params: int = self.n_layers * self.n_params_per_layer

        # Suggested parameter initialization (not used inside circuit)
        # Angles chosen per design for good starting accuracy without stochasticity.
        init: List[float] = []
        for _ in range(self.n_layers):
            # gamma_occ, gamma_vir
            init.append(0.05)
            init.append(0.05)
            # zeta
            init.append(0.05)
            # delta_occ, delta_vir
            init.append(+0.02)
            init.append(-0.02)
            # phi_even, phi_odd (around pi/4 with small offsets)
            init.append(math.pi / 4.0 + 0.02)
            init.append(math.pi / 4.0 - 0.02)
            # chi_p (|occ|), theta_p (|occ|)
            init.extend([0.05] * self.n_occ)
            init.extend([0.05] * self.n_occ)
            # alpha_{pq} for mixer edges (clipped 0.06 * w)
            for e in self.eov_edges:
                init_alpha = min(0.1, 0.06 * self.edge_weight[e])
                init.append(init_alpha)
        # Expose as qml.numpy array for convenience to users
        self.suggested_init = qml.numpy.array(init, dtype=float)

    # -------------------- utility builders --------------------
    def _edge_weight(self, p: int, q: int) -> float:
        # distance-based heuristic approximating stronger near-diagonal couplings
        if self.weight_mode == "distance":
            dist = abs(q - p) + 1.0
            return 1.0 / (dist ** self.weight_eta)
        # fallback constant
        return 1.0

    def _greedy_matching(
        self, occ: List[int], vir: List[int], used_q: Optional[set] = None
    ) -> Dict[int, int]:
        used = set() if used_q is None else set(used_q)
        matching: Dict[int, int] = {}
        for p in occ:
            # sort candidates by weight
            candidates = sorted(vir, key=lambda q: self.edge_weight.get((p, q), 0.0), reverse=True)
            q_sel = None
            for q in candidates:
                if q not in used:
                    q_sel = q
                    break
            if q_sel is None:
                # if disjoint not possible, allow reuse of the highest weight
                q_sel = candidates[0] if candidates else p
            matching[p] = q_sel
            used.add(q_sel)
        return matching

    def _pair_matching(self, items: List[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for i in range(0, len(items) - 1, 2):
            pairs.append((items[i], items[i + 1]))
        return pairs

    def _alpha_wire(self, k: int) -> int:
        return 2 * k

    def _beta_wire(self, k: int) -> int:
        return 2 * k + 1

    def _U_XY_pair(self, theta: float, i: int, j: int) -> None:
        # exp(-i (theta/2) (XX + YY)) using IsingXY(phi = -2*theta)
        qml.IsingXY(phi=-2.0 * theta, wires=[i, j])

    def _U_TXY_pair(self, theta: float, phi: float, i: int, j: int) -> None:
        # Twisted XY via conjugation by opposite RZ rotations to enrich non-commutativity.
        # U = RZ_i(+phi/2) RZ_j(-phi/2); then IsingXY; then U^\dagger
        qml.RZ(phi=+0.5 * phi, wires=i)
        qml.RZ(phi=-0.5 * phi, wires=j)
        qml.IsingXY(phi=-2.0 * theta, wires=[i, j])
        qml.RZ(phi=-0.5 * phi, wires=i)
        qml.RZ(phi=+0.5 * phi, wires=j)

    def _param_index_map(self, layer: int) -> Dict[str, Tuple[int, int]]:
        # Returns start/end indices (start inclusive, end exclusive) for blocks in the flat param vector
        base = layer * self.n_params_per_layer
        idx = {}
        # scalar blocks
        idx["gamma_occ"] = (base + 0, base + 1)
        idx["gamma_vir"] = (base + 1, base + 2)
        idx["zeta"] = (base + 2, base + 3)
        idx["delta_occ"] = (base + 3, base + 4)
        idx["delta_vir"] = (base + 4, base + 5)
        idx["phi_even"] = (base + 5, base + 6)
        idx["phi_odd"] = (base + 6, base + 7)
        # vectors
        idx["chi"] = (base + 7, base + 7 + self.n_occ)
        idx["theta_p"] = (idx["chi"][1], idx["chi"][1] + self.n_occ)
        idx["alpha_edges"] = (idx["theta_p"][1], idx["theta_p"][1] + self.n_eov)
        return idx

    def _get_layer_params(self, params: qml.numpy.ndarray, layer: int) -> Dict[str, object]:
        imap = self._param_index_map(layer)
        # extract scalars without casting to Python float to preserve autodiff types
        gamma_occ = params[imap["gamma_occ"][0]]
        gamma_vir = params[imap["gamma_vir"][0]]
        zeta = params[imap["zeta"][0]]
        delta_occ = params[imap["delta_occ"][0]]
        delta_vir = params[imap["delta_vir"][0]]
        phi_even = params[imap["phi_even"][0]]
        phi_odd = params[imap["phi_odd"][0]]
        # vectors (keep as qml.numpy arrays for differentiability)
        chi = params[imap["chi"][0] : imap["chi"][1]]
        theta_p = params[imap["theta_p"][0] : imap["theta_p"][1]]
        alpha_edges = params[imap["alpha_edges"][0] : imap["alpha_edges"][1]]
        return {
            "gamma_occ": gamma_occ,
            "gamma_vir": gamma_vir,
            "zeta": zeta,
            "delta_occ": delta_occ,
            "delta_vir": delta_vir,
            "phi_even": phi_even,
            "phi_odd": phi_odd,
            "chi": chi,
            "theta_p": theta_p,
            "alpha_edges": alpha_edges,
        }

    def _prepare_hf(self) -> None:
        # Construct RHF bitstring: fill lowest n_occ_spatial orbitals with both spins
        bitstr = [0] * self.n_qubits
        filled_pairs = self.n_occ_spatial
        # If electrons odd, add one more alpha in the next spatial orbital if available
        leftover = self.n_elec - 2 * filled_pairs
        for k in range(filled_pairs):
            a = self._alpha_wire(k)
            b = self._beta_wire(k)
            if a < self.n_qubits:
                bitstr[a] = 1
            if b < self.n_qubits:
                bitstr[b] = 1
        if leftover == 1 and filled_pairs < self.n_spatial:
            a = self._alpha_wire(filled_pairs)
            if a < self.n_qubits:
                bitstr[a] = 1
        # Use a standard NumPy array to avoid deprecation warnings related to array subclasses
        qml.BasisState(state=np.array(bitstr, dtype=int), wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EPD-DB-Mix-PE2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        # 0) Prepare RHF reference state
        self._prepare_hf()

        # short-hands
        occ = self.occ_list
        vir = self.vir_list

        # apply L layers
        for l in range(self.n_layers):
            lp = self._get_layer_params(params, l)

            # 1) Intra-space relaxations on disjoint pairings (identical on alpha/beta)
            for (i, j) in self.occ_relax_pairs:
                ia, ib = self._alpha_wire(i), self._beta_wire(i)
                ja, jb = self._alpha_wire(j), self._beta_wire(j)
                self._U_XY_pair(theta=lp["gamma_occ"], i=ia, j=ja)
                self._U_XY_pair(theta=lp["gamma_occ"], i=ib, j=jb)
            for (u, v) in self.vir_relax_pairs:
                ua, ub = self._alpha_wire(u), self._beta_wire(u)
                va, vb = self._alpha_wire(v), self._beta_wire(v)
                self._U_XY_pair(theta=lp["gamma_vir"], i=ua, j=va)
                self._U_XY_pair(theta=lp["gamma_vir"], i=ub, j=vb)

            # helper for twist selection
            def twist_for_p(p_idx: int) -> float:
                return lp["phi_even"] if (p_idx % 2 == 0) else lp["phi_odd"]

            # 2) Backbone M^(1): EPD^twist with theta_c then per-p TXY with theta_p
            for idx_p, p in enumerate(occ):
                q1 = self.backbone1.get(p, vir[0] if vir else p)
                phi_s = twist_for_p(p)
                chi_p = lp["chi"][idx_p]
                theta_p = lp["theta_p"][idx_p]
                # RZZ pre (chi/2) on p and q1, both spins
                qml.IsingZZ(phi=+0.5 * chi_p, wires=[self._alpha_wire(p), self._beta_wire(p)])
                qml.IsingZZ(phi=+0.5 * chi_p, wires=[self._alpha_wire(q1), self._beta_wire(q1)])
                # TXY with theta_c
                self._U_TXY_pair(theta=self.theta_c, phi=phi_s, i=self._alpha_wire(p), j=self._alpha_wire(q1))
                self._U_TXY_pair(theta=self.theta_c, phi=phi_s, i=self._beta_wire(p), j=self._beta_wire(q1))
                # RZZ post (-chi/2)
                qml.IsingZZ(phi=-0.5 * chi_p, wires=[self._alpha_wire(p), self._beta_wire(p)])
                qml.IsingZZ(phi=-0.5 * chi_p, wires=[self._alpha_wire(q1), self._beta_wire(q1)])
                # Per-p TXY with theta_p
                self._U_TXY_pair(theta=theta_p, phi=phi_s, i=self._alpha_wire(p), j=self._alpha_wire(q1))
                self._U_TXY_pair(theta=theta_p, phi=phi_s, i=self._beta_wire(p), j=self._beta_wire(q1))

            # 3) Mixer with phase echo and micro-Jastrow echo
            # Phase pre-echo
            for k in self.occ_endpoints:
                qml.RZ(phi=+0.5 * lp["delta_occ"], wires=self._alpha_wire(k))
                qml.RZ(phi=+0.5 * lp["delta_occ"], wires=self._beta_wire(k))
            for k in self.vir_endpoints:
                qml.RZ(phi=+0.5 * lp["delta_vir"], wires=self._alpha_wire(k))
                qml.RZ(phi=+0.5 * lp["delta_vir"], wires=self._beta_wire(k))
            # Micro-Jastrow pre-echo
            for (p, q) in self.eov_edges:
                qml.IsingZZ(phi=+0.5 * lp["zeta"], wires=[self._alpha_wire(p), self._alpha_wire(q)])
                qml.IsingZZ(phi=+0.5 * lp["zeta"], wires=[self._beta_wire(p), self._beta_wire(q)])
            # Mixer per-edge XY
            for idx_e, (p, q) in enumerate(self.eov_edges):
                alpha_e = lp["alpha_edges"][idx_e]
                self._U_XY_pair(theta=alpha_e, i=self._alpha_wire(p), j=self._alpha_wire(q))
                self._U_XY_pair(theta=alpha_e, i=self._beta_wire(p), j=self._beta_wire(q))
            # Micro-Jastrow post-echo
            for (p, q) in self.eov_edges:
                qml.IsingZZ(phi=-0.5 * lp["zeta"], wires=[self._alpha_wire(p), self._alpha_wire(q)])
                qml.IsingZZ(phi=-0.5 * lp["zeta"], wires=[self._beta_wire(p), self._beta_wire(q)])
            # Phase post-echo
            for k in self.occ_endpoints:
                qml.RZ(phi=-0.5 * lp["delta_occ"], wires=self._alpha_wire(k))
                qml.RZ(phi=-0.5 * lp["delta_occ"], wires=self._beta_wire(k))
            for k in self.vir_endpoints:
                qml.RZ(phi=-0.5 * lp["delta_vir"], wires=self._alpha_wire(k))
                qml.RZ(phi=-0.5 * lp["delta_vir"], wires=self._beta_wire(k))

            # 4) Backbone M^(2)
            for idx_p, p in enumerate(occ):
                q2 = self.backbone2.get(p, vir[0] if vir else p)
                phi_s = twist_for_p(p)
                chi_p = lp["chi"][idx_p]
                theta_p = lp["theta_p"][idx_p]
                # RZZ pre (chi/2)
                qml.IsingZZ(phi=+0.5 * chi_p, wires=[self._alpha_wire(p), self._beta_wire(p)])
                qml.IsingZZ(phi=+0.5 * chi_p, wires=[self._alpha_wire(q2), self._beta_wire(q2)])
                # TXY with theta_c
                self._U_TXY_pair(theta=self.theta_c, phi=phi_s, i=self._alpha_wire(p), j=self._alpha_wire(q2))
                self._U_TXY_pair(theta=self.theta_c, phi=phi_s, i=self._beta_wire(p), j=self._beta_wire(q2))
                # RZZ post (-chi/2)
                qml.IsingZZ(phi=-0.5 * chi_p, wires=[self._alpha_wire(p), self._beta_wire(p)])
                qml.IsingZZ(phi=-0.5 * chi_p, wires=[self._alpha_wire(q2), self._beta_wire(q2)])
                # Per-p TXY with theta_p
                self._U_TXY_pair(theta=theta_p, phi=phi_s, i=self._alpha_wire(p), j=self._alpha_wire(q2))
                self._U_TXY_pair(theta=theta_p, phi=phi_s, i=self._beta_wire(p), j=self._beta_wire(q2))

        # No measurements here as required.
