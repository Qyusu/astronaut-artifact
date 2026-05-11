from typing import cast, Dict, List, Optional, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import warnings

# Suppress known NumPy 2.0 deprecation warnings from upstream libraries
warnings.filterwarnings(
    "ignore",
    message=r"__array_wrap__ must accept context and return_scalar arguments.*",
    category=DeprecationWarning,
)


class EPDDBMixPE2PS(BaseVQEAnsatz):
    """EPD-DB-Mix-PE2-PS: Parity-Swapped-Twist EPD Dual-Backbone with Per-Edge Mixer and Two-Scalar Phase Echo.

    Args:
        device (BaseDevice): device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        n_layers (int, optional): number of layers. Defaults to 2.
        rho_mix (float, optional): mixer edge density factor (K = round(rho_mix*|occ|)). Defaults to 2.0.
        weight_mode (str, optional): edge weight heuristic ("distance"). Defaults to "distance".
        weight_eta (float, optional): exponent for distance-based weights. Defaults to 2.0.
        enforce_disjoint_backbones (bool, optional): enforce disjoint matching across backbones. Defaults to True.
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
        self.n_occ_spatial: int = min(self.n_spatial, self.n_elec // 2)

        # hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.rho_mix: float = max(0.0, float(rho_mix))
        self.weight_mode: str = weight_mode
        self.weight_eta: float = float(weight_eta)
        self.enforce_disjoint_backbones: bool = bool(enforce_disjoint_backbones)
        self.theta_c: float = math.pi / 4.0  # fixed constant in EPD

        # orbital sets (spatial indices)
        self.occ_list: List[int] = list(range(self.n_occ_spatial))
        self.vir_list: List[int] = list(range(self.n_occ_spatial, self.n_spatial))

        # edge weights (heuristic MP2-like via distance)
        self.all_edges: List[Tuple[int, int]] = []
        self.edge_weight: Dict[Tuple[int, int], float] = {}
        for p in self.occ_list:
            for q in self.vir_list:
                w = self._edge_weight(p, q)
                self.all_edges.append((p, q))
                self.edge_weight[(p, q)] = w

        # mixer edge set: top-K
        K_target = int(round(self.rho_mix * len(self.occ_list)))
        K_max = len(self.all_edges)
        K = max(0, min(K_target, K_max))
        sorted_edges = sorted(self.all_edges, key=lambda e: self.edge_weight[e], reverse=True)
        self.eov_edges: List[Tuple[int, int]] = sorted_edges[:K]

        # dual backbones via greedy matchings
        self.backbone1: Dict[int, int] = self._greedy_matching(self.occ_list, self.vir_list, used_q=set())
        used_q1 = set(self.backbone1.values()) if self.enforce_disjoint_backbones else set()
        self.backbone2: Dict[int, int] = self._greedy_matching(self.occ_list, self.vir_list, used_q=used_q1)

        # endpoint sets for phase echo
        occ_end = set(self.backbone1.keys()) | set(self.backbone2.keys()) | {p for (p, _) in self.eov_edges}
        vir_end = set(self.backbone1.values()) | set(self.backbone2.values()) | {q for (_, q) in self.eov_edges}
        self.occ_endpoints: List[int] = sorted(occ_end)
        self.vir_endpoints: List[int] = sorted(vir_end)

        # intra-space relaxations as disjoint pairings
        self.occ_relax_pairs: List[Tuple[int, int]] = self._pair_matching(self.occ_list)
        self.vir_relax_pairs: List[Tuple[int, int]] = self._pair_matching(self.vir_list)

        # parameter counting per layer
        self.n_occ: int = len(self.occ_list)
        self.n_eov: int = len(self.eov_edges)
        self.n_params_per_layer: int = 7 + 2 * self.n_occ + self.n_eov
        self.n_params: int = self.n_layers * self.n_params_per_layer

        # suggested deterministic initialization for accuracy
        init: List[float] = []
        for _ in range(self.n_layers):
            init.append(0.05)  # gamma_occ
            init.append(0.05)  # gamma_vir
            init.append(0.05)  # zeta
            init.append(+0.02)  # delta_occ
            init.append(-0.02)  # delta_vir
            init.append(math.pi / 4.0 + 0.02)  # phi_even
            init.append(math.pi / 4.0 - 0.02)  # phi_odd
            init.extend([0.05] * self.n_occ)  # chi_p
            init.extend([0.05] * self.n_occ)  # theta_p
            for e in self.eov_edges:
                init_alpha = min(0.1, 0.06 * self.edge_weight[e])
                init.append(init_alpha)
        self.suggested_init = qml.numpy.array(init, dtype=float)

    # ---------- helpers ----------
    def _edge_weight(self, p: int, q: int) -> float:
        if self.weight_mode == "distance":
            return 1.0 / ((abs(q - p) + 1.0) ** self.weight_eta)
        return 1.0

    def _greedy_matching(
        self, occ: List[int], vir: List[int], used_q: Optional[set] = None
    ) -> Dict[int, int]:
        used = set() if used_q is None else set(used_q)
        m: Dict[int, int] = {}
        for p in occ:
            cand = sorted(vir, key=lambda q: self.edge_weight.get((p, q), 0.0), reverse=True)
            q_sel = None
            for q in cand:
                if q not in used:
                    q_sel = q
                    break
            if q_sel is None:
                q_sel = cand[0] if cand else p
            m[p] = q_sel
            used.add(q_sel)
        return m

    def _pair_matching(self, items: List[int]) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        for i in range(0, len(items) - 1, 2):
            out.append((items[i], items[i + 1]))
        return out

    def _alpha_wire(self, k: int) -> int:
        return 2 * k

    def _beta_wire(self, k: int) -> int:
        return 2 * k + 1

    def _U_XY_pair(self, theta: float, i: int, j: int) -> None:
        # exp(-i (theta/2)(XX+YY)) = IsingXX(theta) * IsingYY(theta)
        qml.IsingXX(phi=theta, wires=[i, j])
        qml.IsingYY(phi=theta, wires=[i, j])

    def _U_TXY_pair(self, theta: float, phi: float, i: int, j: int) -> None:
        # exp(-i (theta/2) (cos phi XX + sin phi YY))
        c = qml.numpy.cos(phi)
        s = qml.numpy.sin(phi)
        qml.IsingXX(phi=theta * c, wires=[i, j])
        qml.IsingYY(phi=theta * s, wires=[i, j])

    def _param_index_map(self, layer: int) -> Dict[str, Tuple[int, int]]:
        base = layer * self.n_params_per_layer
        idx: Dict[str, Tuple[int, int]] = {}
        idx["gamma_occ"] = (base + 0, base + 1)
        idx["gamma_vir"] = (base + 1, base + 2)
        idx["zeta"] = (base + 2, base + 3)
        idx["delta_occ"] = (base + 3, base + 4)
        idx["delta_vir"] = (base + 4, base + 5)
        idx["phi_even"] = (base + 5, base + 6)
        idx["phi_odd"] = (base + 6, base + 7)
        idx["chi"] = (base + 7, base + 7 + self.n_occ)
        idx["theta_p"] = (idx["chi"][1], idx["chi"][1] + self.n_occ)
        idx["alpha_edges"] = (idx["theta_p"][1], idx["theta_p"][1] + self.n_eov)
        return idx

    def _get_layer_params(self, params: qml.numpy.ndarray, layer: int) -> Dict[str, object]:
        im = self._param_index_map(layer)
        gamma_occ = params[im["gamma_occ"][0]]
        gamma_vir = params[im["gamma_vir"][0]]
        zeta = params[im["zeta"][0]]
        delta_occ = params[im["delta_occ"][0]]
        delta_vir = params[im["delta_vir"][0]]
        phi_even = params[im["phi_even"][0]]
        phi_odd = params[im["phi_odd"][0]]
        chi = params[im["chi"][0] : im["chi"][1]]
        theta_p = params[im["theta_p"][0] : im["theta_p"][1]]
        alpha_edges = params[im["alpha_edges"][0] : im["alpha_edges"][1]]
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
        bitstr = [0] * self.n_qubits
        filled = self.n_occ_spatial
        leftover = self.n_elec - 2 * filled
        for k in range(filled):
            a = self._alpha_wire(k)
            b = self._beta_wire(k)
            if a < self.n_qubits:
                bitstr[a] = 1
            if b < self.n_qubits:
                bitstr[b] = 1
        if leftover == 1 and filled < self.n_spatial:
            a = self._alpha_wire(filled)
            if a < self.n_qubits:
                bitstr[a] = 1
        qml.BasisState(state=qml.numpy.array(bitstr, dtype=int), wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        self._prepare_hf()

        occ = self.occ_list
        vir = self.vir_list

        for l in range(self.n_layers):
            lp = self._get_layer_params(params, l)

            # 1) Intra-space relaxations
            for (i, j) in self.occ_relax_pairs:
                self._U_XY_pair(theta=lp["gamma_occ"], i=self._alpha_wire(i), j=self._alpha_wire(j))
                self._U_XY_pair(theta=lp["gamma_occ"], i=self._beta_wire(i), j=self._beta_wire(j))
            for (u, v) in self.vir_relax_pairs:
                self._U_XY_pair(theta=lp["gamma_vir"], i=self._alpha_wire(u), j=self._alpha_wire(v))
                self._U_XY_pair(theta=lp["gamma_vir"], i=self._beta_wire(u), j=self._beta_wire(v))

            def phi_s1(p_idx: int) -> float:
                return lp["phi_even"] if (p_idx % 2 == 0) else lp["phi_odd"]

            def phi_s2(p_idx: int) -> float:
                return lp["phi_odd"] if (p_idx % 2 == 0) else lp["phi_even"]

            # 2) Backbone M^(2): parity-swapped twist and flipped EPD orientation
            for idx_p, p in enumerate(occ):
                if not vir:
                    continue
                q2 = self.backbone2.get(p, vir[0])
                chi_p = lp["chi"][idx_p] if idx_p < len(lp["chi"]) else 0.0
                th_p = lp["theta_p"][idx_p] if idx_p < len(lp["theta_p"]) else 0.0
                phi = phi_s2(p)
                # flipped orientation: pre -chi/2, TXY(theta_c), post +chi/2
                qml.IsingZZ(phi=-0.5 * chi_p, wires=[self._alpha_wire(p), self._beta_wire(p)])
                qml.IsingZZ(phi=-0.5 * chi_p, wires=[self._alpha_wire(q2), self._beta_wire(q2)])
                self._U_TXY_pair(theta=self.theta_c, phi=phi, i=self._alpha_wire(p), j=self._alpha_wire(q2))
                self._U_TXY_pair(theta=self.theta_c, phi=phi, i=self._beta_wire(p), j=self._beta_wire(q2))
                qml.IsingZZ(phi=+0.5 * chi_p, wires=[self._alpha_wire(p), self._beta_wire(p)])
                qml.IsingZZ(phi=+0.5 * chi_p, wires=[self._alpha_wire(q2), self._beta_wire(q2)])
                # per-p TXY (same twist)
                self._U_TXY_pair(theta=th_p, phi=phi, i=self._alpha_wire(p), j=self._alpha_wire(q2))
                self._U_TXY_pair(theta=th_p, phi=phi, i=self._beta_wire(p), j=self._beta_wire(q2))

            # 3) Mixer with micro-Jastrow and phase echo
            for k in self.occ_endpoints:
                qml.RZ(phi=+0.5 * lp["delta_occ"], wires=self._alpha_wire(k))
                qml.RZ(phi=+0.5 * lp["delta_occ"], wires=self._beta_wire(k))
            for k in self.vir_endpoints:
                qml.RZ(phi=+0.5 * lp["delta_vir"], wires=self._alpha_wire(k))
                qml.RZ(phi=+0.5 * lp["delta_vir"], wires=self._beta_wire(k))

            for (p, q) in self.eov_edges:
                qml.IsingZZ(phi=+0.5 * lp["zeta"], wires=[self._alpha_wire(p), self._alpha_wire(q)])
                qml.IsingZZ(phi=+0.5 * lp["zeta"], wires=[self._beta_wire(p), self._beta_wire(q)])

            for idx_e, (p, q) in enumerate(self.eov_edges):
                alpha_e = lp["alpha_edges"][idx_e] if idx_e < len(lp["alpha_edges"]) else 0.0
                self._U_XY_pair(theta=alpha_e, i=self._alpha_wire(p), j=self._alpha_wire(q))
                self._U_XY_pair(theta=alpha_e, i=self._beta_wire(p), j=self._beta_wire(q))

            for (p, q) in self.eov_edges:
                qml.IsingZZ(phi=-0.5 * lp["zeta"], wires=[self._alpha_wire(p), self._alpha_wire(q)])
                qml.IsingZZ(phi=-0.5 * lp["zeta"], wires=[self._beta_wire(p), self._beta_wire(q)])

            for k in self.occ_endpoints:
                qml.RZ(phi=-0.5 * lp["delta_occ"], wires=self._alpha_wire(k))
                qml.RZ(phi=-0.5 * lp["delta_occ"], wires=self._beta_wire(k))
            for k in self.vir_endpoints:
                qml.RZ(phi=-0.5 * lp["delta_vir"], wires=self._alpha_wire(k))
                qml.RZ(phi=-0.5 * lp["delta_vir"], wires=self._beta_wire(k))

            # 4) Backbone M^(1): standard echo orientation, original parity
            for idx_p, p in enumerate(occ):
                if not vir:
                    continue
                q1 = self.backbone1.get(p, vir[0])
                chi_p = lp["chi"][idx_p] if idx_p < len(lp["chi"]) else 0.0
                th_p = lp["theta_p"][idx_p] if idx_p < len(lp["theta_p"]) else 0.0
                phi = phi_s1(p)
                qml.IsingZZ(phi=+0.5 * chi_p, wires=[self._alpha_wire(p), self._beta_wire(p)])
                qml.IsingZZ(phi=+0.5 * chi_p, wires=[self._alpha_wire(q1), self._beta_wire(q1)])
                self._U_TXY_pair(theta=self.theta_c, phi=phi, i=self._alpha_wire(p), j=self._alpha_wire(q1))
                self._U_TXY_pair(theta=self.theta_c, phi=phi, i=self._beta_wire(p), j=self._beta_wire(q1))
                qml.IsingZZ(phi=-0.5 * chi_p, wires=[self._alpha_wire(p), self._beta_wire(p)])
                qml.IsingZZ(phi=-0.5 * chi_p, wires=[self._alpha_wire(q1), self._beta_wire(q1)])
                self._U_TXY_pair(theta=th_p, phi=phi, i=self._alpha_wire(p), j=self._alpha_wire(q1))
                self._U_TXY_pair(theta=th_p, phi=phi, i=self._beta_wire(p), j=self._beta_wire(q1))

        # no measurements
