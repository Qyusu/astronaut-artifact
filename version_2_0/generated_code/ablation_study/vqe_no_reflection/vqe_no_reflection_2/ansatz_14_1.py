from typing import cast, List, Tuple, Dict, Set

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class EPDDBXYMinBLEDaSM(BaseVQEAnsatz):
    """EPD-DB-XY-Min+BLEDa-SM: Minimal Twisted EPD Dual‑Backbone with Adaptive Backbone‑Local Echo Density and Staggered Mixer.

    Design highlights (device-agnostic, O(N) per layer):
    - Dual OV backbones per occupied p: two virtual partners q1(p), q2(p).
    - EPD core with fixed theta_c = pi/4 followed by per-p TXY singles (SingleExcitation) with staggered twists (phi_even/phi_odd).
    - BLEDa: pair-local ZZ echo density with layer-shared eta_back and sparse per-p corrections Delta_eta only for active occupied S_act.
    - Staggered mixer: OV XY (SingleExcitation) on backbone edges plus a round-robin subset of non-backbone edges, with micro-Jastrow echo (zeta) and endpoint Z echoes (delta_occ, delta_vir).
    - Automatic MR toggle (two-color intra-space XY) via a filling heuristic when electronic gap data is unavailable.

    Notes:
    - Only MolecularHamiltonian getter methods are used, per the strict requirement.
    - Wires are assumed ordered such that the first n_elec are initially occupied for the HF state. The ansatz preserves particle number.

    Args:
        device: backend device wrapper
        hamiltonian: molecular Hamiltonian
        layers (int, optional): number of ansatz layers L. Defaults to 2.
        rho_bled (float, optional): fraction of occupied orbitals considered active for BLED corrections. Defaults to 1/3.
        rho_mix (float, optional): target mixer scale coefficient; total ov mixer edges per layer target is ~max(2*|occ|, int(rho_mix*|occ|)). Defaults to 1.5.
        theta_c (float, optional): fixed EPD core angle. Defaults to math.pi/4.
        auto_mr (bool, optional): enable automatic two-color intra-space relax if filling ~ half. Defaults to True.
        fill_center (float, optional): half-filling center for MR heuristic. Defaults to 0.5.
        fill_halfwidth (float, optional): half-width window around center to trigger MR. Defaults to 0.1.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        rho_bled: float = 1.0 / 3.0,
        rho_mix: float = 1.5,
        theta_c: float = math.pi / 4.0,
        auto_mr: bool = True,
        fill_center: float = 0.5,
        fill_halfwidth: float = 0.1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (strictly via getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_elec: int = self.hamiltonian.get_electrons()
        self.n_occ: int = max(0, min(self.n_elec, self.n_qubits))
        self.n_vir: int = max(0, self.n_qubits - self.n_occ)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.rho_bled: float = float(rho_bled) if rho_bled is not None else 1.0 / 3.0
        self.rho_bled = max(0.0, min(1.0, self.rho_bled))
        self.rho_mix: float = float(rho_mix) if rho_mix is not None else 1.5
        self.theta_c: float = float(theta_c) if theta_c is not None else (math.pi / 4.0)
        self.auto_mr: bool = bool(auto_mr) if auto_mr is not None else True
        self.fill_center: float = float(fill_center) if fill_center is not None else 0.5
        self.fill_halfwidth: float = float(fill_halfwidth) if fill_halfwidth is not None else 0.1

        # Index sets
        self.occ: List[int] = list(range(self.n_occ))
        self.vir: List[int] = list(range(self.n_occ, self.n_qubits))

        # MR heuristic (no spectral data available): trigger near half-filling
        filling = 0.0 if self.n_qubits == 0 else (self.n_occ / float(self.n_qubits))
        self.mr_on: bool = False
        if self.auto_mr:
            self.mr_on = abs(filling - self.fill_center) <= self.fill_halfwidth

        # Intra-space matchings
        self.M_occ_1, self.M_occ_2 = self._two_color_matchings(self.occ)
        self.M_vir_1, self.M_vir_2 = self._two_color_matchings(self.vir)
        self.M_occ_single = self._single_matching(self.occ)
        self.M_vir_single = self._single_matching(self.vir)

        # Backbones: two disjoint virtual partners per occupied p (round-robin)
        self.bb1: List[Tuple[int, int]] = []  # (p, q1)
        self.bb2: List[Tuple[int, int]] = []  # (p, q2)
        self._build_backbones()
        self.backbone_edges: List[Tuple[int, int]] = self.bb1 + self.bb2

        # Activity scores for BLED selection (proxy weights by index distance)
        activity: Dict[int, float] = {}
        for p in self.occ:
            w1 = self._pair_weight(p, self._q_for_p(p, which=1))
            w2 = self._pair_weight(p, self._q_for_p(p, which=2))
            activity[p] = abs(w1) + abs(w2)
        s = int(math.ceil(self.rho_bled * max(1, self.n_occ)))
        ranked_occ = sorted(self.occ, key=lambda x: activity.get(x, 0.0), reverse=True)
        self.S_act: Set[int] = set(ranked_occ[:s]) if s > 0 else set()

        # Candidate non-backbone OV edges, ranked by proxy weight
        bb_set = set((min(i, j), max(i, j)) for (i, j) in self.backbone_edges)
        nb_cand: List[Tuple[int, int]] = []
        for p in self.occ:
            for q in self.vir:
                key = (min(p, q), max(p, q))
                if key in bb_set:
                    continue
                nb_cand.append((p, q))
        nb_cand.sort(key=lambda e: self._pair_weight(e[0], e[1]), reverse=True)

        # Staggered mixer per layer: backbone edges + a round-robin chunk of non-backbone edges
        target_total_edges = max(2 * self.n_occ, int(max(1.0, self.rho_mix) * self.n_occ))
        n_bb = len(self.backbone_edges)
        k_extra = max(0, target_total_edges - n_bb)
        self.mixer_groups: List[List[Tuple[int, int]]] = []
        if k_extra > 0 and len(nb_cand) > 0:
            for i in range(0, len(nb_cand), k_extra):
                self.mixer_groups.append(nb_cand[i : i + k_extra])
            if len(self.mixer_groups) == 0:
                self.mixer_groups = [nb_cand[:k_extra]]
        else:
            self.mixer_groups = [[]]

        self.E_ov_layers: List[List[Tuple[int, int]]] = []
        for ell in range(self.layers):
            grp = self.mixer_groups[ell % len(self.mixer_groups)] if len(self.mixer_groups) > 0 else []
            edges = list(dict.fromkeys(self.backbone_edges + list(grp)))
            self.E_ov_layers.append(edges)

        # Count parameters per layer
        self.n_params_per_layer: List[int] = []
        total = 0
        for ell in range(self.layers):
            n_gam = 4 if self.mr_on else 2
            n_twist = 2
            n_eta = 1 + len(self.S_act)
            n_bb_local = 2 * self.n_occ  # chi_p and theta_p per occupied p
            n_mixer = len(self.E_ov_layers[ell])  # alpha per edge
            n_jastrow = 1  # zeta
            n_echo = 2  # delta_occ, delta_vir
            n_layer = n_gam + n_twist + n_eta + n_bb_local + n_mixer + n_jastrow + n_echo
            self.n_params_per_layer.append(n_layer)
            total += n_layer

        self.n_params = total

    # ------------------------- helpers (structure) -------------------------
    def _single_matching(self, arr: List[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for i in range(0, len(arr) - 1, 2):
            pairs.append((arr[i], arr[i + 1]))
        return pairs

    def _two_color_matchings(self, arr: List[int]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Color 1: (0,1), (2,3), ...; Color 2: (1,2), (3,4), ...
        m1 = []
        m2 = []
        for i in range(0, len(arr) - 1, 2):
            m1.append((arr[i], arr[i + 1]))
        for i in range(1, len(arr) - 1, 2):
            m2.append((arr[i], arr[i + 1]))
        return m1, m2

    def _q_for_p(self, p: int, which: int) -> int:
        # Round-robin mapping into virtuals; ensure two (ideally disjoint) partners
        if self.n_vir == 0:
            return p  # degenerate, unused
        offset = 0 if which == 1 else max(1, self.n_vir // 2)
        q = self.n_occ + ((p + offset) % self.n_vir)
        return q

    def _build_backbones(self) -> None:
        self.bb1.clear()
        self.bb2.clear()
        for p in self.occ:
            q1 = self._q_for_p(p, which=1)
            q2 = self._q_for_p(p, which=2)
            if q1 != p and q1 < self.n_qubits:
                self.bb1.append((p, q1))
            if q2 != p and q2 < self.n_qubits and q2 != q1:
                self.bb2.append((p, q2))

    def _pair_weight(self, p: int, q: int) -> float:
        # Proxy for MP2 weight: favor closer index gaps and distinct spaces
        gap = abs(q - p)
        base = 1.0 / float(gap + 1)
        # Small boost for backbone-like mapping
        is_bb = (p, q) in self.bb1 or (p, q) in self.bb2
        return base * (1.2 if is_bb else 1.0)

    # ---------------------------- circuit core ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EPD-DB-XY-Min+BLEDa-SM ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Layer structure per ell:
                    - gammas (2 or 4), twists (2), eta_back (1), Delta_eta for p in S_act (|S_act|),
                      chi_p and theta_p for each occupied p (2*n_occ), mixer alphas per edge in E_ov_layers[ell],
                      zeta (1), delta_occ (1), delta_vir (1)
        """
        # Prepare HF reference: fill first n_occ wires
        for w in self.occ:
            qml.PauliX(wires=w)

        idx = 0
        # iterate layers
        for ell in range(self.layers):
            # ---------------- Intra-space relax ----------------
            if self.mr_on:
                gamma_occ_1 = params[idx]; idx += 1
                gamma_occ_2 = params[idx]; idx += 1
                gamma_vir_1 = params[idx]; idx += 1
                gamma_vir_2 = params[idx]; idx += 1
                for (i, j) in self.M_occ_1:
                    qml.SingleExcitation(phi=gamma_occ_1, wires=[i, j])
                for (i, j) in self.M_occ_2:
                    qml.SingleExcitation(phi=gamma_occ_2, wires=[i, j])
                for (u, v) in self.M_vir_1:
                    qml.SingleExcitation(phi=gamma_vir_1, wires=[u, v])
                for (u, v) in self.M_vir_2:
                    qml.SingleExcitation(phi=gamma_vir_2, wires=[u, v])
            else:
                gamma_occ = params[idx]; idx += 1
                gamma_vir = params[idx]; idx += 1
                for (i, j) in self.M_occ_single:
                    qml.SingleExcitation(phi=gamma_occ, wires=[i, j])
                for (u, v) in self.M_vir_single:
                    qml.SingleExcitation(phi=gamma_vir, wires=[u, v])

            # ---------------- Twists and BLED base ----------------
            phi_even = params[idx]; idx += 1
            phi_odd = params[idx]; idx += 1
            eta_back = params[idx]; idx += 1
            # collect per-p Delta_eta for S_act; zero otherwise
            delta_eta_map: Dict[int, float] = {p: 0.0 for p in self.occ}
            for p in self.occ:
                if p in self.S_act:
                    delta_eta_map[p] = params[idx]
                    idx += 1

            # ---------------- Backbone 2 (bb2) ----------------
            # For each occupied p, apply: twist -> echo(chi_p) -> EPD(theta_c) -> echo(-chi_p)
            # then BLEDa sandwich around TXY(theta_p)
            chi_list: Dict[int, float] = {}
            theta_list: Dict[int, float] = {}
            for p in self.occ:
                chi_p = params[idx]; idx += 1
                theta_p = params[idx]; idx += 1
                chi_list[p] = chi_p
                theta_list[p] = theta_p

            for (p, q) in self.bb2:
                phi = phi_even if (p % 2 == 0) else phi_odd
                # Staggered twist pre-rotations
                qml.RZ(phi=0.5 * phi, wires=p)
                qml.RZ(phi=0.5 * phi, wires=q)
                # EPD echo around fixed core
                qml.IsingZZ(phi=chi_list[p], wires=[p, q])
                qml.SingleExcitation(phi=self.theta_c, wires=[p, q])
                qml.IsingZZ(phi=-chi_list[p], wires=[p, q])
                # BLEDa sandwich around per-p TXY
                eta_total = eta_back + delta_eta_map.get(p, 0.0)
                qml.IsingZZ(phi=eta_total, wires=[p, q])
                qml.SingleExcitation(phi=theta_list[p], wires=[p, q])
                qml.IsingZZ(phi=-eta_total, wires=[p, q])
                # Undo twist
                qml.RZ(phi=-0.5 * phi, wires=p)
                qml.RZ(phi=-0.5 * phi, wires=q)

            # ---------------- Mixer + echo (staggered edges) ----------------
            zeta = None
            E_ov = self.E_ov_layers[ell]
            # Endpoint echoes (occ/vir) pre
            delta_occ = None
            delta_vir = None
            zeta = None
            # zeta and deltas come after alphas in our layout or before?
            # Layout: ... [alphas for E_ov] [zeta] [delta_occ] [delta_vir]
            # But we need deltas and zeta before mixing to apply echoes.
            # Therefore: read ahead but apply in order.
            # Peek without consuming: copy index to re-read later would complicate.
            # Instead, temporarily store alphas to apply after echoes; read all three first.
            # However, we don't know them yet at this point in layout. So we will:
            # 1) Read and store alphas
            # 2) Read zeta, delta_occ, delta_vir
            # 3) Apply pre echoes, Jastrow, mixer, post echoes

            # Read mixer alphas
            alphas: List[float] = []
            for _ in range(len(E_ov)):
                alphas.append(params[idx]); idx += 1
            # Read zeta and endpoint deltas
            zeta = params[idx]; idx += 1
            delta_occ = params[idx]; idx += 1
            delta_vir = params[idx]; idx += 1

            # Pre endpoint echoes
            for k in self.occ:
                qml.RZ(phi=0.5 * delta_occ, wires=k)
            for k in self.vir:
                qml.RZ(phi=0.5 * delta_vir, wires=k)
            # Pre Jastrow echo
            for (i, j) in E_ov:
                qml.IsingZZ(phi=zeta, wires=[i, j])
            # Mixer XY (number-preserving) with per-edge alpha
            for (edge, a) in zip(E_ov, alphas):
                qml.SingleExcitation(phi=a, wires=[edge[0], edge[1]])
            # Post Jastrow echo
            for (i, j) in E_ov:
                qml.IsingZZ(phi=-zeta, wires=[i, j])
            # Post endpoint echoes
            for k in self.occ:
                qml.RZ(phi=-0.5 * delta_occ, wires=k)
            for k in self.vir:
                qml.RZ(phi=-0.5 * delta_vir, wires=k)

            # ---------------- Backbone 1 (bb1) ----------------
            for (p, q) in self.bb1:
                phi = phi_even if (p % 2 == 0) else phi_odd
                qml.RZ(phi=0.5 * phi, wires=p)
                qml.RZ(phi=0.5 * phi, wires=q)
                qml.IsingZZ(phi=chi_list[p], wires=[p, q])
                qml.SingleExcitation(phi=self.theta_c, wires=[p, q])
                qml.IsingZZ(phi=-chi_list[p], wires=[p, q])
                eta_total = eta_back + delta_eta_map.get(p, 0.0)
                qml.IsingZZ(phi=eta_total, wires=[p, q])
                qml.SingleExcitation(phi=theta_list[p], wires=[p, q])
                qml.IsingZZ(phi=-eta_total, wires=[p, q])
                qml.RZ(phi=-0.5 * phi, wires=p)
                qml.RZ(phi=-0.5 * phi, wires=q)

        # End of ansatz; no measurements here
        return None
