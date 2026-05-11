from typing import cast, List, Tuple, Dict, Set

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class EPDDBXY2MixPE2BLEDsplitSM(BaseVQEAnsatz):
    """EPD-DB-XY2-Mix-PE2+BLEDsplit-SM: Split-BLED Dual-Backbone with Two-Color-on-Demand XY Relaxations and Staggered Mixer.

    Layer structure per ell:
        U_layer^(ell) = U_relax^(ell) · U_bb2^(ell) · U_mix+echo^(ell) · U_bb1^(ell)

    Notes:
    - Uses only MolecularHamiltonian getter methods, as required.
    - Builds dual backbones (occ->vir) and staggered mixer groups in O(N), device-agnostic.
    - Provides a recommended initial parameter vector at self.init_params (qml.numpy.ndarray).

    Args:
        device: backend device wrapper
        hamiltonian: molecular Hamiltonian
        layers (int, optional): number of layers. Defaults to 2.
        rho_mix (float, optional): mixer density coefficient; per-layer |E_ov| ≈ max(2|occ|, int(rho_mix*|occ|)). Defaults to 1.5.
        theta_c (float, optional): fixed EPD core angle. Defaults to math.pi/4.
        auto_mr (bool, optional): enable two-color relax near half-filling. Defaults to True.
        fill_center (float, optional): filling center for MR heuristic. Defaults to 0.5.
        fill_halfwidth (float, optional): tolerance window for MR heuristic. Defaults to 0.1.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        rho_mix: float = 1.5,
        theta_c: float = math.pi / 4.0,
        auto_mr: bool = True,
        fill_center: float = 0.5,
        fill_halfwidth: float = 0.1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes strictly via getters
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_elec: int = self.hamiltonian.get_electrons()
        self.n_occ: int = max(0, min(self.n_elec, self.n_qubits))
        self.n_vir: int = max(0, self.n_qubits - self.n_occ)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.rho_mix: float = float(rho_mix) if rho_mix is not None else 1.5
        self.theta_c: float = float(theta_c) if theta_c is not None else (math.pi / 4.0)
        self.auto_mr: bool = bool(auto_mr) if auto_mr is not None else True
        self.fill_center: float = float(fill_center) if fill_center is not None else 0.5
        self.fill_halfwidth: float = float(fill_halfwidth) if fill_halfwidth is not None else 0.1

        # Index partitions (spin orbitals ordering assumed: first n_occ occupied at HF)
        self.occ: List[int] = list(range(self.n_occ))
        self.vir: List[int] = list(range(self.n_occ, self.n_qubits))

        # MR heuristic (without orbital energies): trigger near half-filling
        filling = 0.0 if self.n_qubits == 0 else (self.n_occ / float(self.n_qubits))
        self.mr_on: bool = False
        if self.auto_mr:
            self.mr_on = abs(filling - self.fill_center) <= self.fill_halfwidth

        # Intra-space matchings
        self.M_occ_1, self.M_occ_2 = self._two_color_matchings(self.occ)
        self.M_vir_1, self.M_vir_2 = self._two_color_matchings(self.vir)
        self.M_occ_single = self._single_matching(self.occ)
        self.M_vir_single = self._single_matching(self.vir)

        # Build two disjoint backbones using a greedy proxy weight
        self.bb1: List[Tuple[int, int]] = []  # (p, q1)
        self.bb2: List[Tuple[int, int]] = []  # (p, q2)
        self._build_backbones()
        self.backbone_edges: List[Tuple[int, int]] = self.bb1 + self.bb2

        # Rank non-backbone OV edges by proxy weights for staggered mixer groups
        bb_set = set((min(i, j), max(i, j)) for (i, j) in self.backbone_edges)
        nb_cand: List[Tuple[int, int]] = []
        for p in self.occ:
            for q in self.vir:
                key = (min(p, q), max(p, q))
                if key in bb_set:
                    continue
                nb_cand.append((p, q))
        nb_cand.sort(key=lambda e: self._pair_weight(e[0], e[1]), reverse=True)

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

        # Per-layer mixer edges: backbones plus staggered non-backbone chunk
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
            n_twist = 2  # phi_even, phi_odd
            n_eta_split = 2  # eta_back,2 and eta_back,1
            n_bb_local = 2 * self.n_occ  # chi_p and theta_p per occupied
            n_mixer = len(self.E_ov_layers[ell])  # alpha per edge
            n_jastrow = 1  # zeta
            n_echo = 2  # delta_occ, delta_vir
            n_layer = n_gam + n_twist + n_eta_split + n_bb_local + n_mixer + n_jastrow + n_echo
            self.n_params_per_layer.append(n_layer)
            total += n_layer
        self.n_params = total

        # Recommended initialization vector (deterministic within [0,0.1])
        # - Scalars: 0.06; twists ~ pi/4 with small staggered offsets; alphas = clip(0.06*w, 0, 0.1)
        init_vals: List[float] = []
        for ell in range(self.layers):
            # gammas
            if self.mr_on:
                init_vals += [0.06, 0.06, 0.06, 0.06]
            else:
                init_vals += [0.06, 0.06]
            # twists
            dphi = 0.02 * (1 if (ell % 2 == 0) else -1)
            init_vals += [math.pi / 4.0 + dphi, math.pi / 4.0 - dphi]
            # eta_back,2 then eta_back,1
            init_vals += [0.06, 0.06]
            # chi_p and theta_p
            for _ in self.occ:
                init_vals += [0.06, 0.06]
            # alphas for this layer
            for (p, q) in self.E_ov_layers[ell]:
                w = self._pair_weight(p, q)
                init_vals += [min(0.1, max(0.0, 0.06 * w))]
            # zeta, delta_occ, delta_vir
            init_vals += [0.06, 0.04, 0.04]
        try:
            self.init_params = qml.numpy.array(init_vals, requires_grad=True)
        except Exception:  # fallback without requires_grad in non-Autograd contexts
            self.init_params = qml.numpy.array(init_vals)

    # ------------------------- helpers (structure) -------------------------
    def _single_matching(self, arr: List[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for i in range(0, len(arr) - 1, 2):
            pairs.append((arr[i], arr[i + 1]))
        return pairs

    def _two_color_matchings(self, arr: List[int]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Color 1: (0,1), (2,3), ...; Color 2: (1,2), (3,4), ...
        m1: List[Tuple[int, int]] = []
        m2: List[Tuple[int, int]] = []
        for i in range(0, len(arr) - 1, 2):
            m1.append((arr[i], arr[i + 1]))
        for i in range(1, len(arr) - 1, 2):
            m2.append((arr[i], arr[i + 1]))
        return m1, m2

    def _pair_weight(self, p: int, q: int) -> float:
        # Proxy for MP2-type importance: prefer small index gap and OV character
        gap = abs(q - p)
        base = 1.0 / float(gap + 1)
        return base

    def _build_backbones(self) -> None:
        self.bb1.clear()
        self.bb2.clear()
        if self.n_vir == 0:
            return
        used_q1: Set[int] = set()
        used_q2: Set[int] = set()
        # Greedy: for each p, pick top q not used in that backbone
        for p in self.occ:
            ranked = sorted(self.vir, key=lambda q: self._pair_weight(p, q), reverse=True)
            q1 = next((q for q in ranked if q not in used_q1), None)
            if q1 is not None:
                self.bb1.append((p, q1))
                used_q1.add(q1)
        for p in self.occ:
            ranked = sorted(self.vir, key=lambda q: self._pair_weight(p, q), reverse=True)
            # avoid reusing the same q as in bb1 for the same p when possible
            forb = {q for (pp, q) in self.bb1 if pp == p}
            q2 = next((q for q in ranked if (q not in used_q2) and (q not in forb)), None)
            if q2 is not None:
                self.bb2.append((p, q2))
                used_q2.add(q2)

    # ---------------------------- circuit core ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EPD-DB-XY2-Mix-PE2+BLEDsplit-SM ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Per-layer ordering:
                - gammas (2 or 4), twists (2), eta_back,2 (1), eta_back,1 (1),
                  chi_p (|occ|), theta_p (|occ|),
                  mixer alphas for edges in E_ov_layers[ell] (|E_ov|), zeta (1), delta_occ (1), delta_vir (1)
        """
        # Prepare HF reference |1..1 0..0>
        for w in self.occ:
            qml.PauliX(wires=w)

        idx = 0
        for ell in range(self.layers):
            # ---------------- Intra-space XY relax ----------------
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

            # ---------------- Twists and Split-BLED scalars ----------------
            phi_even = params[idx]; idx += 1
            phi_odd = params[idx]; idx += 1
            eta_back_2 = params[idx]; idx += 1
            eta_back_1 = params[idx]; idx += 1

            # ---------------- Backbone locals (shared across bb1 and bb2) ----------------
            chi_list: Dict[int, float] = {}
            theta_list: Dict[int, float] = {}
            for p in self.occ:
                chi_p = params[idx]; idx += 1
                theta_p = params[idx]; idx += 1
                chi_list[p] = chi_p
                theta_list[p] = theta_p

            # ---------------- U_bb2 (pre-mixer), with BLED2 ----------------
            for (p, q) in self.bb2:
                # staggered twist selection
                phi = phi_even if (p % 2 == 0) else phi_odd
                qml.RZ(phi=0.5 * phi, wires=p)
                qml.RZ(phi=0.5 * phi, wires=q)
                # EPD echo around fixed core theta_c
                qml.IsingZZ(phi=chi_list[p], wires=[p, q])
                qml.SingleExcitation(phi=self.theta_c, wires=[p, q])
                qml.IsingZZ(phi=-chi_list[p], wires=[p, q])
                # Split-BLED (eta_back_2) sandwich around per-p single theta_p
                qml.IsingZZ(phi=eta_back_2, wires=[p, q])
                qml.SingleExcitation(phi=theta_list[p], wires=[p, q])
                qml.IsingZZ(phi=-eta_back_2, wires=[p, q])
                # undo twist
                qml.RZ(phi=-0.5 * phi, wires=p)
                qml.RZ(phi=-0.5 * phi, wires=q)

            # ---------------- Mixer + phase/jastrow echoes ----------------
            E_ov = self.E_ov_layers[ell]
            alphas: List[float] = []
            for _ in range(len(E_ov)):
                alphas.append(params[idx]); idx += 1
            zeta = params[idx]; idx += 1
            delta_occ = params[idx]; idx += 1
            delta_vir = params[idx]; idx += 1

            # Endpoint Z echoes (pre)
            for k in self.occ:
                qml.RZ(phi=0.5 * delta_occ, wires=k)
            for k in self.vir:
                qml.RZ(phi=0.5 * delta_vir, wires=k)
            # Micro-Jastrow (pre)
            for (i, j) in E_ov:
                qml.IsingZZ(phi=zeta, wires=[i, j])
            # XY mixer
            for (edge, a) in zip(E_ov, alphas):
                qml.SingleExcitation(phi=a, wires=[edge[0], edge[1]])
            # Micro-Jastrow (post)
            for (i, j) in E_ov:
                qml.IsingZZ(phi=-zeta, wires=[i, j])
            # Endpoint Z echoes (post)
            for k in self.occ:
                qml.RZ(phi=-0.5 * delta_occ, wires=k)
            for k in self.vir:
                qml.RZ(phi=-0.5 * delta_vir, wires=k)

            # ---------------- U_bb1 (post-mixer), with BLED1 ----------------
            for (p, q) in self.bb1:
                phi = phi_even if (p % 2 == 0) else phi_odd
                qml.RZ(phi=0.5 * phi, wires=p)
                qml.RZ(phi=0.5 * phi, wires=q)
                qml.IsingZZ(phi=chi_list[p], wires=[p, q])
                qml.SingleExcitation(phi=self.theta_c, wires=[p, q])
                qml.IsingZZ(phi=-chi_list[p], wires=[p, q])
                qml.IsingZZ(phi=eta_back_1, wires=[p, q])
                qml.SingleExcitation(phi=theta_list[p], wires=[p, q])
                qml.IsingZZ(phi=-eta_back_1, wires=[p, q])
                qml.RZ(phi=-0.5 * phi, wires=p)
                qml.RZ(phi=-0.5 * phi, wires=q)

        return None
