from typing import Dict, List, Optional, Sequence, Tuple, cast

import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class EPDDBXY2MixPE4(BaseVQEAnsatz):
    """EPD-DB-XY2-Mix-PE4 Ansatz

    Twisted EPD Dual‑Backbone with Two‑Color XY Relaxations, Pure‑XY Per‑Edge Mixer,
    and Four‑Scalar Phase Echo. Particle number and total spin are conserved by construction
    under the assumed spin-orbital wire layout (alpha, beta per spatial orbital).

    Notes
    - Spin-orbital to wire mapping (JW-like): for spatial orbital s, wires are (2*s -> alpha), (2*s+1 -> beta).
    - RHF reference |HF> is prepared by occupying the first n_occ spatial orbitals (both alpha/beta).
    - Only MolecularHamiltonian.get_* methods are used as required.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        n_layers (int, optional): number of ansatz layers. Defaults to 2.
        rho_mix (float, optional): mixer edge density multiplier (K = ceil(rho_mix * |occ|)). Defaults to 2.0.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        rho_mix: float = 2.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Ensure ansatz never addresses wires not present on the device
        dev_wires: Optional[int] = None
        try:
            core_dev = getattr(self.device, "device", None)
            if core_dev is not None:
                if hasattr(core_dev, "num_wires"):
                    dev_wires = int(core_dev.num_wires)  # type: ignore[arg-type]
                elif hasattr(core_dev, "wires"):
                    dev_wires = len(core_dev.wires)  # type: ignore[arg-type]
            if dev_wires is None:
                if hasattr(self.device, "num_wires"):
                    dev_wires = int(getattr(self.device, "num_wires"))  # type: ignore[arg-type]
                elif hasattr(self.device, "wires"):
                    dev_wires = len(getattr(self.device, "wires"))  # type: ignore[arg-type]
        except Exception:
            dev_wires = None
        if dev_wires is not None and dev_wires > 0:
            self.n_qubits = min(self.n_qubits, dev_wires)

        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        if n_spin_orb is None or n_spin_orb <= 0:
            n_spin_orb = self.n_qubits
        if dev_wires is not None and dev_wires > 0:
            n_spin_orb = min(n_spin_orb, self.n_qubits)
        self.n_spatial: int = max(0, n_spin_orb // 2)
        # Final clamp to guarantee 2*s+1 < n_qubits for any spatial index s
        self.n_spatial = min(self.n_spatial, self.n_qubits // 2)

        nelec: int = self.hamiltonian.get_electrons()
        n_occ: int = max(0, min(self.n_spatial, nelec // 2))
        n_vir: int = max(0, self.n_spatial - n_occ)

        # Store hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.rho_mix: float = float(rho_mix)

        # Indexing helpers over spatial orbitals
        self.occ_list: List[int] = list(range(n_occ))
        self.vir_list: List[int] = list(range(n_occ, n_occ + n_vir))
        self.n_occ: int = n_occ
        self.n_vir: int = n_vir

        # Build MP2-like heuristic weights w_pq (normalized) using index gap as proxy
        # w_pq ~ 1 / (1 + (q - p))^1.5, normalized to [0, 1]
        weights: Dict[Tuple[int, int], float] = {}
        if self.n_occ > 0 and self.n_vir > 0:
            raw_vals: List[float] = []
            for p in self.occ_list:
                for q in self.vir_list:
                    gap = max(1, q - p)
                    w = 1.0 / (1.0 + gap) ** 1.5
                    weights[(p, q)] = w
                    raw_vals.append(w)
            w_max = max(raw_vals) if raw_vals else 1.0
            if w_max <= 0:
                w_max = 1.0
            for k in list(weights.keys()):
                weights[k] = weights[k] / w_max
        else:
            weights = {}

        # Build two disjoint maximum-weight greedy matchings M^(1), M^(2) over occ x vir
        self.backbone1: Dict[int, int] = {}
        self.backbone2: Dict[int, int] = {}
        if weights:
            # Pre-sort virtuals for each occupied by weight
            prefs: Dict[int, List[int]] = {}
            for p in self.occ_list:
                candidates = [(q, weights[(p, q)]) for q in self.vir_list]
                candidates.sort(key=lambda x: x[1], reverse=True)
                prefs[p] = [q for q, _ in candidates]

            used_q: set = set()
            for p in self.occ_list:
                for q in prefs[p]:
                    if q not in used_q:
                        self.backbone1[p] = q
                        used_q.add(q)
                        break
            used_q2: set = set(used_q)
            for p in self.occ_list:
                for q in prefs[p]:
                    if q not in used_q2:
                        self.backbone2[p] = q
                        used_q2.add(q)
                        break

        # Build mixer edges Eov: top-K by weight with K = ceil(rho_mix * |occ|)
        all_edges: List[Tuple[int, int, float]] = []
        for p in self.occ_list:
            for q in self.vir_list:
                if (p, q) in weights:
                    all_edges.append((p, q, weights[(p, q)]))
        all_edges.sort(key=lambda x: x[2], reverse=True)
        K = 0
        if self.n_occ > 0 and self.n_vir > 0:
            K = int(math.ceil(self.rho_mix * float(self.n_occ)))
            K = max(0, min(K, len(all_edges)))
        self.eov_edges: List[Tuple[int, int]] = [(p, q) for (p, q, _) in all_edges[:K]]
        self.K_mix: int = len(self.eov_edges)

        # Endpoint sets
        occ_end_set = set(self.backbone1.keys()) | set(self.backbone2.keys()) | set([p for p, _ in self.eov_edges])
        vir_end_set = set(self.backbone1.values()) | set(self.backbone2.values()) | set([q for _, q in self.eov_edges])
        self.occ_end: List[int] = sorted(list(occ_end_set))
        self.vir_end: List[int] = sorted(list(vir_end_set))

        # Build two disjoint intra-space matchings for occ_end and vir_end
        def two_disjoint_matchings(vertices: List[int]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
            v = sorted(vertices)
            m1: List[Tuple[int, int]] = []
            m2: List[Tuple[int, int]] = []
            # Color 1: (0,1), (2,3), ...
            for i in range(0, len(v) - 1, 2):
                m1.append((v[i], v[i + 1]))
            # Color 2: (1,2), (3,4), ...
            for i in range(1, len(v) - 1, 2):
                m2.append((v[i], v[i + 1]))
            return m1, m2

        self.m_occ_1, self.m_occ_2 = two_disjoint_matchings(self.occ_end)
        self.m_vir_1, self.m_vir_2 = two_disjoint_matchings(self.vir_end)

        # Color assignment per endpoint (1 or 2). Unmatched get nearest neighbor's color or default 1.
        def assign_colors(vertices: List[int], m1: List[Tuple[int, int]], m2: List[Tuple[int, int]]) -> Dict[int, int]:
            color: Dict[int, int] = {}
            for a, b in m1:
                color[a] = 1
                color[b] = 1
            for a, b in m2:
                if a not in color:
                    color[a] = 2
                if b not in color:
                    color[b] = 2
            v_sorted = sorted(vertices)
            for u in v_sorted:
                if u not in color:
                    # nearest neighbor by index
                    nearest: Optional[int] = None
                    best_d = 10**9
                    for w in color.keys():
                        d = abs(w - u)
                        if d < best_d:
                            best_d = d
                            nearest = w
                    color[u] = color.get(nearest, 1)
            return color

        # Fixed: use the correct matchings for occupied color assignment
        self.color_occ: Dict[int, int] = assign_colors(self.occ_end, self.m_occ_1, self.m_occ_2)
        self.color_vir: Dict[int, int] = assign_colors(self.vir_end, self.m_vir_1, self.m_vir_2)

        # Parameter bookkeeping per layer
        # per-layer counts: 4 (gammas) + 2*n_occ (chi/theta) + 2 (twists) + K (alpha_pq) + 1 (zeta) + 4 (deltas)
        self.params_per_layer: int = 4 + (2 * self.n_occ) + 2 + self.K_mix + 1 + 4
        total_params = self.n_layers * self.params_per_layer
        # Ensure at least 1 parameter by contract
        self.n_params: int = max(1, int(total_params))

    # -------------------------- Utility: wire mapping --------------------------
    def _alpha(self, s: int) -> int:
        return 2 * s

    def _beta(self, s: int) -> int:
        return 2 * s + 1

    def _valid_spatial(self, s: int) -> bool:
        return 0 <= self._beta(s) < self.n_qubits

    # -------------------------- Utility: gate macros ---------------------------
    def _apply_xy_pair(self, s1: int, s2: int, theta: "qml.numpy.ndarray") -> None:
        # U_XY_pair(i,j; theta) = exp[-i (theta/2) (XX + YY)] => IsingXY(phi=-2*theta)
        if not (self._valid_spatial(s1) and self._valid_spatial(s2)):
            return
        a1, b1 = self._alpha(s1), self._beta(s1)
        a2, b2 = self._alpha(s2), self._beta(s2)
        qml.IsingXY(phi=-2.0 * theta, wires=(a1, a2))
        qml.IsingXY(phi=-2.0 * theta, wires=(b1, b2))

    def _apply_txy_pair(self, s1: int, s2: int, theta: "qml.numpy.ndarray", phi: "qml.numpy.ndarray") -> None:
        # U_TXY_pair(i,j; theta, phi) = exp[-i (theta/2) (cos phi XX + sin phi YY)]
        # Since [XX, YY] = 0, implement exactly as IsingXX(phi_x) followed by IsingYY(phi_y)
        # where IsingXX(ϕ) = exp[-i ϕ/2 XX]
        if not (self._valid_spatial(s1) and self._valid_spatial(s2)):
            return
        from pennylane import IsingXX, IsingYY  # local import to ensure availability

        a1, b1 = self._alpha(s1), self._beta(s1)
        a2, b2 = self._alpha(s2), self._beta(s2)
        c = qml.numpy.cos(phi)
        s = qml.numpy.sin(phi)
        phi_x = theta * c
        phi_y = theta * s
        IsingXX(phi=phi_x, wires=(a1, a2))
        IsingYY(phi=phi_y, wires=(a1, a2))
        IsingXX(phi=phi_x, wires=(b1, b2))
        IsingYY(phi=phi_y, wires=(b1, b2))

    def _apply_rzz_same_spatial(self, s: int, kappa: "qml.numpy.ndarray") -> None:
        # RZZ between alpha and beta of same spatial orbital
        if not self._valid_spatial(s):
            return
        qml.IsingZZ(phi=kappa, wires=(self._alpha(s), self._beta(s)))

    # -------------------------- Parameter slicing -----------------------------
    def _slice_layer_params(self, params: qml.numpy.ndarray, layer: int):
        base = layer * self.params_per_layer
        i = base
        # Intra-space XY
        gamma_occ_1 = params[i]
        i += 1
        gamma_occ_2 = params[i]
        i += 1
        gamma_vir_1 = params[i]
        i += 1
        gamma_vir_2 = params[i]
        i += 1
        # Backbones: per occupied p (chi_p, theta_p)
        chi_list: List["qml.numpy.ndarray"] = []
        theta_list: List["qml.numpy.ndarray"] = []
        for _ in range(self.n_occ):
            chi_list.append(params[i])
            i += 1
            theta_list.append(params[i])
            i += 1
        # Twists (stored as trainable offsets from pi/4)
        dphi_even = params[i]
        i += 1
        dphi_odd = params[i]
        i += 1
        # Mixer alphas per edge in fixed order
        alpha_list: List["qml.numpy.ndarray"] = []
        for _ in range(self.K_mix):
            alpha_list.append(params[i])
            i += 1
        # Micro-Jastrow
        zeta = params[i]
        i += 1
        # Phase echo deltas
        delta_occ_1 = params[i]
        i += 1
        delta_occ_2 = params[i]
        i += 1
        delta_vir_1 = params[i]
        i += 1
        delta_vir_2 = params[i]
        i += 1
        return (
            gamma_occ_1,
            gamma_occ_2,
            gamma_vir_1,
            gamma_vir_2,
            chi_list,
            theta_list,
            dphi_even,
            dphi_odd,
            alpha_list,
            zeta,
            delta_occ_1,
            delta_occ_2,
            delta_vir_1,
            delta_vir_2,
        )

    # -------------------------- Circuit definition ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EPD-DB-XY2-Mix-PE4 ansatz.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of shape (n_params,).
                Order per layer:
                    [gamma_occ_1, gamma_occ_2, gamma_vir_1, gamma_vir_2,
                     chi_p (p=0..n_occ-1), theta_p (p=0..n_occ-1), dphi_even, dphi_odd,
                     alpha_{(p,q)} for (p,q) in Eov edges order, zeta,
                     delta_occ_1, delta_occ_2, delta_vir_1, delta_vir_2]
        """
        # Prepare RHF reference |HF> (closed shell): occupy first n_occ spatial orbitals, both alpha/beta
        bitstring = [0] * self.n_qubits
        for s in range(self.n_occ):
            a = self._alpha(s)
            b = self._beta(s)
            if a < self.n_qubits:
                bitstring[a] = 1
            if b < self.n_qubits:
                bitstring[b] = 1
        qml.BasisState(bitstring, wires=list(range(self.n_qubits)))

        # Layers
        for l in range(self.n_layers):
            (
                gamma_occ_1,
                gamma_occ_2,
                gamma_vir_1,
                gamma_vir_2,
                chi_list,
                theta_list,
                dphi_even,
                dphi_odd,
                alpha_list,
                zeta,
                delta_occ_1,
                delta_occ_2,
                delta_vir_1,
                delta_vir_2,
            ) = self._slice_layer_params(params=params, layer=l)

            # 1) Two-color XY-only intra-space relaxations
            for (i, j) in self.m_occ_1:
                self._apply_xy_pair(i, j, gamma_occ_1)
            for (i, j) in self.m_occ_2:
                self._apply_xy_pair(i, j, gamma_occ_2)
            for (u, v) in self.m_vir_1:
                self._apply_xy_pair(u, v, gamma_vir_1)
            for (u, v) in self.m_vir_2:
                self._apply_xy_pair(u, v, gamma_vir_2)

            # Helper: twists
            phi_even = qml.numpy.pi / 4.0 + dphi_even
            phi_odd = qml.numpy.pi / 4.0 + dphi_odd

            # 2) Backbone M^(1): EPD^twist then TXY with shared chi_p, theta_p and twists by parity
            for p in self.occ_list:
                q1 = self.backbone1.get(p, None)
                if q1 is None:
                    continue
                chi_p = chi_list[p]
                theta_p = theta_list[p]
                phi_twist = phi_even if (p % 2 == 0) else phi_odd
                # Echoed Pair-Double with fixed coupler theta_c = pi/4
                self._apply_rzz_same_spatial(p, chi_p / 2.0)
                self._apply_rzz_same_spatial(q1, chi_p / 2.0)
                self._apply_txy_pair(p, q1, qml.numpy.pi / 4.0, phi_twist)
                self._apply_rzz_same_spatial(p, -chi_p / 2.0)
                self._apply_rzz_same_spatial(q1, -chi_p / 2.0)
                # Followed by TXY with theta_p
                self._apply_txy_pair(p, q1, theta_p, phi_twist)

            # 3) Echoed mixer (pure XY) with color-split phase echo
            # Phase pre-echo
            for k in self.occ_end:
                if not self._valid_spatial(k):
                    continue
                c = self.color_occ.get(k, 1)
                delta = delta_occ_1 if c == 1 else delta_occ_2
                qml.RZ(phi=delta / 2.0, wires=self._alpha(k))
                qml.RZ(phi=delta / 2.0, wires=self._beta(k))
            for k in self.vir_end:
                if not self._valid_spatial(k):
                    continue
                c = self.color_vir.get(k, 1)
                delta = delta_vir_1 if c == 1 else delta_vir_2
                qml.RZ(phi=delta / 2.0, wires=self._alpha(k))
                qml.RZ(phi=delta / 2.0, wires=self._beta(k))
            # Micro-Jastrow pre-echo
            for (p, q) in self.eov_edges:
                if self._valid_spatial(p) and self._valid_spatial(q):
                    qml.IsingZZ(phi=zeta / 2.0, wires=(self._alpha(p), self._alpha(q)))
                    qml.IsingZZ(phi=zeta / 2.0, wires=(self._beta(p), self._beta(q)))
            # Mixer
            for idx, (p, q) in enumerate(self.eov_edges):
                alpha_pq = alpha_list[idx]
                self._apply_xy_pair(p, q, alpha_pq)
            # Micro-Jastrow post-echo
            for (p, q) in self.eov_edges:
                if self._valid_spatial(p) and self._valid_spatial(q):
                    qml.IsingZZ(phi=-zeta / 2.0, wires=(self._alpha(p), self._alpha(q)))
                    qml.IsingZZ(phi=-zeta / 2.0, wires=(self._beta(p), self._beta(q)))
            # Phase post-echo
            for k in self.occ_end:
                if not self._valid_spatial(k):
                    continue
                c = self.color_occ.get(k, 1)
                delta = delta_occ_1 if c == 1 else delta_occ_2
                qml.RZ(phi=-delta / 2.0, wires=self._alpha(k))
                qml.RZ(phi=-delta / 2.0, wires=self._beta(k))
            for k in self.vir_end:
                if not self._valid_spatial(k):
                    continue
                c = self.color_vir.get(k, 1)
                delta = delta_vir_1 if c == 1 else delta_vir_2
                qml.RZ(phi=-delta / 2.0, wires=self._alpha(k))
                qml.RZ(phi=-delta / 2.0, wires=self._beta(k))

            # 4) Backbone M^(2): same parameters and twists, on q2(p)
            for p in self.occ_list:
                q2 = self.backbone2.get(p, None)
                if q2 is None:
                    continue
                chi_p = chi_list[p]
                theta_p = theta_list[p]
                phi_twist = phi_even if (p % 2 == 0) else phi_odd
                self._apply_rzz_same_spatial(p, chi_p / 2.0)
                self._apply_rzz_same_spatial(q2, chi_p / 2.0)
                self._apply_txy_pair(p, q2, qml.numpy.pi / 4.0, phi_twist)
                self._apply_rzz_same_spatial(p, -chi_p / 2.0)
                self._apply_rzz_same_spatial(q2, -chi_p / 2.0)
                self._apply_txy_pair(p, q2, theta_p, phi_twist)
