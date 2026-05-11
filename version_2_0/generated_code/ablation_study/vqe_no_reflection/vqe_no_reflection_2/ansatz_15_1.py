from typing import cast, Dict, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from pennylane import numpy as np


class EPD_DB_XY_Min_BLED_StaticEov(BaseVQEAnsatz):
    """EPD-DB-XY-Min+BLED-StaticEov: Minimal Twisted EPD Dual‑Backbone with Uniform BLED and Fixed Mixer Coverage.

    Core layer order: U_relax(XY only) -> U_bb2(EPD+TXY) -> U_mix+echo -> U_bb1(EPD+TXY).

    Notes:
    - RHF reference is prepared by filling the first n_electrons spin-orbitals.
    - Spatial-orbital wire map: alpha=2*p, beta=2*p+1.
    - Backbones and mixer edge set are computed once (fixed across layers) using a heuristic
      MP2-like weight based on spatial index distance.

    Hyperparameters are given default values; trainable parameters are provided via `params` at runtime.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        rho_mix: float = 2.0,
        theta_c: float = math.pi / 4.0,  # fixed EPD coupler
        use_active_space: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes
        self.n_qubits = self.hamiltonian.get_n_qubits()

        if use_active_space:
            n_spin = self.hamiltonian.get_active_spin_orbitals()
            n_elec = self.hamiltonian.get_active_electrons()
            n_orb = self.hamiltonian.get_active_orbitals()
        else:
            n_spin = self.hamiltonian.get_spin_orbitals()
            n_elec = self.hamiltonian.get_electrons()
            n_orb = self.hamiltonian.get_molecular_orbitals()

        # Fallbacks in case active-space methods return non-positive values
        if n_spin is None or n_spin <= 0:
            n_spin = self.hamiltonian.get_spin_orbitals()
        if n_orb is None or n_orb <= 0:
            n_orb = max(1, n_spin // 2)
        if n_elec is None or n_elec < 0:
            n_elec = self.hamiltonian.get_electrons()

        self.n_spin = int(n_spin)
        self.n_orb = int(n_orb)
        self.n_elec = int(n_elec)

        # Partition into occupied and virtual spatial orbitals (RHF)
        self.occ_count = min(self.n_orb, self.n_elec // 2)
        self.vir_count = max(0, self.n_orb - self.occ_count)
        self.occ_orbs = list(range(self.occ_count))
        self.vir_orbs = list(range(self.occ_count, self.n_orb))

        # Hyperparameters
        self.n_layers = int(max(1, n_layers))
        self.rho_mix = float(max(0.0, rho_mix))
        self.theta_c = float(theta_c)

        # Build weights and fixed edge sets (two backbones and mixer set E_ov)
        self._build_backbones_and_mixer_edges()

        # Parameter accounting per layer
        # Per layer params: [gamma_occ, gamma_vir] (2)
        # + chi_p (occ_count)
        # + theta_p (occ_count)
        # + phi_even, phi_odd (2)
        # + eta_back (1)
        # + alpha_pq for each mixer edge (m_edges)
        # + zeta (1)
        # + delta_occ, delta_vir (2)
        self.layer_param_count = 2 + self.occ_count + self.occ_count + 2 + 1 + self.m_edges + 1 + 2
        self.n_params = self.n_layers * self.layer_param_count

        # Precompute endpoint sets for mixer phase echoes
        occ_end = set(p for (p, _) in self.mixer_edges)
        vir_end = set(q for (_, q) in self.mixer_edges)
        self._occ_endpoints = sorted(occ_end)
        self._vir_endpoints = sorted(vir_end)

    # ------------------------- helpers: indexing and structures -------------------------
    def _wire_alpha(self, p: int) -> int:
        return 2 * p

    def _wire_beta(self, p: int) -> int:
        return 2 * p + 1

    def _matching_pairs(self, indices: List[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for k in range(0, len(indices) - 1, 2):
            pairs.append((indices[k], indices[k + 1]))
        return pairs

    def _build_weights(self) -> List[Tuple[float, int, int]]:
        # Heuristic MP2-like weights: larger for nearer occ-virt pairs
        # w_pq = 1 / (1 + (q - p)^2), with q in virtual block, p in occupied block
        cands: List[Tuple[float, int, int]] = []
        if self.vir_count <= 0 or self.occ_count <= 0:
            return cands
        for p in self.occ_orbs:
            for q in self.vir_orbs:
                d = max(1, (q - p))
                w = 1.0 / (1.0 + float(d * d))
                cands.append((w, p, q))
        # Sort by descending weight, then by small distance, then by indices for determinism
        cands.sort(key=lambda t: (-t[0], (t[2] - t[1]), t[1], t[2]))
        return cands

    def _greedy_matching(self, cands: List[Tuple[float, int, int]], used_p: set, used_q: set) -> Dict[int, int]:
        match: Dict[int, int] = {}
        for _, p, q in cands:
            if p in used_p or q in used_q:
                continue
            match[p] = q
            used_p.add(p)
            used_q.add(q)
            if len(match) >= min(self.occ_count, self.vir_count):
                break
        return match

    def _build_backbones_and_mixer_edges(self) -> None:
        # Build two disjoint maximum-weight backbones via greedy matching
        cands = self._build_weights()
        used_p1, used_q1 = set(), set()
        bb1 = self._greedy_matching(cands, used_p1, used_q1)

        used_p2, used_q2 = set(), set()
        # prevent reusing endpoints from bb1 for the second backbone
        used_p2.update(bb1.keys())
        used_q2.update(bb1.values())
        bb2 = self._greedy_matching(cands, used_p2, used_q2)

        self.backbone1: Dict[int, int] = bb1
        self.backbone2: Dict[int, int] = bb2

        # Mixer edge set E_ov: ensure both backbones are included, then add top edges up to K
        edges_set = set((p, q) for p, q in bb1.items()) | set((p, q) for p, q in bb2.items())
        K_target = max(2 * self.occ_count, int(round(self.rho_mix * float(self.occ_count))))
        total_pairs = self.occ_count * self.vir_count
        K_target = min(K_target, total_pairs) if total_pairs > 0 else 0

        for _, p, q in cands:
            if len(edges_set) >= K_target:
                break
            edges_set.add((p, q))

        # Deterministic ordering of mixer edges
        self.mixer_edges: List[Tuple[int, int]] = sorted(list(edges_set))
        self.m_edges = len(self.mixer_edges)

    # ------------------------- gate blocks -------------------------
    def _twisted_xy(self, p: int, q: int, theta: float, phi: float) -> None:
        ax, bx = self._wire_alpha(p), self._wire_alpha(q)
        ay, by = self._wire_beta(p), self._wire_beta(q)
        # exp(-i theta/2 (cos(phi) XX + sin(phi) YY)) = XX(theta cos) then YY(theta sin)
        qml.IsingXX(phi=theta * np.cos(phi), wires=[ax, bx])
        qml.IsingYY(phi=theta * np.sin(phi), wires=[ax, bx])
        qml.IsingXX(phi=theta * np.cos(phi), wires=[ay, by])
        qml.IsingYY(phi=theta * np.sin(phi), wires=[ay, by])

    def _epd_block(self, p: int, q: int, chi_p: float, phi_twist: float) -> None:
        # Echoed Pair-Double around fixed coupler theta_c
        # Pre-echo ZZ on on-site spin pairs
        qml.IsingZZ(phi=chi_p, wires=[self._wire_alpha(p), self._wire_beta(p)])
        qml.IsingZZ(phi=chi_p, wires=[self._wire_alpha(q), self._wire_beta(q)])
        # Twisted XY coupler with fixed theta_c
        self._twisted_xy(p=p, q=q, theta=self.theta_c, phi=phi_twist)
        # Post-echo inverse ZZ
        qml.IsingZZ(phi=-chi_p, wires=[self._wire_alpha(p), self._wire_beta(p)])
        qml.IsingZZ(phi=-chi_p, wires=[self._wire_alpha(q), self._wire_beta(q)])

    def _txy_with_bled(self, p: int, q: int, theta_p: float, eta_back: float, phi_twist: float) -> None:
        # Uniform BLED around per-occupied TXY single
        qml.IsingZZ(phi=eta_back, wires=[self._wire_alpha(p), self._wire_alpha(q)])
        qml.IsingZZ(phi=eta_back, wires=[self._wire_beta(p), self._wire_beta(q)])
        self._twisted_xy(p=p, q=q, theta=theta_p, phi=phi_twist)
        qml.IsingZZ(phi=-eta_back, wires=[self._wire_alpha(p), self._wire_alpha(q)])
        qml.IsingZZ(phi=-eta_back, wires=[self._wire_beta(p), self._wire_beta(q)])

    # ------------------------- main circuit -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EPD-DB-XY-Min+BLED-StaticEov ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Trainable parameters arranged per layer:
                [gamma_occ, gamma_vir,
                 chi_p... (occ_count), theta_p... (occ_count),
                 phi_even, phi_odd, eta_back,
                 alpha_(p,q)... for mixer_edges (m_edges),
                 zeta, delta_occ, delta_vir] repeated for n_layers.
        """
        # Prepare RHF reference |HF> by occupying the first n_elec spin orbitals
        for w in range(min(self.n_elec, self.n_spin)):
            qml.PauliX(wires=w)

        # Early exit if no spatial orbitals or no virtuals (pure relaxation)
        if self.n_orb <= 1:
            return

        # Relaxation matchings inside occ and vir subspaces (XY-only)
        occ_pairs = self._matching_pairs(self.occ_orbs)
        vir_pairs = self._matching_pairs(self.vir_orbs)

        # Layered application
        idx = 0
        for _layer in range(self.n_layers):
            # Intra-space relaxations
            gamma_occ = params[idx + 0]
            gamma_vir = params[idx + 1]
            pos = idx + 2

            # Backbone scalars per occupied orbital
            chi_vals = [params[pos + k] for k in range(self.occ_count)]
            pos += self.occ_count
            theta_vals = [params[pos + k] for k in range(self.occ_count)]
            pos += self.occ_count

            phi_even = params[pos + 0]
            phi_odd = params[pos + 1]
            pos += 2

            eta_back = params[pos + 0]
            pos += 1

            # Mixer parameters
            alpha_vals = [params[pos + k] for k in range(self.m_edges)]
            pos += self.m_edges
            zeta = params[pos + 0]
            delta_occ = params[pos + 1]
            delta_vir = params[pos + 2]
            pos += 3

            # U_relax on disjoint pairs in occ and vir via pure XY (IsingXY)
            # Desired exp(-i gamma/2 (XX+YY)) => IsingXY(phi=-2*gamma)
            for i, j in occ_pairs:
                qml.IsingXY(phi=-2.0 * gamma_occ, wires=[self._wire_alpha(i), self._wire_alpha(j)])
                qml.IsingXY(phi=-2.0 * gamma_occ, wires=[self._wire_beta(i), self._wire_beta(j)])
            for u, v in vir_pairs:
                qml.IsingXY(phi=-2.0 * gamma_vir, wires=[self._wire_alpha(u), self._wire_alpha(v)])
                qml.IsingXY(phi=-2.0 * gamma_vir, wires=[self._wire_beta(u), self._wire_beta(v)])

            # U_bb2: EPD+TXY on second backbone
            if self.backbone2:
                for p, q in self.backbone2.items():
                    chi_p = chi_vals[p] if p < len(chi_vals) else 0.0
                    theta_p = theta_vals[p] if p < len(theta_vals) else 0.0
                    phi_twist = phi_even if (p % 2 == 0) else phi_odd
                    self._epd_block(p=p, q=q, chi_p=chi_p, phi_twist=phi_twist)
                    self._txy_with_bled(p=p, q=q, theta_p=theta_p, eta_back=eta_back, phi_twist=phi_twist)

            # U_mix+echo on fixed E_ov
            # Phase pre-echo on endpoints
            for p in self._occ_endpoints:
                qml.RZ(phi=0.5 * delta_occ, wires=self._wire_alpha(p))
                qml.RZ(phi=0.5 * delta_occ, wires=self._wire_beta(p))
            for q in self._vir_endpoints:
                qml.RZ(phi=0.5 * delta_vir, wires=self._wire_alpha(q))
                qml.RZ(phi=0.5 * delta_vir, wires=self._wire_beta(q))

            # Micro-Jastrow pre-echo (ZZ on like spins)
            for (e_idx, (p, q)) in enumerate(self.mixer_edges):
                qml.IsingZZ(phi=zeta, wires=[self._wire_alpha(p), self._wire_alpha(q)])
                qml.IsingZZ(phi=zeta, wires=[self._wire_beta(p), self._wire_beta(q)])

            # Pure-XY mixer per edge (identical on alpha/beta)
            for e_idx, (p, q) in enumerate(self.mixer_edges):
                a = alpha_vals[e_idx] if e_idx < len(alpha_vals) else 0.0
                qml.IsingXY(phi=-2.0 * a, wires=[self._wire_alpha(p), self._wire_alpha(q)])
                qml.IsingXY(phi=-2.0 * a, wires=[self._wire_beta(p), self._wire_beta(q)])

            # Undo micro-Jastrow
            for (p, q) in self.mixer_edges:
                qml.IsingZZ(phi=-zeta, wires=[self._wire_alpha(p), self._wire_alpha(q)])
                qml.IsingZZ(phi=-zeta, wires=[self._wire_beta(p), self._wire_beta(q)])

            # Undo phase pre-echo
            for p in self._occ_endpoints:
                qml.RZ(phi=-0.5 * delta_occ, wires=self._wire_alpha(p))
                qml.RZ(phi=-0.5 * delta_occ, wires=self._wire_beta(p))
            for q in self._vir_endpoints:
                qml.RZ(phi=-0.5 * delta_vir, wires=self._wire_alpha(q))
                qml.RZ(phi=-0.5 * delta_vir, wires=self._wire_beta(q))

            # U_bb1: EPD+TXY on first backbone
            if self.backbone1:
                for p, q in self.backbone1.items():
                    chi_p = chi_vals[p] if p < len(chi_vals) else 0.0
                    theta_p = theta_vals[p] if p < len(theta_vals) else 0.0
                    phi_twist = phi_even if (p % 2 == 0) else phi_odd
                    self._epd_block(p=p, q=q, chi_p=chi_p, phi_twist=phi_twist)
                    self._txy_with_bled(p=p, q=q, theta_p=theta_p, eta_back=eta_back, phi_twist=phi_twist)

            # advance layer index
            idx += self.layer_param_count
        # end of circuit
