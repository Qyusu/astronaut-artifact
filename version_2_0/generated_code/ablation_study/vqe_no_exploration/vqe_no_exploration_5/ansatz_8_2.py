from typing import cast, List, Tuple, Optional, Sequence

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import numpy as np


class S2BE2JExactDualMixV20(BaseVQEAnsatz):
    """S2-BE-2J-ExactDualMix v2.0 ansatz.

    Layer order:
      U_mixA(β^A) -> U_micro(t) -> [ PT(ε) J(u1, +ε) PT(-ε) J(u1, -ε) ] -> U_micro^†(t)
      -> PT(κ) -> J(u1, θ1) -> PT(-λ κ) -> U_mixB(β^B) -> U_twist(s) -> J(u2, θ2) -> U_twist^†(s)

    Conventions:
      - Spatial orbital p maps to spin wires (alpha, beta) = (2p, 2p+1).
      - Pair-preserving SU(2): apply identical operations on α and β channels.
      - J(u, θ) implements exp(-i θ (Σ_p u_p N_p)^2) with N_p = n_{pα}+n_{pβ}.

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        layers: number of repeating layers L
        mix_depth: number of mixer cycles per mixer (each cycle = even then odd edges)
        closed_ring: build neighbor graph as ring (True) or open chain (False)
        lambda_scale: echo bias λ for PT(-λ κ)
        epsilon_kicker: small PT "kicker" angle ε used in the sandwich
        tau: sparsification threshold for l-vectors (relative to max |entry|)
        eta_ev: explained-variance proxy for selecting ranks when l_factors provided (>0..1]
        l_factors: optional low-rank factor bank (R x N_spatial); top-2 are used for (u1, u2)
        micro_scale: scale for U_micro ZZ within each spatial orbital (α-β)
        twist_scale: scale for U_twist ZZ on spatial ring (α-α and β-β)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        mix_depth: int = 1,
        closed_ring: bool = True,
        lambda_scale: float = 0.5,
        epsilon_kicker: float = 0.02,
        tau: float = 1e-3,
        eta_ev: float = 0.95,
        l_factors: Optional[Sequence[Sequence[float]]] = None,
        micro_scale: float = 0.02,
        twist_scale: float = 0.2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orbitals // 2)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.mix_depth: int = max(1, int(mix_depth))
        self.closed_ring: bool = bool(closed_ring)
        self.lambda_scale: float = float(lambda_scale)
        self.epsilon_kicker: float = float(epsilon_kicker)
        self.tau: float = float(tau)
        self.eta_ev: float = float(eta_ev)
        self.micro_scale: float = float(micro_scale)
        self.twist_scale: float = float(twist_scale)

        # Spatial wire mapping (alpha, beta)
        self.spatial_wires: List[Tuple[int, int]] = [
            (2 * p, 2 * p + 1) if 2 * p + 1 < self.n_spin_orbitals else (2 * p, 2 * p)
            for p in range(self.n_spatial)
        ]

        # Spatial neighbor edges for mixers/PT
        self.edges_all: List[Tuple[int, int]] = self._build_neighbor_edges(
            n_sp=self.n_spatial, closed=self.closed_ring
        )
        self.edges_even, self.edges_odd = self._split_even_odd_edges(self.edges_all)

        # Twisting ring edges (spatial ring)
        self.twist_edges: List[Tuple[int, int]] = self._build_neighbor_edges(
            n_sp=self.n_spatial, closed=True
        )

        # Build two SU(2)-respecting l-vectors u1, u2 at spatial level
        self.u1_lvec, self.u2_lvec = self._init_dual_lvecs(l_factors_in=l_factors)

        # Parameter counting (flattened order per layer):
        # [MixerA (mix_depth*|E|), Micro t (1), PT kappa (|E|), theta1 (1), MixerB (mix_depth*|E|), s (1), theta2 (1)]
        E = len(self.edges_all)
        params_per_layer = 2 * self.mix_depth * E + 1 + E + 1 + 1 + 1
        self.n_params: int = self.layers * params_per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the circuit. Parameter order per layer:
        MixerA[ mix_depth*|E| ] | t (1) | kappa[|E|] | theta1 (1) | MixerB[ mix_depth*|E| ] | s (1) | theta2 (1)
        """
        # Hartree-Fock reference (fill lowest spin orbitals)
        n_e = self._get_active_electron_count()
        n_occ = int(min(max(0, n_e), self.n_spin_orbitals))
        for w in range(n_occ):
            qml.PauliX(wires=w)

        if self.n_spatial <= 0:
            return

        idx = 0
        E = len(self.edges_all)

        for _layer in range(self.layers):
            # Mixer A
            idx = self._apply_mixer_from_params(params=params, start_idx=idx)

            # Micro twist U_micro(t)
            t_val = params[idx]
            idx += 1
            self._apply_micro_twist(t_scalar=t_val)

            # PT kicker sandwich with exact diagonal twist along u1
            self._apply_PT_constant(angle=self.epsilon_kicker)
            self._apply_jastrow_from_lvec(theta=+self.epsilon_kicker, lvec=self.u1_lvec)
            self._apply_PT_constant(angle=-self.epsilon_kicker)
            self._apply_jastrow_from_lvec(theta=-self.epsilon_kicker, lvec=self.u1_lvec)

            # Undo micro twist (adjoint)
            self._apply_micro_twist(t_scalar=-t_val)

            # PT(kappa): |E| parameters
            if E > 0:
                kappa_vals: List[float] = []
                for _ in range(E):
                    kappa_vals.append(params[idx])
                    idx += 1
                self._apply_PT_from_list(kappa_vals)
            else:
                kappa_vals = []

            # J1 with u1
            theta1 = params[idx]
            idx += 1
            self._apply_jastrow_from_lvec(theta=theta1, lvec=self.u1_lvec)

            # PT(-λ κ)
            if E > 0 and len(kappa_vals) == E:
                self._apply_PT_from_list([-self.lambda_scale * kv for kv in kappa_vals])

            # Mixer B
            idx = self._apply_mixer_from_params(params=params, start_idx=idx)

            # Twist U_twist(s)
            s_val = params[idx]
            idx += 1
            self._apply_twist_ring(s_scalar=s_val)

            # J2 with u2
            theta2 = params[idx]
            idx += 1
            self._apply_jastrow_from_lvec(theta=theta2, lvec=self.u2_lvec)

            # U_twist^†(s)
            self._apply_twist_ring(s_scalar=-s_val)

        return

    # ----------------------------
    # Helpers
    # ----------------------------
    def _get_active_electron_count(self) -> int:
        try:
            ne_act = int(self.hamiltonian.get_active_electrons())
            if ne_act > 0:
                return ne_act
        except Exception:
            pass
        try:
            return int(self.hamiltonian.get_electrons())
        except Exception:
            return 0

    @staticmethod
    def _build_neighbor_edges(n_sp: int, closed: bool = True) -> List[Tuple[int, int]]:
        if n_sp <= 1:
            return []
        edges: List[Tuple[int, int]] = [(p, p + 1) for p in range(n_sp - 1)]
        if closed and n_sp > 2:
            edges.append((n_sp - 1, 0))
        return edges

    @staticmethod
    def _split_even_odd_edges(edges: List[Tuple[int, int]]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        even_edges: List[Tuple[int, int]] = []
        odd_edges: List[Tuple[int, int]] = []
        for u, v in edges:
            low = min(u, v)
            if low % 2 == 0:
                even_edges.append((u, v))
            else:
                odd_edges.append((u, v))
        return even_edges, odd_edges

    def _init_dual_lvecs(self, l_factors_in: Optional[Sequence[Sequence[float]]]) -> Tuple[np.ndarray, np.ndarray]:
        n_sp = self.n_spatial
        if n_sp <= 0:
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

        if l_factors_in is not None:
            L = np.array(l_factors_in, dtype=float).reshape(len(l_factors_in), n_sp)
            # select top-2 by norm as proxy for explained variance
            norms2 = np.sum(L * L, axis=1)
            order = np.argsort(-norms2)
            L = L[order]
            # choose minimal r so cumulative >= eta_ev; keep at least 2
            cum = np.cumsum(norms2[order])
            total = float(np.sum(norms2)) if float(np.sum(norms2)) > 0 else 1.0
            r_sel = max(2, int(np.searchsorted(cum, self.eta_ev * total) + 1))
            L = L[: max(2, min(r_sel, L.shape[0]))]
            # pad if only one row remains
            if L.shape[0] == 1:
                L = np.vstack([L, np.roll(L[0], 1)])
            u1, u2 = L[0].copy(), L[1].copy()
        else:
            # Synthetic reproducible directions: two localized exponentials at distinct centers
            coords = np.arange(n_sp, dtype=float)
            c1 = 0.25 * (n_sp - 1)
            c2 = 0.75 * (n_sp - 1)
            gamma = max(0.6, 1.0 / max(1, n_sp - 1))
            u1 = np.exp(-gamma * np.abs(coords - c1))
            u2 = np.exp(-gamma * np.abs(coords - c2))
            # zero-mean to reduce trivial global phases
            u1 = u1 - np.mean(u1)
            u2 = u2 - np.mean(u2)

        # Sparsify with relative tau and renormalize
        def sparsify_norm(v: np.ndarray) -> np.ndarray:
            if v.size == 0:
                return v
            thr = self.tau * float(np.max(np.abs(v))) if np.max(np.abs(v)) > 0 else 0.0
            v = np.where(np.abs(v) >= thr, v, 0.0)
            nrm = float(np.linalg.norm(v))
            return v / nrm if nrm > 0 else v

        u1 = sparsify_norm(u1)
        u2 = sparsify_norm(u2)

        # If collinear after sparsify, orthogonalize u2 against u1
        if u1.size == u2.size and float(np.linalg.norm(u1)) > 0:
            proj = float(np.dot(u2, u1))
            u2 = u2 - proj * u1
            nrm2 = float(np.linalg.norm(u2))
            if nrm2 > 0:
                u2 = u2 / nrm2

        return u1.astype(float), u2.astype(float)

    def _apply_pair_excitation(self, p: int, q: int, angle: float) -> None:
        wa_a, wa_b = self.spatial_wires[p]
        wb_a, wb_b = self.spatial_wires[q]
        # α-α
        qml.SingleExcitation(phi=angle, wires=[wa_a, wb_a])
        # β-β (guard identical wire edge case)
        if wa_b != wb_b:
            qml.SingleExcitation(phi=angle, wires=[wa_b, wb_b])

    def _apply_PT_constant(self, angle: float) -> None:
        for (p, q) in self.edges_all:
            self._apply_pair_excitation(p=p, q=q, angle=angle)

    def _apply_PT_from_list(self, kappa_vals: Sequence[float]) -> None:
        for (edge, kappa) in zip(self.edges_all, kappa_vals):
            p, q = edge
            self._apply_pair_excitation(p=p, q=q, angle=kappa)

    def _apply_mixer_from_params(self, params: qml.numpy.ndarray, start_idx: int) -> int:
        idx = start_idx
        # even sweep then odd sweep per cycle
        for _ in range(self.mix_depth):
            for (p, q) in self.edges_even:
                ang = params[idx]
                idx += 1
                self._apply_pair_excitation(p=p, q=q, angle=ang)
            for (p, q) in self.edges_odd:
                ang = params[idx]
                idx += 1
                self._apply_pair_excitation(p=p, q=q, angle=ang)
        return idx

    def _apply_micro_twist(self, t_scalar: float) -> None:
        # Within each spatial orbital, apply ZZ between α and β with shared scalar
        if self.micro_scale == 0.0:
            return
        phi = self.micro_scale * t_scalar
        for p in range(self.n_spatial):
            wa, wb = self.spatial_wires[p]
            if wa != wb:
                qml.IsingZZ(phi=phi, wires=[wa, wb])

    def _apply_twist_ring(self, s_scalar: float) -> None:
        # Ring ZZ couplings on spatial neighbors for α-α and β-β
        phi = self.twist_scale * s_scalar
        for (p, q) in self.twist_edges:
            wa_a, wa_b = self.spatial_wires[p]
            wb_a, wb_b = self.spatial_wires[q]
            # α-α
            qml.IsingZZ(phi=phi, wires=[wa_a, wb_a])
            # β-β
            if wa_b != wb_b:
                qml.IsingZZ(phi=phi, wires=[wa_b, wb_b])

    def _apply_jastrow_from_lvec(self, theta: float, lvec: np.ndarray) -> None:
        # Implements exp(-i theta (Σ_p l_p N_p)^2), with N_p = n_{pα}+n_{pβ}
        if self.n_spatial <= 0 or lvec.size == 0:
            return
        C = float(np.sum(lvec))
        # Single-qubit Z phases per spin-orbital (from squared sum expansion)
        for p in range(self.n_spatial):
            lp = float(lvec[p])
            if lp == 0.0:
                continue
            phi_z = -2.0 * theta * C * lp
            wa, wb = self.spatial_wires[p]
            qml.RZ(phi=phi_z, wires=wa)
            if wb != wa:
                qml.RZ(phi=phi_z, wires=wb)

        # Two-body ZZ terms for all unordered spin-wire pairs in active support
        active = np.nonzero(np.abs(lvec) > 0)[0].tolist()
        spin_wires: List[Tuple[int, float]] = []
        for p in active:
            lp = float(lvec[p])
            wa, wb = self.spatial_wires[p]
            spin_wires.append((wa, lp))
            if wb != wa:
                spin_wires.append((wb, lp))
        n_sw = len(spin_wires)
        for i in range(n_sw):
            wi, li = spin_wires[i]
            for j in range(i + 1, n_sw):
                wj, lj = spin_wires[j]
                if wi == wj:
                    continue
                phi_zz = theta * li * lj
                qml.IsingZZ(phi=phi_zz, wires=[wi, wj])
