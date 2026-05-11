from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SagaRAGGLadderModePalUT(BaseVQEAnsatz):
    """SAGA-RA-GG-Ladder-ModePal-UT ansatz (robustified, productionized).

    - Rank-adaptive (fixed graph with r modes, soft gating via parameters)
    - Givens-built orthonormal mode columns (nearest-neighbor chain)
    - Ladder occ-vir rungs + backbone even/odd (untied forward/back)
    - ModePal rings within occ/vir subsets

    Mapping: spin-interleaved JW [p↑, p↓, (p+1)↑, (p+1)↓, ...].

    Args:
        device: QXMT device wrapper
        hamiltonian: MolecularHamiltonian (use getters only)
        n_layers: number of layers (default 3)
        r_max: number of modes (default 3)
        n_givens_sweeps: nearest-neighbor Givens sweeps to build orthonormal columns (default 2)
        ladder_span: how many virtual neighbors each occupied can target for ladder; 1 keeps a strict rung (default 1)
        eps_reg: small regularizer for softabs (default 1e-6)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 3,
        r_max: int = 3,
        n_givens_sweeps: int = 2,
        ladder_span: int = 1,
        eps_reg: float = 1e-6,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed getters
        try:
            n_spin = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            try:
                n_spin = int(self.hamiltonian.get_spin_orbitals())
            except Exception:
                n_spin = int(self.hamiltonian.get_n_qubits())
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_elec = int(self.hamiltonian.get_electrons())

        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        self.n_spatial = max(1, n_spin // 2)
        self.n_alpha_occ = max(0, min(self.n_spatial, n_elec // 2))
        self.n_occ_spatial = self.n_alpha_occ
        self.n_vir_spatial = max(0, self.n_spatial - self.n_occ_spatial)

        # Hyperparameters
        self.n_layers = max(1, int(n_layers))
        self.r_max = max(1, int(r_max))
        self.n_givens_sweeps = max(1, int(n_givens_sweeps))
        self.ladder_span = max(1, int(ladder_span))
        self.eps_reg = float(eps_reg)

        # Indexing helpers
        self.occ_spatial: List[int] = list(range(self.n_occ_spatial))
        self.vir_spatial: List[int] = list(range(self.n_occ_spatial, self.n_spatial))

        # Edge structures
        self.back_even, self.back_odd = self._make_even_odd_edges(self.n_spatial)
        self.ring_edges: List[Tuple[int, int]] = self._make_ring_edges(list(range(self.n_spatial)))
        self.occ_ring_edges: List[Tuple[int, int]] = (
            self._make_ring_edges(self.occ_spatial) if len(self.occ_spatial) > 1 else []
        )
        self.vir_ring_edges: List[Tuple[int, int]] = (
            self._make_ring_edges(self.vir_spatial) if len(self.vir_spatial) > 1 else []
        )
        self.ladder_edges: List[Tuple[int, int]] = self._make_ladder_edges()

        # Parameter count per layer
        n_sp = self.n_spatial
        n_occ = self.n_occ_spatial
        r = self.r_max
        n_giv = (n_sp - 1) * self.n_givens_sweeps if n_sp > 1 else 0
        # per-layer params:
        # local Z (n_sp) + occ/vir half-rings (2) + backbone fwd even/odd (2) + pi ring (1)
        # + modes: u_k (r) + gamma_k_fwd (r) + Givens angles (n_giv)
        # + ladder fwd (1) + per-occ ladder logits (n_occ)
        # + backbone bwd even/odd (2) + ladder bwd (1)
        # + ModePal deltas: occ (r) + vir (r)
        per_layer = n_sp + 2 + 2 + 1 + r + r + n_giv + 1 + n_occ + 2 + 1 + r + r
        self.n_params = max(1, self.n_layers * per_layer)

    # ---------- helpers ----------
    @staticmethod
    def _alpha_wire(p_spatial: int) -> int:
        return 2 * p_spatial

    @staticmethod
    def _beta_wire(p_spatial: int) -> int:
        return 2 * p_spatial + 1

    @staticmethod
    def _make_ring_edges(nodes: List[int]) -> List[Tuple[int, int]]:
        if len(nodes) < 2:
            return []
        return [(nodes[i], nodes[(i + 1) % len(nodes)]) for i in range(len(nodes))]

    @staticmethod
    def _make_even_odd_edges(n_spatial: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        even = [(i, i + 1) for i in range(0, n_spatial - 1, 2)]
        odd = [(i, i + 1) for i in range(1, n_spatial - 1, 2)]
        return even, odd

    def _make_ladder_edges(self) -> List[Tuple[int, int]]:
        # Pair occupied p with virtual q close to p index, spanning up to ladder_span neighbors
        edges: List[Tuple[int, int]] = []
        if self.n_vir_spatial <= 0:
            return edges
        for j, p in enumerate(self.occ_spatial):
            for s in range(self.ladder_span):
                q_idx = (j + s) % max(1, self.n_vir_spatial)
                q = self.n_occ_spatial + q_idx
                edges.append((p, q))
        return edges

    def _softabs(self, x: float):
        return qml.numpy.sqrt(x * x + self.eps_reg)

    def _apply_spin_adapted_givens(self, phi: float, p: int, q: int) -> None:
        if p == q or qml.math.allclose(phi, 0.0, atol=1e-12):
            return
        # alpha chain
        wa = self._alpha_wire(p)
        wb = self._alpha_wire(q)
        lo, hi = (wa, wb) if wa <= wb else (wb, wa)
        qml.FermionicSingleExcitation(phi, wires=list(range(lo, hi + 1)))
        # beta chain
        wa = self._beta_wire(p)
        wb = self._beta_wire(q)
        lo, hi = (wa, wb) if wa <= wb else (wb, wa)
        qml.FermionicSingleExcitation(phi, wires=list(range(lo, hi + 1)))

    def _apply_edges(self, angle: float, edges: List[Tuple[int, int]]) -> None:
        if qml.math.allclose(angle, 0.0, atol=1e-12):
            return
        for (u, v) in edges:
            self._apply_spin_adapted_givens(phi=angle, p=int(u), q=int(v))

    def _build_orthogonal_from_nn_givens(self, n: int, angles: qml.numpy.ndarray) -> qml.numpy.ndarray:
        # Build O in SO(n) via nearest-neighbor Givens sweeps (row rotations)
        base = qml.numpy.eye(n)
        O_rows = [base[i, :].copy() for i in range(n)]
        idx = 0
        for _ in range(self.n_givens_sweeps):
            if n <= 1:
                break
            for i in range(n - 1):
                a = angles[idx]
                idx += 1
                c = qml.numpy.cos(a)
                s = qml.numpy.sin(a)
                r_i = O_rows[i]
                r_j = O_rows[i + 1]
                new_i = c * r_i + s * r_j
                new_j = -s * r_i + c * r_j
                O_rows[i] = new_i
                O_rows[i + 1] = new_j
        O = qml.numpy.stack(O_rows, axis=0)
        return O

    def _prepare_hf(self) -> None:
        # HF state: fill lowest spin orbitals
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_elec = int(self.hamiltonian.get_electrons())
        n_qubits = int(self.hamiltonian.get_n_qubits())
        bitstr = qml.numpy.zeros(n_qubits, dtype=int)
        occ_spin = min(n_elec, n_qubits)
        if occ_spin > 0:
            bitstr[:occ_spin] = 1
        qml.BasisState(state=bitstr, wires=list(range(n_qubits)))

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # Reference
        self._prepare_hf()

        n_sp = self.n_spatial
        n_occ = self.n_occ_spatial
        n_vir = self.n_vir_spatial
        r = self.r_max
        back_even, back_odd = self.back_even, self.back_odd

        idx = 0
        for _ in range(self.n_layers):
            # Local phases per spatial orbital (apply to both spins)
            phis = params[idx : idx + n_sp]
            idx += n_sp
            for p in range(n_sp):
                ang = phis[p]
                qml.RZ(phi=ang, wires=self._alpha_wire(p))
                qml.RZ(phi=ang, wires=self._beta_wire(p))

            # Half-rings within occ/vir
            gamma_occ = params[idx]; idx += 1
            gamma_vir = params[idx]; idx += 1
            if n_occ > 1 and len(self.occ_ring_edges) > 0:
                self._apply_edges(angle=0.5 * gamma_occ, edges=self.occ_ring_edges)
            if n_vir > 1 and len(self.vir_ring_edges) > 0:
                self._apply_edges(angle=0.5 * gamma_vir, edges=self.vir_ring_edges)

            # Backbone forward (even/odd, untied)
            beta_even_fwd = params[idx]; idx += 1
            beta_odd_fwd = params[idx]; idx += 1
            if len(back_even) > 0:
                self._apply_edges(angle=beta_even_fwd, edges=back_even)
            if len(back_odd) > 0:
                self._apply_edges(angle=beta_odd_fwd, edges=back_odd)

            # Pi ring over full line
            gamma_pi = params[idx]; idx += 1
            if len(self.ring_edges) > 0:
                self._apply_edges(angle=gamma_pi, edges=self.ring_edges)

            # Modes: logits u_k, scales gamma_k_fwd
            u_k = params[idx : idx + r]; idx += r
            gam_k = params[idx : idx + r]; idx += r

            # Givens angles -> orthonormal columns S (n_sp x r)
            n_giv = (n_sp - 1) * self.n_givens_sweeps if n_sp > 1 else 0
            giv_angles = params[idx : idx + n_giv]; idx += n_giv
            if n_sp >= 1:
                O = self._build_orthogonal_from_nn_givens(n_sp, giv_angles) if n_giv > 0 else qml.numpy.eye(n_sp)
                S = O[:, :r] if r <= n_sp else qml.numpy.hstack([O, qml.numpy.zeros((n_sp, r - n_sp))])
            else:
                S = qml.numpy.zeros((0, r))

            # Apply mode-weighted interactions on backbone ring (G graph here)
            if len(self.ring_edges) > 0 and r > 0:
                a = 1.0 / (1.0 + qml.numpy.exp(-u_k)) * gam_k  # sigmoid(u_k) * gamma_k
                for (p, q) in self.ring_edges:
                    acc = 0.0
                    for k in range(min(r, S.shape[1])):
                        acc = acc + a[k] * S[p, k] * S[q, k]
                    if not qml.math.allclose(acc, 0.0, atol=1e-12):
                        self._apply_spin_adapted_givens(phi=acc, p=p, q=q)

            # Ladder forward (per-occ logits scale)
            gamma_ladder_fwd = params[idx]; idx += 1
            g_p_logits = params[idx : idx + n_occ]; idx += n_occ
            if len(self.ladder_edges) > 0 and n_occ > 0:
                for j, (p, q) in enumerate(self.ladder_edges):
                    # use per-occupied gate if available, else clamp to last
                    oidx = min(p, n_occ - 1) if n_occ > 0 else 0
                    gate_scale = gamma_ladder_fwd * (1.0 / (1.0 + qml.numpy.exp(-g_p_logits[oidx])))
                    if not qml.math.allclose(gate_scale, 0.0, atol=1e-12):
                        self._apply_spin_adapted_givens(phi=gate_scale, p=p, q=q)

            # Backbone backward (untied echo)
            beta_even_bwd = params[idx]; idx += 1
            beta_odd_bwd = params[idx]; idx += 1
            if len(back_even) > 0:
                self._apply_edges(angle=beta_even_bwd, edges=back_even)
            if len(back_odd) > 0:
                self._apply_edges(angle=beta_odd_bwd, edges=back_odd)

            # Ladder backward (untied)
            gamma_ladder_bwd = params[idx]; idx += 1
            if len(self.ladder_edges) > 0 and not qml.math.allclose(gamma_ladder_bwd, 0.0, atol=1e-12):
                for (p, q) in self.ladder_edges:
                    self._apply_spin_adapted_givens(phi=gamma_ladder_bwd, p=p, q=q)

            # ModePal rings within occ and vir subsets
            delta_occ = params[idx : idx + r]; idx += r
            delta_vir = params[idx : idx + r]; idx += r
            # occ
            if len(self.occ_ring_edges) > 0 and r > 0:
                for k in range(min(r, S.shape[1])):
                    weights = [self._softabs(S[i, k] * S[j, k]) for (i, j) in self.occ_ring_edges]
                    denom = qml.numpy.sum(qml.numpy.array(weights))
                    if qml.math.allclose(denom, 0.0, atol=1e-16):
                        continue
                    scale = delta_occ[k]
                    if qml.math.allclose(scale, 0.0, atol=1e-12):
                        continue
                    for t, (i, j) in enumerate(self.occ_ring_edges):
                        ang = scale * (weights[t] / denom)
                        self._apply_spin_adapted_givens(phi=ang, p=i, q=j)
            # vir
            if len(self.vir_ring_edges) > 0 and r > 0:
                for k in range(min(r, S.shape[1])):
                    weights = [self._softabs(S[i, k] * S[j, k]) for (i, j) in self.vir_ring_edges]
                    denom = qml.numpy.sum(qml.numpy.array(weights))
                    if qml.math.allclose(denom, 0.0, atol=1e-16):
                        continue
                    scale = delta_vir[k]
                    if qml.math.allclose(scale, 0.0, atol=1e-12):
                        continue
                    for t, (i, j) in enumerate(self.vir_ring_edges):
                        ang = scale * (weights[t] / denom)
                        self._apply_spin_adapted_givens(phi=ang, p=i, q=j)

            # Close half-rings
            if n_vir > 1 and len(self.vir_ring_edges) > 0:
                self._apply_edges(angle=0.5 * gamma_vir, edges=self.vir_ring_edges)
            if n_occ > 1 and len(self.occ_ring_edges) > 0:
                self._apply_edges(angle=0.5 * gamma_occ, edges=self.occ_ring_edges)

        return
