from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math
import warnings

# Suppress NumPy 2.0 deprecation warnings originating from upstream libraries
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar",
    category=DeprecationWarning,
)


class SagaRA3GivensSoftGateModePalUT(BaseVQEAnsatz):
    """SAGA-RA3-Givens-SoftGate-ModePal-UT ansatz.

    Production, rank-adaptive (r_max=3) spin-adapted Givens network with soft gating and
    untied forward/back mixers. The ansatz adapts automatically to the number of qubits.

    Args:
        device (BaseDevice): QXMT device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        n_layers (int, optional): number of SAGA layers. Defaults to 3.
        r_max (int, optional): maximum rank (modes). Defaults to 3.
        n_givens_sweeps (int, optional): nearest-neighbor Givens sweeps to build S columns. Defaults to 2.
        k_candidates (int, optional): number of virtual candidates per occupied for mixing. Defaults to 2.
        tau (float, optional): softmax temperature for candidate mixing. Defaults to 0.06.
        eps_reg (float, optional): regularizer for softabs/normalizations. Defaults to 1e-6.

    Notes:
        - Initial state is Hartree–Fock (spin-interleaved JW): fill lowest spin orbitals.
        - Spin interleaved mapping: wires [p↑, p↓, (p+1)↑, (p+1)↓, ...] (alpha=even, beta=odd indices).
        - No measurements are applied here; only state preparation and parametrized unitaries.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 3,
        r_max: int = 3,
        n_givens_sweeps: int = 2,
        k_candidates: int = 2,
        tau: float = 0.06,
        eps_reg: float = 1e-6,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (use allowed getters only)
        # Prefer active spaces when available; fall back otherwise.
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
        # Spin-interleaved JW expects even #qubits (alpha/beta for each spatial orbital)
        self.n_spatial = max(1, n_spin // 2)
        self.n_alpha_occ = max(0, min(self.n_spatial, n_elec // 2))
        self.n_occ_spatial = self.n_alpha_occ
        self.n_vir_spatial = max(0, self.n_spatial - self.n_occ_spatial)

        # Hyperparameters
        self.n_layers = max(1, int(n_layers))
        self.r_max = max(1, int(r_max))
        self.n_givens_sweeps = max(1, int(n_givens_sweeps))
        self.k_candidates = max(1, int(k_candidates))
        self.tau = float(tau)
        self.eps_reg = float(eps_reg)

        # Precomputed index lists
        self.occ_spatial: List[int] = list(range(self.n_occ_spatial))
        self.vir_spatial: List[int] = list(range(self.n_occ_spatial, self.n_spatial))

        # Edge sets reused across layers
        self.full_ring_edges: List[Tuple[int, int]] = self._make_ring_edges(list(range(self.n_spatial)))
        self.M_even, self.M_odd = self._make_even_odd_edges(self.n_spatial)
        self.occ_ring_edges: List[Tuple[int, int]] = (
            self._make_ring_edges(self.occ_spatial) if len(self.occ_spatial) > 1 else []
        )
        self.vir_ring_edges: List[Tuple[int, int]] = (
            self._make_ring_edges(self.vir_spatial) if len(self.vir_spatial) > 1 else []
        )

        # Parameter counting per layer
        n_sp = self.n_spatial
        n_occ = self.n_occ_spatial
        n_giv = (n_sp - 1) * self.n_givens_sweeps if n_sp > 1 else 0
        # Blocks: phi[n_sp] + gammas(2) + theta_occ[n_occ] + gamma_pi(1) + modes(2*r)
        #       + givens(n_giv) + mixers(4) + mix_amp(1 + n_occ) + deltas(2*r)
        per_layer = (
            n_sp + 2 + n_occ + 1 + 2 * self.r_max + n_giv + 4 + (1 + n_occ) + 2 * self.r_max
        )
        self.n_params = self.n_layers * per_layer if per_layer > 0 else 1

    # ---------------------- Helpers ----------------------
    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + qml.numpy.exp(-x))

    def _softabs(self, x):
        return qml.numpy.sqrt(x * x + self.eps_reg)

    @staticmethod
    def _make_ring_edges(nodes: List[int]) -> List[Tuple[int, int]]:
        if len(nodes) < 2:
            return []
        edges = []
        for i in range(len(nodes)):
            u = nodes[i]
            v = nodes[(i + 1) % len(nodes)]
            edges.append((u, v))
        return edges

    @staticmethod
    def _make_even_odd_edges(n_spatial: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        even = []
        odd = []
        for i in range(0, n_spatial - 1, 2):
            even.append((i, i + 1))
        for i in range(1, n_spatial - 1, 2):
            odd.append((i, i + 1))
        return even, odd

    @staticmethod
    def _alpha_wire(p_spatial: int) -> int:
        return 2 * p_spatial

    @staticmethod
    def _beta_wire(p_spatial: int) -> int:
        return 2 * p_spatial + 1

    # Safe converters to avoid breaking differentiability
    @staticmethod
    def _to_scalar(x):
        try:
            return float(x)
        except Exception:
            return x

    @staticmethod
    def _is_small(x, tol: float = 1e-12) -> bool:
        try:
            return abs(float(x)) < tol
        except Exception:
            return False

    def _apply_spin_adapted_givens(self, phi: float, p: int, q: int) -> None:
        if p == q or self._is_small(phi):
            return
        # alpha spin chain
        wa = self._alpha_wire(p)
        wb = self._alpha_wire(q)
        lo, hi = (wa, wb) if wa <= wb else (wb, wa)
        qml.FermionicSingleExcitation(weight=self._to_scalar(phi), wires=list(range(lo, hi + 1)))
        # beta spin chain
        wa = self._beta_wire(p)
        wb = self._beta_wire(q)
        lo, hi = (wa, wb) if wa <= wb else (wb, wa)
        qml.FermionicSingleExcitation(weight=self._to_scalar(phi), wires=list(range(lo, hi + 1)))

    def _apply_ring(self, angle: float, edges: List[Tuple[int, int]]) -> None:
        if self._is_small(angle):
            return
        for (u, v) in edges:
            self._apply_spin_adapted_givens(phi=angle, p=int(u), q=int(v))

    def _build_orthogonal_from_nn_givens(self, n: int, angles: qml.numpy.ndarray) -> qml.numpy.ndarray:
        # Build O in SO(n) via nearest-neighbor Givens sweeps (pre-multiplying row rotations)
        O = qml.numpy.eye(n)
        idx = 0
        if n <= 1:
            return O
        for _ in range(self.n_givens_sweeps):
            for i in range(n - 1):
                a = angles[idx]
                idx += 1
                c = qml.numpy.cos(a)
                s = qml.numpy.sin(a)
                row_i = O[i, :]
                row_j = O[i + 1, :]
                new_i = c * row_i + s * row_j
                new_j = -s * row_i + c * row_j
                # Rebuild O without in-place assignment to remain compatible with autograd/ArrayBox
                rows = []
                for row_idx in range(n):
                    if row_idx == i:
                        rows.append(new_i)
                    elif row_idx == i + 1:
                        rows.append(new_j)
                    else:
                        rows.append(O[row_idx, :])
                O = qml.numpy.stack(rows, axis=0)
        return O

    def _prepare_hf(self) -> None:
        # Hartree–Fock basis state: fill lowest n_elec spin orbitals (spin-interleaved JW)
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

    # ---------------------- Circuit ----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define SAGA-RA3-Givens-SoftGate-ModePal-UT circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
        """
        # Prepare HF reference state
        self._prepare_hf()

        n_sp = self.n_spatial
        n_occ = self.n_occ_spatial
        n_vir = self.n_vir_spatial
        r = self.r_max
        edges_G = self.full_ring_edges  # production backbone graph G: ring
        M_even, M_odd = self.M_even, self.M_odd

        # Parameter reader
        idx = 0
        for _layer in range(self.n_layers):
            # 1) Onsite Z phases per spatial orbital (applied to both spins)
            phi = params[idx : idx + n_sp]
            idx += n_sp
            for p in range(n_sp):
                pa = self._alpha_wire(p)
                pb = self._beta_wire(p)
                ang = self._to_scalar(phi[p])
                qml.RZ(phi=ang, wires=pa)
                qml.RZ(phi=ang, wires=pb)

            # 2) Half-ring within occ and vir
            gamma_occ = params[idx]
            idx += 1
            gamma_vir = params[idx]
            idx += 1
            if n_occ > 1 and len(self.occ_ring_edges) > 0:
                self._apply_ring(angle=0.5 * gamma_occ, edges=self.occ_ring_edges)
            if n_vir > 1 and len(self.vir_ring_edges) > 0:
                self._apply_ring(angle=0.5 * gamma_vir, edges=self.vir_ring_edges)

            # 3) Matched occ->virt singles (spin-adapted)
            theta_occ = params[idx : idx + n_occ]
            idx += n_occ
            if n_vir > 0:
                for j, p in enumerate(self.occ_spatial):
                    q_base = self.n_occ_spatial + (j % max(1, n_vir))
                    self._apply_spin_adapted_givens(phi=theta_occ[j], p=p, q=q_base)

            # 4) pi-ring over all spatial with shared scale
            gamma_pi = params[idx]
            idx += 1
            if len(self.full_ring_edges) > 0:
                self._apply_ring(angle=gamma_pi, edges=self.full_ring_edges)

            # 5) Rank-adaptive mode block: α_k (sigmoid logits) and γ_k
            u_k = params[idx : idx + r]
            idx += r
            gamma_k = params[idx : idx + r]
            idx += r

            # 6) Givens angles to build orthonormal S in R^{n_sp x r}
            n_giv = (n_sp - 1) * self.n_givens_sweeps if n_sp > 1 else 0
            giv_angles = params[idx : idx + n_giv]
            idx += n_giv
            if n_sp >= 1:
                O = self._build_orthogonal_from_nn_givens(n_sp, giv_angles) if n_giv > 0 else qml.numpy.eye(n_sp)
                S = O[:, :r] if r <= n_sp else qml.numpy.hstack([O, qml.numpy.zeros((n_sp, r - n_sp))])
            else:
                S = qml.numpy.zeros((0, r))

            # 7) Mixers (forward half)
            beta_even_fwd = params[idx]; idx += 1
            beta_odd_fwd = params[idx]; idx += 1
            if len(M_even) > 0:
                self._apply_ring(angle=beta_even_fwd, edges=M_even)
            if len(M_odd) > 0:
                self._apply_ring(angle=beta_odd_fwd, edges=M_odd)

            # 8) Global G graph with mode-weighted angles
            if len(edges_G) > 0 and r > 0:
                # Precompute mode scales a_k = sigma(u_k) * gamma_k
                a = self._sigmoid(u_k) * gamma_k
                for (p, q) in edges_G:
                    acc = qml.numpy.array(0.0)
                    for k in range(min(r, S.shape[1])):
                        acc = acc + a[k] * S[p, k] * S[q, k]
                    if not self._is_small(acc):
                        self._apply_spin_adapted_givens(phi=acc, p=p, q=q)

            # 9) Candidate mixing from occ into selected virtuals (softmax weights)
            gamma_mix = params[idx]; idx += 1
            g_p_logits = params[idx : idx + n_occ]
            idx += n_occ
            if n_vir > 0 and n_occ > 0 and (not self._is_small(gamma_mix)):
                for j, p in enumerate(self.occ_spatial):
                    # virtual candidates near target index (n_occ + j)
                    target = self.n_occ_spatial + j
                    cand = list(self.vir_spatial)
                    # choose k_candidates closest by index distance
                    cand.sort(key=lambda q: abs(q - target))
                    cand = cand[: min(self.k_candidates, len(cand))]
                    if len(cand) == 0:
                        continue
                    dists = qml.numpy.array([abs(q - target) for q in cand], dtype=float)
                    # scores ~ -dist/tau
                    scores = -dists / max(self.tau, 1e-6)
                    # numerically stable softmax
                    m = qml.numpy.max(scores)
                    exps = qml.numpy.exp(scores - m)
                    w = exps / qml.numpy.maximum(qml.numpy.sum(exps), 1e-12)
                    gate_scale = gamma_mix * self._sigmoid(g_p_logits[j])
                    if self._is_small(gate_scale):
                        continue
                    for t, q in enumerate(cand):
                        ang = gate_scale * w[t]
                        self._apply_spin_adapted_givens(phi=ang, p=p, q=int(q))

            # 10) Mixers (backward half, untied)
            beta_even_bwd = params[idx]; idx += 1
            beta_odd_bwd = params[idx]; idx += 1
            if len(M_even) > 0:
                self._apply_ring(angle=beta_even_bwd, edges=M_even)
            if len(M_odd) > 0:
                self._apply_ring(angle=beta_odd_bwd, edges=M_odd)

            # 11) Mode-pal rings within occ and vir subsets
            delta_occ = params[idx : idx + r]
            idx += r
            delta_vir = params[idx : idx + r]
            idx += r
            # occ ring per mode
            if len(self.occ_ring_edges) > 0 and r > 0:
                for k in range(min(r, S.shape[1])):
                    # weights ~ softabs(s_i s_j) normalized on edges
                    weights = []
                    for (i, j) in self.occ_ring_edges:
                        weights.append(self._softabs(S[i, k] * S[j, k]))
                    denom = qml.numpy.sum(qml.numpy.array(weights))
                    if self._is_small(denom, 1e-16):
                        continue
                    scale = delta_occ[k]
                    if self._is_small(scale):
                        continue
                    for t, (i, j) in enumerate(self.occ_ring_edges):
                        ang = scale * (weights[t] / denom)
                        self._apply_spin_adapted_givens(phi=ang, p=i, q=j)
            # vir ring per mode
            if len(self.vir_ring_edges) > 0 and r > 0:
                for k in range(min(r, S.shape[1])):
                    weights = []
                    for (i, j) in self.vir_ring_edges:
                        weights.append(self._softabs(S[i, k] * S[j, k]))
                    denom = qml.numpy.sum(qml.numpy.array(weights))
                    if self._is_small(denom, 1e-16):
                        continue
                    scale = delta_vir[k]
                    if self._is_small(scale):
                        continue
                    for t, (i, j) in enumerate(self.vir_ring_edges):
                        ang = scale * (weights[t] / denom)
                        self._apply_spin_adapted_givens(phi=ang, p=i, q=j)

            # 12) Close half-rings
            if n_vir > 1 and len(self.vir_ring_edges) > 0:
                self._apply_ring(angle=0.5 * gamma_vir, edges=self.vir_ring_edges)
            if n_occ > 1 and len(self.occ_ring_edges) > 0:
                self._apply_ring(angle=0.5 * gamma_occ, edges=self.occ_ring_edges)

        # End layers
        return
