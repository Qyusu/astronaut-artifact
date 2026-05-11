from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as _np
from pennylane import numpy as qnp


class S2BE2JPGExact2DirXCCurvV3(BaseVQEAnsatz):
    """S2-BE-2J-PG-Exact2Dir-XC+Curv-v3 ansatz.

    Log-adaptive transport edges, sparse low-rank Jastrow (with near-identity trainable rotation),
    reproducible static compiler-friendly structure. No measurements; number of qubits agnostic.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 3,
        # Sparse low-rank Jastrow basis
        rank_R: int = 3,
        max_support: int = 6,
        # Transport
        long_gamma: float = 1.0,
        long_max: int | None = None,
        # Cross-correlation TopK density (~alpha * N)
        xcorr_alpha: float = 0.15,
        # Twist and kicker
        twist_depth: int = 1,
        kicker_scale: float = 0.04,
        # Reproducibility
        seed: int | None = 11,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_elec: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.n_layers: int = int(max(1, n_layers))
        self.rank_R: int = int(max(1, rank_R))
        self.max_support: int = int(max(1, min(max_support, self.n_qubits)))
        self.long_gamma: float = float(long_gamma)
        self.twist_depth: int = int(max(0, twist_depth))
        self.kicker_scale: float = float(kicker_scale)
        self._rng = _np.random.default_rng(seed)

        # Transport long-edge cap
        all_pairs = self._all_pairs()
        nn_pairs = self._nearest_neighbor_pairs()
        nn_set = {tuple(sorted(p)) for p in nn_pairs}
        long_candidates = [p for p in all_pairs if tuple(sorted(p)) not in nn_set]
        # Sort long edges by ring distance (farthest first)
        long_candidates = sorted(long_candidates, key=lambda pq: -self._ring_distance(pq[0], pq[1]))
        if long_max is None:
            self.long_max: int = max(0, min(len(long_candidates), max(2, self.n_qubits // 2)))
        else:
            self.long_max = int(max(0, min(long_max, len(long_candidates))))
        self.long_edges: List[Tuple[int, int]] = long_candidates
        self.nn_edges: List[Tuple[int, int]] = nn_pairs

        # Sparse low-rank basis vectors v_b and their fixed supports (reproducible)
        self.basis_vecs, self.supports = self._build_sparse_basis(R=self.rank_R, p_max=self.max_support)
        # For cross-correlation TopK pairs, build from first two basis vectors if available
        u_a = self.basis_vecs[0] if self.rank_R >= 1 else _np.eye(1, self.n_qubits, 0).ravel()
        u_b = self.basis_vecs[1] if self.rank_R >= 2 else self.basis_vecs[0]
        k_xc = int(max(0, min(len(all_pairs), round(xcorr_alpha * self.n_qubits))))
        self.xcorr_pairs = self._cross_topk_pairs(u_a, u_b, k_xc)

        # Global trainable near-identity rotation R_train = I + A (A skew-symmetric); params are independent entries of A (upper triangle)
        self.n_A = self.rank_R * (self.rank_R - 1) // 2

        # Per-layer parameter counts
        # mixA(rx, rz)=2, kicker=1, transport nn=1, long=1, theta(R)=R, c(R)=R, chi=1, zeta=1, tilde_theta(R)=R, mixB(rx,rz)=2, tail=1
        self._params_per_layer = 10 + 3 * self.rank_R

        # Total trainables
        self.n_params = self.n_A + self.n_layers * self._params_per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit (no measurements).

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        # Prepare HF reference by occupying lowest spin-orbitals
        self._prepare_hf_state(nelec=self.n_elec)

        if self.n_qubits <= 0:
            return

        # Build global near-identity rotation matrix R_train = I + A, with A skew-symmetric from first n_A params
        off = 0
        A = qnp.zeros((self.rank_R, self.rank_R))
        # Fill upper triangle with parameters (small values expected); lower triangle is negative
        idx = 0
        E = qnp.eye(self.rank_R)
        for i in range(self.rank_R):
            for j in range(i + 1, self.rank_R):
                if idx < self.n_A:
                    val = params[off + idx]
                    e_i = E[i]
                    e_j = E[j]
                    A = A + val * (qnp.outer(e_i, e_j) - qnp.outer(e_j, e_i))
                    idx += 1
        off += self.n_A
        R_train = qml.math.cast_like(qnp.eye(self.rank_R) + A, A)

        # Layer loop
        for l in range(self.n_layers):
            base = off + l * self._params_per_layer
            # Unpack per-layer params
            mixA_rx = params[base + 0]
            mixA_rz = params[base + 1]
            eps_raw = params[base + 2]
            pt_nn_amp = params[base + 3]
            pt_long_amp = params[base + 4]
            # theta_r (R)
            theta_slice = [params[base + 5 + r] for r in range(self.rank_R)]
            # c_b (R)
            c_slice = [params[base + 5 + self.rank_R + r] for r in range(self.rank_R)]
            chi = params[base + 5 + 2 * self.rank_R]
            zeta = params[base + 6 + 2 * self.rank_R]
            # tilde_theta_r (R)
            ttheta_slice = [params[base + 7 + 2 * self.rank_R + r] for r in range(self.rank_R)]
            mixB_rx = params[base + 7 + 3 * self.rank_R]
            mixB_rz = params[base + 8 + 3 * self.rank_R]
            tail_amp = params[base + 9 + 3 * self.rank_R]

            # U_mixA (global light mixer)
            self._apply_mix_global(rx=mixA_rx, rz=mixA_rz)

            # Soft-gated kicker (ring entangler)
            eps_eff = self.kicker_scale * eps_raw
            self._apply_kicker_ring(eps=eps_eff)

            # Transport U_PT with nn and log-adaptive long edges
            k_long = self._k_long(layer_index=l + 1)
            self._apply_transport(amp_nn=pt_nn_amp, amp_long=pt_long_amp, k_long=k_long)

            # Sparse low-rank Jastrow block 1
            c_vec = qnp.stack(c_slice)
            for r in range(self.rank_R):
                # u_r = sum_b (R_train[r,b] * c_b) v_b
                coeffs = R_train[r, :] * c_vec
                u_r = qnp.zeros(self.n_qubits)
                for b in range(self.rank_R):
                    u_r = u_r + coeffs[b] * qnp.array(self.basis_vecs[b])
                # Apply diagonal quadratic along fixed sparse support for mode r
                support = self.supports[min(r, len(self.supports) - 1)]
                self._apply_jastrow_from_weights(weights=u_r, theta=theta_slice[r], support=support)

            # Reverse transport (scaled)
            self._apply_transport(amp_nn=-0.7 * pt_nn_amp, amp_long=-0.7 * pt_long_amp, k_long=k_long)

            # Cross-correlation TopK
            self._apply_xcorr_topk(chi=chi, pairs=self.xcorr_pairs)

            # U_mixB
            self._apply_mix_global(rx=mixB_rx, rz=mixB_rz)

            # Local curvature U_loc(zeta): product_p e^{i zeta N_p} ~ RZ(+zeta)
            for w in range(self.n_qubits):
                qml.RZ(phi=zeta, wires=w)

            # Twist sandwich + second Jastrow block
            self._apply_twist(depth=self.twist_depth)
            for r in range(self.rank_R):
                coeffs = R_train[r, :] * c_vec
                u_r = qnp.zeros(self.n_qubits)
                for b in range(self.rank_R):
                    u_r = u_r + coeffs[b] * qnp.array(self.basis_vecs[b])
                support = self.supports[min(r, len(self.supports) - 1)]
                self._apply_jastrow_from_weights(weights=u_r, theta=ttheta_slice[r], support=support)
            self._apply_twist_dagger(depth=self.twist_depth)

            # Tail transport (nn only)
            self._apply_transport(amp_nn=tail_amp, amp_long=0.0, k_long=0)

    # -------------------------
    # Helper methods (no measurements)
    # -------------------------

    def _prepare_hf_state(self, nelec: int) -> None:
        occ = int(max(0, min(self.n_qubits, nelec)))
        for w in range(occ):
            qml.PauliX(wires=w)

    def _apply_mix_global(self, rx: float, rz: float) -> None:
        for w in range(self.n_qubits):
            qml.RX(phi=rx, wires=w)
            qml.RZ(phi=rz, wires=w)

    def _apply_kicker_ring(self, eps: float) -> None:
        if self.n_qubits < 2:
            return
        for i in range(self.n_qubits - 1):
            qml.IsingXX(phi=eps, wires=[i, i + 1])
        qml.IsingXX(phi=eps, wires=[self.n_qubits - 1, 0])

    def _is_nonzero_param(self, x) -> bool:
        try:
            iface = qml.math.get_interface(x)
        except Exception:
            iface = None
        if iface is not None and iface != "numpy":
            # Differentiable/abstract parameter: avoid Python casting; assume nonzero to prevent tracing issues
            return True
        try:
            return float(_np.abs(x)) > 0.0
        except Exception:
            return True

    def _apply_transport(self, amp_nn: float, amp_long: float, k_long: int) -> None:
        # Nearest-neighbor number-conserving transport
        if self.n_qubits >= 2 and self._is_nonzero_param(amp_nn):
            for (i, j) in self.nn_edges:
                qml.SingleExcitation(phi=amp_nn, wires=[i, j])
        # Log-adaptive long edges
        if k_long > 0 and self._is_nonzero_param(amp_long) and len(self.long_edges) > 0:
            for (i, j) in self.long_edges[: min(k_long, len(self.long_edges))]:
                qml.SingleExcitation(phi=amp_long, wires=[i, j])

    def _apply_twist(self, depth: int) -> None:
        if depth <= 0:
            return
        for _ in range(depth):
            for w in range(self.n_qubits):
                if (w % 2) == 0:
                    qml.Hadamard(wires=w)
                else:
                    qml.RX(phi=_np.pi / 2.0, wires=w)
            if self.n_qubits >= 2:
                for i in range(self.n_qubits - 1):
                    qml.CZ(wires=[i, i + 1])

    def _apply_twist_dagger(self, depth: int) -> None:
        if depth <= 0:
            return
        if self.n_qubits >= 2:
            for i in reversed(range(self.n_qubits - 1)):
                qml.CZ(wires=[i, i + 1])
        for _ in range(depth):
            for w in reversed(range(self.n_qubits)):
                if (w % 2) == 0:
                    qml.Hadamard(wires=w)
                else:
                    qml.RX(phi=-_np.pi / 2.0, wires=w)

    def _apply_jastrow_from_weights(self, weights: qnp.ndarray, theta: float, support: List[int]) -> None:
        # Implement e^{-i theta (sum_{p in S} w_p N_p)^2} on a fixed support S using N and N N terms.
        if len(support) == 0:
            return
        # Single-qubit N terms: a_p = theta * w_p^2, implemented via RZ(-a_p)
        for p in support:
            wp = weights[p]
            a_p = theta * (wp * wp)
            if self._is_nonzero_param(a_p):
                qml.RZ(phi=-a_p, wires=p)
        # Two-qubit NpNq terms: b_pq = 2 * theta * w_p * w_q
        n = len(support)
        for i in range(n - 1):
            p = support[i]
            wp = weights[p]
            for j in range(i + 1, n):
                q = support[j]
                wq = weights[q]
                b_pq = 2.0 * theta * wp * wq
                if self._is_nonzero_param(b_pq):
                    # e^{-i b NpNq} = RZ_p(-b/2) RZ_q(-b/2) ZZ(p,q, b/2) up to global phase
                    qml.RZ(phi=-(b_pq / 2.0), wires=p)
                    qml.RZ(phi=-(b_pq / 2.0), wires=q)
                    qml.IsingZZ(phi=b_pq / 2.0, wires=[p, q])

    def _apply_xcorr_topk(self, chi: float, pairs: List[Tuple[int, int, float]]) -> None:
        if len(pairs) == 0:
            return
        for (p, q, w) in pairs:
            c = chi * float(w)
            if not self._is_nonzero_param(c):
                continue
            # e^{-i c NpNq}
            qml.RZ(phi=-(c / 2.0), wires=p)
            qml.RZ(phi=-(c / 2.0), wires=q)
            qml.IsingZZ(phi=c / 2.0, wires=[p, q])

    # -------------------------
    # Precompute structure
    # -------------------------

    def _k_long(self, layer_index: int) -> int:
        # K_long(l) = min(long_max, 1 + round(gamma * log(1 + l)))
        val = 1 + int(round(self.long_gamma * _np.log(1.0 + float(layer_index))))
        return int(max(0, min(self.long_max, val)))

    def _all_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                pairs.append((i, j))
        return pairs

    def _nearest_neighbor_pairs(self) -> List[Tuple[int, int]]:
        if self.n_qubits < 2:
            return []
        pairs: List[Tuple[int, int]] = [(i, i + 1) for i in range(self.n_qubits - 1)]
        pairs.append((self.n_qubits - 1, 0))
        return pairs

    def _ring_distance(self, i: int, j: int) -> int:
        n = self.n_qubits
        d = abs(i - j)
        return min(d, n - d)

    def _build_sparse_basis(self, R: int, p_max: int) -> Tuple[List[_np.ndarray], List[List[int]]]:
        # Build R reproducible localized/spectral vectors with support <= p_max and unit norm
        n = self.n_qubits
        if n == 0:
            return [], []
        vecs: List[_np.ndarray] = []
        supports: List[List[int]] = []
        # Anchor centers evenly spaced
        centers = _np.linspace(0, n - 1, num=R, dtype=float)
        for r in range(R):
            c = centers[r]
            # Hann-like window around the center with width ~ p_max
            idx = _np.arange(n)
            dist = _np.minimum(_np.abs(idx - c), n - _np.abs(idx - c))
            # Window
            win = _np.cos(_np.pi * _np.clip(dist / max(p_max, 1), 0, 1))
            # Alternate phase to produce distinct directions
            phase = ((-1.0) ** (_np.mod(idx + r, 2)))
            v = win * phase
            # Truncate to top p_max by absolute value
            order = _np.argsort(-_np.abs(v))
            supp = order[: min(p_max, n)].tolist()
            mask = _np.zeros(n)
            mask[supp] = 1.0
            v = v * mask
            nrm = _np.linalg.norm(v)
            if nrm < 1e-12:
                v = _np.eye(1, n, r % n).ravel()
                supp = [int(r % n)]
                nrm = 1.0
            vecs.append((v / nrm).astype(float))
            supports.append([int(s) for s in supp])
        return vecs, supports

    def _cross_topk_pairs(self, u1: _np.ndarray, u2: _np.ndarray, k: int) -> List[Tuple[int, int, float]]:
        n = len(u1)
        if n < 2 or k <= 0:
            return []
        items: List[Tuple[int, int, float]] = []
        for p in range(n - 1):
            for q in range(p + 1, n):
                w = abs(float(u1[p]) * float(u2[q]) + float(u2[p]) * float(u1[q]))
                items.append((p, q, w))
        items.sort(key=lambda x: x[2], reverse=True)
        return items[: min(k, len(items))]
