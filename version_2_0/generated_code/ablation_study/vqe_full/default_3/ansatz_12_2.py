from typing import cast, Dict, List, Optional, Set, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings as _warnings

# Suppress Autograd/Numpy 2.0 deprecation noise unrelated to logic
_warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class AdaptiveLSOVSU2DBHeisMinR(BaseVQEAnsatz):
    """Adaptive LS-OVSU2-DB+HeisMinR v2 ansatz.

    Layers:
      1) OV symmetric SU(2) blocks on selected occupied→virtual pairs.
      2) Delocalizer (distance-binned DoubleExcitation), shared kappa_d.
      3) Distance-binned shared symmetric SU(2) with low-rank (LS) factors per distance d
         for both pair-coupling (alpha) and imbalance (beta) angles.
      4) Sparse residual symmetric SU(2) microblocks on selected residual pairs.
      5) Per-distance Heisenberg projector with symmetric Trotterization (default τ=0.015, order=2, n=2).

    Defaults follow the high-accuracy guidance in the idea (small τ, symmetric Trotter, modest ranks).

    Args:
        device: device wrapper
        hamiltonian: MolecularHamiltonian (use only allowed getters)
        ov_pairs_per_occ: number of virtual partners per occupied orbital in Layer-1 (default 2)
        deloc_distances: distances D for delocalizer layer (default [1,2,4] within bounds)
        shared_distances: distances for shared low-rank SU(2) layer (default [1,2,4] within bounds)
        residual_count: number of residual pairs for Layer-4 (default ceil(0.03*M), min 1 if M>=4)
        rank_alpha: target rank r0 for alpha low-rank per distance (auto-capped by pair count; default 2)
        rank_beta: target rank r0 for beta low-rank per distance (auto-capped by pair count; default 2)
        gauge_eps: small epsilon to stabilize v-hat normalization (default 1e-8)
        include_heisenberg: include Heisenberg projector layer (default True)
        heis_distances: distances for Heisenberg layer (default: shared_distances ∪ distances(residual))
        heis_tau_default: default τ per distance (non-trainable unless heis_trainable=True; default 0.015)
        heis_trotter_order: Suzuki–Trotter order (1 or even; default 2)
        heis_trotter_slices: number of Trotter slices (default 2)
        heis_trainable: whether τ_d are trainable (default False for minimal extra params)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        ov_pairs_per_occ: int = 2,
        deloc_distances: Optional[List[int]] = None,
        shared_distances: Optional[List[int]] = None,
        residual_count: Optional[int] = None,
        rank_alpha: int = 2,
        rank_beta: int = 2,
        gauge_eps: float = 1e-8,
        include_heisenberg: bool = True,
        heis_distances: Optional[List[int]] = None,
        heis_tau_default: float = 0.015,
        heis_trotter_order: int = 2,
        heis_trotter_slices: int = 2,
        heis_trainable: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = max(1, self.n_qubits // 2)  # spatial orbitals under paired-JW convention

        # Helper: clamp distances to valid range
        def valid_dists(cands: List[int]) -> List[int]:
            return [d for d in cands if 1 <= d <= max(1, self.M - 1)]

        self.deloc_distances: List[int] = (
            valid_dists([1, 2, 4]) if deloc_distances is None else valid_dists(deloc_distances)
        )
        self.shared_distances: List[int] = (
            valid_dists([1, 2, 4]) if shared_distances is None else valid_dists(shared_distances)
        )

        # Electrons (active preferred; fallback to total)
        try:
            ne_active = int(self.hamiltonian.get_active_electrons())
        except Exception:
            ne_active = 0
        if ne_active <= 0:
            try:
                ne_active = int(self.hamiltonian.get_electrons())
            except Exception:
                ne_active = 0
        self.ne: int = max(0, min(self.n_qubits, ne_active))
        self.ne_pairs: int = max(0, min(self.M, self.ne // 2))

        # OV pairs (Layer-1): nearest virtuals per occupied
        self.ov_pairs_per_occ: int = max(0, int(ov_pairs_per_occ))
        occ = list(range(self.ne_pairs))
        virt = list(range(self.ne_pairs, self.M))
        self.ov_pairs: List[Tuple[int, int]] = []
        if len(occ) > 0 and len(virt) > 0 and self.ov_pairs_per_occ > 0:
            for p in occ:
                v_sorted = sorted(virt, key=lambda q: abs(q - p))
                for q in v_sorted[: self.ov_pairs_per_occ]:
                    pair = (min(p, q), max(p, q))
                    if pair not in self.ov_pairs:
                        self.ov_pairs.append(pair)

        # Distance-indexed pair sets
        def pairs_at_distance(d: int) -> List[Tuple[int, int]]:
            return [(p, p + d) for p in range(self.M - d)]

        self.deloc_pairs_by_d: Dict[int, List[Tuple[int, int]]] = {
            d: pairs_at_distance(d) for d in self.deloc_distances
        }
        self.shared_pairs_by_d: Dict[int, List[Tuple[int, int]]] = {
            d: pairs_at_distance(d) for d in self.shared_distances
        }

        # Residual pairs (Layer-4): farthest unused pairs
        already_used: Set[Tuple[int, int]] = set()
        for d in self.shared_distances:
            already_used.update(self.shared_pairs_by_d[d])
        all_pairs: List[Tuple[int, int]] = []
        for d in range(1, max(1, self.M)):
            all_pairs.extend(pairs_at_distance(d))
        candidates = [pq for pq in all_pairs if pq not in already_used]
        candidates.sort(key=lambda pq: (-(pq[1] - pq[0]), abs((pq[0] + pq[1]) / 2 - (self.M - 1) / 2)))
        if residual_count is None:
            # default ~3% of M, at least 1 if M>=4
            rc = max(1 if self.M >= 4 else 0, int((0.03 * self.M) + 0.5))
        else:
            rc = max(0, int(residual_count))
        self.residual_pairs: List[Tuple[int, int]] = candidates[:rc]

        # Heisenberg projector layer config
        self.include_heisenberg: bool = bool(include_heisenberg)
        base_heis = self.shared_distances if heis_distances is None else valid_dists(heis_distances)
        resid_d = sorted({q - p for (p, q) in self.residual_pairs})
        self.heis_distances: List[int] = sorted(set(base_heis).union(resid_d))
        self.heis_tau_default: float = float(heis_tau_default)
        self.heis_trotter_order: int = int(
            heis_trotter_order if heis_trotter_order == 1 or heis_trotter_order % 2 == 0 else 2
        )
        self.heis_trotter_slices: int = max(1, int(heis_trotter_slices))
        self.heis_trainable: bool = bool(heis_trainable)

        # Low-rank configuration
        self.rank_alpha: int = max(1, int(rank_alpha))
        self.rank_beta: int = max(1, int(rank_beta))
        self.gauge_eps: float = float(gauge_eps)

        # Build parameter indices
        self.param_index: Dict[str, object] = {}
        pos = 0

        # Layer-1 OV: per-pair (alpha,beta)
        self.param_index["ov"] = []  # list of ((p,q), ia, ib)
        for (p, q) in self.ov_pairs:
            self.param_index["ov"].append(((p, q), pos, pos + 1))
            pos += 2

        # Layer-2 delocalizer: per-distance kappa_d
        self.param_index["deloc"] = {}
        for d in self.deloc_distances:
            if len(self.deloc_pairs_by_d.get(d, [])) > 0:
                self.param_index["deloc"][d] = pos
                pos += 1

        # Layer-3 shared low-rank SU(2): per-distance factorization for alpha and beta
        # For distance d, number of pairs P_d = M - d. Define index p_idx in [0..P_d-1] for p, and q_idx=p_idx for q=p+d
        self.param_index["ls_alpha"] = {}
        self.param_index["ls_beta"] = {}
        for d in self.shared_distances:
            P_d = max(0, self.M - d)
            if P_d == 0:
                continue
            rA = min(self.rank_alpha, P_d)
            rB = min(self.rank_beta, P_d)
            # alpha: s_r (scalars), u_r[p_idx], v_r[q_idx]
            s_idx_A: List[int] = []
            u_idx_A: List[List[int]] = []
            v_idx_A: List[List[int]] = []
            for _ in range(rA):
                s_idx_A.append(pos)
                pos += 1
                u_block = list(range(pos, pos + P_d))
                pos += P_d
                v_block = list(range(pos, pos + P_d))
                pos += P_d
                u_idx_A.append(u_block)
                v_idx_A.append(v_block)
            self.param_index["ls_alpha"][d] = {
                "rank": rA,
                "s": s_idx_A,
                "u": u_idx_A,
                "v": v_idx_A,
            }
            # beta: s'_r, u'_r, v'_r
            s_idx_B: List[int] = []
            u_idx_B: List[List[int]] = []
            v_idx_B: List[List[int]] = []
            for _ in range(rB):
                s_idx_B.append(pos)
                pos += 1
                u_block = list(range(pos, pos + P_d))
                pos += P_d
                v_block = list(range(pos, pos + P_d))
                pos += P_d
                u_idx_B.append(u_block)
                v_idx_B.append(v_block)
            self.param_index["ls_beta"][d] = {
                "rank": rB,
                "s": s_idx_B,
                "u": u_idx_B,
                "v": v_idx_B,
            }

        # Layer-4 residual: per-pair (alpha,beta)
        self.param_index["residual"] = []  # list of ((p,q), ia, ib)
        for (p, q) in self.residual_pairs:
            self.param_index["residual"].append(((p, q), pos, pos + 1))
            pos += 2

        # Layer-5 Heisenberg: optional per-distance trainable tau_d
        if self.include_heisenberg and self.heis_trainable:
            self.param_index["heis"] = {}
            for d in self.heis_distances:
                self.param_index["heis"][d] = pos
                pos += 1

        # Total parameter count
        self.n_params: int = max(1, pos)

    # ---------- wire helpers ----------
    def _wa(self, p: int) -> int:
        return 2 * p

    def _wb(self, p: int) -> int:
        return 2 * p + 1

    # ---------- building blocks ----------
    def _number_diff_rotation(self, p: int, q: int, beta):
        # exp(-i beta/2 (N_p - N_q)) via RZ on each spin-orbital
        qml.RZ(phi=-beta / 2.0, wires=self._wa(p))
        qml.RZ(phi=-beta / 2.0, wires=self._wb(p))
        qml.RZ(phi=beta / 2.0, wires=self._wa(q))
        qml.RZ(phi=beta / 2.0, wires=self._wb(q))

    def _pair_su2_block(self, p: int, q: int, alpha, beta) -> None:
        wires = [self._wa(p), self._wb(p), self._wa(q), self._wb(q)]
        qml.DoubleExcitation(phi=alpha, wires=wires)
        self._number_diff_rotation(p=p, q=q, beta=beta)
        qml.DoubleExcitation(phi=alpha, wires=wires)

    def _double_excitation(self, p: int, q: int, kappa) -> None:
        wires = [self._wa(p), self._wb(p), self._wa(q), self._wb(q)]
        qml.DoubleExcitation(phi=2.0 * kappa, wires=wires)

    def _heisenberg_pair(self, p: int, q: int, tau) -> None:
        ops = []
        for w1, w2 in [(self._wa(p), self._wa(q)), (self._wb(p), self._wb(q))]:
            ops.extend(
                [
                    qml.PauliX(w1) @ qml.PauliX(w2),
                    qml.PauliY(w1) @ qml.PauliY(w2),
                    qml.PauliZ(w1) @ qml.PauliZ(w2),
                ]
            )
        coeffs = [-0.5] * len(ops)
        H = qml.Hamiltonian(coeffs=coeffs, observables=ops)
        qml.TrotterProduct(
            hamiltonian=H,
            time=tau,
            n=self.heis_trotter_slices,
            order=self.heis_trotter_order,
            check_hermitian=True,
        )

    # ---------- reference preparation ----------
    def _prepare_hf(self) -> None:
        for i in range(self.ne):
            qml.PauliX(wires=i)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Construct the Adaptive LS-OVSU2-DB+HeisMinR circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,)
        """
        self._prepare_hf()

        def gp(i: int):
            return params[i] if 0 <= i < len(params) else qml.numpy.array(0.0)

        # 1) OV symmetric SU(2)
        for (p, q), ia, ib in self.param_index.get("ov", []):
            alpha = gp(ia)
            beta = gp(ib)
            self._pair_su2_block(p=p, q=q, alpha=alpha, beta=beta)

        # 2) Delocalizer
        for d, idx in self.param_index.get("deloc", {}).items():
            kappa_d = gp(idx)
            if qml.math.allclose(kappa_d, 0.0):
                continue
            for (p, q) in self.deloc_pairs_by_d.get(d, []):
                self._double_excitation(p=p, q=q, kappa=kappa_d)

        # 3) Shared low-rank SU(2) per distance
        qnp = qml.numpy
        for d in self.shared_distances:
            P_d = max(0, self.M - d)
            if P_d == 0:
                continue
            lsA = self.param_index.get("ls_alpha", {}).get(d, None)
            lsB = self.param_index.get("ls_beta", {}).get(d, None)
            # Preassemble factor arrays for alpha and beta with gauge-normalized v
            # Indices: p_idx in [0..P_d-1] corresponds to spatial p, q = p + d, q_idx=p_idx
            # Alpha factors
            A_r = int(lsA["rank"]) if lsA is not None else 0
            sA = [gp(i) for i in (lsA["s"] if lsA else [])]
            uA = []  # shape [r, P_d]
            vA = []  # shape [r, P_d] (normalized)
            for r in range(A_r):
                u_vec = qnp.stack([gp(j) for j in lsA["u"][r]], axis=0)
                v_raw = qnp.stack([gp(j) for j in lsA["v"][r]], axis=0)
                denom = qnp.sqrt(qnp.sum(v_raw * v_raw) + self.gauge_eps)
                v_hat = v_raw / denom
                uA.append(u_vec)
                vA.append(v_hat)
            # Beta factors
            B_r = int(lsB["rank"]) if lsB is not None else 0
            sB = [gp(i) for i in (lsB["s"] if lsB else [])]
            uB = []
            vB = []
            for r in range(B_r):
                u_vec = qnp.stack([gp(j) for j in lsB["u"][r]], axis=0)
                v_raw = qnp.stack([gp(j) for j in lsB["v"][r]], axis=0)
                denom = qnp.sqrt(qnp.sum(v_raw * v_raw) + self.gauge_eps)
                v_hat = v_raw / denom
                uB.append(u_vec)
                vB.append(v_hat)
            # Apply blocks across pairs at distance d
            for p_idx, (p, q) in enumerate(self.shared_pairs_by_d.get(d, [])):
                # alpha_{pq} = sum_r s_r * u_r[p_idx] * v_r[q_idx] (q_idx==p_idx)
                alpha_val = qnp.array(0.0)
                for r in range(A_r):
                    alpha_val = alpha_val + sA[r] * uA[r][p_idx] * vA[r][p_idx]
                beta_val = qnp.array(0.0)
                for r in range(B_r):
                    beta_val = beta_val + sB[r] * uB[r][p_idx] * vB[r][p_idx]
                self._pair_su2_block(p=p, q=q, alpha=alpha_val, beta=beta_val)

        # 4) Residual symmetric SU(2)
        for (p, q), ia, ib in self.param_index.get("residual", []):
            a_hat = gp(ia)
            b_hat = gp(ib)
            self._pair_su2_block(p=p, q=q, alpha=a_hat, beta=b_hat)

        # 5) Heisenberg projector layer (per selected distances on union of shared/residual pairs)
        if self.include_heisenberg and self.M >= 2:
            # Pairs per distance (union of shared and residual at that d)
            heis_pairs_by_d: Dict[int, List[Tuple[int, int]]] = {d: [] for d in self.heis_distances}
            for d in self.heis_distances:
                heis_pairs_by_d[d].extend(self.shared_pairs_by_d.get(d, []))
            for (p, q) in self.residual_pairs:
                d = q - p
                if d in heis_pairs_by_d and (p, q) not in heis_pairs_by_d[d]:
                    heis_pairs_by_d[d].append((p, q))
            for d in self.heis_distances:
                tau_d = (
                    gp(self.param_index.get("heis", {}).get(d, -1)) if self.heis_trainable else float(self.heis_tau_default)
                )
                if qml.math.allclose(tau_d, 0.0):
                    continue
                for (p, q) in heis_pairs_by_d.get(d, []):
                    self._heisenberg_pair(p=p, q=q, tau=tau_d)
