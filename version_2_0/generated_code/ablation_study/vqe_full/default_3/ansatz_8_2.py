from typing import cast, Dict, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class DUOSymSU22LDBLRHSLSZZZSchedTrainAdaptAnsatz(BaseVQEAnsatz):
    """DUO‑SymSU2‑2L‑DB‑LR+HS‑LS+ZZZ‑Sched+TrainAdapt

    Spin-summed, number-preserving two-layer SU(2) ansatz with:
      - Circulant dyadic Sx prelayer (shared kappa per dyadic distance)
      - Layer-1: untied SU(2) Euler blocks on OV edges
      - Layer-2: distance-binned base with per-distance scalars plus low-rank residuals
                 and K untied edge residuals
      - Optional ZZZ correlator blocks on selected triples

    Defaults emphasize accuracy while remaining device-agnostic and scalable.

    Args:
        device: target device
        hamiltonian: MolecularHamiltonian (use only provided getters)
        wire_order_scheme: 'interleaved' (0:a0,1:b0,2:a1,3:b1,...), 'bitrev', or 'spin_separated'
        l1_max_distance: max |p-q| for Layer-1 OV edges
        l2_distances: list of distances for Layer-2; if None, set to [1..min(ceil(log2 M),3)]
        dyadic_layers_cap: cap for number of dyadic distances (|D| <= min(ceil(log2 M), cap))
        rank_x: low-rank modes for alpha (Sx) channel; if None, set to min(2, M)
        rank_z: low-rank modes for beta (Sz) channel; if None, set to min(2, M)
        residual_K: number of untied residual pairs in Layer-2; if None, set to min(ceil(M/2), 6)
        enable_zzz: include ZZZ triple correlators
        max_triples: max number of ZZZ triples (selected evenly along chain) if enable_zzz
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        wire_order_scheme: str = "interleaved",
        l1_max_distance: int = 3,
        l2_distances: Optional[List[int]] = None,
        dyadic_layers_cap: int = 6,
        rank_x: Optional[int] = None,
        rank_z: Optional[int] = None,
        residual_K: Optional[int] = None,
        enable_zzz: bool = True,
        max_triples: int = 4,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spin_orbs: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orbs // 2)

        # Wire ordering
        self.wire_order_scheme: str = wire_order_scheme if wire_order_scheme in {"interleaved", "bitrev", "spin_separated"} else "interleaved"
        self.wire_order: List[int] = self._build_wire_order(self.wire_order_scheme)

        # Derived spin-wire maps
        self.alpha_wire: List[int] = [0] * self.n_spatial
        self.beta_wire: List[int] = [0] * self.n_spatial
        for p in range(self.n_spatial):
            self.alpha_wire[p] = self.wire_order[2 * p]
            if 2 * p + 1 < self.n_spin_orbs:
                self.beta_wire[p] = self.wire_order[2 * p + 1]
            else:
                self.beta_wire[p] = self.wire_order[2 * p]  # safe fallback if odd

        # Electrons for OV partition
        ne = 0
        try:
            ne = int(self.hamiltonian.get_active_electrons())
        except Exception:
            try:
                ne = int(self.hamiltonian.get_electrons())
            except Exception:
                ne = 0
        ne = max(0, min(ne, self.n_spin_orbs))
        self.nocc_spatial: int = max(0, min(self.n_spatial, ne // 2))

        # Prelayer (dyadic) distances D
        max_dyadic = int(math.ceil(math.log2(self.n_spatial))) if self.n_spatial > 1 else 0
        max_dyadic = min(max_dyadic, max(1, int(dyadic_layers_cap)))
        self.prelayer_distances: List[int] = [1 << k for k in range(max_dyadic) if (1 << k) < self.n_spatial]

        # Layer-1 settings and OV edges
        self.l1_max_distance: int = max(1, int(l1_max_distance))
        self.E1_ov: List[Tuple[int, int]] = self._build_L1_ov_edges()

        # Layer-2 distances and edge set per distance
        if l2_distances is None:
            auto_cap = min(int(math.ceil(math.log2(self.n_spatial))) if self.n_spatial > 1 else 1, 3)
            self.L2_distances: List[int] = [d for d in range(1, min(self.n_spatial, auto_cap + 1))]
        else:
            self.L2_distances = sorted(list({d for d in l2_distances if 1 <= d < self.n_spatial}))
            if not self.L2_distances and self.n_spatial > 1:
                self.L2_distances = [1]
        self.E2_by_d: Dict[int, List[Tuple[int, int]]] = {d: [(p, p + d) for p in range(self.n_spatial - d)] for d in self.L2_distances}

        # Low-rank settings
        self.rank_x: int = min(self.n_spatial, rank_x if isinstance(rank_x, int) and rank_x > 0 else min(2, self.n_spatial))
        self.rank_z: int = min(self.n_spatial, rank_z if isinstance(rank_z, int) and rank_z > 0 else min(2, self.n_spatial))

        # Residual edges for Layer-2
        if residual_K is None:
            K_def = min(max(1, (self.n_spatial + 1) // 2), 6)
        else:
            K_def = max(0, int(residual_K))
        self.residual_edges: List[Tuple[int, int]] = self._select_residual_edges(K_def)
        self.K_residual: int = len(self.residual_edges)
        self.residual_index: Dict[Tuple[int, int], int] = {e: k for k, e in enumerate(self.residual_edges)}

        # ZZZ correlator selection
        self.enable_zzz: bool = bool(enable_zzz)
        self.max_triples: int = max(0, int(max_triples))
        self.zzz_triples: List[Tuple[int, int, int]] = self._select_triples(self.max_triples) if self.enable_zzz else []

        # Parameter indexing registry
        self.param_index: Dict[str, object] = {}
        idx = 0

        # Prelayer kappa_d
        self.param_index["kappa"] = {d: idx + i for i, d in enumerate(self.prelayer_distances)}
        idx += len(self.prelayer_distances)

        # Layer-1: per-edge alpha and beta
        l1_a: Dict[Tuple[int, int], int] = {}
        l1_b: Dict[Tuple[int, int], int] = {}
        for e in self.E1_ov:
            l1_a[e] = idx
            idx += 1
            l1_b[e] = idx
            idx += 1
        self.param_index["L1_alpha"] = l1_a
        self.param_index["L1_beta"] = l1_b

        # Layer-2 base per-distance: A_d, B_d, s_x(d), s_z(d)
        L2_A: Dict[int, int] = {}
        L2_B: Dict[int, int] = {}
        L2_sx: Dict[int, int] = {}
        L2_sz: Dict[int, int] = {}
        for d in self.L2_distances:
            L2_A[d] = idx
            idx += 1
            L2_B[d] = idx
            idx += 1
            L2_sx[d] = idx
            idx += 1
            L2_sz[d] = idx
            idx += 1
        self.param_index["L2_A"] = L2_A
        self.param_index["L2_B"] = L2_B
        self.param_index["L2_sx"] = L2_sx
        self.param_index["L2_sz"] = L2_sz

        # Low-rank X channel: u_raw (M x r_x) and lambda_x (r_x)
        self.param_index["LR_u_start"] = idx
        self.param_index["LR_u_shape"] = (self.n_spatial, self.rank_x)
        idx += self.n_spatial * self.rank_x
        self.param_index["LR_lambda_x_start"] = idx
        idx += self.rank_x

        # Low-rank Z channel: v_raw (M x r_z) and lambda_z (r_z)
        self.param_index["LR_v_start"] = idx
        self.param_index["LR_v_shape"] = (self.n_spatial, self.rank_z)
        idx += self.n_spatial * self.rank_z
        self.param_index["LR_lambda_z_start"] = idx
        idx += self.rank_z

        # Residual deltas for Layer-2 (K pairs): delta_x[k], delta_z[k]
        if self.K_residual > 0:
            self.param_index["L2_delta_x_start"] = idx
            idx += self.K_residual
            self.param_index["L2_delta_z_start"] = idx
            idx += self.K_residual
        else:
            self.param_index["L2_delta_x_start"] = None
            self.param_index["L2_delta_z_start"] = None

        # ZZZ tau parameters (one per selected triple)
        if self.enable_zzz and len(self.zzz_triples) > 0:
            self.param_index["ZZZ_tau_start"] = idx
            idx += len(self.zzz_triples)
        else:
            self.param_index["ZZZ_tau_start"] = None

        # Expose total count
        self.n_params: int = idx

        # Parameter groups for staged training (indices only; external optimizer may use these)
        self.param_groups: Dict[str, List[int]] = self._build_param_groups()

    # ------------------------- helpers: topology and selection -------------------------
    def _build_wire_order(self, scheme: str) -> List[int]:
        base = list(range(self.n_spin_orbs))
        if scheme == "bitrev":
            return list(reversed(base))
        if scheme == "spin_separated":
            alphas = [2 * p for p in range(self.n_spatial) if 2 * p < self.n_spin_orbs]
            betas = [2 * p + 1 for p in range(self.n_spatial) if 2 * p + 1 < self.n_spin_orbs]
            return alphas + betas
        return base  # interleaved by default

    def _build_L1_ov_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if 0 < self.nocc_spatial < self.n_spatial:
            for p in range(self.nocc_spatial):
                for q in range(max(self.nocc_spatial, p + 1), self.n_spatial):
                    if q - p <= self.l1_max_distance:
                        edges.append((p, q))
        else:
            # fallback: near-neighbor window
            for p in range(self.n_spatial):
                for d in range(1, min(self.l1_max_distance, self.n_spatial - p)):
                    edges.append((p, p + d))
        edges = sorted(list({e for e in edges}))
        return edges

    def _select_residual_edges(self, K: int) -> List[Tuple[int, int]]:
        # Prefer pairs not already in E1, sampling medium/large distances first
        chosen: List[Tuple[int, int]] = []
        dis_sorted = sorted(self.L2_distances, reverse=True) if self.L2_distances else []
        E1_set = set(self.E1_ov)
        # Build candidate list ordered by distance then by starting index
        candidates: List[Tuple[int, int]] = []
        for d in dis_sorted:
            candidates.extend([(p, p + d) for p in range(self.n_spatial - d)])
        # add any missing smaller distances if K not filled
        for d in sorted(self.L2_distances):
            candidates.extend([(p, p + d) for p in range(self.n_spatial - d)])
        # deduplicate while keeping order
        seen = set()
        ordered: List[Tuple[int, int]] = []
        for e in candidates:
            if e not in seen:
                seen.add(e)
                ordered.append(e)
        for e in ordered:
            if e in E1_set:
                continue
            chosen.append(e)
            if len(chosen) >= K:
                break
        return chosen

    def _select_triples(self, max_triples: int) -> List[Tuple[int, int, int]]:
        if self.n_qubits < 3 or max_triples <= 0:
            return []
        stride = max(1, self.n_qubits // max(1, min(max_triples, (self.n_qubits - 2))))
        triples: List[Tuple[int, int, int]] = []
        i = 0
        used = 0
        while i + 2 < self.n_qubits and used < max_triples:
            w0 = self.wire_order[i]
            w1 = self.wire_order[i + 1]
            w2 = self.wire_order[i + 2]
            triples.append((w0, w1, w2))
            used += 1
            i += stride
        if not triples:
            # Fallback to first triple
            triples = [(self.wire_order[0], self.wire_order[1], self.wire_order[2])]
        return triples[:max_triples]

    def _build_param_groups(self) -> Dict[str, List[int]]:
        groups: Dict[str, List[int]] = {}
        span = lambda s, e: list(range(s, e))
        all_indices: List[int] = []

        # kappa
        kappa_map: Dict[int, int] = self.param_index.get("kappa", {})  # type: ignore
        groups["kappa"] = sorted(list(kappa_map.values()))
        all_indices += groups["kappa"]

        # L1
        l1a: Dict[Tuple[int, int], int] = self.param_index.get("L1_alpha", {})  # type: ignore
        l1b: Dict[Tuple[int, int], int] = self.param_index.get("L1_beta", {})  # type: ignore
        groups["L1_alpha"] = sorted(list(l1a.values()))
        groups["L1_beta"] = sorted(list(l1b.values()))
        all_indices += groups["L1_alpha"] + groups["L1_beta"]

        # L2 base
        for tag in ("L2_A", "L2_B", "L2_sx", "L2_sz"):
            amap: Dict[int, int] = self.param_index.get(tag, {})  # type: ignore
            groups[tag] = sorted(list(amap.values()))
            all_indices += groups[tag]

        # Low-rank blocks
        u_start = self.param_index["LR_u_start"]  # type: ignore
        u_M, u_r = self.param_index["LR_u_shape"]  # type: ignore
        lamx_start = self.param_index["LR_lambda_x_start"]  # type: ignore
        v_start = self.param_index["LR_v_start"]  # type: ignore
        v_M, v_r = self.param_index["LR_v_shape"]  # type: ignore
        lamz_start = self.param_index["LR_lambda_z_start"]  # type: ignore
        groups["LR_u_raw"] = span(u_start, u_start + u_M * u_r)
        groups["LR_lambda_x"] = span(lamx_start, lamx_start + u_r)
        groups["LR_v_raw"] = span(v_start, v_start + v_M * v_r)
        groups["LR_lambda_z"] = span(lamz_start, lamz_start + v_r)
        all_indices += groups["LR_u_raw"] + groups["LR_lambda_x"] + groups["LR_v_raw"] + groups["LR_lambda_z"]

        # Residuals
        if self.K_residual > 0:
            dx_s = self.param_index["L2_delta_x_start"]  # type: ignore
            dz_s = self.param_index["L2_delta_z_start"]  # type: ignore
            groups["L2_delta_x"] = span(dx_s, dx_s + self.K_residual)
            groups["L2_delta_z"] = span(dz_s, dz_s + self.K_residual)
            all_indices += groups["L2_delta_x"] + groups["L2_delta_z"]
        else:
            groups["L2_delta_x"] = []
            groups["L2_delta_z"] = []

        # ZZZ
        if self.enable_zzz and self.param_index["ZZZ_tau_start"] is not None:
            tz_s = self.param_index["ZZZ_tau_start"]  # type: ignore
            groups["ZZZ_tau"] = span(tz_s, tz_s + len(self.zzz_triples))
            all_indices += groups["ZZZ_tau"]
        else:
            groups["ZZZ_tau"] = []

        groups["all"] = sorted(all_indices)
        return groups

    # ------------------------------- gate builders -------------------------------
    def _apply_hf_reference(self) -> None:
        # Closed-shell HF: occupy first ne spin orbitals in the chosen wire order
        ne = 0
        try:
            ne = int(self.hamiltonian.get_active_electrons())
        except Exception:
            try:
                ne = int(self.hamiltonian.get_electrons())
            except Exception:
                ne = 0
        ne = max(0, min(ne, self.n_spin_orbs))
        occ_wires = set(self.wire_order[:ne])
        bitstr = [1 if w in occ_wires else 0 for w in range(self.n_spin_orbs)]
        qml.BasisState(state=bitstr, wires=list(range(self.n_spin_orbs)))

    def _sx_pair(self, theta: qml.numpy.ndarray, p: int, q: int) -> None:
        # Spin-summed single-particle exchange Sx_{pq}
        qa, qb = self.alpha_wire[p], self.alpha_wire[q]
        qml.SingleExcitation(phi=theta, wires=[qa, qb])
        qa, qb = self.beta_wire[p], self.beta_wire[q]
        qml.SingleExcitation(phi=theta, wires=[qa, qb])

    def _sz_pair(self, beta: qml.numpy.ndarray, p: int, q: int) -> None:
        # Sz_{pq} = (n_p - n_q)/2 -> local RZ on both spins of p and q with ±beta/2
        rz_p = beta / 2.0
        rz_q = -beta / 2.0
        for w in (self.alpha_wire[p], self.beta_wire[p]):
            qml.RZ(phi=rz_p, wires=w)
        for w in (self.alpha_wire[q], self.beta_wire[q]):
            qml.RZ(phi=rz_q, wires=w)

    def _su2_euler(self, alpha: qml.numpy.ndarray, beta: qml.numpy.ndarray, p: int, q: int) -> None:
        # e^{-i α Sx/2} e^{-i β Sz} e^{-i α Sx/2}
        self._sx_pair(theta=alpha / 2.0, p=p, q=q)
        self._sz_pair(beta=beta, p=p, q=q)
        self._sx_pair(theta=alpha / 2.0, p=p, q=q)

    def _apply_zzz_block(self, tau: qml.numpy.ndarray, w0: int, w1: int, w2: int) -> None:
        # Implement exp(-i tau Z_w0 Z_w1 Z_w2) via parity accumulation on w2
        qml.CNOT(wires=[w0, w2])
        qml.CNOT(wires=[w1, w2])
        qml.RZ(phi=2.0 * tau, wires=w2)
        qml.CNOT(wires=[w1, w2])
        qml.CNOT(wires=[w0, w2])

    # ----------------------------------- circuit -----------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the DUO‑SymSU2‑2L‑DB‑LR+HS‑LS+ZZZ circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params
        """
        # 0) HF reference
        self._apply_hf_reference()

        # 1) Prelayer: dyadic Sx with shared kappa per distance
        kappa_map: Dict[int, int] = self.param_index.get("kappa", {})  # type: ignore
        for d, pidx in kappa_map.items():
            theta = params[pidx]
            for p in range(self.n_spatial - d):
                self._sx_pair(theta=theta, p=p, q=p + d)

        # 2) Layer-1: untied SU(2) on OV edges
        l1a: Dict[Tuple[int, int], int] = self.param_index["L1_alpha"]  # type: ignore
        l1b: Dict[Tuple[int, int], int] = self.param_index["L1_beta"]  # type: ignore
        for (p, q) in self.E1_ov:
            a = params[l1a[(p, q)]]
            b = params[l1b[(p, q)]]
            self._su2_euler(alpha=a, beta=b, p=p, q=q)

        # Prepare Layer-2 ingredients
        L2_A: Dict[int, int] = self.param_index["L2_A"]  # type: ignore
        L2_B: Dict[int, int] = self.param_index["L2_B"]  # type: ignore
        L2_sx: Dict[int, int] = self.param_index["L2_sx"]  # type: ignore
        L2_sz: Dict[int, int] = self.param_index["L2_sz"]  # type: ignore

        # Low-rank vectors and scales
        u_start = self.param_index["LR_u_start"]  # type: ignore
        U_M, U_r = self.param_index["LR_u_shape"]  # type: ignore
        lamx_start = self.param_index["LR_lambda_x_start"]  # type: ignore
        v_start = self.param_index["LR_v_start"]  # type: ignore
        V_M, V_r = self.param_index["LR_v_shape"]  # type: ignore
        lamz_start = self.param_index["LR_lambda_z_start"]  # type: ignore

        if U_r > 0:
            u_raw = qml.numpy.reshape(params[u_start : u_start + U_M * U_r], (U_M, U_r))
            # Normalize columns
            u_norms = qml.numpy.sqrt(qml.numpy.sum(u_raw * u_raw, axis=0) + 1e-12)
            U = u_raw / u_norms
            lambda_x = params[lamx_start : lamx_start + U_r]
        else:
            U = qml.numpy.zeros((self.n_spatial, 0))
            lambda_x = qml.numpy.zeros((0,))

        if V_r > 0:
            v_raw = qml.numpy.reshape(params[v_start : v_start + V_M * V_r], (V_M, V_r))
            v_norms = qml.numpy.sqrt(qml.numpy.sum(v_raw * v_raw, axis=0) + 1e-12)
            V = v_raw / v_norms
            lambda_z = params[lamz_start : lamz_start + V_r]
        else:
            V = qml.numpy.zeros((self.n_spatial, 0))
            lambda_z = qml.numpy.zeros((0,))

        # Residual deltas
        dx_start = self.param_index.get("L2_delta_x_start", None)
        dz_start = self.param_index.get("L2_delta_z_start", None)

        # 3) Layer-2: distance-binned SU(2)
        for d in self.L2_distances:
            A_d = params[L2_A[d]]
            B_d = params[L2_B[d]]
            sx_d = params[L2_sx[d]]
            sz_d = params[L2_sz[d]]
            base_alpha = sx_d * A_d
            base_beta = sz_d * B_d
            for (p, q) in self.E2_by_d[d]:
                # Low-rank sums
                a_lr = 0.0
                if U_r > 0:
                    # sum_t lambda_x[t] * U[p,t] * U[q,t]
                    a_lr = qml.numpy.dot(lambda_x, U[p, :] * U[q, :])
                b_lr = 0.0
                if V_r > 0:
                    b_lr = qml.numpy.dot(lambda_z, V[p, :] * V[q, :])
                # Residual deltas if present
                a_res = 0.0
                b_res = 0.0
                if self.K_residual > 0 and (p, q) in self.residual_index:
                    k = self.residual_index[(p, q)]
                    if dx_start is not None:
                        a_res = params[dx_start + k]
                    if dz_start is not None:
                        b_res = params[dz_start + k]
                a_tot = base_alpha + a_lr + a_res
                b_tot = base_beta + b_lr + b_res
                self._su2_euler(alpha=a_tot, beta=b_tot, p=p, q=q)

        # 4) Optional ZZZ correlator tier
        if self.enable_zzz and self.param_index["ZZZ_tau_start"] is not None and len(self.zzz_triples) > 0:
            tz_s = self.param_index["ZZZ_tau_start"]  # type: ignore
            for k, (w0, w1, w2) in enumerate(self.zzz_triples):
                self._apply_zzz_block(tau=params[tz_s + k], w0=w0, w1=w1, w2=w2)
