from typing import cast, Dict, List, Tuple, Optional

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SymOVSU2DBLSv3(BaseVQEAnsatz):
    """Sym-OVSU2-DB-LS v3: Adaptive Layer-Shared Distance-Binned SU(2) with Low-Rank + Sparse Residuals.

    Gate structure:
      - HF reference preparation (closed-shell fill of active electrons).
      - Dyadic prelayer: shared angle kappa_d per dyadic distance d applied to all pairs at that distance via DoubleExcitation.
      - Main layer 1: per-pair untied SU(2) blocks (alpha_{pq}^{(1)}, beta_{pq}^{(1)}).
      - Layers 2..L_main: layer-shared low-rank coefficients per distance with global layer gains and sparse residual per-pair corrections; per-layer single-qubit Z phases.

    Defaults target high accuracy on simulators and balanced cost on hardware by limiting dyadic scales and
    using low-rank bases (DCT-like constant + first harmonics) with sparse residuals.

    Args:
        device: device wrapper
        hamiltonian: MolecularHamiltonian
        L_main: number of main layers (>=1)
        D: optional explicit dyadic distances; if None, use first min(ceil(log2 M), 4) dyadic scales
        rank_rule: base low-rank per distance (int >=1); rank for d=1 is min(rank_rule+1, P_d)
        residual_density: fraction of pairs per layer that receive residual parameters (0..1); defaults 0.15
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L_main: int = 3,
        D: Optional[List[int]] = None,
        rank_rule: int = 2,
        residual_density: float = 0.15,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = max(1, self.n_qubits // 2)
        self.L_main: int = max(1, int(L_main))

        # Dyadic distance set (independent of qubit count, scales with M)
        full_dyadic = self._full_dyadic_set(self.M)
        if D is None or len(D) == 0:
            keep = min(max(1, math.ceil(math.log2(self.M)) if self.M > 1 else 1), 4)
            self.D_list: List[int] = full_dyadic[:keep]
        else:
            self.D_list = sorted([d for d in D if 1 <= d <= max(1, self.M // 2)])
            if len(self.D_list) == 0:
                self.D_list = full_dyadic[:1]

        # Pairs grouped by distance (unordered pairs p<q on a ring)
        self.pairs_by_d: Dict[int, List[Tuple[int, int]]] = self._build_pair_lists(self.M, self.D_list)
        # Stable pair order for all layers (distance-major, then p ascending)
        self.all_pairs: List[Tuple[int, int]] = [pq for d in self.D_list for pq in self.pairs_by_d[d]]
        self.P_total: int = len(self.all_pairs)

        # Low-rank bases per distance (DCT-like: constant, cos, sin ...), A for Sx, B for Sz (identical by default)
        self.rank_per_d: Dict[int, int] = {}
        self.A_bases: Dict[int, List[List[float]]] = {}
        self.B_bases: Dict[int, List[List[float]]] = {}
        base_rank = max(1, int(rank_rule))
        for d in self.D_list:
            P_d = len(self.pairs_by_d[d])
            kd = min(P_d, base_rank + 1) if d == 1 else min(P_d, base_rank)
            kd = max(1, kd)
            self.rank_per_d[d] = kd
            self.A_bases[d] = self._build_orthonormal_ring_basis(P_d=P_d, k=kd)
            # identical copy for Sz path; can be customized by users
            self.B_bases[d] = [row[:] for row in self.A_bases[d]]

        # Map pair -> (distance d, local index within that distance)
        self.pair_to_d_idx: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for d in self.D_list:
            for idx, pq in enumerate(self.pairs_by_d[d]):
                self.pair_to_d_idx[pq] = (d, idx)

        # Sparse residual selection per layer (same set for layers >=2 by default)
        self.residual_density: float = float(min(max(residual_density, 0.0), 1.0))
        self.residual_pairs: List[Tuple[int, int]] = self._select_residual_pairs(self.all_pairs, self.residual_density)
        self.R_per_layer: int = len(self.residual_pairs)

        # Parameter counting
        K = len(self.D_list)
        P = self.P_total
        n_pre = K  # kappa_d per distance
        n_l1 = 2 * P  # alpha,beta per pair in layer 1
        n_phi = self.L_main * self.n_qubits  # per-layer Z phases
        n_coeff_shared = 0
        for d in self.D_list:
            n_coeff_shared += 2 * self.rank_per_d[d]  # c_x and c_z per basis vector
        # layers 2..L: per-layer gains (s_x, s_z) + residuals (r_x, r_z per selected pair)
        n_layers_later = max(0, self.L_main - 1)
        n_later = n_layers_later * (2 + 2 * self.R_per_layer)
        self.n_params = n_pre + n_l1 + n_phi + n_coeff_shared + n_later

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Builds the Sym-OVSU2-DB-LS v3 circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params
        """
        # Prepare HF reference state
        self._prepare_hf_reference()

        idx = 0
        K = len(self.D_list)

        # 1) Dyadic prelayer: DoubleExcitation with shared kappa_d per distance
        kappas = []
        for d_i, d in enumerate(self.D_list):
            kappa_d = params[idx + d_i]
            kappas.append(kappa_d)
            for (p, q) in self.pairs_by_d[d]:
                wires = [2 * p, 2 * p + 1, 2 * q, 2 * q + 1]
                qml.DoubleExcitation(phi=kappa_d, wires=wires)
        idx += K

        # 2) Main layer 1: fully untied SU(2) per pair
        for (p, q) in self.all_pairs:
            alpha = params[idx]
            beta = params[idx + 1]
            idx += 2
            self._su2_pair_block(p=p, q=q, alpha=alpha, beta=beta)
        # per-layer Z phases (layer 1)
        for w in range(self.n_qubits):
            phi = params[idx + w]
            qml.RZ(phi=phi, wires=w)
        idx += self.n_qubits

        # 3) Shared low-rank coefficients per distance (layer-shared across layers >=2)
        #    Order: for d in D_list: for t in 0..k_d-1: c_x[d,t], c_z[d,t]
        c_x: Dict[int, List[float]] = {}
        c_z: Dict[int, List[float]] = {}
        for d in self.D_list:
            kd = self.rank_per_d[d]
            cx_list: List[float] = []
            cz_list: List[float] = []
            for _t in range(kd):
                cx = params[idx]
                cz = params[idx + 1]
                idx += 2
                cx_list.append(cx)
                cz_list.append(cz)
            c_x[d] = cx_list
            c_z[d] = cz_list

        # Precompute projected basis values per pair for efficiency
        # a_val[pq] = sum_t c_x[d,t] * A_{d,t}[idx_d], similarly for b_val
        a_val: Dict[Tuple[int, int], float] = {}
        b_val: Dict[Tuple[int, int], float] = {}
        for (p, q) in self.all_pairs:
            d, loc = self.pair_to_d_idx[(p, q)]
            aval = 0.0
            bval = 0.0
            for t in range(self.rank_per_d[d]):
                aval = aval + c_x[d][t] * self.A_bases[d][t][loc]
                bval = bval + c_z[d][t] * self.B_bases[d][t][loc]
            a_val[(p, q)] = aval
            b_val[(p, q)] = bval

        # Residual pairs order reused for every later layer
        residual_pairs = self.residual_pairs
        R = len(residual_pairs)

        # 4) Layers 2..L_main: apply SU(2) with layer gain and sparse residuals; then layer Z phases
        for _layer in range(2, self.L_main + 1):
            # per-layer global gains
            s_x = params[idx]
            s_z = params[idx + 1]
            idx += 2

            # per-pair residuals for selected pairs only
            r_x_vals: Dict[Tuple[int, int], float] = {}
            r_z_vals: Dict[Tuple[int, int], float] = {}
            for i in range(R):
                rx = params[idx]
                rz = params[idx + 1]
                idx += 2
                rpair = residual_pairs[i]
                r_x_vals[rpair] = rx
                r_z_vals[rpair] = rz

            # apply SU(2) blocks
            for (p, q) in self.all_pairs:
                alpha = s_x * a_val[(p, q)] + (r_x_vals.get((p, q), 0.0))
                beta = s_z * b_val[(p, q)] + (r_z_vals.get((p, q), 0.0))
                self._su2_pair_block(p=p, q=q, alpha=alpha, beta=beta)

            # per-layer Z phases
            for w in range(self.n_qubits):
                phi = params[idx + w]
                qml.RZ(phi=phi, wires=w)
            idx += self.n_qubits

    # -------------------- helpers --------------------

    def _su2_pair_block(self, p: int, q: int, alpha: float, beta: float) -> None:
        """Symmetric SU(2) block on spatial-orbital pair (p,q).
        Implemented with DoubleExcitation and Sz-like local Z rotations.
        """
        wires = [2 * p, 2 * p + 1, 2 * q, 2 * q + 1]
        qml.DoubleExcitation(phi=alpha / 2.0, wires=wires)
        qml.RZ(phi=-beta / 2.0, wires=2 * p)
        qml.RZ(phi=-beta / 2.0, wires=2 * p + 1)
        qml.RZ(phi=beta / 2.0, wires=2 * q)
        qml.RZ(phi=beta / 2.0, wires=2 * q + 1)
        qml.DoubleExcitation(phi=alpha / 2.0, wires=wires)

    def _prepare_hf_reference(self) -> None:
        """Prepare closed-shell-like HF reference using active_electrons if available."""
        try:
            ne = int(self.hamiltonian.get_active_electrons())
        except Exception:
            ne = int(self.hamiltonian.get_electrons())
        ne = max(0, min(ne, self.n_qubits))
        occ = [0] * self.n_qubits
        rem = ne
        for p in range(self.M):
            for s in (0, 1):
                if rem <= 0:
                    break
                w = 2 * p + s
                if w < self.n_qubits:
                    occ[w] = 1
                    rem -= 1
            if rem <= 0:
                break
        qml.BasisState(state=occ, wires=range(self.n_qubits))

    @staticmethod
    def _full_dyadic_set(M: int) -> List[int]:
        max_d = max(1, M // 2)
        ds: List[int] = []
        val = 1
        while val <= max_d:
            ds.append(val)
            val *= 2
        return ds

    @staticmethod
    def _build_pair_lists(M: int, D_list: List[int]) -> Dict[int, List[Tuple[int, int]]]:
        pairs_by_d: Dict[int, List[Tuple[int, int]]] = {}
        for d in D_list:
            seen = set()
            plist: List[Tuple[int, int]] = []
            for p in range(M):
                q = (p + d) % M
                a, b = (p, q) if p < q else (q, p)
                if a == b:
                    continue
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                plist.append((a, b))
            pairs_by_d[d] = plist
        return pairs_by_d

    @staticmethod
    def _build_orthonormal_ring_basis(P_d: int, k: int) -> List[List[float]]:
        """Build an orthonormal set of k vectors (length P_d) over ring indices 0..P_d-1.
        Basis: constant, cos(2πi/P), sin(2πi/P), cos(4πi/P), sin(4πi/P), ...
        """
        if P_d <= 0:
            return []
        vecs: List[List[float]] = []
        # constant
        const = [1.0 / math.sqrt(P_d)] * P_d
        vecs.append(const)
        if k == 1:
            return vecs
        i_vals = list(range(P_d))
        t = 1
        while len(vecs) < k:
            # cosine
            cosv = [math.cos(2.0 * math.pi * t * i / P_d) for i in i_vals]
            # sine
            sinv = [math.sin(2.0 * math.pi * t * i / P_d) for i in i_vals]
            # orthonormalize via normalization (DCT/DST modes are orthogonal on uniform grid)
            norm_c = math.sqrt(sum(x * x for x in cosv))
            norm_s = math.sqrt(sum(x * x for x in sinv))
            if norm_c > 1e-12 and len(vecs) < k:
                vecs.append([x / norm_c for x in cosv])
            if norm_s > 1e-12 and len(vecs) < k:
                vecs.append([x / norm_s for x in sinv])
            t += 1
            if t > P_d:  # safety bound
                break
        return vecs[:k]

    @staticmethod
    def _select_residual_pairs(all_pairs: List[Tuple[int, int]], density: float) -> List[Tuple[int, int]]:
        P = len(all_pairs)
        R = int(round(density * P))
        R = max(0, min(P, R))
        if R == 0:
            return []
        # Deterministic spread: take every ceil(P/R)-th pair to spread residuals
        step = max(1, math.ceil(P / R))
        chosen: List[Tuple[int, int]] = []
        for i in range(0, P, step):
            chosen.append(all_pairs[i])
            if len(chosen) >= R:
                break
        return chosen
