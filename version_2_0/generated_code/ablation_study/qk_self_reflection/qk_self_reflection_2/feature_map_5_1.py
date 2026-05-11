import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Dict
import math


class HCW_CZZ_2Tap_LCG(BaseFeatureMap):
    """Head-conditioned walk with CZ/Z-tap and deterministic LCG banks.

    A scalable, ancilla-conditioned feature map implementing the HCW-CZZ-2Tap-LCG idea.
    Deterministic sparse banks are built offline (in __init__), encoding angles as
    linear forms in the PCA inputs. The circuit works for any number of qubits.

    Args:
        n_qubits (int): total number of qubits (ancilla + work)
        layers (int, optional): number of encoder layers L. Defaults to 3.
        ancilla_qubits (int, optional): number of ancilla qubits m (heads H=2^m). Defaults to 2.
        walk_steps (int, optional): number of walk steps N in mixer. Defaults to 1.
        ancilla_connect_degree (int, optional): degree of ancilla→work couplings in C_j. Defaults to 2.
        lambda_scale (float, optional): global input scaling λ. Defaults to 0.7.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 3,
        ancilla_qubits: int = 2,
        walk_steps: int = 1,
        ancilla_connect_degree: int = 2,
        lambda_scale: float = 0.7,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.m: int = int(ancilla_qubits)
        # ensure at least one work qubit
        if self.m >= self.n_qubits:
            self.m = max(1, self.n_qubits - 1)
        self.walk_steps: int = max(1, int(walk_steps))
        self.ancilla_connect_degree: int = max(0, int(ancilla_connect_degree))
        self.lambda_scale: float = float(lambda_scale)

        # constants and scales (conservative defaults)
        self.n_features: int = 80  # PCA features
        self.alpha_X: float = np.pi / 2.0
        self.alpha_Z: float = np.pi
        self.alpha_Y: float = np.pi / math.sqrt(2.0)
        # 4-cycle layer scales c_l
        self.scale_cycle: List[float] = [1.0, 0.9, 1.1, 0.8]
        # mixer scales
        # per-step ancilla coin scale δ_{c_j}
        self.delta_c_list: List[float] = [np.pi / 6.0 for _ in range(self.walk_steps)]
        # per-step ancilla-work coupling δ_{cw_j}
        self.delta_cw_list: List[float] = [np.pi / 16.0 for _ in range(self.walk_steps)]
        # ancilla-ancilla coupling δ_{aa}
        self.delta_aa: float = np.pi / 24.0
        # weak second tap δ_{tap}
        self.delta_tap: float = np.pi / 8.0

        # derived
        self.Q: int = self.n_qubits - self.m
        self.H: int = 1 << self.m
        self.ancilla_wires: List[int] = list(range(self.m))
        self.work_wires: List[int] = list(range(self.m, self.n_qubits))
        self.shift_stride: int = max(1, self.n_features // max(1, self.H))

        # LCG fan-in allocation ratios (fixed, deterministic)
        self.fanins: List[int] = [3, 4, 9, 12]
        self.fanin_ratio: Dict[int, float] = {3: 0.30, 4: 0.30, 9: 0.20, 12: 0.20}
        self.coverage_M: int = 2

        # Precompute deterministic banks
        self._build_banks()

    # -------------------- LCG helpers --------------------
    def _thue_morse_parity(self, k: int) -> int:
        # 0 for even parity, 1 for odd parity of bitcount
        return (bin(k).count("1") & 1)

    def _generate_candidates(
        self, *, fanins: List[int], n_features: int, limit_per_f: int, offset: int
    ) -> List[Tuple[np.ndarray, int, Tuple[int, int]]]:
        """Create deterministic sparse ±1/f candidates.

        Returns list of tuples (row_vector, fanin_f, (start, step)).
        """
        candidates: List[Tuple[np.ndarray, int, Tuple[int, int]]] = []
        # choose a small set of coprime steps for low overlap
        coprimes: List[int] = [s for s in range(1, n_features) if math.gcd(s, n_features) == 1]
        # deterministically rotate coprimes by offset to diversify sets
        if coprimes:
            rot = offset % len(coprimes)
            coprimes = coprimes[rot:] + coprimes[:rot]
        for f in fanins:
            count_f = 0
            # stride_start and step rotation depend on offset and f
            for step in coprimes:
                if count_f >= limit_per_f:
                    break
                # iterate over starts; stride of 1 but with deterministic start rotation
                start_rot = (offset * (f + 1)) % n_features
                for s in range(n_features):
                    start = (s + start_rot) % n_features
                    # build sparse row
                    r = np.zeros(n_features, dtype=float)
                    for k in range(f):
                        idx = (start + k * step) % n_features
                        # signs via Thue-Morse with offset
                        sign = 1.0 if ((self._thue_morse_parity(k + offset) ^ (f & 1)) == 0) else -1.0
                        r[idx] = sign / float(f)
                    candidates.append((r, f, (start, step)))
                    count_f += 1
                    if count_f >= limit_per_f:
                        break
        return candidates

    def _greedy_select(
        self,
        n_rows: int,
        *,
        fanins: List[int],
        ratio: Dict[int, float],
        n_features: int,
        coverage_M: int,
        offset: int,
    ) -> List[np.ndarray]:
        # build candidate pool
        limit_per_f = max(n_features, 4 * n_features // max(1, len(fanins)))
        pool = self._generate_candidates(
            fanins=fanins, n_features=n_features, limit_per_f=limit_per_f, offset=offset
        )
        # targets per fan-in
        target_per_f: Dict[int, int] = {}
        total_assigned = 0
        for f in fanins:
            cnt = int(round(ratio.get(f, 0.0) * n_rows))
            target_per_f[f] = cnt
            total_assigned += cnt
        # distribute remainder deterministically (smallest f first)
        rem = n_rows - total_assigned
        fi_sorted = sorted(fanins)
        i = 0
        while rem > 0 and fi_sorted:
            target_per_f[fi_sorted[i % len(fi_sorted)]] += 1
            rem -= 1
            i += 1

        selected: List[np.ndarray] = []
        selected_f: List[int] = []
        used = np.zeros(len(pool), dtype=bool)
        coverage = np.zeros(n_features, dtype=int)

        def coherence(cvec: np.ndarray) -> float:
            if not selected:
                return 0.0
            m = 0.0
            for r in selected:
                # absolute inner product (l2-based proxy since values are small)
                m = max(m, float(np.sum(r * cvec)))
                m = max(m, float(-np.sum(r * cvec)))
            return m

        # selection loop
        while len(selected) < n_rows:
            best_gain = -1
            best_coh = float("inf")
            best_idx = -1
            best_tie = (1 << 30, 1 << 30, 1 << 30)

            # filter feasible fan-ins first
            feasible_f = {f for f in fanins if selected_f.count(f) < target_per_f[f]}
            for idx, (row, f, meta) in enumerate(pool):
                if used[idx]:
                    continue
                if feasible_f and (f not in feasible_f):
                    continue
                # compute coverage gain
                nz = np.nonzero(row)[0]
                gain = 0
                for i_feat in nz:
                    if coverage[i_feat] < coverage_M:
                        gain += 1
                coh = coherence(row)
                tie = (f, meta[0], meta[1])
                # lexicographic: maximize gain, then minimize coh, then tie-break by tuple
                if gain > best_gain:
                    best_gain, best_coh, best_idx, best_tie = gain, coh, idx, tie
                elif gain == best_gain:
                    if coh < best_coh:
                        best_gain, best_coh, best_idx, best_tie = gain, coh, idx, tie
                    elif coh == best_coh and tie < best_tie:
                        best_gain, best_coh, best_idx, best_tie = gain, coh, idx, tie
            # if nothing feasible (shouldn't happen), relax fan-in targets
            if best_idx < 0:
                for idx, (row, f, meta) in enumerate(pool):
                    if used[idx]:
                        continue
                    best_idx = idx
                    break
                if best_idx < 0:
                    break

            # select
            used[best_idx] = True
            row, f, _ = pool[best_idx]
            selected.append(row)
            selected_f.append(f)
            for i_feat in np.nonzero(row)[0]:
                coverage[i_feat] += 1

        return selected[:n_rows]

    def _assign_rows_layered(self, rows: List[np.ndarray], layers: int, Q: int) -> List[List[np.ndarray]]:
        out: List[List[np.ndarray]] = [[None for _ in range(Q)] for __ in range(layers)]  # type: ignore
        it = iter(rows)
        for l in range(layers):
            for q in range(Q):
                out[l][q] = next(it)
        return out

    def _build_banks(self) -> None:
        # Build banks for T,S,U encoders
        need = self.layers * self.Q
        self.T_rows: List[List[np.ndarray]] = self._assign_rows_layered(
            self._greedy_select(
                need,
                fanins=self.fanins,
                ratio=self.fanin_ratio,
                n_features=self.n_features,
                coverage_M=self.coverage_M,
                offset=0,
            ),
            self.layers,
            self.Q,
        )
        self.S_rows: List[List[np.ndarray]] = self._assign_rows_layered(
            self._greedy_select(
                need,
                fanins=self.fanins,
                ratio=self.fanin_ratio,
                n_features=self.n_features,
                coverage_M=self.coverage_M,
                offset=1,
            ),
            self.layers,
            self.Q,
        )
        self.U_rows: List[List[np.ndarray]] = self._assign_rows_layered(
            self._greedy_select(
                need,
                fanins=self.fanins,
                ratio=self.fanin_ratio,
                n_features=self.n_features,
                coverage_M=self.coverage_M,
                offset=2,
            ),
            self.layers,
            self.Q,
        )

        # ancilla coin rows per step j
        self.wc_rows: List[List[np.ndarray]] = []  # [j][a]
        for j in range(self.walk_steps):
            rows_j = self._greedy_select(
                self.m,
                fanins=self.fanins,
                ratio=self.fanin_ratio,
                n_features=self.n_features,
                coverage_M=self.coverage_M,
                offset=3 + j,
            )
            self.wc_rows.append(rows_j)

        # ancilla-work coupling edges per step j
        self.edges_per_j: List[List[Tuple[int, int]]] = []
        self.p_rows_per_j: List[List[np.ndarray]] = []
        for j in range(self.walk_steps):
            edges: List[Tuple[int, int]] = []
            if self.ancilla_connect_degree > 0 and self.Q > 0:
                for a in range(self.m):
                    # deterministic, well-spread connections
                    for b in range(self.ancilla_connect_degree):
                        q = (a * (self.ancilla_connect_degree + 1) + b * max(1, self.Q // self.ancilla_connect_degree)) % self.Q
                        edges.append((a, q))
            self.edges_per_j.append(edges)
            p_rows = self._greedy_select(
                len(edges) if edges else 0,
                fanins=self.fanins,
                ratio=self.fanin_ratio,
                n_features=self.n_features,
                coverage_M=self.coverage_M,
                offset=5 + j,
            )
            self.p_rows_per_j.append(p_rows)

        # ancilla-ancilla coupling rows (circulant)
        self.v_rows: List[np.ndarray] = self._greedy_select(
            self.m if self.m > 0 else 0,
            fanins=self.fanins,
            ratio=self.fanin_ratio,
            n_features=self.n_features,
            coverage_M=self.coverage_M,
            offset=7,
        )

        # tap rows per ancilla
        self.wtap_rows: List[np.ndarray] = self._greedy_select(
            self.m if self.m > 0 else 0,
            fanins=self.fanins,
            ratio=self.fanin_ratio,
            n_features=self.n_features,
            coverage_M=self.coverage_M,
            offset=9,
        )

    # -------------------- encoding helpers --------------------
    def _shift_row(self, row: np.ndarray, shift: int) -> np.ndarray:
        if shift % self.n_features == 0:
            return row
        return np.roll(row, shift)

    def _dot(self, row: np.ndarray, x: np.ndarray) -> float:
        return float(np.dot(row, x))

    def _head_bits(self, k: int) -> List[bool]:
        return [bool((k >> a) & 1) for a in range(self.m)]

    def _apply_entangler(self, controlled_cz, layer: int) -> None:
        Q = self.Q
        if Q < 2:
            return
        ww = self.work_wires
        # ring on even layers, distance-2 on odd layers
        if (layer % 2) == 0:
            # ring
            for i in range(Q):
                j = (i + 1) % Q
                controlled_cz(wires=[ww[i], ww[j]])
        else:
            for i in range(Q):
                j = (i + 2) % Q
                if i != j:
                    controlled_cz(wires=[ww[i], ww[j]])

    def _apply_head_encoder(self, k: int, x: np.ndarray) -> None:
        bits = self._head_bits(k)
        anc = self.ancilla_wires
        # pre-build controlled ops
        c_RX = qml.ctrl(qml.RX, control=anc, control_values=bits)
        c_RZ = qml.ctrl(qml.RZ, control=anc, control_values=bits)
        c_RY = qml.ctrl(qml.RY, control=anc, control_values=bits)
        c_CZ = qml.ctrl(qml.CZ, control=anc, control_values=bits)

        shift = (k * self.shift_stride) % self.n_features
        lam_x = self.lambda_scale * x

        for l in range(self.layers):
            c_l = self.scale_cycle[(l + 0) % 4]
            c_lp1 = self.scale_cycle[(l + 1) % 4]
            c_lp2 = self.scale_cycle[(l + 2) % 4]
            for q_idx, w in enumerate(self.work_wires):
                # angles
                t_row = self._shift_row(self.T_rows[l][q_idx], shift)
                s_row = self._shift_row(self.S_rows[l][q_idx], shift)
                u_row = self._shift_row(self.U_rows[l][q_idx], shift)
                theta_x = self.alpha_X * c_l * self._dot(t_row, lam_x)
                theta_z = self.alpha_Z * c_lp1 * self._dot(s_row, lam_x)
                theta_y = self.alpha_Y * c_lp2 * self._dot(u_row, lam_x)
                # R_X then R_Z then R_Y
                c_RX(phi=theta_x, wires=w)
                c_RZ(phi=theta_z, wires=w)
                c_RY(phi=theta_y, wires=w)
            # entangler
            self._apply_entangler(c_CZ, l)

    def _apply_mixer(self, x: np.ndarray) -> None:
        if self.m <= 0:
            return
        anc = self.ancilla_wires
        ww = self.work_wires
        lam_x = self.lambda_scale * x
        # Walk: H, then N steps of S_j C_j, then H
        for a in anc:
            qml.Hadamard(wires=a)
        for j in range(self.walk_steps):
            # S_j: ancilla-controlled SWAP networks to permute work qubits
            if len(ww) >= 2:
                for a in range(self.m):
                    c_SWAP = qml.ctrl(qml.SWAP, control=anc[a])
                    # two tilings depending on (j+a) parity
                    if ((j + a) % 2) == 0:
                        pairs = [(i, i + 1) for i in range(0, len(ww) - 1, 2)]
                    else:
                        pairs = [(i, i + 1) for i in range(1, len(ww) - 1, 2)]
                    for i, j2 in pairs:
                        c_SWAP(wires=[ww[i], ww[j2]])
            # C_j: local ancilla coins and ancilla-work couplings
            # ancilla local phases
            for a in range(self.m):
                phi = self.delta_c_list[j] * self._dot(self.wc_rows[j][a], lam_x)
                qml.RZ(phi=phi, wires=anc[a])
            # ancilla-work CPhase couplings
            edges = self.edges_per_j[j]
            prows = self.p_rows_per_j[j]
            for idx_e, (a, q) in enumerate(edges):
                phi_cw = self.delta_cw_list[j] * self._dot(prows[idx_e], lam_x)
                qml.CPhase(phi=phi_cw, wires=[anc[a], ww[q]])
        for a in anc:
            qml.Hadamard(wires=a)

        # Ancilla-ancilla circulant CPhase (degree-2)
        if self.m >= 2:
            for a in range(self.m):
                b = (a + 1) % self.m
                phi_aa = self.delta_aa * self._dot(self.v_rows[a], lam_x)
                qml.CPhase(phi=phi_aa, wires=[anc[a], anc[b]])

        # Weak second tap on ancilla (H RZ H)
        for a in anc:
            qml.Hadamard(wires=a)
        for a in range(self.m):
            phi_t = self.delta_tap * self._dot(self.wtap_rows[a], lam_x)
            qml.RZ(phi=phi_t, wires=anc[a])
        for a in anc:
            qml.Hadamard(wires=a)

    # -------------------- public API --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure shape (80,); if not, deterministically adapt by trunc/pad with zeros
        if x.ndim != 1:
            x = np.ravel(x)
        if x.shape[0] != self.n_features:
            if x.shape[0] > self.n_features:
                x = x[: self.n_features]
            else:
                x = np.pad(x, (0, self.n_features - x.shape[0]), mode="constant")
        x = x.astype(float, copy=False)

        # Controlled encoders before mixer
        if self.m > 0 and self.Q > 0:
            for k in range(self.H):
                self._apply_head_encoder(k, x)
        else:
            # fallback: single-head (no ancilla) encoder
            lam_x = self.lambda_scale * x
            for l in range(self.layers):
                c_l = self.scale_cycle[(l + 0) % 4]
                c_lp1 = self.scale_cycle[(l + 1) % 4]
                c_lp2 = self.scale_cycle[(l + 2) % 4]
                for q_idx, w in enumerate(self.work_wires):
                    theta_x = self.alpha_X * c_l * self._dot(self.T_rows[l][q_idx], lam_x)
                    theta_z = self.alpha_Z * c_lp1 * self._dot(self.S_rows[l][q_idx], lam_x)
                    theta_y = self.alpha_Y * c_lp2 * self._dot(self.U_rows[l][q_idx], lam_x)
                    qml.RX(phi=theta_x, wires=w)
                    qml.RZ(phi=theta_z, wires=w)
                    qml.RY(phi=theta_y, wires=w)
                # CZ entangler ring
                if self.Q >= 2:
                    for i in range(self.Q):
                        j = (i + 1) % self.Q
                        qml.CZ(wires=[self.work_wires[i], self.work_wires[j]])

        # Mixer
        if self.m > 0:
            self._apply_mixer(x)

        # Controlled encoders after mixer
        if self.m > 0 and self.Q > 0:
            for k in range(self.H):
                self._apply_head_encoder(k, x)
