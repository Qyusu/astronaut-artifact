import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple, Optional


class LinCP3v3FeatureMap(BaseFeatureMap):
    """Lin-CP3-v3: Banked n-agnostic linear feature map with scheduling, leverage-aware pruning,
    and obfuscation. Works for any number of qubits (n_qubits).

    Design:
    - Build a fixed rational generator bank G_bank (B x 80, with B = 80*m) with per-row gate types
      in {single, RYY, RXX, RZZ} and preassigned leaps for two-qubit couplings.
    - Obfuscation: input permutation and tiny dither of G_bank bounded in Frobenius norm.
    - Mode I pruning: randomized range finder + leverage-score stratified sampling to select r rows.
    - Scheduling: partition rows into logical layers with <= floor(n/2) two-qubit encoders per layer,
      and greedy vertex coloring inside each layer to bound two-qubit micro-steps.

    Angles are linear: phi_r = 2*pi * (g_r^T x_perm), with |g_r(x)| <= (1 - eta).
    """

    def __init__(
        self,
        n_qubits: int,
        m: int = 8,  # bank multiplicity; default suited for n=10
        Q: int = 257,  # rational denominator for coefficients
        k_nonzero: int = 6,  # number of nonzeros per bank row
        eta: float = 1e-3,  # aliasing margin -> |phi| <= 2*pi*(1-eta)
        alpha_set: Optional[List[float]] = None,  # per-row L1 bounds; default trimmed to <= 1-eta
        # single-qubit sandwich scales (all linear in theta)
        ry_tilt_scale: float = 0.5,
        rz_scale: float = 0.5,
        rx2_scale: float = 1.0,
        # pruning (Mode I) defaults
        r_prune: int = 128,
        oversample_p: int = 20,
        sample_factor: float = 4.0,
        # obfuscation
        perm_seed: int = 1337,
        bank_seed: int = 7777,
        obfuscate: bool = True,
        obf_epsilon: float = 1e-8,
    ) -> None:
        """Initialize LinCP3-v3 feature map.

        Args:
            n_qubits (int): number of qubits.
            m (int): bank multiplicity (B = 80*m).
            Q (int): rational denominator.
            k_nonzero (int): nonzero count per bank row.
            eta (float): aliasing safety margin.
            alpha_set (Optional[List[float]]): per-row L1 caps; trimmed to <= (1-eta) if provided.
            ry_tilt_scale (float): coefficient for the initial RY tilt in the single-qubit sandwich.
            rz_scale (float): coefficient for the RZ in the single-qubit sandwich.
            rx2_scale (float): coefficient for the trailing RX in the single-qubit sandwich.
            r_prune (int): target active row count after Mode I pruning.
            oversample_p (int): randomized range finder oversampling parameter.
            sample_factor (float): s/r factor for leverage sampling (s = sample_factor * r).
            perm_seed (int): seed for input permutation.
            bank_seed (int): seed for bank generation and randomized algorithms.
            obfuscate (bool): whether to add tiny dither to G_bank.
            obf_epsilon (float): Frobenius-norm bound for dither.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.m: int = int(m)
        self.Q: int = int(Q)
        self.k_nonzero: int = int(k_nonzero)
        self.eta: float = float(eta)
        self.alpha_max: float = min(1.0 - self.eta, 0.999)
        self.ry_tilt_scale: float = float(ry_tilt_scale)
        self.rz_scale: float = float(rz_scale)
        self.rx2_scale: float = float(rx2_scale)
        self.r_prune: int = int(r_prune)
        self.oversample_p: int = int(oversample_p)
        self.sample_factor: float = float(sample_factor)
        self.perm_seed: int = int(perm_seed)
        self.bank_seed: int = int(bank_seed)
        self.obfuscate: bool = bool(obfuscate)
        self.obf_epsilon: float = float(obf_epsilon)

        # alpha set defaults with aliasing guard
        if alpha_set is None:
            base_alpha = [0.25, 0.5, 0.75, 0.95]
        else:
            base_alpha = list(alpha_set)
        self.alpha_set: List[float] = [float(a) for a in base_alpha if a <= self.alpha_max]
        if len(self.alpha_set) == 0:
            # safe fallback respecting aliasing
            self.alpha_set = [0.9 * self.alpha_max]

        # deterministic input permutation for obfuscation
        rng_perm = np.random.default_rng(self.perm_seed)
        self.perm: np.ndarray = rng_perm.permutation(80)

        # Build the bank (deterministic given seeds)
        (
            self._G_bank,
            self._gate_types,
            self._leaps,
        ) = self._build_bank()

        # Dither for obfuscation with bounded Fro norm
        if self.obfuscate and self.obf_epsilon > 0.0:
            self._G_bank = self._apply_dither(self._G_bank, self.obf_epsilon, seed=self.bank_seed + 17)

        # Mode I pruning (dataset-independent) to select active rows
        self._active_rows: List[int] = self._leverage_prune(
            G=self._G_bank,
            gate_types=self._gate_types,
            r_target=self.r_prune,
            p=self.oversample_p,
            sample_factor=self.sample_factor,
            seed=self.bank_seed + 23,
        )

        # Prepare schedule based on n_qubits
        self._prepare_schedule()

    # -------------------------------------------------------------------------
    # Core quantum circuit implementation
    # -------------------------------------------------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Permute inputs deterministically for obfuscation
        x_perm = np.asarray(x, dtype=float)[self.perm]

        # Compute all angles for active rows at once: phi = 2*pi * G_active @ x_perm
        phi_vec = 2.0 * np.pi * (self._G_active @ x_perm)

        # Apply per-layer schedule
        for layer in self._layers:
            # Single-qubit sandwiches first (do not affect two-qubit micro-step bound)
            for r in layer["single_rows"]:
                idx = self._row_to_active_idx[r]
                phi = float(phi_vec[idx])
                q = int(self._q_of_row[r])
                qml.RY(phi=self.ry_tilt_scale * phi, wires=q)
                qml.RX(phi=phi, wires=q)
                qml.RZ(phi=self.rz_scale * phi, wires=q)
                qml.RX(phi=self.rx2_scale * phi, wires=q)

            # Two-qubit encoders scheduled by greedy coloring (micro-steps)
            for color_group in layer["microsteps"]:
                for r in color_group:
                    idx = self._row_to_active_idx[r]
                    phi = float(phi_vec[idx])
                    q0 = int(self._q_of_row[r])
                    q1 = int(self._q_partner_of_row[r])
                    gtype = self._gate_types[r]
                    if gtype == "ryy":
                        qml.IsingYY(phi=phi, wires=[q0, q1])
                    elif gtype == "rxx":
                        qml.IsingXX(phi=phi, wires=[q0, q1])
                    else:  # "rzz"
                        qml.IsingZZ(phi=phi, wires=[q0, q1])

    # -------------------------------------------------------------------------
    # Bank construction and utilities
    # -------------------------------------------------------------------------
    def _build_bank(self) -> Tuple[np.ndarray, List[str], List[int]]:
        """Construct deterministic generator bank G_bank and per-row metadata.

        Returns:
            Tuple of (G_bank[B,80], gate_types[B], leaps[B]).
        """
        B = 80 * self.m
        G_int = np.zeros((B, 80), dtype=int)
        gate_types: List[str] = ["single"] * B
        leaps: List[int] = [0] * B

        # Long-range and local leaps (independent of n); odd choices avoid multiples of even n
        long_leaps = [3, 5, 7, 9, 13, 15]
        zz_leaps = [1, 2]

        # Deterministic assignments by row index
        for r in range(B):
            # gate type cycling: 0-single,1-ryy,2-rxx,3-rzz
            t = r % 4
            if t == 0:
                gate_types[r] = "single"
            elif t == 1:
                gate_types[r] = "ryy"
                leaps[r] = long_leaps[(r // 4) % len(long_leaps)]
            elif t == 2:
                gate_types[r] = "rxx"
                leaps[r] = long_leaps[(r // 4 + 2) % len(long_leaps)]
            else:
                gate_types[r] = "rzz"
                leaps[r] = zz_leaps[(r // 4) % len(zz_leaps)]

            # Per-row alpha (L1 bound) with aliasing safety
            a = self.alpha_set[(7 * r + 3) % len(self.alpha_set)]
            # integer magnitude per nonzero so that L1 <= a
            mag = max(1, int(np.floor(a * self.Q / self.k_nonzero)))

            # Deterministic sparse support (pseudo-arithmetic progression)
            base = (37 * r + 11) % 80
            step = 2 * (r % 20) + 1  # odd step
            used = set()
            for j in range(self.k_nonzero):
                idx = (base + j * step) % 80
                # ensure uniqueness if step cycles too fast
                if idx in used:
                    idx = (idx + (2 * j + 1)) % 80
                used.add(idx)
                sgn = 1 if ((r >> (j % 8)) & 1) else -1
                G_int[r, idx] += sgn * mag

        G_bank = G_int.astype(float) / float(self.Q)
        return G_bank, gate_types, leaps

    def _apply_dither(self, G: np.ndarray, eps: float, seed: int) -> np.ndarray:
        """Add tiny obfuscation dither with Frobenius norm <= eps."""
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(size=G.shape)
        nrm = np.linalg.norm(noise)
        if nrm == 0.0:
            return G
        dlt = (eps / nrm) * noise
        return G + dlt

    def _leverage_prune(
        self,
        G: np.ndarray,
        gate_types: List[str],
        r_target: int,
        p: int,
        sample_factor: float,
        seed: int,
    ) -> List[int]:
        """Randomized range finder + leverage-score sampling with stratification by gate type.

        Returns:
            List of selected row indices of length r_target.
        """
        B, d = G.shape
        r_eff = min(r_target, min(B, d + p))
        rng = np.random.default_rng(seed)

        # Randomized range finder
        Omega = rng.standard_normal(size=(d, r_target + p))
        Y = G @ Omega  # (B, r+p)
        Q, _ = np.linalg.qr(Y, mode="reduced")  # (B, r+p)
        Bp = Q.T @ G  # ((r+p), 80)
        U_tilde, _, _ = np.linalg.svd(Bp, full_matrices=False)
        r_use = min(r_target, U_tilde.shape[1])
        U_hat = Q @ U_tilde[:, :r_use]  # (B, r_use)
        # Row leverage scores
        lev = np.sum(U_hat * U_hat, axis=1) / float(r_use)
        lev = np.maximum(lev, 0.0)
        if lev.sum() <= 0.0:
            lev = np.ones(B, dtype=float) / float(B)
        else:
            lev = lev / lev.sum()

        # Type stratification
        types = ["single", "ryy", "rxx", "rzz"]
        idx_by_type: Dict[str, List[int]] = {t: [] for t in types}
        for i, t in enumerate(gate_types):
            idx_by_type[t].append(i)

        # Target counts per type proportional to bank composition
        total_counts = {t: len(idx_by_type[t]) for t in types}
        total = float(sum(total_counts.values()))
        prop = {t: (total_counts[t] / total if total > 0 else 0.0) for t in types}
        raw = {t: prop[t] * r_target for t in types}
        tgt = {t: int(np.floor(raw[t])) for t in types}
        # adjust rounding to hit exactly r_target
        while sum(tgt.values()) < r_target:
            t_best = max(types, key=lambda tt: (raw[tt] - tgt[tt]))
            tgt[t_best] += 1
        while sum(tgt.values()) > r_target:
            t_worst = min(types, key=lambda tt: (raw[tt] - tgt[tt]))
            if tgt[t_worst] > 0:
                tgt[t_worst] -= 1
            else:
                break

        # Sample s = sample_factor * tgt[t] with replacement per type
        selected: set = set()
        for t in types:
            rows_t = idx_by_type[t]
            if len(rows_t) == 0 or tgt[t] == 0:
                continue
            s_t = max(tgt[t], int(np.ceil(sample_factor * tgt[t])))
            p_t = lev[rows_t]
            if p_t.sum() <= 0:
                p_t = np.ones(len(rows_t)) / float(len(rows_t))
            else:
                p_t = p_t / p_t.sum()
            samp = rng.choice(rows_t, size=s_t, replace=True, p=p_t)
            selected.update(int(i) for i in samp)

        # Deterministic topping-up by highest leverage per type to reach exact tgt
        sel_by_type: Dict[str, List[int]] = {t: [] for t in types}
        for i in selected:
            sel_by_type[gate_types[i]].append(i)
        needed = {t: max(0, tgt[t] - len(sel_by_type[t])) for t in types}

        # Candidates sorted by leverage per type
        cand_by_type: Dict[str, List[int]] = {}
        for t in types:
            rows_t = idx_by_type[t]
            rows_sorted = sorted(rows_t, key=lambda i: lev[i], reverse=True)
            cand_by_type[t] = [i for i in rows_sorted if i not in selected]

        for t in types:
            k_need = needed[t]
            if k_need <= 0:
                continue
            take = cand_by_type[t][:k_need]
            selected.update(take)

        # If still off due to edge cases, globally top-up by leverage
        if len(selected) < r_target:
            remaining = [i for i in range(B) if i not in selected]
            rem_sorted = sorted(remaining, key=lambda i: lev[i], reverse=True)
            selected.update(rem_sorted[: (r_target - len(selected))])

        # If overshoot, trim lowest leverage from over-represented types
        if len(selected) > r_target:
            sel_list = list(selected)
            sel_sorted = sorted(sel_list, key=lambda i: lev[i], reverse=True)
            selected = set(sel_sorted[:r_target])

        active_rows = sorted(list(selected))
        return active_rows

    def _prepare_schedule(self) -> None:
        """Precompute per-row wires, active matrix, and per-layer schedule with coloring."""
        n = self.n_qubits
        T_cap = max(1, n // 2)

        # Active matrix and index mapping
        self._G_active = self._G_bank[self._active_rows, :]
        self._row_to_active_idx: Dict[int, int] = {r: k for k, r in enumerate(self._active_rows)}

        # Per-row primary wire and partner resolved w.r.t. n
        self._q_of_row: Dict[int, int] = {}
        self._q_partner_of_row: Dict[int, int] = {}

        for r in self._active_rows:
            q0 = r % n
            self._q_of_row[r] = q0
            if self._gate_types[r] in ("ryy", "rxx", "rzz"):
                d = self._leaps[r]
                d_mod = d % n
                if d_mod == 0:
                    d_mod = 1  # guard against self-pairing
                q1 = (q0 + d_mod) % n
                if q1 == q0:
                    q1 = (q0 + 1) % n  # final guard
                self._q_partner_of_row[r] = q1
            else:
                self._q_partner_of_row[r] = q0

        # Build layers by greedy tiling with two-qubit cap
        layers: List[Dict] = []
        cur_layer = {"single_rows": [], "two_rows": []}
        two_count = 0
        for r in self._active_rows:
            gt = self._gate_types[r]
            if gt in ("ryy", "rxx", "rzz"):
                if two_count >= T_cap:
                    # finalize current layer
                    layers.append(cur_layer)
                    cur_layer = {"single_rows": [], "two_rows": []}
                    two_count = 0
                cur_layer["two_rows"].append(r)
                two_count += 1
            else:
                cur_layer["single_rows"].append(r)
        if len(cur_layer["single_rows"]) > 0 or len(cur_layer["two_rows"]) > 0:
            layers.append(cur_layer)

        # For each layer, build conflict graph among two_rows and greedy-color it
        self._layers: List[Dict] = []
        for L in layers:
            two_rows = L["two_rows"]
            # Build adjacency
            adj: Dict[int, set] = {i: set() for i in range(len(two_rows))}
            for i in range(len(two_rows)):
                ri = two_rows[i]
                ui = self._q_of_row[ri]
                vi = self._q_partner_of_row[ri]
                for j in range(i + 1, len(two_rows)):
                    rj = two_rows[j]
                    uj = self._q_of_row[rj]
                    vj = self._q_partner_of_row[rj]
                    # conflict if share any endpoint
                    if (ui == uj) or (ui == vj) or (vi == uj) or (vi == vj):
                        adj[i].add(j)
                        adj[j].add(i)
            colors = self._greedy_vertex_coloring(adj)
            # group by color to form micro-steps
            max_color = -1 if len(colors) == 0 else max(colors)
            microsteps: List[List[int]] = [[] for _ in range(max_color + 1)]
            for idx, c in enumerate(colors):
                microsteps[c].append(two_rows[idx])

            self._layers.append(
                {
                    "single_rows": L["single_rows"],
                    "microsteps": microsteps,
                }
            )

    @staticmethod
    def _greedy_vertex_coloring(adj: Dict[int, set]) -> List[int]:
        """Greedy vertex coloring of an undirected graph represented by adjacency sets.
        Returns a color list aligned with node indices 0..N-1.
        """
        N = len(adj)
        if N == 0:
            return []
        degrees = {i: len(adj[i]) for i in range(N)}
        order = sorted(range(N), key=lambda i: (-degrees[i], i))
        color_of: Dict[int, int] = {}
        for v in order:
            used = {color_of[u] for u in adj[v] if u in color_of}
            c = 0
            while c in used:
                c += 1
            color_of[v] = c
        return [color_of[i] for i in range(N)]
