import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple, Optional, Set


class LinALTPassV3FeatureMap(BaseFeatureMap):
    """Lin-ALT-Pass v3: Commutator-aware prune-certified linear pass-alternating long-range axis.

    - Bank of linear generators G (rows -> gate encoders) with rationalized coefficients.
    - Deterministic input permutation + optional tiny dither (obfuscation-safe).
    - Commutation-aware cluster pruning with SVD energy target and a computable certificate.
    - Conflict scheduling with greedy coloring; n-agnostic (any n_qubits).
    """

    def __init__(
        self,
        n_qubits: int,
        m: int = 8,  # bank multiplicity, controls rows B = 80*m
        Q: int = 103,  # rational denominator for coefficients
        k_nonzero: int = 6,  # nonzeros per row in G
        eta: float = 1e-3,  # aliasing margin so |c^T x| <= 1-eta
        alpha_single: float = 1.0,  # L1 cap for single-qubit rows (pre-clamp by 1-eta)
        alpha_lr: float = 1.33,  # L1 cap for long-range two-qubit rows (pre-clamp)
        # pruning and certification controls
        svd_energy_tau: float = 0.999,  # column-space energy target to set rank r
        row_energy_tau: float = 0.995,  # target kept row energy at cluster granularity
        cert_tol: float = 1e-3,  # certificate tolerance C_max on calibration set
        n_cal: int = 256,  # calibration samples for certificate and penalties
        comm_penalty_lambda: float = 0.0,  # optional commutation penalty weight
        # obfuscation and determinism
        perm_seed: int = 2027,
        bank_seed: int = 4242,
        obfuscate: bool = True,
        obf_epsilon: float = 1e-8,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.m: int = int(m)
        self.Q: int = int(Q)
        self.k_nonzero: int = int(k_nonzero)
        self.eta: float = float(eta)
        self.alpha_single: float = float(alpha_single)
        self.alpha_lr: float = float(alpha_lr)
        self.alpha_cap_single: float = min(1.0 - self.eta, self.alpha_single)
        self.alpha_cap_lr: float = min(1.0 - self.eta, self.alpha_lr)
        self.svd_energy_tau: float = float(svd_energy_tau)
        self.row_energy_tau_init: float = float(row_energy_tau)
        self.cert_tol: float = float(cert_tol)
        self.n_cal: int = int(n_cal)
        self.comm_penalty_lambda: float = float(comm_penalty_lambda)
        self.perm_seed: int = int(perm_seed)
        self.bank_seed: int = int(bank_seed)
        self.obfuscate: bool = bool(obfuscate)
        self.obf_epsilon: float = float(obf_epsilon)

        # deterministic input permutation
        rng_perm = np.random.default_rng(self.perm_seed)
        self.perm: np.ndarray = rng_perm.permutation(80)

        # build generator bank (device-agnostic metadata)
        (
            self._G_bank,
            self._gate_types,  # 'single','xx','yy','zz'
            self._leaps,
        ) = self._build_bank()

        # tiny obfuscation dither
        if self.obfuscate and self.obf_epsilon > 0.0:
            self._G_bank = self._apply_dither(self._G_bank, self.obf_epsilon, seed=self.bank_seed + 7)

        # map rows to device wires and build Pauli words for commutation logic
        self._q_of_row: Dict[int, int] = {}
        self._q_partner_of_row: Dict[int, int] = {}
        self._pauli_word: Dict[int, Dict[int, str]] = {}
        self._map_rows_to_wires_and_words()

        # pruning with commuting clusters and certification
        self._active_rows: List[int] = self._commutation_aware_prune()

        # finalize active matrix and schedule
        self._G_active: np.ndarray = self._G_bank[self._active_rows, :]
        self._row_to_active_idx: Dict[int, int] = {r: i for i, r in enumerate(self._active_rows)}
        self._prepare_schedule()

    # ----------------------------------------------------------------------------------
    # Quantum circuit
    # ----------------------------------------------------------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample of MNIST image data, decomposed to 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x_perm = np.asarray(x, dtype=float)[self.perm]
        # linear angles for active rows
        phi_vec = 2.0 * np.pi * (self._G_active @ x_perm)

        for layer in self._layers:
            # single-qubit encoders: simple RX with linear angle
            for r in layer["single_rows"]:
                idx = self._row_to_active_idx[r]
                phi = float(phi_vec[idx])
                q = int(self._q_of_row[r])
                qml.RX(phi=phi, wires=q)
            # two-qubit encoders in conflict-free micro-steps
            for color_group in layer["microsteps"]:
                for r in color_group:
                    idx = self._row_to_active_idx[r]
                    phi = float(phi_vec[idx])
                    q0 = int(self._q_of_row[r])
                    q1 = int(self._q_partner_of_row[r])
                    gtype = self._gate_types[r]
                    if gtype == "xx":
                        qml.IsingXX(phi=phi, wires=[q0, q1])
                    elif gtype == "yy":
                        qml.IsingYY(phi=phi, wires=[q0, q1])
                    else:  # 'zz'
                        qml.IsingZZ(phi=phi, wires=[q0, q1])

    # ----------------------------------------------------------------------------------
    # Bank construction
    # ----------------------------------------------------------------------------------
    def _build_bank(self) -> Tuple[np.ndarray, List[str], List[int]]:
        """Construct deterministic generator bank G_bank and metadata.

        Returns:
            (G_bank[B,80], gate_types[B], leaps[B])
        """
        B = 80 * self.m
        G = np.zeros((B, 80), dtype=float)
        gate_types: List[str] = ["single"] * B
        leaps: List[int] = [0] * B

        # leap pools (device-agnostic): odd long-range and local ZZ
        long_leaps = [3, 5, 7, 9, 11, 13]
        zz_leaps = [1, 2]

        rng = np.random.default_rng(self.bank_seed)

        for r in range(B):
            t = r % 4  # 0-single,1-xx,2-yy,3-zz
            if t == 0:
                gate_types[r] = "single"
            elif t == 1:
                gate_types[r] = "xx"
                leaps[r] = long_leaps[(r // 4) % len(long_leaps)]
            elif t == 2:
                gate_types[r] = "yy"
                leaps[r] = long_leaps[(r // 4 + 2) % len(long_leaps)]
            else:
                gate_types[r] = "zz"
                leaps[r] = zz_leaps[(r // 4) % len(zz_leaps)]

            # choose per-row L1 cap respecting aliasing margin
            L1_cap = self.alpha_cap_single if gate_types[r] == "single" else self.alpha_cap_lr
            # integer magnitude per nonzero so L1 <= L1_cap
            int_mag = max(1, int(np.floor(L1_cap * self.Q / self.k_nonzero)))
            mag = int_mag / float(self.Q)

            # deterministic sparse support via arithmetic progression + fallback shift
            base = (37 * r + 11) % 80
            step = 2 * (r % 19) + 1  # odd step
            used: Set[int] = set()
            for j in range(self.k_nonzero):
                idx = (base + j * step) % 80
                if idx in used:
                    idx = (idx + (2 * j + 1)) % 80
                used.add(idx)
                sgn = 1.0 if ((r >> (j % 8)) & 1) else -1.0
                G[r, idx] += sgn * mag

        return G, gate_types, leaps

    def _apply_dither(self, G: np.ndarray, eps: float, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(size=G.shape)
        nrm = np.linalg.norm(noise)
        if nrm == 0.0:
            return G
        return G + (eps / nrm) * noise

    # ----------------------------------------------------------------------------------
    # Wiring and Pauli words
    # ----------------------------------------------------------------------------------
    def _map_rows_to_wires_and_words(self) -> None:
        n = self.n_qubits
        for r in range(self._G_bank.shape[0]):
            q0 = r % n
            self._q_of_row[r] = q0
            gtype = self._gate_types[r]
            if gtype in ("xx", "yy", "zz"):
                d = self._leaps[r] % n
                if d == 0:
                    d = 1
                q1 = (q0 + d) % n
                if q1 == q0:
                    q1 = (q0 + 1) % n
                self._q_partner_of_row[r] = q1
            else:
                self._q_partner_of_row[r] = q0
            # sparse Pauli word representation for commutation checks
            pw: Dict[int, str] = {}
            if gtype == "single":
                pw[q0] = "X"  # represent single-qubit encoder by X on its wire
            elif gtype == "xx":
                pw[q0] = "X"; pw[self._q_partner_of_row[r]] = "X"
            elif gtype == "yy":
                pw[q0] = "Y"; pw[self._q_partner_of_row[r]] = "Y"
            else:  # 'zz'
                pw[q0] = "Z"; pw[self._q_partner_of_row[r]] = "Z"
            self._pauli_word[r] = pw

    # ----------------------------------------------------------------------------------
    # Pruning with commuting clusters and certificate
    # ----------------------------------------------------------------------------------
    def _commutation_aware_prune(self) -> List[int]:
        G = self._G_bank
        B, d = G.shape
        # SVD to determine rank r by column-space energy
        U, s, Vt = np.linalg.svd(G, full_matrices=False)
        s2 = s * s
        cum = np.cumsum(s2) / np.sum(s2) if np.sum(s2) > 0 else np.zeros_like(s2)
        r_dim = int(np.searchsorted(cum, self.svd_energy_tau) + 1)
        r_dim = max(1, min(r_dim, Vt.shape[0]))
        V_r = Vt[:r_dim, :].T  # (d, r)
        proj = G @ V_r  # (B, r)
        row_energy = np.sum(proj * proj, axis=1)  # alpha_proj^2 per row
        total_row_energy = float(np.sum(row_energy)) if np.sum(row_energy) > 0 else 1.0

        # Build anticommute indicator for cluster construction
        anti_adj = self._build_anticommute_matrix(B)

        # Greedy commuting clusters
        clusters = self._build_commuting_clusters(anti_adj)

        # Cluster-level selection by energy
        tau = float(self.row_energy_tau_init)
        kept_rows: Set[int] = self._select_clusters_by_energy(clusters, row_energy, total_row_energy, tau)

        # Certificate-based escalation loop using calibration samples
        rng = np.random.default_rng(self.bank_seed + 101)
        X_cal = rng.uniform(low=0.0, high=1.0, size=(self.n_cal, 80))
        C_max = self._certificate_bound(X_cal, kept_rows, anti_adj)
        while C_max > self.cert_tol and tau < 0.9999:
            tau = min(0.9999, tau + 0.001)
            kept_rows = self._select_clusters_by_energy(clusters, row_energy, total_row_energy, tau)
            C_max = self._certificate_bound(X_cal, kept_rows, anti_adj)

        if len(kept_rows) == 0:
            # safety fallback: keep the highest-energy cluster
            kept_rows = self._select_clusters_by_energy(clusters, row_energy, total_row_energy, tau=0.0)

        active_rows = sorted(list(kept_rows))
        return active_rows

    def _build_anticommute_matrix(self, B: int) -> np.ndarray:
        anti = np.zeros((B, B), dtype=bool)
        for i in range(B):
            wi = self._pauli_word[i]
            supp_i = set(wi.keys())
            for j in range(i + 1, B):
                wj = self._pauli_word[j]
                supp_j = set(wj.keys())
                inter = supp_i & supp_j
                if not inter:
                    # disjoint => commute (anti=False)
                    continue
                # anticommute iff number of differing non-I overlaps is odd
                diff = 0
                for q in inter:
                    if wi[q] != wj[q]:
                        diff += 1
                ac = (diff % 2 == 1)
                anti[i, j] = ac
                anti[j, i] = ac
        np.fill_diagonal(anti, False)
        return anti

    def _build_commuting_clusters(self, anti_adj: np.ndarray) -> List[List[int]]:
        B = anti_adj.shape[0]
        unassigned: Set[int] = set(range(B))
        anti_deg = np.sum(anti_adj, axis=1)
        order = list(range(B))
        order.sort(key=lambda i: (anti_deg[i], i))  # start from low anti-degree
        clusters: List[List[int]] = []
        for v in order:
            if v not in unassigned:
                continue
            cluster = [v]
            unassigned.remove(v)
            # try to add nodes commuting with all in cluster
            candidates = [u for u in order if u in unassigned]
            for u in candidates:
                if all(not anti_adj[u, w] for w in cluster):
                    cluster.append(u)
                    unassigned.remove(u)
            clusters.append(cluster)
        return clusters

    def _select_clusters_by_energy(
        self,
        clusters: List[List[int]],
        row_energy: np.ndarray,
        total_row_energy: float,
        tau: float,
    ) -> Set[int]:
        # score clusters by sum of row energies (optionally add commutation penalty later)
        cl_scores: List[Tuple[float, int]] = []
        for ci, cl in enumerate(clusters):
            e = float(np.sum(row_energy[cl]))
            cl_scores.append((e, ci))
        cl_scores.sort(key=lambda t: (-t[0], t[1]))
        kept_rows: Set[int] = set()
        cum = 0.0
        for e, ci in cl_scores:
            if total_row_energy > 0 and cum / total_row_energy >= tau:
                break
            kept_rows.update(clusters[ci])
            cum += e
        return kept_rows

    def _certificate_bound(
        self,
        X_cal: np.ndarray,
        kept_rows: Set[int],
        anti_adj: np.ndarray,
    ) -> float:
        G = self._G_bank
        B = G.shape[0]
        kept_idx = sorted(list(kept_rows))
        rem_idx = sorted([i for i in range(B) if i not in kept_rows])
        if len(rem_idx) == 0:
            return 0.0
        # angles for calibration set
        Theta = 2.0 * np.pi * (G @ X_cal.T)  # (B, N)
        t_kept = np.abs(Theta[kept_idx, :])  # (K, N)
        t_rem = np.abs(Theta[rem_idx, :])    # (R, N)
        # norms
        Hr = 0.5 * np.sum(t_kept, axis=0)  # (N,)
        dH = 0.5 * np.sum(t_rem, axis=0)   # (N,)
        # commutator bound term: 0.5 * sum_j sum_i |theta_j theta_i| delta_anti(j,i)
        if len(kept_idx) > 0:
            A_KR = anti_adj[np.ix_(kept_idx, rem_idx)].astype(float)  # (K, R)
            M = A_KR @ t_rem  # (K, N)
            comm_term = 0.5 * np.sum(t_kept * M, axis=0)  # (N,)
        else:
            comm_term = np.zeros(X_cal.shape[0], dtype=float)
        # remainder bound
        rem_term = 0.5 * dH * (np.exp(2.0 * Hr) - 1.0 - 2.0 * Hr)
        C = dH + 0.5 * comm_term + rem_term
        return float(np.max(C))

    # ----------------------------------------------------------------------------------
    # Scheduling (tiling + greedy coloring per layer)
    # ----------------------------------------------------------------------------------
    def _prepare_schedule(self) -> None:
        n = self.n_qubits
        T_cap = max(1, n // 2)
        layers: List[Dict] = []
        cur_layer = {"single_rows": [], "two_rows": []}
        two_count = 0
        for r in self._active_rows:
            gt = self._gate_types[r]
            if gt in ("xx", "yy", "zz"):
                if two_count >= T_cap:
                    layers.append(cur_layer)
                    cur_layer = {"single_rows": [], "two_rows": []}
                    two_count = 0
                cur_layer["two_rows"].append(r)
                two_count += 1
            else:
                cur_layer["single_rows"].append(r)
        if len(cur_layer["single_rows"]) > 0 or len(cur_layer["two_rows"]) > 0:
            layers.append(cur_layer)

        # color each layer's two-qubit conflict graph
        self._layers: List[Dict] = []
        for L in layers:
            two_rows = L["two_rows"]
            adj: Dict[int, set] = {i: set() for i in range(len(two_rows))}
            for i in range(len(two_rows)):
                ri = two_rows[i]
                ui = self._q_of_row[ri]
                vi = self._q_partner_of_row[ri]
                for j in range(i + 1, len(two_rows)):
                    rj = two_rows[j]
                    uj = self._q_of_row[rj]
                    vj = self._q_partner_of_row[rj]
                    if (ui == uj) or (ui == vj) or (vi == uj) or (vi == vj):
                        adj[i].add(j)
                        adj[j].add(i)
            colors = self._greedy_vertex_coloring(adj)
            max_color = -1 if len(colors) == 0 else max(colors)
            microsteps: List[List[int]] = [[] for _ in range(max_color + 1)]
            for idx, c in enumerate(colors):
                microsteps[c].append(two_rows[idx])
            self._layers.append({"single_rows": L["single_rows"], "microsteps": microsteps})

    @staticmethod
    def _greedy_vertex_coloring(adj: Dict[int, set]) -> List[int]:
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
