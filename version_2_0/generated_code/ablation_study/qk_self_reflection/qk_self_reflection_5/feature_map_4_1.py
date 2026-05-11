import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Dict, List, Tuple, Optional
import pennylane as qml
import functools
import itertools


class GEncoreFeatureMap(BaseFeatureMap):
    """G-ENCORE: Gray-Echoed Non-Commuting RZX/RYZ with Local-Contrast Rows and Elevated Angle Budget.

    Deterministic, device-agnostic feature map with:
    - Per-layer pre/post single-qubit uploads with Gray schedule and Clifford twirl
    - Echoed non-commuting 2-qubit blocks per entangling edge: CZ · RZX · RYZ · CZ
    - Deterministic linear projection pool with L1 normalization and incoherence pruning
    - Walsh-Hadamard sign masks per layer
    - Ring-chord entanglement with co-prime tiling

    Notes:
    - All angles are linear in x; no measurements are performed in the feature_map.
    - Implementation is qubit-count agnostic and works for any n_qubits.
    - Defaults target small-data stability (n_qubits=10 typical), with an optional deterministic
      proxy diagnostic selecting amplitude presets and depth.
    """

    def __init__(
        self,
        n_qubits: int,
        *,
        layers: Optional[int] = None,
        use_proxy_diagnostics: bool = True,
        # structural and coverage parameters
        pool_T_multiplier: int = 6,
        coverage_min: int = 3,
        mu_max: float = 0.20,
        reupload_period: int = 2,
        use_depth_saving_rule: bool = False,
        # normalization/angle policies
        theta_max_scale: float = 0.95,
        tau_l1_factor: float = 0.5,
        multiplier_scale: float = 1.0,
        # proxy diagnostic thresholds
        r_eff_ratio_thresh: float = 0.6,
        kappa_thresh: float = 1.0e4,
        diag_sample_count: int = 12,
        seed: int = 1337,
    ) -> None:
        """Initialize the G-ENCORE feature map class.

        Args:
            n_qubits (int): number of qubits
            layers (Optional[int], optional): force number of layers; if None, chosen deterministically
                via proxy diagnostics between conservative (2) and aggressive (3). Defaults to None.
            use_proxy_diagnostics (bool, optional): enable deterministic proxy diagnostic to pick
                amplitude preset and possibly downscale. Defaults to True.
            pool_T_multiplier (int, optional): pool size multiplier M >= d * T. Defaults to 6.
            coverage_min (int, optional): per-coordinate minimum coverage in pool. Defaults to 3.
            mu_max (float, optional): incoherence cap for projections. Defaults to 0.20.
            reupload_period (int, optional): deterministic re-upload period R_repeat. Defaults to 2.
            use_depth_saving_rule (bool, optional): enable deterministic depth-saving CZ collapse rule.
                Defaults to False.
            theta_max_scale (float, optional): cap factor for max angles (fraction of pi). Defaults to 0.95.
            tau_l1_factor (float, optional): L1 clip threshold as fraction of d (tau_L1 = tau_l1_factor*d).
                Defaults to 0.5.
            multiplier_scale (float, optional): global scale on angle multipliers. Defaults to 1.0.
            r_eff_ratio_thresh (float, optional): effective-rank ratio threshold for aggressive preset.
                Defaults to 0.6.
            kappa_thresh (float, optional): condition number threshold for aggressive preset.
                Defaults to 1.0e4.
            diag_sample_count (int, optional): number of points in deterministic sample set S for diagnostics.
                Defaults to 12.
            seed (int, optional): base deterministic seed. Defaults to 1337.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        self.n_qubits: int = n_qubits
        self.forced_layers: Optional[int] = layers
        self.use_proxy_diagnostics: bool = use_proxy_diagnostics
        self.pool_T_multiplier: int = max(3, int(pool_T_multiplier))
        self.coverage_min: int = max(1, int(coverage_min))
        self.mu_max: float = float(mu_max)
        self.reupload_period: int = max(1, int(reupload_period))
        self.use_depth_saving_rule: bool = bool(use_depth_saving_rule)
        self.theta_max_scale: float = float(theta_max_scale)
        self.tau_l1_factor: float = float(tau_l1_factor)
        self.multiplier_scale: float = float(multiplier_scale)
        self.r_eff_ratio_thresh: float = float(r_eff_ratio_thresh)
        self.kappa_thresh: float = float(kappa_thresh)
        self.diag_sample_count: int = max(6, int(diag_sample_count))
        self.seed: int = int(seed)

        # presets (in radians); conservative L=2, aggressive L=3
        self._presets = {
            2: {
                "alpha": np.array([0.40 * np.pi, 0.34 * np.pi], dtype=float),
                "beta": np.array([0.36 * np.pi, 0.30 * np.pi], dtype=float),
                "gamma1": np.array([0.26 * np.pi, 0.22 * np.pi], dtype=float),
                "gamma2": np.array([0.24 * np.pi, 0.20 * np.pi], dtype=float),
            },
            3: {
                "alpha": np.array([0.45 * np.pi, 0.38 * np.pi, 0.32 * np.pi], dtype=float),
                "beta": np.array([0.40 * np.pi, 0.34 * np.pi, 0.28 * np.pi], dtype=float),
                "gamma1": np.array([0.30 * np.pi, 0.26 * np.pi, 0.24 * np.pi], dtype=float),
                "gamma2": np.array([0.28 * np.pi, 0.24 * np.pi, 0.22 * np.pi], dtype=float),
            },
        }

        # cache per input dimension d
        self._cache: Dict[int, Dict[str, object]] = {}

    # -----------------------------
    # Helpers: deterministic math
    # -----------------------------
    @staticmethod
    def _next_power_of_two(n: int) -> int:
        k = 1
        while k < n:
            k <<= 1
        return k

    def _hadamard(self, m: int) -> np.ndarray:
        """Deterministic Sylvester-type Walsh-Hadamard (m must be power of two)."""
        assert m > 0 and ((m & (m - 1)) == 0)
        H = np.array([[1]], dtype=int)
        while H.shape[0] < m:
            H = np.block([[H, H], [H, -H]])
        return H

    def _greedy_hadamard_rows(self, m: int, k: int) -> np.ndarray:
        """Pick k Walsh rows with large pairwise Hamming distance deterministically."""
        H = self._hadamard(m)
        # skip the all-ones row (index 0); start from index 1
        candidates = list(range(1, m))
        chosen = []
        # seed choice
        if candidates:
            chosen.append(candidates.pop(0))
        # greedy selection by maximizing min Hamming distance to chosen set
        def hamming(u, v):
            return int((u != v).sum())
        while len(chosen) < k and candidates:
            best_idx = None
            best_score = -1
            for idx in candidates:
                v = H[idx, :]
                score = min(hamming(v, H[c, :]) for c in chosen)
                if score > best_score:
                    best_score = score
                    best_idx = idx
            chosen.append(best_idx)
            candidates.remove(best_idx)
        masks = H[chosen, :]
        return masks

    def _det_seed_rng(self, salt: int) -> np.random.RandomState:
        return np.random.RandomState(self.seed + 131071 * salt + 911)

    def _build_local_rows(self, d: int) -> List[np.ndarray]:
        rows: List[np.ndarray] = []
        # multi-scale boxcar windows and local contrasts
        win_sizes = [max(1, d // 8), max(2, d // 4), max(4, d // 2)]
        for w in win_sizes:
            step = max(1, w // 2)
            for start in range(0, d, step):
                r = np.zeros(d, dtype=float)
                end = min(d, start + w)
                if end > start:
                    r[start:end] = 1.0 / (end - start)
                    rows.append(r)
                # local contrast: forward difference within window
                if end - start >= 2:
                    rc = np.zeros(d, dtype=float)
                    mid = start + (end - start) // 2
                    rc[start:mid] = 1.0 / max(1, (mid - start))
                    rc[mid:end] = -1.0 / max(1, (end - mid))
                    rows.append(rc)
        # ensure per-coordinate coverage by adding coordinate spikes
        for k in range(d):
            r = np.zeros(d, dtype=float)
            r[k] = 1.0
            rows.append(r)
        # add pairwise contrasts to increase incoherence and coverage
        for k in range(0, d - 1, 2):
            r = np.zeros(d, dtype=float)
            r[k] = 0.5
            r[k + 1] = -0.5
            rows.append(r)
        return rows

    def _build_global_rows(self, d: int, count: int) -> List[np.ndarray]:
        rows: List[np.ndarray] = []
        # DCT-like low-frequency cosines
        K = max(1, min(count // 2, d // 2))
        idx = np.arange(d)
        for k in range(1, K + 1):
            r = np.cos(np.pi * (idx + 0.5) * k / d)
            r = r / (np.abs(r).sum() + 1e-12)
            rows.append(r)
        # chirp-like sequences
        rng = self._det_seed_rng(23)
        freqs = rng.choice(np.arange(1, max(2, d // 3)), size=max(1, count - K), replace=False)
        for f in freqs:
            phase = (idx / d) ** 2 * np.pi * f
            r = np.cos(phase)
            r = r / (np.abs(r).sum() + 1e-12)
            rows.append(r)
        return rows

    def _l1_norm_clip(self, r: np.ndarray, tau_l1: float) -> Tuple[np.ndarray, bool]:
        s = float(np.sum(np.abs(r)))
        clipped = False
        if s <= 1.0:
            return r.copy(), clipped
        scale = s
        if s > tau_l1:
            scale = tau_l1
            clipped = True
        return r / (scale + 1e-12), clipped

    def _greedy_incoherent_pool(self, R: List[np.ndarray], d: int, mu_max: float, M_target: int) -> np.ndarray:
        # Greedy selection enforcing incoherence |<ri, rj>| <= mu_max using L2-normalized rows
        L2 = [np.linalg.norm(r) + 1e-12 for r in R]
        order = np.argsort([-n for n in L2])  # start from largest norm
        selected: List[int] = []
        selected_rows: List[np.ndarray] = []
        for idx in order:
            r = R[idx].astype(float)
            r2 = r / (np.linalg.norm(r) + 1e-12)
            ok = True if not selected_rows else all(abs(float(np.dot(r2, s))) <= mu_max for s in selected_rows)
            if ok:
                selected.append(idx)
                selected_rows.append(r2)
                if len(selected_rows) >= M_target:
                    break
        # If not enough, relax and fill deterministically
        if len(selected_rows) < M_target:
            for idx in order:
                if idx in selected:
                    continue
                r = R[idx].astype(float)
                r2 = r / (np.linalg.norm(r) + 1e-12)
                selected_rows.append(r2)
                if len(selected_rows) >= M_target:
                    break
        return np.stack(selected_rows, axis=0)

    def _build_pool(self, d: int) -> Tuple[np.ndarray, np.ndarray]:
        # Build deterministic candidate rows
        locals_rows = self._build_local_rows(d)
        globals_rows = self._build_global_rows(d, count=max(d // 3, 8))
        R_raw: List[np.ndarray] = locals_rows + globals_rows
        # Ensure pool size
        M_target = max(d * self.pool_T_multiplier, len(R_raw))
        # Add deterministic pseudo-random sign rows to reach target
        rng = self._det_seed_rng(777)
        while len(R_raw) < M_target:
            signs = rng.choice([-1.0, 1.0], size=d)
            R_raw.append(signs / (np.abs(signs).sum() + 1e-12))
        # L1 normalization and clipping
        tau_l1 = self.tau_l1_factor * d
        R_norm: List[np.ndarray] = []
        for r in R_raw:
            rbar, _ = self._l1_norm_clip(r, tau_l1)
            R_norm.append(rbar)
        # Incoherence pruning/ordering
        R_pool = self._greedy_incoherent_pool(R_norm, d, self.mu_max, M_target)
        # Also return a boolean mask for clipped rows if needed (here not used further)
        clipped_mask = np.zeros(R_pool.shape[0], dtype=bool)
        return R_pool, clipped_mask

    def _choose_coprimes(self, M: int) -> Tuple[int, int, int]:
        # Choose co-prime (a, b) with M, b=1 is co-prime always; find odd a co-prime
        b = 1
        a = 2 * (M // 3) + 1
        def gcd(x, y):
            while y:
                x, y = y, x % y
            return x
        while gcd(a, M) != 1:
            a += 2
        c = 7 % M
        return a, b, c

    def _build_masks(self, d: int, L: int) -> np.ndarray:
        m = self._next_power_of_two(d)
        Hrows = self._greedy_hadamard_rows(m, L)
        masks = Hrows[:, :d].astype(float)
        # convert {+1,-1} to signs
        return masks

    def _axis_for(self, l: int, q: int) -> str:
        axes = ["X", "Y", "Z", "Y"]
        return axes[(l + q) % 4]

    def _axis_next_for(self, l: int, q: int) -> str:
        axes = ["X", "Y", "Z", "Y"]
        return axes[(l + q + 1) % 4]

    def _apply_axis_rot(self, axis: str, angle: float, wire: int) -> None:
        if axis == "X":
            qml.RX(phi=float(angle), wires=wire)
        elif axis == "Y":
            qml.RY(phi=float(angle), wires=wire)
        else:
            qml.RZ(phi=float(angle), wires=wire)

    def _entangler_edges(self, n: int, l: int) -> List[Tuple[int, int]]:
        # ring-chord distances
        dists = []
        dists.append(1)
        dists.append(max(1, n // 2))
        dists.append(max(1, n // 3))
        s = dists[l % len(dists)]
        # co-prime permutation factor
        p = 2 * l + 1
        def gcd(x, y):
            while y:
                x, y = y, x % y
            return x
        while gcd(p, n) != 1:
            p += 2
        offset = l % n
        edges = []
        for q in range(n):
            i = (p * q + offset) % n
            j = (i + s) % n
            if i != j:
                edges.append((i, j))
        # deduplicate undirected pairs deterministically by ordering
        seen = set()
        unique = []
        for (i, j) in edges:
            key = (min(i, j), max(i, j))
            if key not in seen:
                seen.add(key)
                unique.append((i, j))
        return unique

    def _RZZ(self, i: int, j: int, theta: float) -> None:
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=float(theta), wires=j)
        qml.CNOT(wires=[i, j])

    def _RZX(self, i: int, j: int, theta: float) -> None:
        qml.H(wires=j)
        self._RZZ(i, j, theta)
        qml.H(wires=j)

    def _RYZ(self, i: int, j: int, theta: float) -> None:
        # (SH on i), RZZ, then (HS† on i) adjoint at the end; here implement as pre/post around RZZ
        qml.S(wires=i)
        qml.H(wires=i)
        self._RZZ(i, j, theta)
        qml.H(wires=i)
        qml.adjoint(qml.S)(wires=i)

    def _twirl_T(self, l: int, wires: List[int]) -> None:
        for q in wires:
            if ((q + l) % 2) == 0:
                qml.H(wires=q)
            else:
                qml.H(wires=q)
                qml.adjoint(qml.S)(wires=q)

    def _twirl_T_dag(self, l: int, wires: List[int]) -> None:
        for q in wires:
            if ((q + l) % 2) == 0:
                qml.H(wires=q)
            else:
                qml.S(wires=q)
                qml.H(wires=q)

    def _proxy_diag_select(self, d: int, pool: np.ndarray, masks2: Dict[int, np.ndarray]) -> Tuple[int, Dict[str, np.ndarray]]:
        # Build deterministic sample set S in [0,1]^d
        S: List[np.ndarray] = []
        S.append(np.zeros(d, dtype=float))
        S.append(np.ones(d, dtype=float))
        S.append(np.full(d, 0.5, dtype=float))
        # low-discrepancy van der Corput-based points
        def vdc(n, base=2):
            v, denom = 0.0, 1.0
            while n:
                n, rem = divmod(n, base)
                denom *= base
                v += rem / denom
            return v
        for t in range(1, self.diag_sample_count - 3 + 1):
            u = np.array([vdc(t + k + 1, base=2 + (k % 3)) for k in range(d)], dtype=float)
            S.append(u)
        S = S[: self.diag_sample_count]

        # Build a proxy feature vector z(x) consisting of all angles (pre/post and pair angles)
        def make_angles(x: np.ndarray, L: int, preset: Dict[str, np.ndarray]) -> np.ndarray:
            alpha = preset["alpha"] * self.multiplier_scale
            beta = preset["beta"] * self.multiplier_scale
            gamma1 = preset["gamma1"] * self.multiplier_scale
            gamma2 = preset["gamma2"] * self.multiplier_scale
            a, b, c = self._choose_coprimes(pool.shape[0])
            # pre/post per qubit + two per edge
            components: List[float] = []
            for l in range(L):
                mask = masks2[l]
                for q in range(self.n_qubits):
                    idx_r = (a * l + b * q + c) % pool.shape[0]
                    idx_v = (a * ((l + self.reupload_period) % max(1, L)) + b * q + c) % pool.shape[0]
                    r = mask[:d] * pool[idx_r, :d]
                    v = mask[:d] * pool[idx_v, :d]
                    components.append(float(alpha[l] * float(np.dot(r, x))))
                    components.append(float(beta[l] * float(np.dot(v, x))))
                edges = self._entangler_edges(self.n_qubits, l)
                for e_idx, (i, j) in enumerate(edges):
                    idx_w1 = (a * l + b * (i + j) + c + 17) % pool.shape[0]
                    idx_w2 = (a * l + b * (i * 3 + j * 5) + c + 29) % pool.shape[0]
                    w1 = mask[:d] * pool[idx_w1, :d]
                    w2 = mask[:d] * pool[idx_w2, :d]
                    components.append(float(gamma1[l] * float(np.dot(w1, x))))
                    components.append(float(gamma2[l] * float(np.dot(w2, x))))
            return np.array(components, dtype=float)

        def gram_from_angles(L: int, preset: Dict[str, np.ndarray]) -> Tuple[float, float]:
            Z = [make_angles(x, L, preset) for x in S]
            Z = np.stack(Z, axis=0)
            G = Z @ Z.T
            tr = float(np.trace(G))
            tr2 = float(np.sum(G * G))
            r_eff = (tr * tr) / (tr2 + 1e-12)
            # simple stable condition estimate using eigenvalues via SVD of G
            try:
                s = np.linalg.svd(G, compute_uv=False)
                smax = float(np.max(s))
                smin = float(np.min(s)) + 1e-12
                kappa = smax / smin
            except Exception:
                kappa = float("inf")
            return r_eff, kappa

        # Evaluate both candidates
        choices = [2, 3]
        best_L = 2
        best_preset = self._presets[2]
        reff2, kap2 = gram_from_angles(2, self._presets[2])
        reff3, kap3 = gram_from_angles(3, self._presets[3])
        # relative to sample size
        N = len(S)
        if self.forced_layers in (2, 3):
            best_L = int(self.forced_layers)
            best_preset = self._presets[best_L]
        else:
            # choose aggressive if safe
            if (reff3 >= self.r_eff_ratio_thresh * N) and (kap3 <= self.kappa_thresh):
                best_L = 3
                best_preset = self._presets[3]
            else:
                best_L = 2
                best_preset = self._presets[2]
        # angle cap scaling if needed
        theta_max = self.theta_max_scale * np.pi
        scale = 1.0
        if max(best_preset["alpha"]).max() * self.multiplier_scale > theta_max or \
           max(best_preset["beta"]).max() * self.multiplier_scale > theta_max or \
           max(best_preset["gamma1"]).max() * self.multiplier_scale > theta_max or \
           max(best_preset["gamma2"]).max() * self.multiplier_scale > theta_max:
            scale = min(
                theta_max / (max(best_preset["alpha"]) + 1e-12),
                theta_max / (max(best_preset["beta"]) + 1e-12),
                theta_max / (max(best_preset["gamma1"]) + 1e-12),
                theta_max / (max(best_preset["gamma2"]) + 1e-12),
            )
        # if proxy indicates too peaked or ill-conditioned, downscale deterministically
        reff, kap = (reff2, kap2) if best_L == 2 else (reff3, kap3)
        if (reff < self.r_eff_ratio_thresh * N) or (kap > self.kappa_thresh):
            scale *= 0.85
        preset_scaled = {
            k: np.array(v[:best_L], dtype=float) * (self.multiplier_scale * scale)
            for k, v in best_preset.items()
        }
        return best_L, preset_scaled

    def _ensure_setup(self, d: int) -> None:
        if d in self._cache:
            return
        # Build deterministic pool and select masks and amplitude presets
        pool, _ = self._build_pool(d)
        a, b, c = self._choose_coprimes(pool.shape[0])
        # temporary masks for proxy diag (we will rebuild exact masks once L chosen)
        masks_tmp = {l: np.ones(d, dtype=float) for l in range(3)}
        if self.use_proxy_diagnostics:
            L, preset = self._proxy_diag_select(d, pool, masks_tmp)
        else:
            L = int(self.forced_layers) if self.forced_layers in (2, 3) else 2
            preset = {k: np.array(v[:L], dtype=float) * self.multiplier_scale for k, v in self._presets[L].items()}
        masks = self._build_masks(d, L)
        # cache
        self._cache[d] = {
            "pool": pool,
            "M": pool.shape[0],
            "coprimes": (a, b, c),
            "L": L,
            "masks": masks,  # shape (L, d)
            "preset": preset,
        }

    # -----------------------------
    # Quantum circuit (feature map)
    # -----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # lazy setup per input dimension
        d = int(x.shape[0])
        self._ensure_setup(d)
        info = self._cache[d]
        pool: np.ndarray = info["pool"]
        M: int = info["M"]
        a, b, c = info["coprimes"]
        L: int = info["L"]
        masks: np.ndarray = info["masks"]  # (L, d)
        preset: Dict[str, np.ndarray] = info["preset"]

        # cap
        theta_max = self.theta_max_scale * np.pi
        wires = list(range(self.n_qubits))

        # layers
        for l in range(L):
            mask = masks[l]
            # Clifford twirl T_l
            self._twirl_T(l, wires)

            # pre-upload: per-qubit
            for q in wires:
                axis = self._axis_for(l, q)
                idx_r = (a * l + b * q + c) % M
                r = mask[:d] * pool[idx_r, :d]
                angle = float(preset["alpha"][l] * float(np.dot(r, x)))
                angle = float(np.clip(angle, -theta_max, theta_max))
                self._apply_axis_rot(axis=axis, angle=angle, wire=q)

            # entangling CZ shell
            edges = self._entangler_edges(self.n_qubits, l)
            prev_edges = self._entangler_edges(self.n_qubits, l - 1) if l > 0 else []
            same_as_prev = (set(tuple(sorted(e)) for e in edges) == set(tuple(sorted(e)) for e in prev_edges))

            for (i, j) in edges:
                qml.CZ(wires=[i, j])

            # echoed non-commuting pair per edge: RZX and RYZ angles
            for e_idx, (i, j) in enumerate(edges):
                idx_w1 = (a * l + b * (i + j) + c + 17) % M
                idx_w2 = (a * l + b * (i * 3 + j * 5) + c + 29) % M
                w1 = mask[:d] * pool[idx_w1, :d]
                w2 = mask[:d] * pool[idx_w2, :d]
                ang1 = float(preset["gamma1"][l] * float(np.dot(w1, x)))
                ang2 = float(preset["gamma2"][l] * float(np.dot(w2, x)))
                ang1 = float(np.clip(ang1, -theta_max, theta_max))
                ang2 = float(np.clip(ang2, -theta_max, theta_max))
                self._RZX(i, j, ang1)
                self._RYZ(i, j, ang2)

            # closing CZ shell (optionally depth-saving)
            if self.use_depth_saving_rule and same_as_prev:
                # depth-saving: collapse echoed CZ shells deterministically (skip this shell)
                pass
            else:
                for (i, j) in edges:
                    qml.CZ(wires=[i, j])

            # post-upload: per-qubit
            for q in wires:
                axis2 = self._axis_next_for(l, q)
                # deterministic reupload index shift
                l_rep = (l + self.reupload_period) % max(1, L)
                idx_v = (a * l_rep + b * q + c) % M
                v = mask[:d] * pool[idx_v, :d]
                angle2 = float(preset["beta"][l] * float(np.dot(v, x)))
                angle2 = float(np.clip(angle2, -theta_max, theta_max))
                self._apply_axis_rot(axis=axis2, angle=angle2, wire=q)

            # undo twirl
            self._twirl_T_dag(l, wires)
