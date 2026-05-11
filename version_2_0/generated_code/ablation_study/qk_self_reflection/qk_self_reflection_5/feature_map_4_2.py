import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Dict, List, Tuple, Optional
import pennylane as qml


class NCPStaggerFeatureMap(BaseFeatureMap):
    """NCP-Stagger: Staggered Echoed Non-Commuting Pairs with Gray Uploads and Local-First Projection Tiling.

    Deterministic, qubit-count agnostic feature map implementing:
    - Gray-coded single-qubit uploads (pre/post) per layer
    - Staggered echoed non-commuting two-qubit pairs (RZX on color A, RYZ on color B), with CZ echoes
    - Local-first projection row bank with cyclic orbitization, L1 bounding and incoherence pruning
    - Walsh-Hadamard sign masks per layer
    - Co-prime tiling for deterministic row assignment across wires and edges
    - Lipschitz-aware amplitude budgeting to bound sensitivity and angle magnitudes
    """

    def __init__(
        self,
        n_qubits: int,
        *,
        layers: Optional[int] = 2,
        pool_T_multiplier: int = 6,
        mu_max: float = 0.22,
        global_frac_max: float = 0.20,
        lipschitz_target: float = 3.2,
        theta_max_scale: float = 0.95,
        seed: int = 1231,
    ) -> None:
        """Initialize the NCP-Stagger feature map class.

        Args:
            n_qubits (int): number of qubits
            layers (Optional[int], optional): number of layers; if None, defaults to 2. Defaults to 2.
            pool_T_multiplier (int, optional): controls pool size M >= d*T. Defaults to 6.
            mu_max (float, optional): incoherence cap |<ri,rj>| for row selection. Defaults to 0.22.
            global_frac_max (float, optional): fraction cap for global rows (DCT/chirp). Defaults to 0.20.
            lipschitz_target (float, optional): target bound A_max for conservative Lipschitz proxy. Defaults to 3.2.
            theta_max_scale (float, optional): max angle fraction of pi. Defaults to 0.95.
            seed (int, optional): deterministic seed. Defaults to 1231.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers_default: int = 2 if layers is None else int(layers)
        self.pool_T_multiplier: int = max(3, int(pool_T_multiplier))
        self.mu_max: float = float(mu_max)
        self.global_frac_max: float = float(global_frac_max)
        self.lipschitz_target: float = float(lipschitz_target)
        self.theta_max_scale: float = float(theta_max_scale)
        self.seed: int = int(seed)

        # base amplitude presets (before Lipschitz scaling); radians
        self._base_presets = {
            2: {
                "alpha": np.array([0.42 * np.pi, 0.34 * np.pi], dtype=float),
                "beta": np.array([0.38 * np.pi, 0.30 * np.pi], dtype=float),
                "gammaA": np.array([0.26 * np.pi, 0.22 * np.pi], dtype=float),
                "gammaB": np.array([0.24 * np.pi, 0.20 * np.pi], dtype=float),
            },
            3: {
                "alpha": np.array([0.45 * np.pi, 0.38 * np.pi, 0.32 * np.pi], dtype=float),
                "beta": np.array([0.40 * np.pi, 0.34 * np.pi, 0.28 * np.pi], dtype=float),
                "gammaA": np.array([0.30 * np.pi, 0.26 * np.pi, 0.24 * np.pi], dtype=float),
                "gammaB": np.array([0.28 * np.pi, 0.24 * np.pi, 0.22 * np.pi], dtype=float),
            },
        }

        self._cache: Dict[int, Dict[str, object]] = {}

    # ----------------------------- helpers -----------------------------
    @staticmethod
    def _next_pow2(n: int) -> int:
        k = 1
        while k < n:
            k <<= 1
        return k

    def _rng(self, salt: int) -> np.random.RandomState:
        return np.random.RandomState(self.seed + 7919 * salt + 37)

    def _hadamard(self, m: int) -> np.ndarray:
        H = np.array([[1]], dtype=int)
        while H.shape[0] < m:
            H = np.block([[H, H], [H, -H]])
        return H

    def _greedy_hadamard_rows(self, d: int, L: int) -> np.ndarray:
        m = self._next_pow2(d)
        H = self._hadamard(m)
        cand = list(range(1, m))
        chosen = [cand.pop(0)] if cand else []
        def hamming(u, v):
            return int((u != v).sum())
        while len(chosen) < L and cand:
            best, best_sc = None, -1
            for idx in range(len(cand)):
                ci = cand[idx]
                v = H[ci]
                sc = min(hamming(v, H[c]) for c in chosen)
                if sc > best_sc:
                    best_sc, best = sc, ci
            if best is None:
                break
            cand.remove(best)
            chosen.append(best)
        masks = H[np.array(chosen)][:, :d].astype(float)
        return masks

    def _build_local_rows(self, d: int) -> List[np.ndarray]:
        rows: List[np.ndarray] = []
        # local windows and contrasts
        sizes = [max(1, d // 10), max(2, d // 6), max(3, d // 4)]
        for w in sizes:
            step = max(1, w // 2)
            for start in range(0, d, step):
                end = min(d, start + w)
                r = np.zeros(d, dtype=float)
                if end > start:
                    r[start:end] = 1.0 / max(1, (end - start))
                    rows.append(r)
                if end - start >= 2:
                    rc = np.zeros(d, dtype=float)
                    mid = start + (end - start) // 2
                    rc[start:mid] = 1.0 / max(1, (mid - start))
                    rc[mid:end] = -1.0 / max(1, (end - mid))
                    rows.append(rc)
        # single-coordinate spikes ensure coverage
        for k in range(d):
            r = np.zeros(d, dtype=float)
            r[k] = 1.0
            rows.append(r)
        # short-range pair contrasts
        for k in range(0, d - 1, 2):
            r = np.zeros(d, dtype=float)
            r[k] = 0.5
            r[k + 1] = -0.5
            rows.append(r)
        return rows

    def _build_global_rows(self, d: int, max_count: int) -> List[np.ndarray]:
        rows: List[np.ndarray] = []
        idx = np.arange(d)
        K = max(1, min(d // 4, max_count // 2))
        for k in range(1, K + 1):
            r = np.cos(np.pi * (idx + 0.5) * k / d)
            r /= (np.abs(r).sum() + 1e-12)
            rows.append(r)
        rng = self._rng(401)
        pop = np.arange(1, max(2, d // 3))
        pop_size = int(pop.size)
        size = max(1, max_count - K)
        size = min(size, pop_size)  # ensure no over-sampling without replacement
        if size > 0 and pop_size > 0:
            freqs = rng.choice(pop, size=size, replace=False)
            for f in freqs:
                phase = (idx / d) ** 2 * np.pi * f
                r = np.cos(phase)
                r /= (np.abs(r).sum() + 1e-12)
                rows.append(r)
        return rows

    def _orbitize_cyclic(self, base_rows: List[np.ndarray]) -> List[np.ndarray]:
        # add all cyclic shifts for each base row
        orows: List[np.ndarray] = []
        for r in base_rows:
            d = r.shape[0]
            for s in range(d):
                orows.append(np.roll(r, s))
        return orows

    def _greedy_incoherent(self, R: List[np.ndarray], mu_max: float, M_target: int) -> np.ndarray:
        # select rows with low mutual coherence (L2-normalized inner product bound)
        norms = [np.linalg.norm(r) + 1e-12 for r in R]
        order = np.argsort([-n for n in norms])
        selected: List[np.ndarray] = []
        taken = 0
        for idx in order:
            r = R[idx].astype(float)
            r2 = r / (np.linalg.norm(r) + 1e-12)
            ok = all(abs(float(np.dot(r2, s))) <= mu_max for s in selected)
            if ok:
                selected.append(r2)
                taken += 1
                if taken >= M_target:
                    break
        if taken < M_target:
            for idx in order:
                r = R[idx].astype(float)
                r2 = r / (np.linalg.norm(r) + 1e-12)
                selected.append(r2)
                taken += 1
                if taken >= M_target:
                    break
        return np.stack(selected, axis=0)

    def _build_pool(self, d: int) -> np.ndarray:
        locals_rows = self._build_local_rows(d)
        M_target = max(d * self.pool_T_multiplier, len(locals_rows))
        globals_max = int(self.global_frac_max * M_target)
        globals_rows = self._build_global_rows(d, max_count=max(1, globals_max))
        base = locals_rows + globals_rows
        orbitized = self._orbitize_cyclic(base)
        # limit to deterministic size by cycling
        if len(orbitized) < M_target:
            rng = self._rng(877)
            while len(orbitized) < M_target:
                signs = rng.choice([-1.0, 1.0], size=d)
                orbitized.append(signs / (np.abs(signs).sum() + 1e-12))
        # incoherence selection
        pool = self._greedy_incoherent(orbitized, self.mu_max, M_target)
        return pool

    @staticmethod
    def _B_sup_positive(r: np.ndarray) -> float:
        # B(r) = sum of positive entries for x in [0,1]^d maximizer
        return float(np.sum(np.maximum(r, 0.0)))

    @staticmethod
    def _l1_norm(v: np.ndarray) -> float:
        return float(np.sum(np.abs(v)))

    def _coprimes(self, M: int) -> Tuple[int, int, int]:
        def gcd(a, b):
            while b:
                a, b = b, a % b
            return a
        a = 2 * (M // 3) + 1
        while gcd(a, M) != 1:
            a += 2
        b = 1
        c = 11 % M
        return a, b, c

    def _edges_step(self, n: int, s: int) -> List[Tuple[int, int]]:
        edges = []
        for i in range(n):
            j = (i + s) % n
            if i != j:
                a, b = (i, j) if i < j else (j, i)
                edges.append((a, b))
        # unique
        uniq = []
        seen = set()
        for e in edges:
            if e not in seen:
                seen.add(e)
                uniq.append(e)
        return uniq

    def _colored_edges(self, n: int, l: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        steps = [1, max(1, n // 2), max(1, n // 3)]
        s = steps[l % len(steps)]
        edges = self._edges_step(n, s)
        EA, EB = [], []
        for (i, j) in edges:
            if ((i + j + l) % 2) == 0:
                EA.append((i, j))
            else:
                EB.append((i, j))
        return EA, EB

    @staticmethod
    def _gray_index(q: int) -> int:
        return q ^ (q >> 1)

    @staticmethod
    def _axis_from_index(idx: int) -> str:
        return ["X", "Y", "Z"][idx % 3]

    def _apply_axis_rot(self, axis: str, angle: float, wire: int) -> None:
        if axis == "X":
            qml.RX(phi=float(angle), wires=wire)
        elif axis == "Y":
            qml.RY(phi=float(angle), wires=wire)
        else:
            qml.RZ(phi=float(angle), wires=wire)

    def _RZZ(self, i: int, j: int, theta: float) -> None:
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=float(theta), wires=j)
        qml.CNOT(wires=[i, j])

    def _RZX(self, i: int, j: int, theta: float) -> None:
        qml.H(wires=j)
        self._RZZ(i, j, theta)
        qml.H(wires=j)

    def _RYZ(self, i: int, j: int, theta: float) -> None:
        qml.S(wires=i)
        qml.H(wires=i)
        self._RZZ(i, j, theta)
        qml.H(wires=i)
        qml.adjoint(qml.S)(wires=i)

    def _ensure_setup(self, d: int) -> None:
        if d in self._cache:
            return
        pool = self._build_pool(d)
        M = pool.shape[0]
        a, b, c = self._coprimes(M)
        L = int(self.layers_default)
        masks = self._greedy_hadamard_rows(d, L)
        theta_cap = self.theta_max_scale * np.pi
        base = self._base_presets[L]

        # compute conservative Lipschitz proxy A for base presets and scale
        def row_norm_with_mask(idx_row: int, mask: np.ndarray) -> Tuple[np.ndarray, float]:
            r = mask * pool[idx_row, :d]
            B = self._B_sup_positive(r)
            B = max(B, 1.0)
            rhat = r / B
            s = self._l1_norm(rhat)
            return rhat, s

        # accumulate s_j counts for assignments
        S_pre = np.zeros(L, dtype=float)
        S_post = np.zeros(L, dtype=float)
        S_rzx = np.zeros(L, dtype=float)
        S_ryz = np.zeros(L, dtype=float)

        for l in range(L):
            mask = masks[l]
            # singles
            for q in range(self.n_qubits):
                idx_r = (a * l + b * q + c) % M
                _, s_pre = row_norm_with_mask(idx_r, mask)
                S_pre[l] += s_pre
                idx_v = (a * (l + 1) + b * q + (c + 7)) % M
                _, s_post = row_norm_with_mask(idx_v, mask)
                S_post[l] += s_post
            # edges
            EA, EB = self._colored_edges(self.n_qubits, l)
            for (i, j) in EA:
                idx = (a * l + b * (i + j) + c + 13) % M
                _, s = row_norm_with_mask(idx, mask)
                S_rzx[l] += s
            for (i, j) in EB:
                idx = (a * l + b * (i * 3 + j * 5) + c + 29) % M
                _, s = row_norm_with_mask(idx, mask)
                S_ryz[l] += s

        A_base = (
            float(np.sum(np.abs(base["alpha"]) * S_pre))
            + float(np.sum(np.abs(base["beta"]) * S_post))
            + float(np.sum(np.abs(base["gammaA"]) * S_rzx))
            + float(np.sum(np.abs(base["gammaB"]) * S_ryz))
        )
        scale_L = 1.0 if A_base <= self.lipschitz_target else float(self.lipschitz_target / (A_base + 1e-12))
        # also enforce angle cap
        max_amp = max(
            float(np.max(base["alpha"])),
            float(np.max(base["beta"])),
            float(np.max(base["gammaA"])),
            float(np.max(base["gammaB"]))
        )
        scale_theta = float(min(1.0, theta_cap / (max_amp + 1e-12)))
        scale = min(scale_L, scale_theta)
        preset = {k: np.array(v, dtype=float) * scale for k, v in base.items()}

        self._cache[d] = {
            "pool": pool,
            "M": M,
            "tiling": (a, b, c),
            "L": L,
            "masks": masks,
            "preset": preset,
            "theta_cap": theta_cap,
        }

    # ----------------------------- circuit -----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        d = int(x.shape[0])
        self._ensure_setup(d)
        info = self._cache[d]
        pool: np.ndarray = info["pool"]
        M: int = info["M"]
        a, b, c = info["tiling"]
        L: int = info["L"]
        masks: np.ndarray = info["masks"]
        preset: Dict[str, np.ndarray] = info["preset"]
        theta_cap: float = float(info["theta_cap"])

        wires = list(range(self.n_qubits))

        for l in range(L):
            mask = masks[l]
            # pre-upload
            for q in wires:
                idx = (a * l + b * q + c) % M
                r = mask[:d] * pool[idx, :d]
                B = self._B_sup_positive(r)
                B = max(B, 1.0)
                rhat = r / B
                angle = float(preset["alpha"][l] * float(np.dot(rhat, x)))
                angle = float(np.clip(angle, -theta_cap, theta_cap))
                axis = self._axis_from_index((l + self._gray_index(q)) % 3)
                self._apply_axis_rot(axis=axis, angle=angle, wire=q)

            # color A: CZ shell, RZX, CZ shell
            EA, EB = self._colored_edges(self.n_qubits, l)
            for (i, j) in EA:
                qml.CZ(wires=[i, j])
            for (i, j) in EA:
                idx = (a * l + b * (i + j) + c + 13) % M
                w = mask[:d] * pool[idx, :d]
                B = self._B_sup_positive(w)
                B = max(B, 1.0)
                what = w / B
                ang = float(preset["gammaA"][l] * float(np.dot(what, x)))
                ang = float(np.clip(ang, -theta_cap, theta_cap))
                self._RZX(i, j, ang)
            for (i, j) in EA:
                qml.CZ(wires=[i, j])

            # color B: CZ shell, RYZ, CZ shell
            for (i, j) in EB:
                qml.CZ(wires=[i, j])
            for (i, j) in EB:
                idx = (a * l + b * (i * 3 + j * 5) + c + 29) % M
                w = mask[:d] * pool[idx, :d]
                B = self._B_sup_positive(w)
                B = max(B, 1.0)
                what = w / B
                ang = float(preset["gammaB"][l] * float(np.dot(what, x)))
                ang = float(np.clip(ang, -theta_cap, theta_cap))
                self._RYZ(i, j, ang)
            for (i, j) in EB:
                qml.CZ(wires=[i, j])

            # post-upload
            for q in wires:
                idx = (a * (l + 1) + b * q + (c + 7)) % M
                v = mask[:d] * pool[idx, :d]
                B = self._B_sup_positive(v)
                B = max(B, 1.0)
                vhat = v / B
                angle = float(preset["beta"][l] * float(np.dot(vhat, x)))
                angle = float(np.clip(angle, -theta_cap, theta_cap))
                axis2 = self._axis_from_index((l + self._gray_index(q) + 1) % 3)
                self._apply_axis_rot(axis=axis2, angle=angle, wire=q)
