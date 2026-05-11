import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, pi
from typing import Dict, Tuple, List


class DEGlobRMKFeatureMap(BaseFeatureMap):
    """DE-GLOB-RMK: Dual-Echo with Post-Global Injection, family-QR μ-cap, and RM/Kerdock mask pairing.

    Deterministic, linear-in-x feature map:
      - Gray-triad pre/post single-qubit uploads
      - Dual echo shells E_A/E_B from CZ chords with local injections
      - Sparse inter-echo CRX/CRY layer with alternating orientation by layer
      - RM masks for (pre, center-A) and Kerdock-like masks for (center-B, post)
      - Small post-global injection bank (≈10–15% wires)

    Angles are linear forms θ = s * (r^T x), with fixed rows r and scales s.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of dual-echo layers. Default 3.
        theta_cap_prepost (float, optional): cap for pre/post triad angles. Default 0.8.
        theta_cap_center (float, optional): cap for center-A/B local injections. Default 0.6.
        theta_cap_cr (float, optional): cap for inter-echo CR angles. Default 0.35.
        theta_cap_global (float, optional): cap for post-global injection. Default 0.4.
        mu (float, optional): target coherence cap (used implicitly by row orthonormalization). Default 0.20.
        gfrac (float, optional): fraction of wires receiving post-global injection per tile. Default 0.12.
        tile_period (int, optional): period for device-agnostic tiling. Default 10.
    """

    N_FEAT: int = 80
    _WIDTHS: Tuple[int, ...] = (3, 5)
    _DILATIONS: Tuple[int, ...] = (1, 2, 4)
    _EPS: float = 1e-9

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        theta_cap_prepost: float = 0.8,
        theta_cap_center: float = 0.6,
        theta_cap_cr: float = 0.35,
        theta_cap_global: float = 0.4,
        mu: float = 0.20,
        gfrac: float = 0.12,
        tile_period: int = 10,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(n_layers)
        self.theta_cap_prepost: float = float(theta_cap_prepost)
        self.theta_cap_center: float = float(theta_cap_center)
        self.theta_cap_cr: float = float(theta_cap_cr)
        self.theta_cap_global: float = float(theta_cap_global)
        self.mu: float = float(mu)
        self.gfrac: float = float(np.clip(gfrac, 0.0, 1.0))
        self.tile_period: int = max(2, int(tile_period))

        # precompute constants
        self._build_constants()

    # ------------------------- deterministic helpers ------------------------- #
    def _gray(self, i: int) -> int:
        return i ^ (i >> 1)

    def _co_prime_stride(self, n: int, base: int) -> int:
        s = max(1, base)
        while gcd(s, n) != 1:
            s += 1
        return s

    def _hann_window(self, N: int, center: int, width: int) -> np.ndarray:
        if width <= 1:
            w = np.zeros(N)
            w[center % N] = 1.0
            return w
        w = np.zeros(N, dtype=float)
        half = max(1, width // 2)
        for j in range(N):
            d = abs((j - center) % N)
            d = min(d, N - d)
            if d <= half:
                w[j] = 0.5 * (1 + np.cos(pi * d / (half + self._EPS)))
        s = np.sum(np.abs(w)) + self._EPS
        return w / s

    def _dct_row(self, N: int, k: int) -> np.ndarray:
        j = np.arange(N, dtype=float)
        return np.cos(pi * k * (j + 0.5) / float(N))

    # ---- masks: RM and Kerdock-like ---- #
    def _mask_rm(self, N: int, seed: int) -> np.ndarray:
        n_bits = 7
        subset = [((seed + 2 * b + 1) % n_bits) for b in range(3)]
        subset = sorted(set(subset))
        m = np.empty(N, dtype=float)
        for j in range(N):
            bitsum = 0
            for b in subset:
                bitsum ^= ((j >> b) & 1)
            m[j] = 1.0 if bitsum == 0 else -1.0
        return m

    def _boolean_quadratic(self, j: int, A: np.ndarray, lin: np.ndarray, c: int, n_bits: int) -> int:
        x = np.array([(j >> b) & 1 for b in range(n_bits)], dtype=int)
        q = 0
        for r in range(n_bits):
            for s in range(r, n_bits):
                q ^= (A[r, s] & (x[r] & x[s]))
        l = 0
        for r in range(n_bits):
            l ^= (lin[r] & x[r])
        val = (q ^ l ^ (c & 1)) & 1
        return 1 if val == 0 else -1

    def _mask_kerdock(self, N: int, seed: int) -> np.ndarray:
        n_bits = 7
        rng = (seed * 1103515245 + 12345) & 0xFFFFFFFF
        A = np.zeros((n_bits, n_bits), dtype=int)
        lin = np.zeros(n_bits, dtype=int)
        for r in range(n_bits):
            for s in range(r, n_bits):
                A[r, s] = ((rng >> ((r + 3 * s) % 29)) & 1)
        for r in range(n_bits):
            lin[r] = ((rng >> ((5 * r + 7) % 27)) & 1)
        c = (rng >> 13) & 1
        m = np.empty(N, dtype=float)
        for j in range(N):
            m[j] = float(self._boolean_quadratic(j, A, lin, c, n_bits))
        return m

    def _row_base(self, N: int, center: int, width: int, k: int, mask_type: str, seed: int) -> np.ndarray:
        base = self._hann_window(N=N, center=center, width=width) * self._dct_row(N=N, k=k)
        mask = self._mask_rm(N, seed) if mask_type == "rm" else self._mask_kerdock(N, seed)
        r = mask * base
        r = r - np.mean(r)
        nrm = np.linalg.norm(r) + self._EPS
        return r / nrm

    def _l1_cap_scale(self, row: np.ndarray, cap: float) -> float:
        l1 = float(np.sum(np.abs(row))) + self._EPS
        return float(cap / l1)

    def _orthonormalize_rows(self, rows: List[np.ndarray]) -> List[np.ndarray]:
        # Simple Gram-Schmidt to reduce coherence deterministically
        U: List[np.ndarray] = []
        for r in rows:
            v = r.copy()
            for u in U:
                v = v - np.dot(v, u) * u
            nrm = np.linalg.norm(v)
            if nrm < 1e-12:
                # fall back to a small perturbation to keep count
                v = r + 1e-3 * np.random.default_rng(0).standard_normal(r.shape[0])
                for u in U:
                    v = v - np.dot(v, u) * u
                nrm = np.linalg.norm(v) + self._EPS
            U.append(v / nrm)
        return U

    # ---- families of rows per layer ---- #
    def _build_family_rows(self, l: int, axis_id: int, mask_type: str) -> List[np.ndarray]:
        N = self.N_FEAT
        rows: List[np.ndarray] = []
        stride_c = self._co_prime_stride(n=N, base=1 + 2 * l + 3 * axis_id)
        for q in range(self.n_qubits):
            center = (self._gray(q) * stride_c + 5 * (axis_id + 1) + 7 * (l + 1)) % N
            width = self._WIDTHS[(q + axis_id) % len(self._WIDTHS)] * self._DILATIONS[l % len(self._DILATIONS)]
            k = 3 + ((q * 7 + axis_id * 11 + l * 13) % (N - 3))
            if gcd(k, N) != 1:
                k = self._co_prime_stride(n=N, base=k)
            seed = (l + 1) * 1013 + (axis_id + 1) * 809 + (q + 1) * 727
            r = self._row_base(N=N, center=center, width=width, k=k, mask_type=mask_type, seed=seed)
            rows.append(r)
        rows = self._orthonormalize_rows(rows)
        return rows

    def _build_cr_rows(self, l: int, edges: List[Tuple[int, int, int]]) -> List[np.ndarray]:
        # edges: (control, target, gate_type) where gate_type 0:CRX, 1:CRY
        N = self.N_FEAT
        cr_rows: List[np.ndarray] = []
        for e_idx, (c, t, gtype) in enumerate(edges):
            # broader support row around two centers linked to wires
            stride = self._co_prime_stride(n=N, base=7 + 3 * l)
            c0 = ((c + 1) * stride + 11 * (e_idx + 1)) % N
            c1 = ((t + 1) * stride + 17 * (e_idx + 1)) % N
            width = max(6, self._DILATIONS[(l + e_idx) % len(self._DILATIONS)] * self._WIDTHS[(c + t) % len(self._WIDTHS)] * 2)
            w0 = self._hann_window(N=N, center=c0, width=width)
            w1 = self._hann_window(N=N, center=c1, width=width)
            w = 0.5 * (w0 + w1)
            k = self._co_prime_stride(n=N, base=13 + 5 * (e_idx + 1))
            base = w * self._dct_row(N=N, k=k)
            # mask pairing: RM for CRX, Kerdock for CRY
            mask_type = "rm" if gtype == 0 else "kerdock"
            seed = (l + 1) * 1493 + (e_idx + 1) * 1877 + (gtype + 1) * 433
            mask = self._mask_rm(N, seed) if mask_type == "rm" else self._mask_kerdock(N, seed)
            r = mask * base
            r = r - np.mean(r)
            r = r / (np.linalg.norm(r) + self._EPS)
            cr_rows.append(r)
        return cr_rows

    def _build_global_rows(self, l: int) -> List[np.ndarray]:
        # global sinusoidal rows (no window) for post injection
        N = self.N_FEAT
        rows: List[np.ndarray] = []
        for q in range(self.n_qubits):
            k = self._co_prime_stride(n=N, base=5 + (q + 3 * l) % (N - 5))
            base = self._dct_row(N=N, k=k)
            seed = (l + 1) * 2029 + (q + 1) * 1237
            mask = self._mask_kerdock(N, seed)
            r = mask * base
            r = r - np.mean(r)
            rows.append(r / (np.linalg.norm(r) + self._EPS))
        return rows

    def _build_cz_edges_stride(self, s: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        edges: List[Tuple[int, int]] = []
        for q in range(n):
            t = (q + s) % n
            if q < t:
                edges.append((q, t))
        return edges

    def _build_cr_edges(self, l: int) -> List[Tuple[int, int, int]]:
        # sparse ring edges with alternating gate types
        n = self.n_qubits
        edges: List[Tuple[int, int, int]] = []
        for q in range(n):
            if (q + l) % 2 == 0:
                t = (q + 1) % n
                gtype = (q + l) % 2  # 0: CRX, 1: CRY alternating
                edges.append((q, t, gtype))
        return edges

    def _build_constants(self) -> None:
        # dictionaries
        self.pre_rows: Dict[Tuple[int, int, int], np.ndarray] = {}
        self.pre_scales: Dict[Tuple[int, int, int], float] = {}
        self.post_rows: Dict[Tuple[int, int, int], np.ndarray] = {}
        self.post_scales: Dict[Tuple[int, int, int], float] = {}
        self.centerA_rows: Dict[Tuple[int, int], np.ndarray] = {}
        self.centerA_scales: Dict[Tuple[int, int], float] = {}
        self.centerB_rows: Dict[Tuple[int, int], np.ndarray] = {}
        self.centerB_scales: Dict[Tuple[int, int], float] = {}
        self.global_rows: Dict[Tuple[int, int], np.ndarray] = {}
        self.global_scales: Dict[Tuple[int, int], float] = {}
        self.cr_edges: Dict[int, List[Tuple[int, int, int]]] = {}
        self.cr_rows: Dict[Tuple[int, int], np.ndarray] = {}
        self.cr_scales: Dict[Tuple[int, int], float] = {}

        # Build pre/post triads (three axes per family)
        for l in range(self.n_layers):
            # pre uses RM masks
            pre_fams = [self._build_family_rows(l=l, axis_id=a, mask_type="rm") for a in range(3)]
            # post uses Kerdock masks
            post_fams = [self._build_family_rows(l=l, axis_id=a, mask_type="kerdock") for a in range(3)]
            for a in range(3):
                for q in range(self.n_qubits):
                    r_pre = pre_fams[a][q]
                    s_pre = self._l1_cap_scale(row=r_pre, cap=self.theta_cap_prepost)
                    self.pre_rows[(l, a, q)] = r_pre
                    self.pre_scales[(l, a, q)] = s_pre

                    r_post = post_fams[a][q]
                    s_post = self._l1_cap_scale(row=r_post, cap=self.theta_cap_prepost)
                    self.post_rows[(l, a, q)] = r_post
                    self.post_scales[(l, a, q)] = s_post

            # center-A uses RM masks (single axis choose RY)
            famA = self._build_family_rows(l=l, axis_id=1, mask_type="rm")
            for q in range(self.n_qubits):
                r = famA[q]
                s = self._l1_cap_scale(row=r, cap=self.theta_cap_center)
                self.centerA_rows[(l, q)] = r
                self.centerA_scales[(l, q)] = s

            # center-B uses Kerdock masks (single axis mixed later)
            famB = self._build_family_rows(l=l, axis_id=2, mask_type="kerdock")
            for q in range(self.n_qubits):
                r = famB[q]
                s = self._l1_cap_scale(row=r, cap=self.theta_cap_center)
                self.centerB_rows[(l, q)] = r
                self.centerB_scales[(l, q)] = s

            # post-global rows
            glob_rows = self._build_global_rows(l=l)
            for q in range(self.n_qubits):
                r = glob_rows[q]
                s = self._l1_cap_scale(row=r, cap=self.theta_cap_global)
                self.global_rows[(l, q)] = r
                self.global_scales[(l, q)] = s

            # CR edges and rows
            edges = self._build_cr_edges(l=l)
            self.cr_edges[l] = edges
            cr_rows = self._build_cr_rows(l=l, edges=edges)
            for e_idx, r in enumerate(cr_rows):
                s = self._l1_cap_scale(row=r, cap=self.theta_cap_cr)
                self.cr_rows[(l, e_idx)] = r
                self.cr_scales[(l, e_idx)] = s

    # ------------------------- angle evaluators ------------------------- #
    def _triad_angles(self, x: np.ndarray, l: int, q: int, which: str) -> Tuple[float, float, float]:
        thetas = []
        for a in range(3):
            if which == "pre":
                r = self.pre_rows[(l, a, q)]
                s = self.pre_scales[(l, a, q)]
            else:
                r = self.post_rows[(l, a, q)]
                s = self.post_scales[(l, a, q)]
            thetas.append(float(s * float(np.dot(r, x))))
        return thetas[0], thetas[1], thetas[2]

    # ------------------------- circuit ------------------------- #
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None:
            return
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.N_FEAT:
            if x.shape[0] < self.N_FEAT:
                x = np.pad(x, (0, self.N_FEAT - x.shape[0]))
            else:
                x = x[: self.N_FEAT]

        # Initialize superposition
        for q in range(self.n_qubits):
            qml.H(wires=q)

        for l in range(self.n_layers):
            # Pre triad (Gray)
            for q in range(self.n_qubits):
                thx, thy, thz = self._triad_angles(x=x, l=l, q=q, which="pre")
                qml.RX(phi=thx, wires=q)
                qml.RY(phi=thy, wires=q)
                qml.RZ(phi=thz, wires=q)

            # Echo shell A: CZ chords + local RY + CZ chords
            S_A = []
            n = self.n_qubits
            for s in [1, 2]:
                if s < n:
                    S_A.append(s)
            for s in S_A:
                for (i, j) in self._build_cz_edges_stride(s):
                    qml.CZ(wires=[i, j])
            for q in range(self.n_qubits):
                r = self.centerA_rows[(l, q)]
                s = self.centerA_scales[(l, q)]
                theta = float(s * float(np.dot(r, x)))
                qml.RY(phi=theta, wires=q)
            for s in S_A:
                for (i, j) in self._build_cz_edges_stride(s):
                    qml.CZ(wires=[i, j])

            # Inter-echo sparse CRX/CRY with alternating orientation by layer
            edges = self.cr_edges[l]
            for e_idx, (c, t, gtype) in enumerate(edges):
                r = self.cr_rows[(l, e_idx)]
                s = self.cr_scales[(l, e_idx)]
                phi = float(s * float(np.dot(r, x)))
                if (l % 2) == 0:
                    ctrl, trg = c, t
                else:
                    ctrl, trg = t, c
                if gtype == 0:
                    qml.CRX(phi=phi, wires=[ctrl, trg])
                else:
                    qml.CRY(phi=phi, wires=[ctrl, trg])

            # Echo shell B: CZ chords + local mixed axis + CZ chords
            S_B = []
            for s in [min(4, max(1, n // 2 - 1)), max(1, n // 2)]:
                if s < n and s not in S_B:
                    S_B.append(s)
            for s in S_B:
                for (i, j) in self._build_cz_edges_stride(s):
                    qml.CZ(wires=[i, j])
            for q in range(self.n_qubits):
                r = self.centerB_rows[(l, q)]
                s = self.centerB_scales[(l, q)]
                theta = float(s * float(np.dot(r, x)))
                # mixed axis to diversify: even->RX, odd->RZ
                if (q % 2) == 0:
                    qml.RX(phi=theta, wires=q)
                else:
                    qml.RZ(phi=theta, wires=q)
            for s in S_B:
                for (i, j) in self._build_cz_edges_stride(s):
                    qml.CZ(wires=[i, j])

            # Post triad
            for q in range(self.n_qubits):
                thx, thy, thz = self._triad_angles(x=x, l=l, q=q, which="post")
                qml.RX(phi=thx, wires=q)
                qml.RY(phi=thy, wires=q)
                qml.RZ(phi=thz, wires=q)

            # Post-global injection on a small deterministic subset of wires
            quota = int(np.floor(self.gfrac * float(self.tile_period)))
            for q in range(self.n_qubits):
                if ((q + 2 * l) % self.tile_period) < quota:
                    r = self.global_rows[(l, q)]
                    s = self.global_scales[(l, q)]
                    theta = float(s * float(np.dot(r, x)))
                    qml.RZ(phi=theta, wires=q)
