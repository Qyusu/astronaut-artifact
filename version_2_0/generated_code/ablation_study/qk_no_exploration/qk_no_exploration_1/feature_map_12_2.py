import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Dict, List, Tuple, Optional
import pennylane as qml
import math


class XORTriadHDCF_GfCheckerV2FeatureMap(BaseFeatureMap):
    """XOR‑Triad H/DCT + GF‑Checker Dyadics v2.0 feature map.

    Deterministic, input-linear encoding with anti-resonant scalers, modular bucketing,
    alternating H/DCT pre-processing, and GF-checker dyadics with deterministic randomized boosts.

    Args:
        n_qubits (int): number of qubits.
        depth (Optional[int]): number of encoding layers. Default: ceil(80/(3*n_qubits)).
        lambda_scale (float): global scale λ in c_A(ℓ)=λπ(ε+(1-ε)s_A). Default 0.38.
        eps_axis (float): ε_A baseline per axis (same for all axes). Default 0.12.
        window_K (int): boost schedule window length in layers. Default 8.
        boosts_per_window (int): number of boost events per window. Default 2.
        theta_base (float): base entangler angle θ0. Default π/30.
        theta_boost (float): boost entangler angle θ_b. Default π/18.
        use_boosts (bool): enable deterministic randomized boosts. Default True.
        seed (int): deterministic seed for boost scheduling and permutations. Default 2025.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: Optional[int] = None,
        lambda_scale: float = 0.38,
        eps_axis: float = 0.12,
        window_K: int = 8,
        boosts_per_window: int = 2,
        theta_base: float = math.pi / 30.0,
        theta_boost: float = math.pi / 18.0,
        use_boosts: bool = True,
        seed: int = 2025,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core settings
        self.n_qubits: int = n_qubits
        self.n_features: int = 80
        self.depth: int = int(
            math.ceil(self.n_features / max(1, 3 * n_qubits)) if depth is None else max(1, depth)
        )
        # anti-resonant scaler parameters
        self.lambda_scale: float = float(lambda_scale)
        self.eps_axis: float = float(eps_axis)
        # dyadic angles and boosting
        self.theta_base: float = float(theta_base)
        self.theta_boost: float = float(theta_boost)
        self.window_K: int = int(window_K)
        self.boosts_per_window: int = int(max(0, boosts_per_window))
        self.use_boosts: bool = bool(use_boosts)
        self.seed: int = int(seed)

        # constants for scalers (irrational multipliers and Halton bases per axis)
        self._alpha: Dict[str, float] = {"Z": math.sqrt(2.0), "X": (1.0 + math.sqrt(5.0)) / 2.0, "Y": math.sqrt(3.0)}
        self._beta: Dict[str, float] = {"Z": math.pi, "X": math.e, "Y": math.sqrt(5.0)}
        self._xi: Dict[str, float] = {"Z": 0.06, "X": 0.07, "Y": 0.05}
        self._halton_base: Dict[str, int] = {"Z": 2, "X": 3, "Y": 5}

        # signed diagonal and permutation used to wrap Q_ell
        self._sign80: np.ndarray = self._make_signs_80()
        self._perm80: np.ndarray = self._make_perm_80()

        # Precompute C rows: from 128x128 Hadamard restricted to 80 columns S
        self._cols_S: np.ndarray = self._select_cols_S()
        self._Crows: np.ndarray = self._build_Crows(self._cols_S)  # shape (128, 80)

        # Precompute scaler sequences c_A(ell) for all layers
        self._cZ: np.ndarray = self._build_axis_scales(axis="Z", L=self.depth)
        self._cX: np.ndarray = self._build_axis_scales(axis="X", L=self.depth)
        self._cY: np.ndarray = self._build_axis_scales(axis="Y", L=self.depth)

        # Modular bijection constants
        self._P: int = 127
        self._a2: int = 31  # coprime with 127

        # Precompute boost schedule and edge selections
        self._delta_cycle: List[int] = [1, 2, 4]  # Δ_ell cycle
        self._boost_layers: List[int]
        self._boost_edges: Dict[int, List[Tuple[int, int]]]
        self._boost_layers, self._boost_edges = self._plan_boost_schedule()

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # center input to [-0.5, 0.5]
        x80 = self._prepare_input(x)

        # encoding layers
        for ell in range(self.depth):
            # classical linear pre-processing y_ell = Q_ell x80 (alternating H/DCT wrapped by sign+perm)
            y_ell = self._apply_Q(ell=ell, x=x80)

            # build angles via XOR-triad mapping per qubit
            for q in range(self.n_qubits):
                rZ, rX, rY = self._triad_row_indices(ell=ell, q=q)
                # theta_{ell,q,A} = c_A(ell) * <C[r_A], y_ell>
                thZ = float(self._cZ[ell]) * float(np.dot(self._Crows[rZ], y_ell))
                thX = float(self._cX[ell]) * float(np.dot(self._Crows[rX], y_ell))
                thY = float(self._cY[ell]) * float(np.dot(self._Crows[rY], y_ell))
                qml.RZ(phi=thZ, wires=q)
                qml.RX(phi=thX, wires=q)
                qml.RY(phi=thY, wires=q)

            # GF-checker dyadics with deterministic randomized boosts
            self._apply_gf_checker_dyadics(ell)

    # ---------------- internal helpers ----------------
    def _prepare_input(self, x: np.ndarray) -> np.ndarray:
        v = np.asarray(x, dtype=float).reshape(-1)
        if v.size < self.n_features:
            v = np.pad(v, (0, self.n_features - v.size), mode="constant")
        elif v.size > self.n_features:
            v = v[: self.n_features]
        return v - 0.5

    # Q_ell wrappers ----------------------------------------------------------
    def _apply_Q(self, ell: int, x: np.ndarray) -> np.ndarray:
        # alternate: even ell -> DCT-II, odd ell -> block-Hadamard (64 ⊕ 16)
        if (ell % 2) == 0:
            y = self._dct2_ortho(x)
        else:
            y = self._hadamard_block(x)
        # wrap by fixed signed diagonal and permutation
        y = y * self._sign80
        y = y[self._perm80]
        return y

    def _dct2_ortho(self, v: np.ndarray) -> np.ndarray:
        n = v.shape[0]
        k = np.arange(n, dtype=float)
        j = np.arange(n, dtype=float)
        angles = (math.pi / n) * np.outer(k, (j + 0.5))
        C = np.cos(angles)
        y = C @ v
        y[0] *= math.sqrt(1.0 / n)
        if n > 1:
            y[1:] *= math.sqrt(2.0 / n)
        return y

    def _fwht_inplace(self, a: np.ndarray) -> None:
        # Fast Walsh-Hadamard Transform, in-place, assumes len(a) is power of two
        h = 1
        n = a.shape[0]
        while h < n:
            for i in range(0, n, h * 2):
                for j in range(i, i + h):
                    x = a[j]
                    y = a[j + h]
                    a[j] = x + y
                    a[j + h] = x - y
            h *= 2
        # normalization
        a /= math.sqrt(n)

    def _hadamard_block(self, v: np.ndarray) -> np.ndarray:
        # apply H_64 on first 64 entries and H_16 on last 16 entries
        out = np.empty_like(v)
        a = v[:64].astype(float).copy()
        b = v[64:].astype(float).copy()  # length 16
        self._fwht_inplace(a)
        self._fwht_inplace(b)
        out[:64] = a
        out[64:] = b
        return out

    def _make_signs_80(self) -> np.ndarray:
        # deterministic Rademacher-like signs using popcount hash
        signs = np.ones(self.n_features, dtype=float)
        for j in range(self.n_features):
            key = (57 * j + 11) & 0x7FFFFFFF
            # popcount parity
            parity = bin(key).count("1") & 1
            signs[j] = -1.0 if parity else 1.0
        return signs

    def _make_perm_80(self) -> np.ndarray:
        # permutation j -> (47*j + 23) mod 80 (47 coprime to 80)
        return np.array([(47 * j + 23) % self.n_features for j in range(self.n_features)], dtype=int)

    # C rows from Hadamard_128 restricted to columns S ----------------------------------
    def _hadamard_128(self) -> np.ndarray:
        # build 128x128 Sylvester matrix with entries in {+1,-1}
        H = np.array([[1]], dtype=float)
        for _ in range(7):  # 2^7 = 128
            H = np.block([[H, H], [H, -H]])
        return H  # unnormalized

    def _select_cols_S(self) -> np.ndarray:
        # choose 80 distinct columns via affine map (13*j + 29) mod 128 (13 coprime with 128)
        S = [(13 * j + 29) % 128 for j in range(self.n_features)]
        return np.array(S, dtype=int)

    def _build_Crows(self, cols_S: np.ndarray) -> np.ndarray:
        H128 = self._hadamard_128()  # entries +/-1
        C = H128[:, cols_S] / math.sqrt(float(cols_S.size))
        return C.astype(float)

    # Anti-resonant scalers --------------------------------------------------------------
    def _halton(self, index: int, base: int) -> float:
        # standard Halton sequence in (0,1)
        f = 1.0
        r = 0.0
        i = index
        while i > 0:
            f = f / base
            r = r + f * (i % base)
            i //= base
        return r

    def _build_axis_scales(self, axis: str, L: int) -> np.ndarray:
        arr = np.zeros(L, dtype=float)
        alpha = self._alpha[axis]
        beta = self._beta[axis]
        xi = self._xi[axis]
        p = self._halton_base[axis]
        for ell in range(1, L + 1):  # 1-indexed
            s = (alpha * ell) + xi * math.fmod(beta * ell, 1.0) + 0.006 * self._halton(ell, p)
            s_frac = s - math.floor(s)
            arr[ell - 1] = self.lambda_scale * math.pi * (self.eps_axis + (1.0 - self.eps_axis) * s_frac)
        return arr

    # Triad mapping (modular bijection + masks) -----------------------------------------
    def _q_to_qhat(self, q: int) -> int:
        return (q * self._a2) % self._P

    def _lfsr_state(self, ell: int, q: int) -> int:
        # simple deterministic state in 1..127 (not a full LFSR implementation, but deterministic)
        qhat = self._q_to_qhat(q)
        s = (qhat + (q % self._P) + 53 * (ell + 1) + 1) % self._P
        return 1 + (s % self._P)  # 1..127

    def _triad_row_indices(self, ell: int, q: int) -> Tuple[int, int, int]:
        # base 7-bit row id from state
        s = self._lfsr_state(ell=ell, q=q) - 1  # 0..126
        rZ128 = s & 0x7F
        m1 = (3 * q + 5) % 128
        m2 = (5 * q + 11) % 128
        rX128 = (rZ128 ^ (32 ^ m1)) & 0x7F
        rY128 = (rZ128 ^ (64 ^ m2)) & 0x7F
        return int(rZ128), int(rX128), int(rY128)

    # Dyadics with boosts ----------------------------------------------------------------
    def _edges_ring(self, delta: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        edges: List[Tuple[int, int]] = []
        for i in range(n):
            j = (i + delta) % n
            if i < j:
                edges.append((i, j))
        return edges

    def _plan_boost_schedule(self) -> Tuple[List[int], Dict[int, List[Tuple[int, int]]]]:
        L = self.depth
        boost_layers: List[int] = []
        boost_edges: Dict[int, List[Tuple[int, int]]] = {}
        if not self.use_boosts or self.boosts_per_window <= 0 or L == 0:
            return boost_layers, boost_edges

        # LCG parameters (Hull-Dobell conditions)
        mod = 2 ** 31 - 1
        a = 1103515245
        c = 12345
        state = (self.seed ^ 0x9E3779B1) & 0x7FFFFFFF
        if state == 0:
            state = 1

        def rnd() -> int:
            nonlocal state
            state = (a * state + c) % mod
            return state

        for w0 in range(0, L, self.window_K):
            w_end = min(w0 + self.window_K, L)
            window_len = w_end - w0
            # pick distinct layers within window
            picks = set()
            tries = 0
            while len(picks) < min(self.boosts_per_window, window_len) and tries < 32 * window_len:
                r = rnd()
                idx = w0 + (r % window_len)
                picks.add(idx)
                tries += 1
            for ell in sorted(picks):
                boost_layers.append(ell)
                # choose M distinct NN edges (Δ=1)
                nn_edges = self._edges_ring(delta=1)
                M = int(math.ceil(len(nn_edges) / 2.0))
                # seeded selection via LCG permutation
                order = list(range(len(nn_edges)))
                # simple Fisher-Yates driven by rnd
                for i in range(len(order) - 1, 0, -1):
                    j = rnd() % (i + 1)
                    order[i], order[j] = order[j], order[i]
                sel = [nn_edges[i] for i in order[:M]]
                boost_edges[ell] = sel
        return boost_layers, boost_edges

    def _apply_gf_checker_dyadics(self, ell: int) -> None:
        # basis pre-rotation F_cb: RY(pi/2) on even wires
        for q in range(self.n_qubits):
            if (q % 2) == 0:
                qml.RY(phi=(math.pi / 2.0), wires=q)
        # layer-dependent global basis G_ell
        g_type = ell % 3  # 0:I, 1:H, 2:S then H
        if g_type == 1:
            for q in range(self.n_qubits):
                qml.H(wires=q)
        elif g_type == 2:
            for q in range(self.n_qubits):
                qml.S(wires=q)
                qml.H(wires=q)

        # base dyadics on ring with distance Δ_ell
        delta = self._delta_cycle[ell % len(self._delta_cycle)]
        theta = self.theta_base / math.sqrt(1.0 + float(delta))
        if theta != 0.0:
            for (i, j) in self._edges_ring(delta=delta):
                qml.IsingZZ(phi=theta, wires=[i, j])

        # boosted edges on Δ=1 for selected layers
        if self.use_boosts and ell in self._boost_layers and self.theta_boost != 0.0:
            for (i, j) in self._boost_edges.get(ell, []):
                qml.IsingZZ(phi=self.theta_boost, wires=[i, j])

        # undo G_ell
        if g_type == 1:
            for q in range(self.n_qubits):
                qml.H(wires=q)  # self-adjoint
        elif g_type == 2:
            for q in range(self.n_qubits):
                qml.H(wires=q)
                qml.adjoint(qml.S)(wires=q)

        # undo F_cb
        for q in range(self.n_qubits):
            if (q % 2) == 0:
                qml.RY(phi=-(math.pi / 2.0), wires=q)
