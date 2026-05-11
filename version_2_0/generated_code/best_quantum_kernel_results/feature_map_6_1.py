import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from itertools import combinations
from typing import List, Tuple


class TriMix2PassEC3FFTFeatureMap(BaseFeatureMap):
    """TriMix-2Pass-EC3-FFT feature map.

    Deterministic two-pass, connectivity-aware expander entangling (EC3 subset: ZZ + ZX),
    with robust global scaling and FFT-driven single-qubit uploads. MultiRZ is disabled by design.

    Args:
        n_qubits (int): number of qubits.
        d_exp (int, optional): number of expander steps (sizes of the step set). Defaults to 2.
        theta_target (float, optional): target RMS angle upper bound (radians). Defaults to np.pi/6.
        scale (float | None, optional): deterministic global scale s used as divisor for features.
            If None, a conservative default 0.5 is used (s ≈ max std for inputs in [0,1]). Defaults to None.
        lambda_impl (float, optional): implementability tradeoff λ for step selection. Defaults to 0.1.
        use_aqft (bool, optional): whether to insert an AQFT mixer between passes. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        d_exp: int = 2,
        theta_target: float = float(np.pi / 6.0),
        scale: float | None = None,
        lambda_impl: float = 0.1,
        use_aqft: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.d_exp: int = int(max(1, d_exp))
        self.theta_target: float = float(theta_target)
        # global scale s (deterministic, non-trainable)
        self.scale: float = float(scale) if scale is not None else 0.5
        # connectivity-aware step selection tradeoff
        self.lambda_impl: float = float(max(0.0, lambda_impl))
        # AQFT mixer usage and order
        self.use_aqft: bool = bool(use_aqft)
        self.aqft_order: int = max(0, min(2, self.n_qubits - 2))  # small order, safe default

        # fixed constants (non-essential to expose)
        self._rho_prim: float = 0.6  # RZZ primitive cost factor (CNOT equivalents)
        self._swap_cnot_equiv: float = 3.0
        # amplitude ratios (upload strengths)
        self._r_alpha_y: float = 1.0
        self._r_alpha_x: float = 0.8
        self._r_alpha_z: float = 0.5
        self._r_beta: float = 0.7        # ZZ channel
        self._r_beta_conj: float = 0.4   # ZX channel
        self._r_eps: float = 0.02        # micro-dither scale (constant RZ pre-twist)

        # select step set S deterministically given (Q, d_exp, lambda_impl)
        self._steps: Tuple[int, ...] = self._select_steps()
        # fixed micro-dither pattern per wire (deterministic)
        rng = np.random.RandomState(23)
        self._dither: np.ndarray = rng.uniform(low=-1.0, high=1.0, size=self.n_qubits)

    # --------------------- internal helpers ---------------------
    def _spectral_gap(self, steps: Tuple[int, ...]) -> float:
        """Compute spectral gap Δ(S) for the circulant graph with step set S on Q nodes."""
        Q = self.n_qubits
        if Q <= 1:
            return 0.0
        deg = 2.0 * len(steps)
        # eigenvalues of circulant adjacency: lambda_k = sum_s 2*cos(2π k s / Q)
        ks = np.arange(1, Q)  # exclude k=0
        vals = []
        for k in ks:
            lam = 0.0
            for s in steps:
                lam += 2.0 * np.cos(2.0 * np.pi * k * s / Q)
            vals.append(lam)
        max_off = max(vals) if vals else 0.0
        return float(deg - max_off)

    def _impl_cost(self, steps: Tuple[int, ...]) -> float:
        """Implementability cost C_impl(S) (avg_chain_hop proxy, deterministic)."""
        cost = 0.0
        for s in steps:
            d_chain = float(min(s, self.n_qubits - s))  # ring distance proxy mapped to chain
            per_edge = self._rho_prim + self._swap_cnot_equiv * max(0.0, d_chain - 1.0)
            cost += per_edge
        return float(cost)

    def _select_steps(self) -> Tuple[int, ...]:
        """Choose step set S by maximizing Score(S) = Δ(S) - λ C_impl(S)."""
        Q = self.n_qubits
        max_step = max(1, Q // 2)
        candidates = list(range(1, max_step + 1))
        best_S: Tuple[int, ...] | None = None
        best_score = -1e18
        for comb in combinations(candidates, min(self.d_exp, len(candidates))):
            gap = self._spectral_gap(comb)
            cost = self._impl_cost(comb)
            score = gap - self.lambda_impl * cost
            # tie-break: smaller average chain hop
            if (score > best_score) or (
                np.isclose(score, best_score) and np.mean(comb) < (np.mean(best_S) if best_S else 1e9)
            ):
                best_S = comb
                best_score = score
        return tuple(best_S) if best_S is not None else (1,)

    def _edge_layers(self, step: int) -> List[List[Tuple[int, int]]]:
        """Two-color edge partition for ring step 'step'. Returns list of color classes of (u,v)."""
        Q = self.n_qubits
        edges = []
        for i in range(Q):
            j = (i + step) % Q
            if i < j:  # avoid duplicates
                edges.append((i, j))
        color0 = [(u, v) for (u, v) in edges if (u % 2) == 0]
        color1 = [(u, v) for (u, v) in edges if (u % 2) == 1]
        return [color0, color1]

    def _reduce_time_features(self, x_scaled: np.ndarray) -> np.ndarray:
        """Stride-mean downsampling from 80 -> Q by averaging indices i, i+Q, ..."""
        Q = self.n_qubits
        out = np.zeros(Q, dtype=float)
        for q in range(Q):
            idxs = list(range(q, x_scaled.shape[0], Q))
            if idxs:
                out[q] = float(np.mean(x_scaled[idxs]))
            else:
                out[q] = 0.0
        return out

    def _fft_features(self, x_centered: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Real/imag parts from rFFT bins k=1..Q (k=0 omitted)."""
        Q = self.n_qubits
        X = np.fft.rfft(x_centered, n=x_centered.shape[0])
        # drop DC (k=0), take next Q bins
        real = np.zeros(Q, dtype=float)
        imag = np.zeros(Q, dtype=float)
        take = min(Q, max(0, X.shape[0] - 1))
        if take > 0:
            real[:take] = np.real(X[1 : 1 + take])
            imag[:take] = np.imag(X[1 : 1 + take])
        # simple normalization to keep magnitudes moderate
        norm = float(np.sqrt(x_centered.shape[0]))
        if norm > 0:
            real /= norm
            imag /= norm
        return real, imag

    # --------------------- quantum feature map ---------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the TriMix-2Pass-EC3-FFT feature map.

        Args:
            x (np.ndarray): input data shape is (80,). Values assumed in [0, 1].
        """
        Q = self.n_qubits
        wires = list(range(Q))

        # robust centering and scaling (deterministic, non-trainable)
        x = np.asarray(x, dtype=float)
        xc = x - 0.5
        s = self.scale if self.scale > 0 else 1.0
        x_scaled = xc / s

        # per-qubit linear features
        tvec = self._reduce_time_features(x_scaled)  # time-domain stride mean (linear)
        fft_r, fft_i = self._fft_features(xc)        # frequency-domain (linear in x)

        # global amplitude base
        base = float(self.theta_target / s)
        alpha_y = self._r_alpha_y * base
        alpha_x = self._r_alpha_x * base
        alpha_z = self._r_alpha_z * base
        beta = self._r_beta * base
        beta_c = self._r_beta_conj * base
        eps = self._r_eps * base

        # small constant pre-twist (dither), independent of data
        for w in wires:
            qml.RZ(phi=float(eps * self._dither[w]), wires=w)

        # Pass 1: local uploads (Y and Z) followed by EC3 (ZZ + ZX)
        thetas_y = alpha_y * tvec
        thetas_z = alpha_z * fft_i
        qml.AngleEmbedding(features=thetas_y, wires=wires, rotation="Y")
        qml.AngleEmbedding(features=thetas_z, wires=wires, rotation="Z")

        # EC3 subset: ZZ and ZX per expander layer (connectivity-aware steps)
        for s_step in self._steps:
            for color_edges in self._edge_layers(step=s_step):
                # ZZ channel (linear angle from time-domain feature differences)
                for (u, v) in color_edges:
                    angle = float(beta * (tvec[u] - tvec[v]))
                    qml.IsingZZ(phi=angle, wires=[u, v])
                # ZX channel (conjugated single-endpoint via H on target)
                for (u, v) in color_edges:
                    angle_c = float(beta_c * (fft_r[u] - fft_r[v]))
                    qml.Hadamard(wires=v)
                    qml.IsingZZ(phi=angle_c, wires=[u, v])
                    qml.Hadamard(wires=v)

        # Optional AQFT mixer (order kept small)
        if self.use_aqft and Q >= 2 and self.aqft_order >= 0:
            qml.AQFT(order=int(self.aqft_order), wires=wires)

        # Pass 2: local uploads (X) and second EC3 sweep with rolled features
        thetas_x = alpha_x * fft_r
        qml.AngleEmbedding(features=thetas_x, wires=wires, rotation="X")

        # decorrelate angles slightly by a deterministic roll
        tvec2 = np.roll(tvec, 1)
        fft_r2 = np.roll(fft_r, -1)

        for s_step in self._steps[::-1]:
            for color_edges in self._edge_layers(step=s_step):
                # ZZ channel
                for (u, v) in color_edges:
                    angle = float(beta * (tvec2[u] - tvec2[v]))
                    qml.IsingZZ(phi=angle, wires=[u, v])
                # ZX channel
                for (u, v) in color_edges:
                    angle_c = float(beta_c * (fft_r2[u] - fft_r2[v]))
                    qml.Hadamard(wires=v)
                    qml.IsingZZ(phi=angle_c, wires=[u, v])
                    qml.Hadamard(wires=v)

        # final small Z tweak to stabilize phases (data-linear)
        qml.AngleEmbedding(features=thetas_z * 0.5, wires=wires, rotation="Z")
