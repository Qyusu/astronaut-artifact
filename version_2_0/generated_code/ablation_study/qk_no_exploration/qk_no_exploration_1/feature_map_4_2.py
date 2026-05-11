import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Tuple, List


class QMixOALCFeatureMap(BaseFeatureMap):
    """QMix-OA-LC v3 feature map: OA-based slotting with deterministic mixers and device-adaptive depth.

    Circuit structure per layer: U_ell(x) = E_ell D_ell(Q x'), with D_ell performing RZ -> RX -> RY
    single-qubit linear encodings and E_ell an expander-style ZZ entangler possibly framed to XX/YY.

    Args:
        n_qubits (int): Number of qubits.
        mode (str, optional): Deployment mode: 'auto', 'device-aware', or 'fixed'. Defaults to 'auto'.
        L_budget (int, optional): Max depth budget used in auto/device-aware mode. Defaults to 6.
        fixed_L0 (Optional[int], optional): Fixed number of layers for 'fixed' mode. If None,
            it is computed as ceil(D/(3*n_ref)). Defaults to None.
        n_ref (int, optional): Reference qubit count for computing L0 in fixed mode. Defaults to 10.
        enc_lambda (float, optional): Encoder strength factor lambda (angles scale is lambda * pi).
            Defaults to 0.30.
        theta0 (float, optional): Base ZZ coupling for entanglers. Defaults to np.pi/16.
        gamma (float, optional): Taper exponent for entangling schedule. Defaults to 0.5.
        kappa (float, optional): Per-feature floor coefficient for encoder strengths. Defaults to 0.05.

    Notes:
        - Set `self.feature_std = np.ndarray(shape=(D,))` externally to enable per-feature floors.
          If None, unit standard deviations are assumed.
        - No measurements are applied. This prepares a feature state for kernel methods.
    """

    def __init__(
        self,
        n_qubits: int,
        mode: str = "auto",
        L_budget: int = 6,
        fixed_L0: Optional[int] = None,
        n_ref: int = 10,
        enc_lambda: float = 0.30,
        theta0: float = float(np.pi / 16.0),
        gamma: float = 0.5,
        kappa: float = 0.05,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.mode: str = str(mode)
        self.L_budget: int = int(L_budget)
        self.fixed_L0: Optional[int] = None if fixed_L0 is None else int(fixed_L0)
        self.n_ref: int = int(n_ref)
        self.enc_lambda: float = float(enc_lambda)
        self.theta0: float = float(theta0)
        self.gamma: float = float(gamma)
        self.kappa: float = float(kappa)

        # internal deterministic schedules
        self._axis_alphas: np.ndarray = np.array([0.618, 0.414, 0.732], dtype=float)
        self._axis_betas: np.ndarray = np.array([0.0, 0.2, 0.4], dtype=float)
        self._lambda_pi: float = float(np.pi)

        # dataset statistics placeholder for per-feature floors
        self.feature_std: Optional[np.ndarray] = None

        # mixer selection cache per dimensionality
        self._mixer_choice: dict[int, str] = {}
        self._chirp_cache: dict[int, np.ndarray] = {}
        self._block_size_cache: dict[int, int] = {}

        # expander stride (near n/3) chosen coprime to n
        self._g1: int = self._nearest_coprime_step(n_qubits, max(1, n_qubits // 3))

    # ------------------------ public API ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        vec = np.asarray(x, dtype=float).ravel()
        d: int = int(vec.shape[0])
        if d == 0:
            return

        # determine layer count according to mode
        L = self._determine_layers(d=d)

        # pre-normalization by feature std (if provided)
        sigma = self._get_feature_std(d=d)
        x_prime = vec / sigma

        # select and cache mixer kind for this dimension (block-hadamard or chirp-dft)
        if d not in self._mixer_choice:
            self._mixer_choice[d] = self._select_mixer_kind(d=d)

        # OA axis shifts (deterministic)
        axis_shifts = self._axis_shifts(d)

        for ell in range(L):
            # deterministic mixer Q applied to x'
            y = self._apply_mixer(x=x_prime, d=d, ell=ell)

            # OA→permutation mapping S_ell as a permutation pi_ell over [0..d-1]
            pi_ell = self._oa_permutation(d=d, ell=ell)

            # compute layer-wise tau according to mode
            tau = self._layer_tau(d=d, L=L, ell=ell)

            # three-axis linear encoders
            # RZ
            for q in range(self.n_qubits):
                j_idx = (q + tau + axis_shifts[0]) % d
                j = int(pi_ell[j_idx])
                phi = self._encoder_coeff(ell=ell, j=j, axis=0, sigma=sigma) * y[j]
                qml.RZ(phi=float(phi), wires=q)
            # RX
            for q in range(self.n_qubits):
                j_idx = (q + tau + axis_shifts[1]) % d
                j = int(pi_ell[j_idx])
                phi = self._encoder_coeff(ell=ell, j=j, axis=1, sigma=sigma) * y[j]
                qml.RX(phi=float(phi), wires=q)
            # RY
            for q in range(self.n_qubits):
                j_idx = (q + tau + axis_shifts[2]) % d
                j = int(pi_ell[j_idx])
                phi = self._encoder_coeff(ell=ell, j=j, axis=2, sigma=sigma) * y[j]
                qml.RY(phi=float(phi), wires=q)

            # expander-aware entangler with mild tapering and frame cycling
            self._apply_entangler_layer(ell=ell)

    # ------------------------ helper methods ------------------------
    def _determine_layers(self, d: int) -> int:
        if self.mode == "device-aware":
            return max(1, int(np.ceil(d / (3.0 * self.n_qubits))))
        if self.mode == "fixed":
            if self.fixed_L0 is not None:
                return max(1, int(self.fixed_L0))
            return max(1, int(np.ceil(d / (3.0 * max(1, self.n_ref)))))
        # auto: choose device-aware if feasible within budget, else fixed-L0
        need_n = int(np.ceil(d / (3.0 * max(1, self.L_budget))))
        if self.n_qubits >= need_n:
            return max(1, int(np.ceil(d / (3.0 * self.n_qubits))))
        # fallback fixed-L0
        if self.fixed_L0 is not None:
            return max(1, int(self.fixed_L0))
        return max(1, int(np.ceil(d / (3.0 * max(1, self.n_ref)))))

    def _get_feature_std(self, d: int) -> np.ndarray:
        if self.feature_std is None:
            return np.ones(d, dtype=float)
        s = np.asarray(self.feature_std, dtype=float).ravel()
        if s.shape[0] != d:
            return np.ones(d, dtype=float)
        s = np.where(s > 1e-8, s, 1.0)  # avoid divide-by-zero; if tiny, treat as 1
        return s

    @staticmethod
    def _axis_shifts(d: int) -> Tuple[int, int, int]:
        return (0, int(d // 3), int((2 * d) // 3))

    def _layer_tau(self, d: int, L: int, ell: int) -> int:
        # deterministic layer-wise shift
        if self.mode == "device-aware" or (
            self.mode == "auto" and self.n_qubits >= int(np.ceil(d / (3.0 * max(1, self.L_budget))))
        ):
            # τ_ell = (δ * ell) mod D with δ coprime to D
            delta = self._nearest_coprime_step(d, max(1, d // 7))
            return int((delta * ell) % d)
        # fixed-L0 mode: τ_ell spaced across D
        return int(np.round(ell * (d / max(1, L))) % d)

    # ----- OA → permutation -----
    def _oa_permutation(self, d: int, ell: int) -> np.ndarray:
        M = self._next_prime(int(np.ceil(1.25 * d)))
        a = (2 * ell + 1) % M
        if a == 0:
            a = 1
        b = (ell * (ell + 1) + 3) % M
        i = np.arange(d, dtype=int)
        symbols = (a * i + b) % M
        # lexicographic argsort by (symbol, index)
        keys = symbols.astype(np.int64) * (d + 1) + i
        return np.argsort(keys, kind="mergesort")

    # ----- encoder coefficients -----
    def _encoder_coeff(self, ell: int, j: int, axis: int, sigma: np.ndarray) -> float:
        # c_A(ell,j) = max(kappa * sigma_j * pi, lambda * pi * frac(alpha_A*(ell+1)+beta_A))
        base = self.enc_lambda * self._lambda_pi * self._frac(self._axis_alphas[axis] * (ell + 1) + self._axis_betas[axis])
        floor = self.kappa * float(sigma[j]) * self._lambda_pi
        return float(max(floor, base))

    # ----- mixer selection and application -----
    def _select_mixer_kind(self, d: int) -> str:
        # compute mu_proxy for two candidates and choose by threshold τ1=0.12
        tau1 = 0.12
        # block-hadamard proxy
        B = self._choose_block_size(d)
        self._block_size_cache[d] = B
        mu_bh = self._mu_proxy(d=d, kind="block-hadamard")
        if mu_bh <= tau1:
            return "block-hadamard"
        # chirp-dft proxy
        mu_chirp = self._mu_proxy(d=d, kind="chirp-dft")
        if mu_chirp <= mu_bh:
            return "chirp-dft"
        return "block-hadamard"

    def _apply_mixer(self, x: np.ndarray, d: int, ell: int) -> np.ndarray:
        kind = self._mixer_choice.get(d, "block-hadamard")
        if kind == "block-hadamard":
            B = self._block_size_cache.get(d, self._choose_block_size(d))
            return self._block_hadamard_transform(x=x, B=B)
        # chirp-dft hybrid (real output)
        return self._chirp_dft_transform(x=x, d=d)

    def _block_hadamard_transform(self, x: np.ndarray, B: int) -> np.ndarray:
        # apply FWHT per block of size B with zero padding inside block
        d = int(x.shape[0])
        out = np.empty_like(x, dtype=float)
        for start in range(0, d, B):
            end = min(start + B, d)
            blk = np.zeros(B, dtype=float)
            blk[: end - start] = x[start:end]
            # FWHT in-place
            h = 1
            while h < B:
                for i in range(0, B, h * 2):
                    for j in range(i, i + h):
                        a = blk[j]
                        b = blk[j + h]
                        blk[j] = a + b
                        blk[j + h] = a - b
                h *= 2
            blk *= (1.0 / np.sqrt(B))
            out[start:end] = blk[: end - start]
        return out

    def _chirp_dft_transform(self, x: np.ndarray, d: int) -> np.ndarray:
        # y = Re( ifft( C * fft(x) ) ), C_k = exp( i*pi*r*k^2 ) with fixed r
        if d not in self._chirp_cache:
            r = 1.0 / (2.0 * np.pi)
            k = np.arange(d, dtype=float)
            self._chirp_cache[d] = np.exp(1j * np.pi * r * (k ** 2))
        C = self._chirp_cache[d]
        y = np.fft.ifft(C * np.fft.fft(x))
        return y.real.astype(float)

    def _choose_block_size(self, d: int) -> int:
        # choose power-of-two block size up to 128 (or next pow2 >= d if smaller)
        target = 128
        if d <= 64:
            target = 64
        if d <= 32:
            target = 32
        if d <= 16:
            target = 16
        return int(target)

    def _mu_proxy(self, d: int, kind: str) -> float:
        # Sample up to s columns by applying the transform to basis vectors
        s = int(min(64, d))
        idxs = np.linspace(0, d - 1, num=s, dtype=int)
        cols = np.zeros((s, d), dtype=float)
        for t, k in enumerate(idxs):
            e = np.zeros(d, dtype=float)
            e[k] = 1.0
            if kind == "block-hadamard":
                cols[t] = self._block_hadamard_transform(x=e, B=self._choose_block_size(d))
            else:
                cols[t] = self._chirp_dft_transform(x=e, d=d)
        # normalize columns
        norms = np.linalg.norm(cols, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        cols /= norms
        # compute max off-diagonal absolute inner product
        mu = 0.0
        for i in range(s):
            vi = cols[i]
            for j in range(i + 1, s):
                mu = max(mu, float(abs(np.dot(vi, cols[j]))))
        return mu

    # ----- entangler -----
    def _apply_entangler_layer(self, ell: int) -> None:
        n = self.n_qubits
        if n < 2:
            return
        # edges: ring (delta=1) + expander stride g1
        deltas = sorted(set([1, self._g1]))
        edges = self._edges_from_deltas(n=n, deltas=deltas)
        mean_delta = float(np.mean([min(d, n - d) for d in deltas]))
        theta = float(self.theta0 / ((1.0 + mean_delta) ** self.gamma))

        # frame cycling: 0->ZZ, 1->XX via H, 2->YY via Rx(pi/2)
        frame = ell % 3
        if frame == 1:
            for w in range(n):
                qml.Hadamard(wires=w)
        elif frame == 2:
            for w in range(n):
                qml.RX(phi=float(np.pi / 2.0), wires=w)

        for (i, j) in edges:
            qml.IsingZZ(phi=theta, wires=[i, j])

        if frame == 1:
            for w in range(n):
                qml.Hadamard(wires=w)
        elif frame == 2:
            for w in range(n):
                qml.RX(phi=float(-np.pi / 2.0), wires=w)

    @staticmethod
    def _edges_from_deltas(n: int, deltas: List[int]) -> List[Tuple[int, int]]:
        es = set()
        for dlt in deltas:
            for q in range(n):
                r = (q + dlt) % n
                a, b = (q, r) if q < r else (r, q)
                if a != b:
                    es.add((a, b))
        return sorted(list(es))

    # ----- utilities -----
    @staticmethod
    def _frac(v: float) -> float:
        return float(v - np.floor(v))

    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _nearest_coprime_step(self, n: int, start: int) -> int:
        if n <= 2:
            return 1 if n == 2 else 0
        s = max(1, min(n - 1, int(start)))
        if self._gcd(s, n) == 1:
            return s
        for k in range(1, n):
            for c in (s - k, s + k):
                if 1 <= c <= n - 1 and (self._gcd(c, n) == 1):
                    return c
        return 1

    @staticmethod
    def _next_prime(m: int) -> int:
        def is_prime(k: int) -> bool:
            if k < 2:
                return False
            if k % 2 == 0:
                return k == 2
            r = int(np.sqrt(k))
            for p in range(3, r + 1, 2):
                if k % p == 0:
                    return False
            return True
        x = max(2, int(m))
        while not is_prime(x):
            x += 1
        return x
