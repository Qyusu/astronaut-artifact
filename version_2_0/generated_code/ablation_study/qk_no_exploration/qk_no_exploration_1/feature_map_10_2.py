import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List, Tuple


class TriadPRPLCGFChkCovV3FeatureMap(BaseFeatureMap):
    """Triad-PRP-LC-GFChk-Cov-v3 feature map (Seed-validated SRHT + Robust Residuals +
    Global-frame checkerboard entangling with coverage-first allocation).

    Args:
        n_qubits (int): number of qubits
        layers (Optional[int]): circuit depth L. If None, set via coverage rule.
        theta0 (float): base rotation scale for triad projections.
        lambda0 (float): modulation amplitude for single-qubit rotation scaling.
        gamma (float): residual projector scale.
        mixer (str): classical mixer base, one of {"hadamard", "dct"}. Default "hadamard".
        seed (int): RNG seed for deterministic SRHT, mixers and triad pool.
    """

    # fixed design constants
    _N_FEAT: int = 80       # input feature dimension
    _R_STAR: int = 128      # triad pool size
    _RHO: float = 1.2       # depth inflation factor for default L

    # SRHT validation defaults
    _SRHT_EPS: float = 0.30
    _SRHT_S_MAX: int = 5

    # coherence threshold tau_coh = 10 / sqrt(R)
    _COH_MULT: float = 10.0

    # residual projector defaults
    _RES_STEP: int = 17
    _KAPPA_BOUND: float = 1e4
    _TAU_MIN: float = 1e-12

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        theta0: float = float(np.pi / 48),
        lambda0: float = 0.36,
        gamma: float = float(0.04 * np.pi * 0.38),
        mixer: str = "hadamard",
        seed: int = 7,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.theta0: float = float(theta0)
        self.lambda0: float = float(lambda0)
        self.gamma: float = float(gamma)
        self.mixer: str = mixer.lower()
        self.seed: int = int(seed)

        # working dimension (SRHT output)
        self._R: int = self._N_FEAT

        # default depth via coverage rule: L >= ceil(rho * 80 * B / (3n))
        B = int(np.ceil(self._N_FEAT / max(1, self.n_qubits)))
        if layers is None:
            L = int(np.ceil(self._RHO * self._N_FEAT * B / (3 * max(1, self.n_qubits))))
        else:
            L = int(layers)
        self.layers: int = max(1, L)

        # base orthonormal frames
        self._H80 = self._hadamard_block_80()  # 80x80 orthonormal
        self._DCT80 = self._dct_matrix(self._N_FEAT)

        # build SRHT with seed validation
        self._srht_D, self._srht_P = self._build_validated_srht(self.seed)

        # per-layer classical mixers Q_l: sign +/- and permutation, with base frame
        rng = np.random.RandomState(self.seed + 101)
        self._mix_perm: List[np.ndarray] = []
        self._mix_sign: List[np.ndarray] = []
        for _ in range(self.layers):
            perm = rng.permutation(self._R)
            signs = rng.choice([-1.0, 1.0], size=self._R).astype(float)
            self._mix_perm.append(perm)
            self._mix_sign.append(signs)

        # triad pool in R-dim with coherence check
        self._triads = self._build_coherent_triads()

        # residual projector precompute v_{T,q} for all triads and qubits
        self._HR = self._H80  # Hadamard frame for residual probes (80x80)
        self._res_v = self._precompute_residual_vectors()

    # --------------------- public API ---------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample with 80 PCA features.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._N_FEAT:
            raise ValueError(f"Expected input of shape ({self._N_FEAT},), got {x.shape}.")

        # SRHT embedding z in R^R (R=80). Centering to improve balance.
        z = self._apply_srht(x - 0.5)

        wires = list(range(self.n_qubits))
        for l in range(self.layers):
            # classical mixer y_l = Q_l z
            y = self._apply_mixer(l, z)

            # single-qubit encodings (triad projections + residual)
            for q in wires:
                t_idx = self._triad_index(l, q)
                axes = self._triads[t_idx]  # shape (3, R)

                pX = float(np.dot(axes[0], y))
                pY = float(np.dot(axes[1], y))
                pZ = float(np.dot(axes[2], y))

                # deterministic layer-wise modulation
                mX = 1.0 + self.lambda0 * np.sin(0.62 * (l + 1) + 0.11)
                mY = 1.0 + self.lambda0 * np.sin(0.62 * (l + 1) + 0.41)
                mZ = 1.0 + self.lambda0 * np.sin(0.62 * (l + 1) + 0.73)

                aX = self.theta0 * mX * pX
                aY = self.theta0 * mY * pY
                aZ = self.theta0 * mZ * pZ

                # residual projector along orthogonal complement
                v = self._res_v[t_idx, q]
                if self._res_has[t_idx, q]:
                    aZ = aZ + self.gamma * float(np.dot(v, y))

                # apply rotations
                qml.RZ(phi=aZ, wires=q)
                qml.RY(phi=aY, wires=q)
                qml.RX(phi=aX, wires=q)

            # global-frame checkerboard entangling (CZ, Clifford)
            if l % 2 == 0:
                pairs = [(i, i + 1) for i in range(0, self.n_qubits - 1, 2)]
            else:
                pairs = [(i, i + 1) for i in range(1, self.n_qubits - 1, 2)]
            for a, b in pairs:
                qml.CZ(wires=[a, b])

    # --------------------- SRHT and mixers ---------------------
    def _apply_srht(self, x: np.ndarray) -> np.ndarray:
        # Sx = (1/sqrt(R)) * P * H * (D * x)
        if self.mixer == "dct":
            H = self._DCT80
        else:
            H = self._H80
        Dx = self._srht_D * x
        hx = H @ Dx
        z = hx[self._srht_P]
        z = z / np.sqrt(self._R)
        return z

    def _apply_mixer(self, layer: int, z: np.ndarray) -> np.ndarray:
        # y = Q_l z = base_frame @ z, then permute and sign
        base = self._H80 if self.mixer == "hadamard" else self._DCT80
        y = base @ z
        perm = self._mix_perm[layer]
        signs = self._mix_sign[layer]
        return y[perm] * signs

    def _build_validated_srht(self, seed0: int) -> Tuple[np.ndarray, np.ndarray]:
        eps = self._SRHT_EPS
        eps_test = eps / 2.0
        H = self._H80 if self.mixer == "hadamard" else self._DCT80
        # probe set T in R^M
        T = self._build_probe_set(self._N_FEAT, H)
        s = int(seed0)
        for attempt in range(self._SRHT_S_MAX + 2):
            rng = np.random.RandomState(s)
            D = rng.choice([-1.0, 1.0], size=self._N_FEAT).astype(float)
            P = rng.permutation(self._R)  # since R=M, pure permutation
            if self._srht_accept(D, P, H, T, eps_test):
                return D, P
            s += 1
        # widen tolerance to 0.75*eps and retry deterministically
        eps_test = 0.75 * eps
        s = int(seed0)
        for _ in range(self._SRHT_S_MAX):
            rng = np.random.RandomState(s)
            D = rng.choice([-1.0, 1.0], size=self._N_FEAT).astype(float)
            P = rng.permutation(self._R)
            if self._srht_accept(D, P, H, T, eps_test):
                return D, P
            s += 1
        # fallback: return last constructed (deterministic)
        return D, P

    def _srht_accept(
        self,
        D: np.ndarray,
        P: np.ndarray,
        H: np.ndarray,
        T: np.ndarray,
        eps_test: float,
    ) -> bool:
        # Check distortions for all pairs in T under S = (1/sqrt(R)) P H D
        R = float(self._R)
        for i in range(T.shape[0]):
            u = T[i]
            Su = (H @ (D * u))[P] / np.sqrt(R)
            for j in range(i + 1, T.shape[0]):
                v = T[j]
                denom = np.linalg.norm(u - v) ** 2
                if denom <= 0.0:
                    continue
                Sv = (H @ (D * v))[P] / np.sqrt(R)
                num = np.linalg.norm(Su - Sv) ** 2
                ratio = num / denom
                if not (1.0 - eps_test <= ratio <= 1.0 + eps_test):
                    return False
        return True

    def _build_probe_set(self, M: int, H: np.ndarray) -> np.ndarray:
        vecs: List[np.ndarray] = []
        # Coordinate basis subset
        for i in range(min(10, M)):
            e = np.zeros(M, dtype=float)
            e[i] = 1.0
            vecs.append(e)
        # Hadamard columns by indices
        for idx in [1, 2, 3, 5, 8]:
            if idx < M:
                vecs.append(H[:, idx].copy())
        # DCT low-frequency vectors
        for k in range(5):
            n = np.arange(M)
            v = np.cos(np.pi * (n + 0.5) * k / M)
            if k == 0:
                v = v * np.sqrt(1.0 / M)
            else:
                v = v * np.sqrt(2.0 / M)
            vecs.append(v.astype(float))
        T = np.stack(vecs, axis=0)
        return T

    # --------------------- triads and residuals ---------------------
    def _build_coherent_triads(self) -> np.ndarray:
        R = self._R
        tau_coh = self._COH_MULT / np.sqrt(R)
        s = self.seed + 1007
        for _ in range(self._SRHT_S_MAX):
            rng = np.random.RandomState(s)
            triads = np.zeros((self._R_STAR, 3, R), dtype=float)
            for t in range(self._R_STAR):
                M = rng.normal(size=(R, 3))
                Q, _ = np.linalg.qr(M)
                triads[t, :, :] = Q[:, :3].T
            # coherence check: max_j |component| across all triad axes
            max_coh = float(np.max(np.abs(triads)))
            if max_coh <= tau_coh:
                return triads
            s += 1
        return triads

    def _precompute_residual_vectors(self) -> np.ndarray:
        R = self._R
        eps_m = np.finfo(float).eps
        tau = max(self._TAU_MIN, 1e-10 * R * eps_m * self._KAPPA_BOUND)
        res_v = np.zeros((self._R_STAR, self.n_qubits, R), dtype=float)
        self._res_has = np.zeros((self._R_STAR, self.n_qubits), dtype=bool)
        I = np.eye(R, dtype=float)
        for t in range(self._R_STAR):
            C = self._triads[t].T  # R x 3
            # thin QR
            U, _ = np.linalg.qr(C)
            U = U[:, :3]
            P_perp = I - U @ U.T
            for q in range(self.n_qubits):
                found = False
                for step in range(R):
                    idx = (q + step * self._RES_STEP) % R
                    b = self._HR[:, idx]
                    w = P_perp @ b
                    nrm = float(np.linalg.norm(w))
                    if nrm >= tau:
                        res_v[t, q, :] = (w / nrm)
                        self._res_has[t, q] = True
                        found = True
                        break
                if not found:
                    # keep zero vector and False flag
                    pass
        return res_v

    # --------------------- utilities ---------------------
    def _triad_index(self, layer: int, q: int) -> int:
        # simple PRP hash to R* pool
        val = (
            np.uint64(self.seed) * np.uint64(11400714819323198485) ^
            (np.uint64(layer + 1) * np.uint64(1469598103934665603)) ^
            (np.uint64(q + 1) * np.uint64(1099511628211))
        )
        return int(val % np.uint64(self._R_STAR))

    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        if n & (n - 1) != 0:
            raise ValueError("Hadamard size must be a power of two.")
        H = np.array([[1.0]], dtype=float)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        H = H / np.sqrt(n)
        return H

    def _hadamard_block_80(self) -> np.ndarray:
        H64 = self._hadamard(64)
        H16 = self._hadamard(16)
        # Pad both blocks to 80x80 so they can be added to form a block-diagonal matrix
        top = np.pad(H64, ((0, 16), (0, 16)), mode="constant")  # places H64 in top-left
        bottom = np.pad(H16, ((64, 0), (64, 0)), mode="constant")  # places H16 in bottom-right
        return top + bottom

    @staticmethod
    def _dct_matrix(N: int) -> np.ndarray:
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        mat = np.cos(np.pi * (n + 0.5) * k / N)
        mat[0, :] *= np.sqrt(1.0 / N)
        mat[1:, :] *= np.sqrt(2.0 / N)
        return mat
