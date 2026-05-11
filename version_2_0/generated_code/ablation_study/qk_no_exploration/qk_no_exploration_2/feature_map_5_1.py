import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class CalEPE_AXDEC62FeatureMap(BaseFeatureMap):
    """CalEPE‑AXDEC v6.2 feature map class.

    A depth-T, axis-decoupled, echoed-palindromic ZZ embedding with
    label-agnostic, synthetic calibration defaults and spectral generator selection.

    The implementation is dynamic in the number of qubits and uses fixed orthonormal
    linear pre-maps y = C x and z = U x (C, U are 80x80 orthonormal).

    Args:
        n_qubits (int): number of qubits (dynamic; optimized for Q=10 by default)
        depth (int, optional): number of macro layers T. Defaults to 3.
        beta (float, optional): exponent for single-qubit frequency norm. Defaults to 0.85.
        mu (float, optional): exponent for ZZ frequency norm. Defaults to 1.0.
        alpha (float, optional): echo pre-factor for first ZZ sublayer. Defaults to 0.5.
        theta_Z (float, optional): base single-Z angle scale used for calibration. Defaults to np.pi/8.
        theta_X (float, optional): base single-X angle scale used for calibration. Defaults to np.pi/8.
        theta_ZZ (float, optional): base ZZ angle scale used for calibration. Defaults to np.pi/10.
        tau (float, optional): floor multiplier for per-index calibration. Defaults to 1e-2.
        estimator (str, optional): calibration statistic in {'p99','p95','median','mad'}. Defaults to 'p95'.
        seed (int, optional): RNG seed for deterministic construction. Defaults to 777.
    """

    # fixed dimensions of compressed input
    D_IN: int = 80

    # fixed clips and targets
    LAMBDA_MIN: float = 0.02
    LAMBDA_MAX: float = np.pi / 2
    GAMMA_MIN: float = 0.01
    GAMMA_MAX: float = 0.6
    ANGLE_TARGET_LOW: float = np.pi / 32
    ANGLE_TARGET_HIGH: float = np.pi / 8
    GLOBAL_RESCALE_MIN: float = 0.5
    GLOBAL_RESCALE_MAX: float = 2.0

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        beta: float = 0.85,
        mu: float = 1.0,
        alpha: float = 0.5,
        theta_Z: float = np.pi / 8,
        theta_X: float = np.pi / 8,
        theta_ZZ: float = np.pi / 10,
        tau: float = 1e-2,
        estimator: str = "p95",
        seed: int = 777,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.beta: float = float(beta)
        self.mu: float = float(mu)
        self.alpha: float = float(alpha)
        self.theta_Z: float = float(theta_Z)
        self.theta_X: float = float(theta_X)
        self.theta_ZZ: float = float(theta_ZZ)
        self.tau: float = float(tau)
        self.estimator: str = str(estimator).lower()
        self.seed: int = int(seed)

        # RNG
        self._rng = np.random.default_rng(self.seed)

        # fixed orthonormal C, U (80x80)
        self.C: np.ndarray
        self.U: np.ndarray
        self.C, self.U = self._make_orthonormal_pair(self.D_IN)

        # default synthetic, label-agnostic calibration tables
        (
            self.lambda0_Z,
            self.lambda0_X,
            self.gamma_Z,
            self.gamma_X,
        ) = self._build_calibration_tables()

        # spectral-optimized generator selection for matchings
        self.g1, self.g2 = self._gen_select(self.n_qubits)

        # index assignment (axis-decoupled coverage)
        self.idxZ, self.idxX = self._build_index_maps(self.depth, self.n_qubits, self.D_IN)

        # precompute pairing schedules per layer (echoed-palindromic)
        self.M_list, self.Mp_list = self._build_pair_schedules(self.depth, self.n_qubits, self.g1, self.g2)

        # global conservative rescale using synthetic probes
        self._apply_global_rescale()

    # ------------------------
    # Construction utilities
    # ------------------------
    def _make_orthonormal_pair(self, d: int) -> Tuple[np.ndarray, np.ndarray]:
        A = self._rng.normal(size=(d, d))
        B = self._rng.normal(size=(d, d))
        Q1, _ = np.linalg.qr(A)
        Q2, _ = np.linalg.qr(B)
        # enforce right-handedness (determinant +1)
        if np.linalg.det(Q1) < 0:
            Q1[:, 0] *= -1
        if np.linalg.det(Q2) < 0:
            Q2[:, 0] *= -1
        return Q1.astype(float), Q2.astype(float)

    def _statistic(self, arr: np.ndarray, kind: str) -> float:
        a = np.asarray(arr)
        if kind == "p99":
            return float(np.quantile(a, 0.99))
        if kind == "p95":
            return float(np.quantile(a, 0.95))
        if kind == "median":
            return float(np.median(a))
        if kind == "mad":
            med = np.median(a)
            return float(np.median(np.abs(a - med)) + 1e-12)
        # default fallback
        return float(np.quantile(a, 0.95))

    def _build_calibration_tables(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # synthetic unlabeled probe set (cheap and deterministic)
        N_cal = 128
        X_cal = self._rng.uniform(low=0.0, high=1.0, size=(N_cal, self.D_IN))
        Y = (X_cal @ self.C.T)
        Z = (X_cal @ self.U.T)

        # per-index statistics on |y| and |z|
        absY = np.abs(Y)
        absZ = np.abs(Z)
        s_y = np.array([self._statistic(absY[:, k], self.estimator) for k in range(self.D_IN)])
        s_z = np.array([self._statistic(absZ[:, k], self.estimator) for k in range(self.D_IN)])

        med_sy = float(np.median(s_y))
        med_sz = float(np.median(s_z))
        p_floor_y = np.maximum(s_y, self.tau * med_sy)
        p_floor_z = np.maximum(s_z, self.tau * med_sz)

        # per-index angle scales with clipping
        lambda0_Z = np.clip(self.theta_Z / p_floor_y, self.LAMBDA_MIN, self.LAMBDA_MAX)
        lambda0_X = np.clip(self.theta_X / p_floor_z, self.LAMBDA_MIN, self.LAMBDA_MAX)
        gamma_Z = np.clip(self.theta_ZZ / p_floor_y, self.GAMMA_MIN, self.GAMMA_MAX)
        gamma_X = np.clip(self.theta_ZZ / p_floor_z, self.GAMMA_MIN, self.GAMMA_MAX)

        return (
            lambda0_Z.astype(float),
            lambda0_X.astype(float),
            gamma_Z.astype(float),
            gamma_X.astype(float),
        )

    def _gen_select(self, Q: int) -> Tuple[int, int]:
        # candidate pool: coprimes with Q
        if Q <= 1:
            return (1, 1)
        G = [g for g in range(1, Q) if np.gcd(g, Q) == 1]
        if not G:
            return (1, 1)
        M = min(16, len(G))
        # score top-M by simple heuristic: prefer small steps then spectral score
        # pick M smallest g's for candidate pool
        cand = G[:M]
        best = (cand[0], cand[min(1, len(cand) - 1)])
        best_score = -1.0
        shifts_eval = list(range(0, min(7, Q - 1) + 1))

        def agg_adjacency(g1: int, g2: int) -> np.ndarray:
            A = np.zeros((Q, Q), dtype=float)
            for s in shifts_eval:
                for g in (g1, g2):
                    pairs = self._matching(Q=Q, g=g, shift=s)
                    for (i, j) in pairs:
                        A[i, j] += 1.0
                        A[j, i] += 1.0
            # normalize by number of layers considered
            if np.sum(A) > 0:
                A = A / np.max(A)
            return A

        def spectral_score(A: np.ndarray) -> float:
            # Laplacian algebraic connectivity
            d = np.sum(A, axis=1)
            L = np.diag(d) - A
            # ensure symmetric small numerical jitter safety
            L = 0.5 * (L + L.T)
            evals = np.linalg.eigvalsh(L)
            evals.sort()
            if len(evals) >= 2:
                return float(evals[1])
            return 0.0

        for i in range(len(cand)):
            for j in range(i + 1, len(cand)):
                g1, g2 = cand[i], cand[j]
                A = agg_adjacency(g1, g2)
                score = spectral_score(A)
                # tie-breaker: prefer more uniform node degrees
                deg = np.sum(A, axis=1)
                cv = float(np.std(deg) / (np.mean(deg) + 1e-12))
                tie = -cv  # lower cv is better
                key = (score, tie)
                best_key = (best_score, -np.inf)
                if key > best_key:
                    best = (g1, g2)
                    best_score = score

        return best

    def _matching(self, Q: int, g: int, shift: int) -> List[Tuple[int, int]]:
        # deterministic perfect matching for even Q; near-perfect with spectator rotation for odd Q
        used = np.zeros(Q, dtype=bool)
        pairs: List[Tuple[int, int]] = []
        for i in range(Q):
            if used[i]:
                continue
            j = (i + g + shift) % Q
            if i == j or used[j]:
                continue
            used[i] = True
            used[j] = True
            a, b = (i, j) if i < j else (j, i)
            pairs.append((a, b))
        return pairs

    def _build_pair_schedules(
        self, T: int, Q: int, g1: int, g2: int
    ) -> Tuple[List[List[Tuple[int, int]]], List[List[Tuple[int, int]]]]:
        M_list: List[List[Tuple[int, int]]] = []
        Mp_list: List[List[Tuple[int, int]]] = []
        for t in range(T):
            shift = t % max(1, Q)
            g_main = g1 if (t % 2 == 0) else g2
            g_prim = g2 if (t % 2 == 0) else g1
            M_t = self._matching(Q=Q, g=g_main, shift=shift)
            M_p = self._matching(Q=Q, g=g_prim, shift=(shift + 1) % max(1, Q))
            M_list.append(M_t)
            Mp_list.append(M_p)
        return M_list, Mp_list

    def _build_index_maps(self, T: int, Q: int, D: int) -> Tuple[np.ndarray, np.ndarray]:
        # axis-decoupled index assignment with two co-prime strides
        stride_z = 3
        stride_x = 5
        idxZ = np.zeros((T, Q), dtype=int)
        idxX = np.zeros((T, Q), dtype=int)
        for t in range(T):
            for q in range(Q):
                idxZ[t, q] = (t * stride_z + q * self.g1) % D
                idxX[t, q] = (t * stride_x + q * self.g2) % D
        return idxZ, idxX

    def _apply_global_rescale(self) -> None:
        # approximate the median |theta| over synthetic probes and rescale into target interval
        Np = 128
        Xp = self._rng.uniform(low=0.0, high=1.0, size=(Np, self.D_IN))
        Yp = (Xp @ self.C.T)
        Zp = (Xp @ self.U.T)

        thetas = []
        for t in range(self.depth):
            fz_hat = (t + 1) / self.depth
            fx_hat = (t + 1) / self.depth
            fzz_hat = np.sqrt((fz_hat * fz_hat + fx_hat * fx_hat) / 2.0)
            sZ = (fz_hat ** self.beta)
            sX = (fx_hat ** self.beta)
            sZZ = (fzz_hat ** self.mu)
            # a small subset of qubits for efficiency if many qubits
            Qsub = min(self.n_qubits, 16)
            qs = list(range(Qsub))
            for n in range(Np):
                y = Yp[n]
                z = Zp[n]
                for q in qs:
                    iZ = self.idxZ[t, q]
                    iX = self.idxX[t, q]
                    thetas.append(abs(sZ * self.lambda0_Z[iZ] * y[iZ]))
                    thetas.append(abs(sX * self.lambda0_X[iX] * z[iX]))
                # ZZ terms over a few pairs
                for (q, r) in self.M_list[t][: max(1, len(self.M_list[t]) // 2)]:
                    iZq = self.idxZ[t, q]
                    iXr = self.idxX[t, r]
                    thzz = sZZ * (self.gamma_Z[iZq] * y[iZq] + self.gamma_X[iXr] * z[iXr])
                    thetas.append(abs(thzz))
        if len(thetas) == 0:
            return
        med_theta = float(np.median(np.array(thetas)))
        if med_theta <= 1e-12:
            return
        # target mid in [low, high]
        target_mid = 0.5 * (self.ANGLE_TARGET_LOW + self.ANGLE_TARGET_HIGH)
        s = np.clip(target_mid / med_theta, self.GLOBAL_RESCALE_MIN, self.GLOBAL_RESCALE_MAX)
        self.lambda0_Z *= s
        self.lambda0_X *= s
        self.gamma_Z *= s
        self.gamma_X *= s

    # ------------------------
    # Encoding circuit
    # ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # validate input
        x = np.asarray(x, dtype=float)
        assert x.ndim == 1 and x.shape[0] == self.D_IN, "x must be a 1D array of length 80"

        # linear axis-decoupled embeddings
        y = self.C @ x  # Z-axis channel
        z = self.U @ x  # X-axis channel

        Q = self.n_qubits
        if Q <= 0:
            return

        for t in range(self.depth):
            fz_hat = (t + 1) / self.depth
            fx_hat = (t + 1) / self.depth
            fzz_hat = np.sqrt((fz_hat * fz_hat + fx_hat * fx_hat) / 2.0)

            sZ = (fz_hat ** self.beta)
            sX = (fx_hat ** self.beta)
            sZZ = (fzz_hat ** self.mu)

            # forward ZZ (echo prelude)
            for (q, r) in self.Mp_list[t]:
                iZq = self.idxZ[t, q]
                iXr = self.idxX[t, r]
                theta_zz = sZZ * (self.gamma_Z[iZq] * y[iZq] + self.gamma_X[iXr] * z[iXr])
                qml.PauliRot(theta=self.alpha * float(theta_zz), pauli_word="ZZ", wires=[q, r])

            # singles
            for q in range(Q):
                iZ = self.idxZ[t, q]
                iX = self.idxX[t, q]
                theta_z = sZ * self.lambda0_Z[iZ] * y[iZ]
                theta_x = sX * self.lambda0_X[iX] * z[iX]
                qml.RZ(phi=float(theta_z), wires=q)
                qml.RX(phi=float(theta_x), wires=q)

            # echoed ZZ (main)
            for (q, r) in self.M_list[t]:
                iZq = self.idxZ[t, q]
                iXr = self.idxX[t, r]
                theta_zz = sZZ * (self.gamma_Z[iZq] * y[iZq] + self.gamma_X[iXr] * z[iXr])
                qml.PauliRot(theta=-float(theta_zz), pauli_word="ZZ", wires=[q, r])

            # singles again (palindrome)
            for q in range(Q):
                iZ = self.idxZ[t, q]
                iX = self.idxX[t, q]
                theta_z = sZ * self.lambda0_Z[iZ] * y[iZ]
                theta_x = sX * self.lambda0_X[iX] * z[iX]
                qml.RZ(phi=float(theta_z), wires=q)
                qml.RX(phi=float(theta_x), wires=q)
