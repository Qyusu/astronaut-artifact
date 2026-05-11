import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, Iterable, List, Sequence, Tuple
import math


class TriAxisEPE_LogicalTunableFeatureMap(BaseFeatureMap):
    """TriAxis‑EPE v8‑LogicalTunable feature map.

    - Tri-axis linear embeddings into RX/RY/RZ using fixed orthonormal bases (deterministic).
    - Echoed-palindromic two-qubit entanglers with geometric schedule and periodic substitutions (XX/XY).
    - Logical dimension L is tunable; the map compiles deterministically to any physical n_qubits.
    - Strictly linear in x at runtime; no measurements are performed here.

    Args:
        n_qubits (int): number of qubits (physical wires).
        depth (int, optional): number of macro-layers (each has singles, main entanglers, singles, echo). Default: 4.
        logical_dim (int, optional): canonical logical dimension L (>= n_qubits allowed). Default: 64.
        theta_single (float, optional): single-qubit rotation strength Θ_B (radians). Default: 0.22.
        theta_zz (float, optional): base ZZ strength Θ_ZZ (radians). Default: 0.08.
        theta_xx (float, optional): base XX substitution strength Θ_XX (radians). Default: 0.06.
        theta_xy (float, optional): base XY substitution strength Θ_XY (radians). Default: 0.06.
        alpha_echo (float, optional): echo scaling factor in (0, 1]. Default: 0.7.
        gamma (float, optional): geometric schedule factor for two-qubit strengths per layer. Default: 0.98.
        seed (int, optional): RNG seed for deterministic bases/schedules. Default: 13579.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 4,
        logical_dim: int = 64,
        theta_single: float = 0.22,
        theta_zz: float = 0.08,
        theta_xx: float = 0.06,
        theta_xy: float = 0.06,
        alpha_echo: float = 0.7,
        gamma: float = 0.98,
        seed: int = 13579,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.depth: int = int(depth)
        self.L: int = int(logical_dim)
        self.theta_single: float = float(theta_single)
        self.theta_zz: float = float(theta_zz)
        self.theta_xx: float = float(theta_xx)
        self.theta_xy: float = float(theta_xy)
        self.alpha_echo: float = float(alpha_echo)
        self.gamma: float = float(gamma)
        self.seed: int = int(seed)

        # fixed data settings
        self.input_dim: int = 80
        self.mu_pair: float = 0.35  # frequency mix exponent for two-body factors
        # default per-axis frequency scalars and exponents (offline-estimated in practice)
        self.fhat_Z: float = 1.0
        self.fhat_X: float = 1.0
        self.fhat_Y: float = 1.0
        self.beta_Z: float = 1.0
        self.beta_X: float = 1.0
        self.beta_Y: float = 1.0

        # deterministic orthonormal bases (Option B): C, U, V in R^{L x L}
        self.B_C: np.ndarray = self._orthonormal_from_seed(self.seed + 101, self.L)
        self.B_U: np.ndarray = self._orthonormal_from_seed(self.seed + 211, self.L)
        self.B_V: np.ndarray = self._orthonormal_from_seed(self.seed + 307, self.L)

        # per-index scales (winsorized p99 placeholders). Ones for runtime linearity; padded indices zeroed later
        self.scale_C: np.ndarray = np.ones(self.L, dtype=float)
        self.scale_U: np.ndarray = np.ones(self.L, dtype=float)
        self.scale_V: np.ndarray = np.ones(self.L, dtype=float)

        # strides for coverage-before-reuse permutations (coprime to L)
        self.rZ: int = self._coprime_step(preferred=1, L=self.L)
        self.rX: int = self._coprime_step(preferred=3, L=self.L)
        self.rY: int = self._coprime_step(preferred=5, L=self.L)

        # choose Cayley generators by spectral gap
        self.generators: Tuple[int, int] = self._choose_generators(self.L)

        # substitution period (deterministic). Every k-th sublayer uses XX/XY alternating.
        self.subst_period: int = max(2, self.depth // 3)

    # ----------------------------- helpers -----------------------------
    def _orthonormal_from_seed(self, seed: int, dim: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((dim, dim))
        Q, R = np.linalg.qr(A)
        d = np.sign(np.diag(R))
        d[d == 0] = 1.0
        Q = Q * d
        return Q.astype(float)

    def _coprime_step(self, preferred: int, L: int) -> int:
        k = max(1, preferred)
        # find nearest >= preferred that is coprime to L
        while math.gcd(k, L) != 1:
            k += 1
        return k

    def _pi(self, t: int, l: int, r: int, L: int) -> int:
        return (l + r * t) % L

    def _choose_generators(self, L: int) -> Tuple[int, int]:
        candidates: List[Tuple[int, int]] = []
        base_sets = [(1, 3), (1, 5), (1, 7), (1, 9), (1, 11)]
        for a, b in base_sets:
            if a < L and b < L and math.gcd(a, L) == 1 and math.gcd(b, L) == 1:
                candidates.append((a, b))
        if not candidates:
            return (1, self._coprime_step(preferred=2, L=L))

        def spectral_gap(S: Tuple[int, int]) -> float:
            S_list = list(S)
            best = 0.0
            for k in range(1, L):
                val = 0.0 + 0.0j
                for s in S_list:
                    val += np.exp(2j * np.pi * k * s / L)
                best = max(best, abs(val) / len(S_list))
            return 1.0 - best

        best_S = candidates[0]
        best_gap = spectral_gap(best_S)
        for S in candidates[1:]:
            g = spectral_gap(S)
            if g > best_gap + 1e-12 or (abs(g - best_gap) <= 1e-12 and sum(S) < sum(best_S)):
                best_S, best_gap = S, g
        return best_S

    def _pairs_matching(self, L: int, g: int, shift: int) -> List[Tuple[int, int]]:
        # M_t = {(i, j): j = (i + g + shift) mod L, i < j}
        seen = set()
        pairs: List[Tuple[int, int]] = []
        for i in range(L):
            j = (i + g + shift) % L
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            if (a, b) not in seen:
                seen.add((a, b))
                pairs.append((a, b))
        return pairs

    def _axis_cycle(self, t: int) -> Tuple[str, str]:
        # cycle over (Z,X), (X,Y), (Y,Z)
        cyc = [("Z", "X"), ("X", "Y"), ("Y", "Z")]
        return cyc[t % len(cyc)]

    def _basis_of_axis(self, axis: str) -> np.ndarray:
        return {"Z": self.B_C, "X": self.B_U, "Y": self.B_V}[axis]

    def _scale_of_axis(self, axis: str) -> np.ndarray:
        return {"Z": self.scale_C, "X": self.scale_U, "Y": self.scale_V}[axis]

    def _fhat_beta_of_axis(self, axis: str) -> Tuple[float, float]:
        fhat = {"Z": self.fhat_Z, "X": self.fhat_X, "Y": self.fhat_Y}[axis]
        beta = {"Z": self.beta_Z, "X": self.beta_X, "Y": self.beta_Y}[axis]
        return fhat, beta

    def _standardize_axis(self, B: np.ndarray, x_pad: np.ndarray, scale: np.ndarray) -> np.ndarray:
        # Linear standardization; padded indices will be zeroed explicitly
        s = B @ x_pad
        denom = np.where(scale > 0.0, scale, 1.0)
        s = s / denom
        # enforce s_k = 0 for padded logical indices (k >= input_dim)
        if self.L > self.input_dim:
            s[self.input_dim :] = 0.0
        return s

    # --------------------------- feature map ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the TriAxis‑EPE v8‑LogicalTunable feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x.ndim != 1 or x.shape[0] != self.input_dim:
            raise ValueError(f"Expected x shape ({self.input_dim},), got {tuple(x.shape)}")
        n = self.n_qubits
        if n <= 0:
            return

        # prepare padded input
        if self.L == self.input_dim:
            x_pad = x.astype(float)
        elif self.L > self.input_dim:
            x_pad = np.zeros(self.L, dtype=float)
            x_pad[: self.input_dim] = x.astype(float)
        else:
            # if L < 80, truncate deterministically
            x_pad = x[: self.L].astype(float)

        # compute standardized coordinates per axis
        sZ = self._standardize_axis(self.B_C, x_pad, self.scale_C)
        sX = self._standardize_axis(self.B_U, x_pad, self.scale_U)
        sY = self._standardize_axis(self.B_V, x_pad, self.scale_V)

        # precompute exponentiated frequency factors for singles
        fZ, bZ = self._fhat_beta_of_axis("Z")
        fX, bX = self._fhat_beta_of_axis("X")
        fY, bY = self._fhat_beta_of_axis("Y")
        gainZ = (fZ ** bZ) * self.theta_single
        gainX = (fX ** bX) * self.theta_single
        gainY = (fY ** bY) * self.theta_single

        g1, g2 = self.generators

        # layer loop
        for t in range(self.depth):
            # coverage-before-reuse permutations
            # single-qubit accumulated angles per physical wire
            accRZ = np.zeros(n, dtype=float)
            accRX = np.zeros(n, dtype=float)
            accRY = np.zeros(n, dtype=float)

            # singles accumulation over logical indices
            for l in range(self.L):
                p = l % n
                idxZ = self._pi(t=t, l=l, r=self.rZ, L=self.L)
                idxX = self._pi(t=t, l=l, r=self.rX, L=self.L)
                idxY = self._pi(t=t, l=l, r=self.rY, L=self.L)
                accRZ[p] += gainZ * float(sZ[idxZ])
                accRX[p] += gainX * float(sX[idxX])
                accRY[p] += gainY * float(sY[idxY])

            # apply singles (RZ then RX then RY for determinism)
            for q in range(n):
                if accRZ[q] != 0.0:
                    qml.RZ(phi=accRZ[q], wires=q)
            for q in range(n):
                if accRX[q] != 0.0:
                    qml.RX(phi=accRX[q], wires=q)
            for q in range(n):
                if accRY[q] != 0.0:
                    qml.RY(phi=accRY[q], wires=q)

            # two-body settings for sublayer t
            B1, B2 = self._axis_cycle(t)
            f1, _ = self._fhat_beta_of_axis(B1)
            f2, _ = self._fhat_beta_of_axis(B2)
            fpair = ((f1 * f1 + f2 * f2) / 2.0) ** (self.mu_pair / 2.0)
            theta_zz_t = self.theta_zz * (self.gamma ** t)
            theta_xx_t = self.theta_xx * (self.gamma ** t)
            theta_xy_t = self.theta_xy * (self.gamma ** t)

            # choose entangler type (with periodic substitution)
            use_subst = (self.subst_period > 0) and (t % self.subst_period == 0)
            subst_type = "none"
            if use_subst:
                subst_type = "xx" if ((t // max(1, self.subst_period)) % 2 == 0) else "xy"

            # access standardized arrays for B1, B2 and strides
            sB1 = {"Z": sZ, "X": sX, "Y": sY}[B1]
            sB2 = {"Z": sZ, "X": sX, "Y": sY}[B2]
            rB1 = {"Z": self.rZ, "X": self.rX, "Y": self.rY}[B1]
            rB2 = {"Z": self.rZ, "X": self.rX, "Y": self.rY}[B2]

            # aggregate angles per physical pair for main and echo, separated by interaction type
            agg_ZZ_main: Dict[Tuple[int, int], float] = {}
            agg_ZZ_echo: Dict[Tuple[int, int], float] = {}
            agg_XX_main: Dict[Tuple[int, int], float] = {}
            agg_XX_echo: Dict[Tuple[int, int], float] = {}
            agg_XY_main: Dict[Tuple[int, int], float] = {}
            agg_XY_echo: Dict[Tuple[int, int], float] = {}

            for g in (g1, g2):
                pairs = self._pairs_matching(self.L, g=g, shift=t)
                for (i, j) in pairs:
                    pi = self._pi(t=t, l=i, r=rB1, L=self.L)
                    pj = self._pi(t=t, l=j, r=rB2, L=self.L)
                    S_ij = float(sB1[pi]) + float(sB2[pj])
                    if S_ij == 0.0:
                        continue
                    a = i % n
                    b = j % n
                    if a == b:
                        continue
                    p, q = (a, b) if a < b else (b, a)

                    if subst_type == "xx":
                        phi_m = -0.5 * theta_xx_t * fpair * S_ij
                        phi_e = +0.5 * self.alpha_echo * theta_xx_t * fpair * S_ij
                        agg_XX_main[p, q] = agg_XX_main.get((p, q), 0.0) + phi_m
                        agg_XX_echo[p, q] = agg_XX_echo.get((p, q), 0.0) + phi_e
                    elif subst_type == "xy":
                        phi_m = -0.5 * theta_xy_t * fpair * S_ij
                        phi_e = +0.5 * self.alpha_echo * theta_xy_t * fpair * S_ij
                        agg_XY_main[p, q] = agg_XY_main.get((p, q), 0.0) + phi_m
                        agg_XY_echo[p, q] = agg_XY_echo.get((p, q), 0.0) + phi_e
                    else:
                        phi_m = -0.5 * theta_zz_t * fpair * S_ij
                        phi_e = +0.5 * self.alpha_echo * theta_zz_t * fpair * S_ij
                        agg_ZZ_main[p, q] = agg_ZZ_main.get((p, q), 0.0) + phi_m
                        agg_ZZ_echo[p, q] = agg_ZZ_echo.get((p, q), 0.0) + phi_e

            # apply main entanglers (order: ZZ, then XX, then XY for determinism)
            for (p, q), phi in agg_ZZ_main.items():
                if phi != 0.0:
                    qml.IsingZZ(phi=phi, wires=[p, q])
            for (p, q), phi in agg_XX_main.items():
                if phi != 0.0:
                    qml.IsingXX(phi=phi, wires=[p, q])
            for (p, q), phi in agg_XY_main.items():
                if phi != 0.0:
                    qml.IsingXY(phi=phi, wires=[p, q])

            # middle singles again (echoed-palindromic structure)
            for q in range(n):
                if accRZ[q] != 0.0:
                    qml.RZ(phi=accRZ[q], wires=q)
            for q in range(n):
                if accRX[q] != 0.0:
                    qml.RX(phi=accRX[q], wires=q)
            for q in range(n):
                if accRY[q] != 0.0:
                    qml.RY(phi=accRY[q], wires=q)

            # apply echo entanglers
            for (p, q), phi in agg_ZZ_echo.items():
                if phi != 0.0:
                    qml.IsingZZ(phi=phi, wires=[p, q])
            for (p, q), phi in agg_XX_echo.items():
                if phi != 0.0:
                    qml.IsingXX(phi=phi, wires=[p, q])
            for (p, q), phi in agg_XY_echo.items():
                if phi != 0.0:
                    qml.IsingXY(phi=phi, wires=[p, q])
