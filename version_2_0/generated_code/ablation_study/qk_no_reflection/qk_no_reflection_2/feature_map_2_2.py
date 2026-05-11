import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple, Dict


class SHCALQFMFeatureMap(BaseFeatureMap):
    """SHCAL-QFM: Spectral Hartley–Chirp Axis Ladder with Coprime Hops.

    Linear, non-trainable feature map with enriched spectral upload, axis-twirled
    multi-scale phases, and a Z→X→Y echo ladder. Scales to any n>=2 qubits.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of layers. Defaults to 3.
        lambda_amp (float, optional): amplitude upload scale for RY triads. Defaults to 1.15.
        phase_scale (float, optional): global scale for phase stacks/echoes. Defaults to math.pi/3.
    """

    def __init__(self, n_qubits: int, layers: int = 3, lambda_amp: float = 1.15, phase_scale: float = math.pi / 3) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.lambda_amp: float = float(lambda_amp)
        self.phase_scale: float = float(phase_scale)

        # fixed design constants
        self._scales: Tuple[int, ...] = (1, 2, 4)
        # coprime-hops (adjusted to feature dim at runtime if necessary)
        self._hops: Dict[str, int] = {"A": 9, "D": 7, "L": 13, "G": 17}
        # per-family multi-scale weights beta_{f,s}
        self._beta_D: Dict[int, float] = {1: 0.9, 2: 0.7, 4: 0.5}
        self._beta_L: Dict[int, float] = {1: 0.8, 2: 0.6, 4: 0.45}
        self._beta_G: Dict[int, float] = {1: 0.7, 2: 0.6, 4: 0.5}
        # echo scaling fractions
        self._echo_frac_Z: float = 0.8
        self._echo_frac_X: float = 0.9
        self._echo_frac_Y: float = 0.85
        # permutation stride candidates (choose coprime to n at runtime)
        self._perm_nu_candidates: Tuple[int, ...] = (2, 3, 5, 7)

    # -------------------- math helpers --------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        return math.gcd(a, b)

    def _ensure_coprime(self, base: int, mod: int) -> int:
        if mod <= 1:
            return 1
        h = base % mod
        if h == 0:
            h = 1
        while self._gcd(h, mod) != 1:
            h = (h + 1) % mod or 1
        return h

    def _alpha_l(self, l: int) -> float:
        # mild per-layer scaling 1.0, 1.25, 1.5, ...
        return 1.0 + 0.25 * (l - 1)

    @staticmethod
    def _roll(x: np.ndarray, k: int) -> np.ndarray:
        return np.roll(x, -k)

    # -------------------- amplitude dictionary and weights --------------------
    def _walsh_sign(self, j: int, d: int, segments: int) -> float:
        # low-sequency Walsh rows: piecewise-constant signs over equal segments
        seg = max(1, d // segments)
        idx = (j // seg) % 2
        return 1.0 if idx == 0 else -1.0

    def _amp_weights(self, j_idxs: List[int], l: int, q: int, d: int) -> np.ndarray:
        # Build balanced, L1-normalized weights using Fourier, Hartley(cas), chirp, and Walsh rows
        ws: List[float] = []
        # chirp parameters
        a_choices = (1, 3)
        b_choices = (0, 1, 2)
        a = a_choices[(l + q) % len(a_choices)]
        b = b_choices[l % len(b_choices)]
        for j in j_idxs:
            jj = j % d
            val = 0.0
            # Fourier rows k in {1,2,4,8}
            for k in (1, 2, 4, 8):
                val += 0.20 * math.cos(2 * math.pi * k * jj / d)
                val += 0.20 * math.sin(2 * math.pi * k * jj / d)
            # Hartley cas rows (cos+sin) for k in {1,2,4}
            for k in (1, 2, 4):
                val += 0.15 * (math.cos(2 * math.pi * k * jj / d) + math.sin(2 * math.pi * k * jj / d))
            # quadratic chirp
            val += 0.25 * math.cos(2 * math.pi * (a * (jj ** 2) + b * jj) / d)
            # two Walsh-like rows (2 and 4 segments)
            val += 0.15 * self._walsh_sign(jj, d, segments=2)
            val += 0.10 * self._walsh_sign(jj, d, segments=4)
            ws.append(val)
        w = np.array(ws, dtype=float)
        # sign balancing across triad
        sign_pattern = np.array([1.0, -1.0, 1.0]) if ((l + q) % 2 == 0) else np.array([-1.0, 1.0, -1.0])
        w = w * sign_pattern[: len(w)]
        # L1 normalization
        s = float(np.sum(np.abs(w)))
        if s < 1e-12:
            w = sign_pattern[: len(w)]
            s = float(np.sum(np.abs(w)))
        return w / s

    # -------------------- linear operators W_f^{(s)} --------------------
    def _W_D(self, x: np.ndarray, s: int) -> np.ndarray:
        # antisymmetric finite difference: y[j] = x[j+s] - x[j-s]
        return self._roll(x, s) - self._roll(x, -s)

    def _W_L(self, x: np.ndarray, s: int) -> np.ndarray:
        # discrete Laplacian: y[j] = x[j+s] - 2x[j] + x[j-s]
        return self._roll(x, s) - 2.0 * x + self._roll(x, -s)

    def _W_G(self, x: np.ndarray, s: int, l: int) -> np.ndarray:
        # sparse global mixing with layer-permuted offsets + slight global centering
        d = int(x.shape[0])
        base = [0, max(1, d // (s + 1)), max(2, (2 * d) // (s + 1))]
        rot = (l - 1) % len(base)
        offs = base[rot:] + base[:rot]
        coeffs = [1.0, -1.0, 1.0]
        y = np.zeros_like(x, dtype=float)
        for o, c in zip(offs, coeffs):
            y = y + c * self._roll(x, o)
        y = y / float(len(coeffs))
        # add small centered component (linear in x)
        mu = np.mean(x)
        y = 0.85 * y + 0.15 * (mu - x)
        return y

    # -------------------- axis twirls --------------------
    def _apply_twirls(self, twirl: str, wire: int) -> None:
        if twirl == "H":
            qml.Hadamard(wires=wire)
        elif twirl == "HS":
            qml.Hadamard(wires=wire)
            qml.S(wires=wire)
        elif twirl == "SH":
            qml.S(wires=wire)
            qml.Hadamard(wires=wire)
        else:
            qml.Hadamard(wires=wire)

    def _apply_twirls_inv(self, twirl: str, wire: int) -> None:
        if twirl == "H":
            qml.Hadamard(wires=wire)
        elif twirl == "HS":
            qml.adjoint(qml.S)(wires=wire)
            qml.Hadamard(wires=wire)
        elif twirl == "SH":
            qml.Hadamard(wires=wire)
            qml.adjoint(qml.S)(wires=wire)
        else:
            qml.Hadamard(wires=wire)

    def _twirl_choice(self, family: str, s: int, l: int) -> str:
        # deterministic cycling to broaden axes
        opt = (l + s + (0 if family == "D" else (1 if family == "L" else 2))) % 3
        return ("H", "HS", "SH")[opt]

    # -------------------- entangler graphs --------------------
    def _edges_ring(self, n: int, deltas: Tuple[int, ...], sigma: int) -> List[Tuple[int, int]]:
        es = set()
        for q in range(n):
            for dlt in deltas + (sigma,):
                u, v = q, (q + dlt) % n
                if u == v:
                    continue
                a, b = (u, v) if u < v else (v, u)
                es.add((a, b))
        return sorted(list(es))

    def _choose_sigma(self, n: int, seeds: Tuple[int, int, int], l: int) -> Tuple[int, int, int]:
        # choose layer-cycled sigmas and ensure non-zero modulo n
        cand = [max(1, s % n) for s in seeds]
        # ensure not equal to 0 or n/2 (if even), and prefer coprime to n
        def fix(s: int) -> int:
            s = s or 1
            # n/2 is problematic for even n; n//2 - 1 is safer
            if n % 2 == 0 and s == n // 2:
                s = max(1, n // 2 - 1)
            # n==1 already handled upstream
            while math.gcd(s, n) != 1:
                s = (s + 1) % n or 1
            return s
        sigZ = fix(cand[(l - 1) % len(cand)])
        sigX = fix(cand[(l) % len(cand)])
        sigY = fix(cand[(l + 1) % len(cand)])
        return sigZ, sigX, sigY

    def _apply_EZ(self, wire_order: List[int], edges: List[Tuple[int, int]]) -> None:
        for (u, v) in edges:
            qml.CZ(wires=[wire_order[u], wire_order[v]])

    def _apply_EX(self, wire_order: List[int], edges: List[Tuple[int, int]]) -> None:
        # map Z-couplings to X-type via H on odd logical indices
        for q in range(len(wire_order)):
            if q % 2 == 1:
                qml.Hadamard(wires=wire_order[q])
        self._apply_EZ(wire_order=wire_order, edges=edges)
        for q in range(len(wire_order)):
            if q % 2 == 1:
                qml.Hadamard(wires=wire_order[q])

    def _apply_EY(self, wire_order: List[int], edges: List[Tuple[int, int]]) -> None:
        # map Z-couplings to Y-type via (S H) on odd logical indices
        for q in range(len(wire_order)):
            if q % 2 == 1:
                qml.S(wires=wire_order[q])
                qml.Hadamard(wires=wire_order[q])
        self._apply_EZ(wire_order=wire_order, edges=edges)
        for q in range(len(wire_order)):
            if q % 2 == 1:
                qml.Hadamard(wires=wire_order[q])
                qml.adjoint(qml.S)(wires=wire_order[q])

    # -------------------- permutation --------------------
    def _permute_wires(self, wire_order: List[int], l: int) -> List[int]:
        n = len(wire_order)
        if n <= 1:
            return wire_order
        valids = []
        for c in self._perm_nu_candidates:
            nu = c % n
            if nu == 0:
                nu = 1
            if math.gcd(nu, n) == 1:
                valids.append(nu)
        if not valids:
            return wire_order
        nu = valids[(l - 1) % len(valids)]
        if nu == 1:
            return wire_order
        return [wire_order[(i * nu) % n] for i in range(n)]

    # -------------------- feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the SHCAL-QFM feature map.

        Args:
            x (np.ndarray): input data shape is (80,) or (d,) in general; values in [0, 1].
        """
        n = int(self.n_qubits)
        d = int(x.shape[0])

        # coprime hops vs feature dimension
        hA = self._ensure_coprime(self._hops["A"], d)
        hD = self._ensure_coprime(self._hops["D"], d)
        hL = self._ensure_coprime(self._hops["L"], d)
        hG = self._ensure_coprime(self._hops["G"], d)

        wire_order: List[int] = list(range(n))

        for l in range(1, self.layers + 1):
            alpha_l = self._alpha_l(l)
            delta = 1 if (l % 2 == 1) else 2  # triad spacing

            # 1) Spectrally enriched RY upload (triads)
            for q in range(n):
                r = (q + hA * l) % d
                triad = [((r - delta) % d), r, ((r + delta) % d)]
                w = self._amp_weights(j_idxs=triad, l=l, q=q, d=d)
                theta = self.lambda_amp * float(np.dot(w, x[np.array(triad, dtype=int)]))
                qml.RY(phi=theta, wires=wire_order[q])

            # 2) Axis-twirled multi-scale phase stacks S_l
            yD: Dict[int, np.ndarray] = {}
            yL: Dict[int, np.ndarray] = {}
            yG: Dict[int, np.ndarray] = {}
            for s in self._scales:
                yD[s] = self._W_D(x=x, s=s)
                yL[s] = self._W_L(x=x, s=s)
                yG[s] = self._W_G(x=x, s=s, l=l)

            for family, betas, hop in (("D", self._beta_D, hD), ("L", self._beta_L, hL), ("G", self._beta_G, hG)):
                for s in self._scales:
                    twirl = self._twirl_choice(family=family, s=s, l=l)
                    y = yD[s] if family == "D" else (yL[s] if family == "L" else yG[s])
                    gamma = alpha_l * betas[s] * self.phase_scale
                    for q in range(n):
                        idx = (q + hop * l) % d
                        phi = gamma * float(y[idx])
                        self._apply_twirls(twirl=twirl, wire=wire_order[q])
                        qml.RZ(phi=phi, wires=wire_order[q])
                        self._apply_twirls_inv(twirl=twirl, wire=wire_order[q])

            # 3) Three-axis echo ladder (Z -> X -> Y)
            # choose chords per layer
            sigZ, sigX, sigY = self._choose_sigma(n=n, seeds=(max(1, n // 3), max(1, (2 * n) // 5), max(1, n // 4)), l=l)
            edges_Z = self._edges_ring(n=n, deltas=(1, 2), sigma=sigZ)
            edges_X = self._edges_ring(n=n, deltas=(1,), sigma=sigX)
            edges_Y = self._edges_ring(n=n, deltas=(2,), sigma=sigY)

            # angles per echo from distinct families
            # Z-echo from D-family
            phiZ: List[float] = []
            for q in range(n):
                acc = 0.0
                for s in self._scales:
                    idx = (q + hD * l) % d
                    acc += self._beta_D[s] * float(yD[s][idx])
                phiZ.append(alpha_l * self._echo_frac_Z * self.phase_scale * acc)
            # X-echo from L-family
            phiX: List[float] = []
            for q in range(n):
                acc = 0.0
                for s in self._scales:
                    idx = (q + hL * l) % d
                    acc += self._beta_L[s] * float(yL[s][idx])
                phiX.append(alpha_l * self._echo_frac_X * self.phase_scale * acc)
            # Y-echo from G-family
            phiY: List[float] = []
            for q in range(n):
                acc = 0.0
                for s in self._scales:
                    idx = (q + hG * l) % d
                    acc += self._beta_G[s] * float(yG[s][idx])
                phiY.append(alpha_l * self._echo_frac_Y * self.phase_scale * acc)

            # M_Z = E_Z · RZ(φZ) · E_Z
            self._apply_EZ(wire_order=wire_order, edges=edges_Z)
            for q in range(n):
                qml.RZ(phi=phiZ[q], wires=wire_order[q])
            self._apply_EZ(wire_order=wire_order, edges=edges_Z)

            # M_X = E_X · RX(φX) · E_X
            self._apply_EX(wire_order=wire_order, edges=edges_X)
            for q in range(n):
                qml.RX(phi=phiX[q], wires=wire_order[q])
            self._apply_EX(wire_order=wire_order, edges=edges_X)

            # M_Y = E_Y · RY(φY) · E_Y
            self._apply_EY(wire_order=wire_order, edges=edges_Y)
            for q in range(n):
                qml.RY(phi=phiY[q], wires=wire_order[q])
            self._apply_EY(wire_order=wire_order, edges=edges_Y)

            # 4) Layer-end permutation Π_l
            wire_order = self._permute_wires(wire_order=wire_order, l=l)
