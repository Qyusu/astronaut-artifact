import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple, Dict


class CHEDQFMFeatureMap(BaseFeatureMap):
    """CHED-QFM: Coprime-Hop Double Echo Feature Map with Axis-Twirled Multi-Scale Phases.

    Purely linear, non-trainable feature map designed to maximize kernel expressivity via
    coprime-hopped indexing, axis-twirled multi-scale phase stacks, and double echo blocks.

    Args:
        n_qubits (int): number of qubits (n >= 2)
        layers (int, optional): number of layers L. Defaults to 3.
        lambda_amp (float, optional): amplitude upload scale for RY triads. Defaults to 1.2.
        phase_scale (float, optional): global phase scale for stacks/echoes. Defaults to math.pi/3.
    """

    def __init__(self, n_qubits: int, layers: int = 3, lambda_amp: float = 1.2, phase_scale: float = math.pi / 3) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.lambda_amp: float = float(lambda_amp)
        self.phase_scale: float = float(phase_scale)

        # fixed design constants (not exposed as __init__ args)
        self._scales: Tuple[int, ...] = (1, 2, 4)
        # base hop seeds; will be made coprime to d at runtime
        self._hops: Dict[str, int] = {
            "A": 11,  # amplitude upload
            "D": 7,   # difference family
            "L": 13,  # Laplacian family
            "G": 17,  # global mixer family
        }
        # multi-scale weights (beta_{f,s})
        self._beta_D: Dict[int, float] = {1: 1.0, 2: 0.7, 4: 0.5}
        self._beta_L: Dict[int, float] = {1: 0.9, 2: 0.7, 4: 0.5}
        self._beta_G: Dict[int, float] = {1: 0.7, 2: 0.7, 4: 0.6}
        # echo scales (fractions of phase_scale)
        self._echo_z_frac: float = 0.7
        self._echo_x_frac: float = 0.9
        # twirl family ids for parity decisions
        self._family_ids: Dict[str, int] = {"D": 0, "L": 1, "G": 2}
        # permutation stride candidates (ensure coprime to n at runtime)
        self._perm_nu_candidates: Tuple[int, ...] = (2, 3, 5, 7)

    # -------------------- helpers --------------------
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
        # mild per-layer scaling: 1.0, 1.25, 1.5, ...
        return 1.0 + 0.25 * (l - 1)

    def _amp_weights(self, j_idxs: List[int], l: int, q: int, d: int) -> np.ndarray:
        # build balanced, L1-normalized weights from fixed dictionary
        a_choices = (1, 3, 5)
        b_choices = (0, 1, 2)
        a = a_choices[(l + q) % len(a_choices)]
        b = b_choices[l % len(b_choices)]
        ws = []
        for j in j_idxs:
            jj = j % d
            val = 0.0
            # low-k Fourier components
            for k in (1, 2, 4):
                val += 0.25 * math.cos(2 * math.pi * k * jj / d)
                val += 0.25 * math.sin(2 * math.pi * k * jj / d)
            # additional cas row k=8
            val += 0.25 * math.cos(2 * math.pi * 8 * jj / d)
            val += 0.25 * math.sin(2 * math.pi * 8 * jj / d)
            # quadratic chirp
            val += 0.25 * math.cos(2 * math.pi * (a * (jj ** 2) + b * jj) / d)
            ws.append(val)
        w = np.array(ws, dtype=float)
        # sign balancing
        sign_pattern = np.array([1.0, -1.0, 1.0]) if ((l + q) % 2 == 0) else np.array([-1.0, 1.0, -1.0])
        w = w * sign_pattern[: len(w)]
        # L1 normalization
        s = float(np.sum(np.abs(w)))
        if s < 1e-12:
            w = sign_pattern[: len(w)]
            s = float(np.sum(np.abs(w)))
        return w / s

    @staticmethod
    def _roll(x: np.ndarray, k: int) -> np.ndarray:
        return np.roll(x, -k)

    def _W_D(self, x: np.ndarray, s: int) -> np.ndarray:
        # antisymmetric finite difference at stride s: y[j] = x[j+s] - x[j-s]
        return self._roll(x, s) - self._roll(x, -s)

    def _W_L(self, x: np.ndarray, s: int) -> np.ndarray:
        # discrete Laplacian: y[j] = x[j+s] - 2x[j] + x[j-s]
        return self._roll(x, s) - 2.0 * x + self._roll(x, -s)

    def _W_G(self, x: np.ndarray, s: int, l: int) -> np.ndarray:
        # grouped global mixing: sparse, layer-permuted column blocks
        d = int(x.shape[0])
        # define offsets per scale with layer permutation
        def offs_for_scale(scale: int) -> List[int]:
            if d <= 5:
                base = [0, 1, 2]
            elif scale == 1:
                base = [0, max(1, d // 3), max(2, (2 * d) // 3)]
            elif scale == 2:
                base = [0, max(1, d // 4), max(2, (3 * d) // 4)]
            else:
                base = [0, max(1, d // 5), max(2, (2 * d) // 5)]
            # layer-permuted order
            rot = l % len(base)
            return base[rot:] + base[:rot]

        offs = offs_for_scale(s)
        coeffs = [1.0, -1.0, 1.0]
        y = np.zeros_like(x, dtype=float)
        for o, c in zip(offs, coeffs):
            y = y + c * self._roll(x, o)
        # normalize to keep ranges comparable
        return y / float(len(coeffs))

    def _basis_twirls(self, twirl_type: str, wire: int) -> Tuple[None, None]:
        # returns functions to apply B and B^\dagger around RZ
        if twirl_type == "HS":
            qml.H(wires=wire)
            qml.S(wires=wire)
            return None, None  # just a placeholder; inverse applied by caller
        else:  # "H"
            qml.H(wires=wire)
            return None, None

    def _basis_twirls_inv(self, twirl_type: str, wire: int) -> None:
        if twirl_type == "HS":
            qml.adjoint(qml.S)(wires=wire)
            qml.H(wires=wire)
        else:  # "H"
            qml.H(wires=wire)

    def _twirl_choice(self, family: str, s: int, l: int) -> str:
        # deterministic twirl selection
        fid = self._family_ids[family]
        return "HS" if ((l + s + fid) % 2 == 0) else "H"

    def _cz_edges(self, n: int, l: int) -> List[Tuple[int, int]]:
        # E_Z graph: local windows (q+1, q+2) + long-range chord with layer-cycled sigma
        sigma_candidates = [max(1, n // 3), max(1, (2 * n) // 5)]
        sigma = sigma_candidates[(l - 1) % len(sigma_candidates)]
        edges_set = set()
        for q in range(n):
            for delta in (1, 2, sigma):
                u = q
                v = (q + delta) % n
                if u == v:
                    continue
                a, b = (u, v) if u < v else (v, u)
                edges_set.add((a, b))
        return sorted(list(edges_set))

    def _apply_E_Z(self, wire_order: List[int], edges: List[Tuple[int, int]]) -> None:
        for (u, v) in edges:
            qml.CZ(wires=[wire_order[u], wire_order[v]])

    def _apply_E_X(self, wire_order: List[int], edges: List[Tuple[int, int]]) -> None:
        # H on odd logical indices, CZ graph, H on odd again
        for q in range(len(wire_order)):
            if q % 2 == 1:
                qml.H(wires=wire_order[q])
        self._apply_E_Z(wire_order=wire_order, edges=edges)
        for q in range(len(wire_order)):
            if q % 2 == 1:
                qml.H(wires=wire_order[q])

    def _permute_wires(self, wire_order: List[int], l: int) -> List[int]:
        # stride-nu permutation (i -> i*nu mod n), nu coprime to n
        n = len(wire_order)
        for cand in self._perm_nu_candidates:
            nu = cand % n if n > 0 else 1
            if nu == 0:
                nu = 1
            if self._gcd(nu, n) == 1:
                # layer-cycle among available coprime candidates
                if ((l - 1) % 2) == 1:
                    # try next candidate if available
                    continue
                chosen = nu
                break
        else:
            chosen = 1  # fallback: identity
        if chosen == 1:
            return wire_order
        new_order = [wire_order[(i * chosen) % n] for i in range(n)]
        return new_order

    # -------------------- feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the CHED-QFM quantum circuit encoding for a single sample.

        Args:
            x (np.ndarray): input data shape is (d,), with values in [0, 1].
        """
        n = int(self.n_qubits)
        if n < 2:
            # minimal guard; still encode with single qubit if requested
            pass
        d = int(x.shape[0])

        # ensure coprime hops against feature dimension d
        hA = self._ensure_coprime(self._hops["A"], d)
        hD = self._ensure_coprime(self._hops["D"], d)
        hL = self._ensure_coprime(self._hops["L"], d)
        hG = self._ensure_coprime(self._hops["G"], d)

        # precompute multi-scale transforms per layer family when needed
        wire_order: List[int] = list(range(n))  # logical -> physical wires mapping

        for l in range(1, self.layers + 1):
            alpha_l = self._alpha_l(l)
            # choose triad spacing
            delta = 1 if (l % 2 == 1) else 2

            # 1) Amplitude upload A_l: balanced RY triads per qubit
            for q in range(n):
                r = (q + hA * l) % d
                triad = [((r - delta) % d), r, ((r + delta) % d)]
                w = self._amp_weights(j_idxs=triad, l=l, q=q, d=d)
                theta = self.lambda_amp * float(np.dot(w, x[np.array(triad, dtype=int)]))
                qml.RY(phi=theta, wires=wire_order[q])

            # 2) Axis-twirled multi-scale stacks S_l
            # compute y^{(f,s)} on original x (index with r_{l,q} later)
            yD: Dict[int, np.ndarray] = {}
            yL: Dict[int, np.ndarray] = {}
            yG: Dict[int, np.ndarray] = {}
            for s in self._scales:
                yD[s] = self._W_D(x=x, s=s)
                yL[s] = self._W_L(x=x, s=s)
                yG[s] = self._W_G(x=x, s=s, l=l)

            # stacks application
            for family, betas, hop in (("D", self._beta_D, hD), ("L", self._beta_L, hL), ("G", self._beta_G, hG)):
                for s in self._scales:
                    twirl_type = self._twirl_choice(family=family, s=s, l=l)
                    y = yD[s] if family == "D" else (yL[s] if family == "L" else yG[s])
                    gamma = alpha_l * betas[s] * self.phase_scale
                    # per-qubit RZ with axis twirls
                    for q in range(n):
                        idx = (q + hop * l) % d
                        phi = gamma * float(y[idx])
                        # B
                        self._basis_twirls(twirl_type=twirl_type, wire=wire_order[q])
                        # RZ
                        qml.RZ(phi=phi, wires=wire_order[q])
                        # B^dagger
                        self._basis_twirls_inv(twirl_type=twirl_type, wire=wire_order[q])

            # 3) Double anti-commuting echo blocks
            edges = self._cz_edges(n=n, l=l)

            # Z-echo: use D-family (higher freq) angles with mask in {X,Y}
            # prepare angles
            phiZ: List[float] = []
            for q in range(n):
                acc = 0.0
                for s in self._scales:
                    idx = (q + hD * l) % d
                    acc += self._beta_D[s] * float(yD[s][idx])
                phiZ.append(alpha_l * self._echo_z_frac * self.phase_scale * acc)

            # M_Z = E_Z · R_mask(φZ) · E_Z
            self._apply_E_Z(wire_order=wire_order, edges=edges)
            for q in range(n):
                axis_xy = 'X' if ((q + l) % 2 == 0) else 'Y'
                if axis_xy == 'X':
                    qml.RX(phi=phiZ[q], wires=wire_order[q])
                else:
                    qml.RY(phi=phiZ[q], wires=wire_order[q])
            self._apply_E_Z(wire_order=wire_order, edges=edges)

            # X-echo: use L/G stacks (lower/mid) with mask in {Z,Y}
            phiX: List[float] = []
            for q in range(n):
                acc = 0.0
                for s in self._scales:
                    idxL = (q + hL * l) % d
                    idxG = (q + hG * l) % d
                    acc += self._beta_L[s] * float(yL[s][idxL])
                    acc += self._beta_G[s] * float(yG[s][idxG])
                phiX.append(alpha_l * self._echo_x_frac * self.phase_scale * acc)

            # M_X = E_X · R_mask(φX) · E_X
            self._apply_E_X(wire_order=wire_order, edges=edges)
            for q in range(n):
                axis_zy = 'Z' if ((q + l) % 2 == 0) else 'Y'
                if axis_zy == 'Z':
                    qml.RZ(phi=phiX[q], wires=wire_order[q])
                else:
                    qml.RY(phi=phiX[q], wires=wire_order[q])
            self._apply_E_X(wire_order=wire_order, edges=edges)

            # 4) Layer-end wire permutation Π_l (stride-ν, coprime to n)
            wire_order = self._permute_wires(wire_order=wire_order, l=l)
