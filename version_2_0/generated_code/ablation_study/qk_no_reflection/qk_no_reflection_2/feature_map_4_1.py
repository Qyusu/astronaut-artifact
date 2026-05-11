import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, pi
from typing import Dict, List, Tuple


class EBALParseQFM(BaseFeatureMap):
    """E-BAL PARSE-QFM: Energy-Balanced Parity-Synthesis Echo with Structured Twirls.

    No trainable parameters; linear in features; scalable to any number of qubits.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of feature-map layers (depth). Defaults to 3.
        amp_scale (float, optional): amplitude upload strength for RY triads. Defaults to 1.2.
        gamma_par (float, optional): parity microblock strength. Defaults to 0.6.
    """

    def __init__(self, n_qubits: int, n_layers: int = 3, amp_scale: float = 1.2, gamma_par: float = 0.6) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        self.amp_scale: float = float(amp_scale)
        self.gamma_par: float = float(gamma_par)

        # fixed data space dimension (PCA-reduced MNIST)
        self.d: int = 80

        # hops for index routing (coprime to d=80 where required)
        self.h_A: int = 9
        self.hops_f: Dict[str, int] = {"D": 7, "L": 13, "G": 17}
        self.h_D8: int = 21  # for parity microblock

        # strides and decay coefficients (energy balancing across scales)
        self.strides: List[int] = [1, 2, 4, 8]
        self.beta_s: Dict[int, float] = {1: 1.0, 2: 0.7, 4: 0.5, 8: 0.35}

        # layer scaling alpha_l
        self.alpha_l: List[float] = [1.0 + 0.25 * l for l in range(self.n_layers)]

        # normalization constants per family/stride (fixed, x-independent)
        # Using average L1 row norms:
        # D_s: two nonzeros (±1) -> 2; L_s: [1,-2,1] -> 4; G_s: projection-mixer ~ sqrt(d)/2
        self.c_norm: Dict[str, Dict[int, float]] = {
            "D": {s: 2.0 for s in self.strides},
            "L": {s: 4.0 for s in self.strides},
            "G": {s: 0.5 * np.sqrt(self.d) for s in self.strides},
        }

        # precompute cos/sin tables for k in {1,2,4,8}
        self.kset: List[int] = [1, 2, 4, 8]
        self._cos_tbl: Dict[int, np.ndarray] = {}
        self._sin_tbl: Dict[int, np.ndarray] = {}
        jj = np.arange(self.d)
        for k in self.kset:
            self._cos_tbl[k] = np.cos(2 * np.pi * k * jj / self.d)
            self._sin_tbl[k] = np.sin(2 * np.pi * k * jj / self.d)

        # coprime chords for E_Z and permutation strides (layer-cycled)
        self._chords: List[int] = self._pick_coprimes(self.n_qubits, candidates=list(range(3, max(4, min(17, self.n_qubits)), 2)))
        if not self._chords:
            self._chords = [1]
        self._perm_strides: List[int] = self._pick_coprimes(self.n_qubits, candidates=list(range(2, min(13, self.n_qubits))))
        if not self._perm_strides:
            self._perm_strides = [1]

        # chirp params and layer-cycled offsets (for amplitude triads)
        self._chirp_a: List[int] = [1, 3]
        self._chirp_b_cycle: List[int] = [0, 5, 11]

    # --------------- helpers (classical preprocessing) -----------------
    @staticmethod
    def _roll(x: np.ndarray, shift: int) -> np.ndarray:
        return np.roll(x, shift=shift)

    @staticmethod
    def _mod(i: int, m: int) -> int:
        return i % m

    @staticmethod
    def _pick_coprimes(n: int, candidates: List[int]) -> List[int]:
        out = [c for c in candidates if gcd(c, n) == 1]
        # ensure uniqueness and keep order
        res, seen = [], set()
        for c in out:
            if c not in seen:
                res.append(c)
                seen.add(c)
        return res

    @staticmethod
    def _finite(v: float) -> float:
        # ensure gate parameters are finite to avoid numerical warnings in simulation
        return float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))

    def _basis_change(self, btype: str, wire: int, dagger: bool = False) -> None:
        # btype in {"H", "HS"}; apply B or B^\dagger
        if not dagger:
            if btype == "H":
                qml.Hadamard(wires=wire)
            else:  # "HS": H then S
                qml.Hadamard(wires=wire)
                qml.S(wires=wire)
        else:
            if btype == "H":
                qml.Hadamard(wires=wire)
            else:
                # (HS)^\dagger = S^\dagger H
                qml.adjoint(qml.S)(wires=wire)
                qml.Hadamard(wires=wire)

    def _E_Z(self, layer: int) -> None:
        n = self.n_qubits
        chord = self._chords[layer % len(self._chords)]
        edges: set = set()
        for q in range(n):
            for delta in (1, 2, chord):
                u, v = q, (q + delta) % n
                if u == v:
                    continue
                a, b = (u, v) if u < v else (v, u)
                if (a, b) not in edges:
                    edges.add((a, b))
        for (u, v) in sorted(edges):
            qml.CZ(wires=[u, v])

    def _E_X(self, layer: int) -> None:
        odd_wires = [w for w in range(self.n_qubits) if (w % 2) == 1]
        for w in odd_wires:
            qml.Hadamard(wires=w)
        self._E_Z(layer=layer)
        for w in odd_wires:
            qml.Hadamard(wires=w)

    def _E_Y(self, layer: int) -> None:
        odd_wires = [w for w in range(self.n_qubits) if (w % 2) == 1]
        for w in odd_wires:
            qml.S(wires=w)
            qml.Hadamard(wires=w)
        self._E_Z(layer=layer)
        for w in odd_wires:
            qml.Hadamard(wires=w)
            qml.adjoint(qml.S)(wires=w)

    def _permute_wires(self, layer: int) -> None:
        # stride permutation q -> (q * s) mod n, with s coprime to n
        n = self.n_qubits
        s = self._perm_strides[layer % len(self._perm_strides)]
        perm = [((q * s) % n) for q in range(n)]
        qml.Permute(permutation=perm, wires=list(range(n)))

    def _compute_W_family(self, x: np.ndarray, family: str, s: int, layer: int) -> np.ndarray:
        # Apply P_f(l) as cyclic shift by hop*h layer, then W_f^{(s)}
        hop = self.hops_f[family]
        xP = self._roll(x, shift=(hop * layer) % self.d)
        jj = np.arange(self.d)
        if family == "D":
            return xP[(jj + s) % self.d] - xP[(jj - s) % self.d]
        if family == "L":
            return xP[(jj + s) % self.d] - 2.0 * xP[jj] + xP[(jj - s) % self.d]
        # family == "G": cas-style circulant mixer using k=s
        k = s
        cos_k = self._cos_tbl[k]
        sin_k = self._sin_tbl[k]
        cproj = float(np.dot(xP, cos_k))
        sproj = float(np.dot(xP, sin_k))
        return 0.5 * (cproj * cos_k + sproj * sin_k)

    def _twirl_choice(self, family: str, s: int, q: int, layer: int) -> str:
        parity = (q + layer + s)
        if family == "D":
            return "H" if (parity % 2 == 0) else "HS"
        if family == "L":
            return "HS" if (parity % 2 == 0) else "H"
        # family == "G":
        return "H" if ((parity + 1) % 2 == 0) else "HS"

    def _triad_weights(self, l: int, q: int, triad_js: List[int]) -> np.ndarray:
        # Build sign-balanced, L1-normalized weights from fixed dictionary
        b = self._chirp_b_cycle[l % len(self._chirp_b_cycle)]
        vals = []
        for j in triad_js:
            wj = 0.0
            for k in self.kset:
                wj += self._cos_tbl[k][j]
                # alternate sin contribution by wire index for sign balancing
                wj += ((-1.0) ** (q % 2)) * self._sin_tbl[k][j]
            # Hartley cas ~ (cos + sin)/sqrt(2) at k=1
            wj += (self._cos_tbl[1][j] + self._sin_tbl[1][j]) / np.sqrt(2.0)
            # quadratic chirps
            for a in self._chirp_a:
                wj += np.cos(2 * np.pi * (a * (j ** 2) + b * j) / self.d)
            # low-sequency Walsh-like (square wave approximation)
            wj += np.sign(np.sin(2 * np.pi * j / self.d))
            vals.append(wj)
        w = np.asarray(vals, dtype=float)
        # sign-balance: center and L1 normalize
        w = w - np.mean(w)
        l1 = float(np.sum(np.abs(w)))
        if l1 < 1e-8:
            w = np.ones(len(triad_js), dtype=float) / float(len(triad_js))
        else:
            w = w / l1
        return w

    # ---------------- main feature map ----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure input dimension d; pad or trim if necessary
        if x.shape[0] != self.d:
            if x.shape[0] < self.d:
                pad = np.zeros(self.d - x.shape[0], dtype=float)
                x = np.concatenate([x, pad], axis=0)
            else:
                x = x[: self.d]
        x = np.asarray(x, dtype=float)

        n = self.n_qubits
        wires = list(range(n))

        for l in range(self.n_layers):
            # ------------------ A_l(x): amplitude upload via balanced RY triads ------------------
            delta = 1 if (l % 2 == 0) else 2
            for q in wires:
                rA = (q + self.h_A * l) % self.d
                triad_js = [((rA - delta) % self.d), rA, ((rA + delta) % self.d)]
                w = self._triad_weights(l=l, q=q, triad_js=triad_js)
                theta = float(self.amp_scale * np.dot(w, x[np.asarray(triad_js)]))
                qml.RY(phi=self._finite(theta), wires=q)

            # ------------------ Precompute y~ for all families/strides ------------------
            ytilde: Dict[str, Dict[int, np.ndarray]] = {"D": {}, "L": {}, "G": {}}
            for fam in ("D", "L", "G"):
                for s in self.strides:
                    y = self._compute_W_family(x=x, family=fam, s=s, layer=l)
                    ytilde[fam][s] = y / self.c_norm[fam][s]

            # ------------------ S_l(x): axis-twirled multi-scale RZ stacks ------------------
            for fam in ("D", "L", "G"):
                hop = self.hops_f[fam]
                for s in self.strides:  # include s=8 here only
                    gamma = self.alpha_l[l] * self.beta_s[s]
                    yv = ytilde[fam][s]
                    for q in wires:
                        r_idx = (q + hop * l) % self.d
                        phi = self._finite(float(gamma * yv[r_idx]))
                        btype = self._twirl_choice(family=fam, s=s, q=q, layer=l)
                        self._basis_change(btype=btype, wire=q, dagger=False)
                        qml.RZ(phi=phi, wires=q)
                        self._basis_change(btype=btype, wire=q, dagger=True)

            # ------------------ Parity microblock M_par ------------------
            # nu from D_8 with independent hop (h_D8)
            yD8 = self._compute_W_family(x=x, family="D", s=8, layer=l) / self.c_norm["D"][8]
            self._E_Z(layer=l)
            for q in wires:
                if (q % 3) == 0:
                    r_idx = (q + self.h_D8 * l) % self.d
                    angle = self._finite(float(self.gamma_par * yD8[r_idx]))
                    if ((q // 3) % 2) == 0:
                        qml.RX(phi=angle, wires=q)
                    else:
                        qml.RY(phi=angle, wires=q)
            self._E_Z(layer=l)

            # ------------------ Echo ladder: M_Z, M_X, M_Y ------------------
            # Aggregate s in {1,2,4} only
            # Z from D
            hop_D = self.hops_f["D"]
            phiZ = []
            for q in wires:
                r = (q + hop_D * l) % self.d
                val = 0.0
                for s in (1, 2, 4):
                    val += self.alpha_l[l] * self.beta_s[s] * ytilde["D"][s][r]
                phiZ.append(self._finite(float(val)))
            self._E_Z(layer=l)
            for q, ang in zip(wires, phiZ):
                qml.RZ(phi=ang, wires=q)
            self._E_Z(layer=l)

            # X from L
            hop_L = self.hops_f["L"]
            phiX = []
            for q in wires:
                r = (q + hop_L * l) % self.d
                val = 0.0
                for s in (1, 2, 4):
                    val += self.alpha_l[l] * self.beta_s[s] * ytilde["L"][s][r]
                phiX.append(self._finite(float(val)))
            self._E_X(layer=l)
            for q, ang in zip(wires, phiX):
                qml.RX(phi=ang, wires=q)
            self._E_X(layer=l)

            # Y from G
            hop_G = self.hops_f["G"]
            phiY = []
            for q in wires:
                r = (q + hop_G * l) % self.d
                val = 0.0
                for s in (1, 2, 4):
                    val += self.alpha_l[l] * self.beta_s[s] * ytilde["G"][s][r]
                phiY.append(self._finite(float(val)))
            self._E_Y(layer=l)
            for q, ang in zip(wires, phiY):
                qml.RY(phi=ang, wires=q)
            self._E_Y(layer=l)

            # ------------------ Wire permutation Π_l ------------------
            self._permute_wires(layer=l)
