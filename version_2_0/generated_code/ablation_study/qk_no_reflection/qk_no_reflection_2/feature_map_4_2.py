import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import Dict, List


class DualParseQFM(BaseFeatureMap):
    """DUAL-PARSE-QFM: Dual-Axis Parity-Synthesis Echo Ladder with Layer-Gated Long Strides.

    Linear, x-dependent feature map with no trainable parameters. Scales to any n_qubits.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of layers. Defaults to 3.
        amp_scale (float, optional): strength of amplitude upload triads. Defaults to 1.15.
        gamma_par_z (float, optional): Z-parity microblock strength. Defaults to 0.55.
        gamma_par_x (float, optional): X-parity microblock strength. Defaults to 0.50.
        include_s16 (bool, optional): enable gated long-stride s=16 in stacks. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        amp_scale: float = 1.15,
        gamma_par_z: float = 0.55,
        gamma_par_x: float = 0.50,
        include_s16: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        self.amp_scale: float = float(amp_scale)
        self.gamma_par_z: float = float(gamma_par_z)
        self.gamma_par_x: float = float(gamma_par_x)
        self.include_s16: bool = bool(include_s16)

        # fixed data dimension (PCA)
        self.d: int = 80

        # amplitude and family hops (coprime to d)
        self.h_A: int = 11
        self.hops_f: Dict[str, int] = {"D": 7, "L": 13, "G": 17}
        self.h_D8: int = 21  # for Z-parity source
        self.h_L8: int = 23  # for X-parity source

        # strides and energy-balancing decays
        self.strides_all: List[int] = [1, 2, 4, 8, 16]
        self.beta_s: Dict[int, float] = {1: 1.0, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.15}

        # layer scaling alpha_l
        self.alpha_l: List[float] = [1.0 + 0.25 * l for l in range(self.n_layers)]

        # normalization constants per family/stride (x-independent)
        # D_s L1 row norm ~ 2; L_s ~ 4; G_s cas-projection ~ 0.5*sqrt(d)
        self.c_norm: Dict[str, Dict[int, float]] = {
            "D": {s: 2.0 for s in self.strides_all},
            "L": {s: 4.0 for s in self.strides_all},
            "G": {s: 0.5 * np.sqrt(self.d) for s in self.strides_all},
        }

        # spectral dictionary caches for amplitude triads (k in {1,2,4,8,16})
        self.kset: List[int] = [1, 2, 4, 8, 16]
        jj = np.arange(self.d)
        self._cos_tbl: Dict[int, np.ndarray] = {k: np.cos(2 * np.pi * k * jj / self.d) for k in self.kset}
        self._sin_tbl: Dict[int, np.ndarray] = {k: np.sin(2 * np.pi * k * jj / self.d) for k in self.kset}

        # chirp params and layer-cycled offsets for amplitude dictionary
        self._chirp_a: List[int] = [1, 3]
        self._chirp_b_cycle: List[int] = [0, 5, 11]

        # coprime chords and permutation strides
        self._chords: List[int] = self._pick_coprimes(self.n_qubits, candidates=list(range(3, max(4, min(19, self.n_qubits)), 2))) or [1]
        self._perm_strides: List[int] = self._pick_coprimes(self.n_qubits, candidates=list(range(2, min(17, self.n_qubits)))) or [1]

    # --------------------------- helpers ---------------------------
    @staticmethod
    def _pick_coprimes(n: int, candidates: List[int]) -> List[int]:
        res: List[int] = []
        seen = set()
        for c in candidates:
            if c not in seen and gcd(c, n) == 1:
                res.append(c)
                seen.add(c)
        return res

    @staticmethod
    def _roll(x: np.ndarray, shift: int) -> np.ndarray:
        return np.roll(x, shift=shift)

    def _basis_change(self, btype: str, wire: int, dagger: bool = False) -> None:
        # btype in {"H", "HS"}; apply B or B^\dagger deterministically
        if not dagger:
            if btype == "H":
                qml.Hadamard(wires=wire)
            else:
                qml.Hadamard(wires=wire)
                qml.S(wires=wire)
        else:
            if btype == "H":
                qml.Hadamard(wires=wire)
            else:
                qml.Hadamard(wires=wire)
                qml.adjoint(qml.S)(wires=wire)

    def _E_Z(self, layer: int) -> None:
        n = self.n_qubits
        chord = self._chords[layer % len(self._chords)]
        edges = set()
        for q in range(n):
            for dlt in (1, 2, chord):
                u, v = q, (q + dlt) % n
                if u == v:
                    continue
                a, b = (u, v) if u < v else (v, u)
                if (a, b) not in edges:
                    edges.add((a, b))
        for (u, v) in sorted(edges):
            qml.CZ(wires=[u, v])

    def _E_X(self, layer: int) -> None:
        odds = [w for w in range(self.n_qubits) if (w % 2) == 1]
        for w in odds:
            qml.Hadamard(wires=w)
        self._E_Z(layer=layer)
        for w in odds:
            qml.Hadamard(wires=w)

    def _E_Y(self, layer: int) -> None:
        odds = [w for w in range(self.n_qubits) if (w % 2) == 1]
        for w in odds:
            qml.S(wires=w)
            qml.Hadamard(wires=w)
        self._E_Z(layer=layer)
        for w in odds:
            qml.Hadamard(wires=w)
            qml.adjoint(qml.S)(wires=w)

    def _twirl_choice(self, family: str, s: int, q: int, layer: int) -> str:
        base = q + layer + s
        if family == "D":
            return "H" if (base % 2 == 0) else "HS"
        if family == "L":
            return "HS" if (base % 2 == 0) else "H"
        # G uses one-step layer shift relative to D
        return "H" if ((base + 1) % 2 == 0) else "HS"

    def _triad_weights(self, l: int, q: int, triad_js: List[int]) -> np.ndarray:
        b = self._chirp_b_cycle[l % len(self._chirp_b_cycle)]
        vals: List[float] = []
        for j in triad_js:
            wj = 0.0
            for k in self.kset:
                wj += self._cos_tbl[k][j]
                wj += ((-1.0) ** (q % 2)) * self._sin_tbl[k][j]
            # Hartley cas (k=1)
            wj += (self._cos_tbl[1][j] + self._sin_tbl[1][j]) / np.sqrt(2.0)
            # quadratic chirps
            for a in (1, 3):
                wj += np.cos(2 * np.pi * (a * (j ** 2) + b * j) / self.d)
            # low-sequency Walsh-like (square-wave approx)
            wj += np.sign(np.sin(2 * np.pi * j / self.d))
            vals.append(wj)
        w = np.asarray(vals, dtype=float)
        # sign balance and L1 normalize
        w = w - np.mean(w)
        s = float(np.sum(np.abs(w)))
        if s < 1e-8:
            w = np.ones(len(triad_js), dtype=float) / float(len(triad_js))
        else:
            w = w / s
        return w

    def _compute_W_family(self, x: np.ndarray, family: str, s: int, layer: int) -> np.ndarray:
        hop = self.hops_f[family]
        xP = self._roll(x, shift=(hop * layer) % self.d)
        jj = np.arange(self.d)
        if family == "D":
            return xP[(jj + s) % self.d] - xP[(jj - s) % self.d]
        if family == "L":
            return xP[(jj + s) % self.d] - 2.0 * xP[jj] + xP[(jj - s) % self.d]
        # G: DC-preserving cas-circulant mixer with k=s
        k = s
        cos_k = self._cos_tbl.get(k)
        sin_k = self._sin_tbl.get(k)
        if cos_k is None or sin_k is None:
            # lazily extend spectral tables if needed (prevents KeyError for unseen k)
            jj2 = np.arange(self.d)
            cos_k = np.cos(2 * np.pi * k * jj2 / self.d)
            sin_k = np.sin(2 * np.pi * k * jj2 / self.d)
            self._cos_tbl[k] = cos_k
            self._sin_tbl[k] = sin_k
        cproj = float(np.dot(xP, cos_k))
        sproj = float(np.dot(xP, sin_k))
        return 0.5 * (cproj * cos_k + sproj * sin_k)

    def _permute_wires(self, layer: int) -> None:
        if self.n_qubits < 2:
            return
        n = self.n_qubits
        stride = self._perm_strides[layer % len(self._perm_strides)]
        perm = [((q * stride) % n) for q in range(n)]
        qml.Permute(permutation=perm, wires=list(range(n)))

    # --------------------------- main circuit ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # adjust input to length d
        if x.shape[0] != self.d:
            if x.shape[0] < self.d:
                x = np.pad(x.astype(float), (0, self.d - x.shape[0]))
            else:
                x = x[: self.d].astype(float)
        else:
            x = x.astype(float)
        # guard against NaN/Inf to avoid invalid numerical operations downstream
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        wires = list(range(self.n_qubits))

        for l in range(self.n_layers):
            # -------- A_l(x): amplitude upload via RY triads --------
            delta = 1 if (l % 2 == 0) else 2
            for q in wires:
                rA = (q + self.h_A * l) % self.d
                triad_js = [((rA - delta) % self.d), rA, ((rA + delta) % self.d)]
                w = self._triad_weights(l=l, q=q, triad_js=triad_js)
                theta = float(self.amp_scale * np.dot(w, x[np.asarray(triad_js)]))
                qml.RY(phi=theta, wires=q)

            # -------- precompute y~ for families and strides --------
            ytilde: Dict[str, Dict[int, np.ndarray]] = {"D": {}, "L": {}, "G": {}}
            for fam in ("D", "L", "G"):
                for s in self.strides_all:
                    y = self._compute_W_family(x=x, family=fam, s=s, layer=l)
                    ytilde[fam][s] = y / self.c_norm[fam][s]

            # Determine active strides for stacks this layer
            active_strides = [1, 2, 4, 8]
            if self.include_s16 and (l % 2 == 0):
                active_strides.append(16)

            # -------- S_l(x): axis-twirled multi-scale RZ stacks --------
            for fam in ("D", "L", "G"):
                hop = self.hops_f[fam]
                for s in active_strides:
                    gamma = self.alpha_l[l] * self.beta_s[s]
                    yv = ytilde[fam][s]
                    for q in wires:
                        r_idx = (q + hop * l) % self.d
                        phi = float(gamma * yv[r_idx])
                        btype = self._twirl_choice(family=fam, s=s, q=q, layer=l)
                        self._basis_change(btype=btype, wire=q, dagger=False)
                        qml.RZ(phi=phi, wires=q)
                        self._basis_change(btype=btype, wire=q, dagger=True)

            # -------- Dual parity microblocks (Z then X) --------
            # Z-parity block on q % 4 == 0 using D_8 source
            yD8 = ytilde["D"][8]
            self._E_Z(layer=l)
            for q in wires:
                if (q % 4) == 0:
                    r_idx = (q + self.h_D8 * l) % self.d
                    ang = float(self.gamma_par_z * yD8[r_idx])
                    if ((q // 4) % 2) == 0:
                        qml.RX(phi=ang, wires=q)
                    else:
                        qml.RY(phi=ang, wires=q)
            self._E_Z(layer=l)

            # X-parity block on q % 4 == 2 using L_8 source
            yL8 = ytilde["L"][8]
            self._E_X(layer=l)
            for q in wires:
                if (q % 4) == 2:
                    r_idx = (q + self.h_L8 * l) % self.d
                    ang = float(self.gamma_par_x * yL8[r_idx])
                    if ((q // 2) % 2) == 0:
                        qml.RZ(phi=ang, wires=q)
                    else:
                        qml.RY(phi=ang, wires=q)
            self._E_X(layer=l)

            # -------- Echo ladder M_Z, M_X, M_Y (use strides {1,2,4}) --------
            # M_Z from D
            hop_D = self.hops_f["D"]
            phiZ = []
            for q in wires:
                r = (q + hop_D * l) % self.d
                val = 0.0
                for s in (1, 2, 4):
                    val += self.alpha_l[l] * self.beta_s[s] * ytilde["D"][s][r]
                phiZ.append(float(val))
            self._E_Z(layer=l)
            for q, ang in zip(wires, phiZ):
                qml.RZ(phi=ang, wires=q)
            self._E_Z(layer=l)

            # M_X from L
            hop_L = self.hops_f["L"]
            phiX = []
            for q in wires:
                r = (q + hop_L * l) % self.d
                val = 0.0
                for s in (1, 2, 4):
                    val += self.alpha_l[l] * self.beta_s[s] * ytilde["L"][s][r]
                phiX.append(float(val))
            self._E_X(layer=l)
            for q, ang in zip(wires, phiX):
                qml.RX(phi=ang, wires=q)
            self._E_X(layer=l)

            # M_Y from G
            hop_G = self.hops_f["G"]
            phiY = []
            for q in wires:
                r = (q + hop_G * l) % self.d
                val = 0.0
                for s in (1, 2, 4):
                    val += self.alpha_l[l] * self.beta_s[s] * ytilde["G"][s][r]
                phiY.append(float(val))
            self._E_Y(layer=l)
            for q, ang in zip(wires, phiY):
                qml.RY(phi=ang, wires=q)
            self._E_Y(layer=l)

            # -------- wire permutation Π_l --------
            self._permute_wires(layer=l)
