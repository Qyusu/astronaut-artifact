import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Dict, List, Tuple


class SPaRC_QFM(BaseFeatureMap):
    """SPaRC-QFM: Sparse Parity Controlled Rotations + Coprime Echo Ladder.

    Deterministic, linear-in-x feature map with:
      - Enriched RY amplitude upload using triads and a fixed spectral dictionary.
      - Axis-twirled multi-scale RZ stacks (Latin-scheduled compact Cliffords).
      - Sparse CRZ/CRX parity injections at broad scales.
      - Thinned three-axis echo ladder (Z retains wider graph; X/Y nearest-neighbor) and wire permutation.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of layers. Defaults to 2.
        lambda_amp (float, optional): amplitude upload strength for RY. Defaults to 1.2.
        gamma_phase (float, optional): global scale for phase stacks and echo angles. Defaults to 1.0.
        eta_z (float, optional): strength for CRZ angles from D16. Defaults to 0.9.
        eta_z2 (float, optional): auxiliary strength for CRZ angles from D8. Defaults to 0.45.
        eta_x (float, optional): strength for CRX angles from L8. Defaults to 0.85.
        use_permute (bool, optional): apply layer wire permutation. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 2,
        lambda_amp: float = 1.2,
        gamma_phase: float = 1.0,
        eta_z: float = 0.9,
        eta_z2: float = 0.45,
        eta_x: float = 0.85,
        use_permute: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        self.lambda_amp: float = float(lambda_amp)
        self.gamma_phase: float = float(gamma_phase)
        self.eta_z: float = float(eta_z)
        self.eta_z2: float = float(eta_z2)
        self.eta_x: float = float(eta_x)
        self.use_permute: bool = bool(use_permute)

        # fixed design constants
        self._h_A: int = 11  # amplitude hop (coprime to d=80)
        self._hops_f: Dict[str, int] = {"D": 7, "L": 13, "G": 17}
        self._beta_scale: Dict[int, float] = {1: 1.0, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.2}
        self._scales: List[int] = [1, 2, 4, 8, 16]

        # Large-stride CR layer hops (for r-index permutation)
        self._h_D16: int = 19
        self._h_L8: int = 23
        self._h_D8: int = 21

        # Latin scheduling for compact 12-element Clifford subset
        self._iota: Dict[str, int] = {"D": 0, "L": 1, "G": 2}
        self._a = {"a0": 1, "a1": 5, "a2": 7, "a3": 11, "a4": 3}
        self._b = {"b0": 2, "b1": 7, "b2": 5, "b3": 9, "b4": 1}
        self._clifford12: List[List[str]] = self._build_clifford12_sequences()

    # ---------------------------- small math utilities ----------------------------
    @staticmethod
    def _wrap(i: int, m: int) -> int:
        return i % m

    @staticmethod
    def _roll(x: np.ndarray, shift: int) -> np.ndarray:
        return np.roll(x, shift=shift)

    @staticmethod
    def _coprimes(m: int) -> List[int]:
        return [k for k in range(1, m) if math.gcd(k, m) == 1]

    @staticmethod
    def _nearest_coprime(target: int, n: int) -> int:
        if n <= 1:
            return 1
        best = None
        best_dist = 10**9
        for k in range(1, n):
            if math.gcd(k, n) != 1:
                continue
            dist = abs(k - target)
            if dist < best_dist:
                best = k
                best_dist = dist
        return best if best is not None else 1

    # --------------------- enriched amplitude upload dictionary -------------------
    def _walsh_like(self, j: int, d: int, freq_pow: int) -> float:
        arg = 2.0 * math.pi * (2 ** freq_pow) * (j / d)
        return 1.0 if math.sin(arg) >= 0.0 else -1.0

    def _chirp(self, j: int, d: int, a: int, b_phase: float) -> float:
        return math.cos(2.0 * math.pi * ((a * (j ** 2) / d) + (b_phase * j / d)))

    def _amp_dict_value(self, j: int, d: int, q: int, l: int) -> float:
        ks = [1, 2, 4, 8]
        k1 = ks[(q + 2 * l) % len(ks)]
        k2 = ks[(q + l) % len(ks)]
        c1 = math.cos(2.0 * math.pi * k1 * j / d)
        s1 = math.sin(2.0 * math.pi * k1 * j / d)
        cas2 = math.cos(2.0 * math.pi * k2 * j / d) + math.sin(2.0 * math.pi * k2 * j / d)
        b_choices = [0.0, 0.25, 0.5, 0.75]
        b = b_choices[(l + q) % len(b_choices)]
        ch1 = self._chirp(j=j, d=d, a=1, b_phase=b)
        ch3 = self._chirp(j=j, d=d, a=3, b_phase=b)
        w1 = self._walsh_like(j=j, d=d, freq_pow=0)
        w2 = self._walsh_like(j=j, d=d, freq_pow=1)
        return 0.25 * c1 + 0.25 * s1 + 0.15 * cas2 + 0.15 * ch1 + 0.1 * ch3 + 0.05 * w1 + 0.05 * w2

    def _amplitude_upload_layer(self, x: np.ndarray, l: int, d: int) -> None:
        Delta = 1 if (l % 2 == 0) else 2
        for q in range(self.n_qubits):
            rA = self._wrap(q + self._h_A * l, d)
            triad = [self._wrap(rA - Delta, d), rA, self._wrap(rA + Delta, d)]
            signpat = [1.0, -1.0, 1.0]
            raw = []
            for j, sp in zip(triad, signpat):
                val = self._amp_dict_value(j=j, d=d, q=q, l=l)
                raw.append(sp * (abs(val) + 1e-6))
            l1 = sum(abs(v) for v in raw)
            if l1 <= 0.0:
                w = [1.0 / 3.0, -1.0 / 3.0, 1.0 / 3.0]
            else:
                w = [v / l1 for v in raw]
            theta = self.lambda_amp * float(w[0] * x[triad[0]] + w[1] * x[triad[1]] + w[2] * x[triad[2]])
            qml.RY(phi=theta, wires=q)

    # --------------------------- linear operators W_f^s ---------------------------
    @staticmethod
    def _finite_diff(x: np.ndarray, s: int) -> np.ndarray:
        return x - np.roll(x, shift=s)

    @staticmethod
    def _laplacian(x: np.ndarray, s: int) -> np.ndarray:
        return 2.0 * x - np.roll(x, shift=s) - np.roll(x, shift=-s)

    @staticmethod
    def _global_mix(x: np.ndarray, s: int) -> np.ndarray:
        d = x.shape[0]
        y = np.empty_like(x)
        for r in range(s):
            idx = np.arange(r, d, s)
            if idx.size == 0:
                continue
            m = float(np.mean(x[idx]))
            y[idx] = x[idx] - m
        return y

    def _family_signals(self, x: np.ndarray, l: int) -> Dict[Tuple[str, int], np.ndarray]:
        d = x.shape[0]
        out: Dict[Tuple[str, int], np.ndarray] = {}
        for f in ("D", "L", "G"):
            shift = (self._hops_f[f] * l) % d
            x_perm = self._roll(x, shift=shift)
            for s in self._scales:
                if f == "D":
                    y = self._finite_diff(x_perm, s=s)
                elif f == "L":
                    y = self._laplacian(x_perm, s=s)
                else:
                    y = self._global_mix(x_perm, s=s)
                out[(f, s)] = y
        return out

    # ----------------------- compact 12-element Clifford set ----------------------
    def _build_clifford12_sequences(self) -> List[List[str]]:
        # 12 = 3 (S^p, p=0..2) * 4 base elements
        base4 = [
            [],  # I
            ["H"],  # H
            ["H", "S"],  # HS
            ["S", "H"],  # SH
        ]
        seqs: List[List[str]] = []
        for p in range(3):
            pre = ["S"] * p  # S^p
            for b in base4:
                seqs.append(pre + b)
        return seqs

    def _apply_tokens(self, tokens: List[str], wire: int) -> None:
        for t in tokens:
            if t == "H":
                qml.Hadamard(wires=wire)
            elif t == "S":
                qml.S(wires=wire)
            elif t == "Sdg":
                qml.adjoint(qml.S)(wires=wire)
            # tokens are from {H,S}, identity is empty

    def _apply_clifford12(self, k: int, wire: int) -> None:
        tokens = self._clifford12[k % 12]
        self._apply_tokens(tokens=tokens, wire=wire)

    def _apply_clifford12_dagger(self, k: int, wire: int) -> None:
        tokens = self._clifford12[k % 12]
        inv: List[str] = []
        for t in reversed(tokens):
            if t == "S":
                inv.append("Sdg")
            elif t == "Sdg":
                inv.append("S")
            else:  # H is self-inverse
                inv.append(t)
        self._apply_tokens(tokens=inv, wire=wire)

    # ------------------------------- entangler graphs -----------------------------
    @staticmethod
    def _edges_ring1(n: int) -> List[Tuple[int, int]]:
        edges = set()
        for u in range(n):
            v = (u + 1) % n
            a, b = (u, v) if u < v else (v, u)
            edges.add((a, b))
        return sorted(edges)

    @staticmethod
    def _edges_EZ(n: int, sigma: int) -> List[Tuple[int, int]]:
        edges = set()
        for u in range(n):
            for dv in (1, 2, sigma % n):
                v = (u + dv) % n
                if u == v:
                    continue
                a, b = (u, v) if u < v else (v, u)
                edges.add((a, b))
        return sorted(edges)

    def _apply_EZ(self, sigma: int) -> None:
        for (u, v) in self._edges_EZ(self.n_qubits, sigma):
            qml.CZ(wires=[u, v])

    def _apply_EX(self) -> None:
        # X-basis: H on odd wires, nearest-neighbor CZ, un-H
        for q in range(self.n_qubits):
            if q % 2 == 1:
                qml.Hadamard(wires=q)
        for (u, v) in self._edges_ring1(self.n_qubits):
            qml.CZ(wires=[u, v])
        for q in range(self.n_qubits):
            if q % 2 == 1:
                qml.Hadamard(wires=q)

    def _apply_EY(self) -> None:
        # Y-basis: S then H on odd wires, nearest-neighbor CZ, inverse
        for q in range(self.n_qubits):
            if q % 2 == 1:
                qml.S(wires=q)
                qml.Hadamard(wires=q)
        for (u, v) in self._edges_ring1(self.n_qubits):
            qml.CZ(wires=[u, v])
        for q in range(self.n_qubits):
            if q % 2 == 1:
                qml.adjoint(qml.Hadamard)(wires=q)
                qml.adjoint(qml.S)(wires=q)

    # --------------------------- stacks: axis-twirled RZ --------------------------
    def _apply_axis_twirled_stacks(self, x: np.ndarray, l: int, fam: Dict[Tuple[str, int], np.ndarray]) -> None:
        d = x.shape[0]
        alpha_l = 1.0 + 0.25 * l
        for f in ("D", "L", "G"):
            hop = self._hops_f[f]
            iota_f = self._iota[f]
            for s in self._scales:
                y = fam[(f, s)]
                beta = self._beta_scale[s]
                for q in range(self.n_qubits):
                    idx = (q + hop * l) % d
                    phi = self.gamma_phase * (alpha_l * beta) * float(y[idx])
                    kappa = (
                        self._a["a1"] * q
                        + self._a["a2"] * l
                        + self._a["a3"] * iota_f
                        + self._a["a4"] * s
                        + self._a["a0"]
                    ) % 12
                    kappa_p = (
                        self._b["b1"] * q
                        + self._b["b2"] * l
                        + self._b["b3"] * iota_f
                        + self._b["b4"] * s
                        + self._b["b0"]
                    ) % 12
                    self._apply_clifford12(k=kappa, wire=q)
                    qml.RZ(phi=phi, wires=q)
                    self._apply_clifford12_dagger(k=kappa_p, wire=q)

    # ----------------------------- sparse CR parity layer -------------------------
    def _apply_sparse_CR_layer(self, x: np.ndarray, l: int) -> None:
        n = self.n_qubits
        d = x.shape[0]
        # Sigma choices: nearest coprimes to floor(n/3) and floor(2n/5)
        sigma1 = self._nearest_coprime(target=max(1, n // 3), n=n)
        sigma2 = self._nearest_coprime(target=max(1, (2 * n) // 5), n=n)

        # Build large-stride signals
        x_D16 = self._roll(x, shift=(self._h_D16 * l) % d)
        vZ16 = self._finite_diff(x_D16, s=16)
        x_L8 = self._roll(x, shift=(self._h_L8 * l) % d)
        vX8 = self._laplacian(x_L8, s=8)
        x_D8 = self._roll(x, shift=(self._h_D8 * l) % d)
        vZ8 = self._finite_diff(x_D8, s=8)

        alpha_l = 1.0 + 0.25 * l
        for q in range(n):
            # CRZ on (q, q+sigma1)
            rD16 = (q + self._h_D16 * l) % d
            theta_z = self.gamma_phase * alpha_l * (
                self.eta_z * float(vZ16[rD16]) + self.eta_z2 * float(vZ8[(q + self._h_D8 * l) % d])
            )
            qml.CRZ(phi=theta_z, wires=[q, (q + sigma1) % n])
            # CRX on (q, q+sigma2)
            rL8 = (q + self._h_L8 * l) % d
            theta_x = self.gamma_phase * alpha_l * (self.eta_x * float(vX8[rL8]))
            qml.CRX(phi=theta_x, wires=[q, (q + sigma2) % n])

    # --------------------------------- echo blocks --------------------------------
    def _apply_echo_block(self, axis: str, phis: List[float], sigmaZ: int) -> None:
        if axis == "Z":
            self._apply_EZ(sigma=sigmaZ)
            for q, phi in enumerate(phis):
                qml.RZ(phi=float(phi), wires=q)
            self._apply_EZ(sigma=sigmaZ)
        elif axis == "X":
            self._apply_EX()
            for q, phi in enumerate(phis):
                qml.RX(phi=float(phi), wires=q)
            self._apply_EX()
        elif axis == "Y":
            self._apply_EY()
            for q, phi in enumerate(phis):
                qml.RY(phi=float(phi), wires=q)
            self._apply_EY()
        else:
            raise ValueError("Unknown axis in echo block: {}".format(axis))

    # ---------------------------------- feature map ---------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        d = int(x.shape[0])
        n = self.n_qubits
        cop_n = self._coprimes(max(2, n))
        sigma_pool = [c for c in cop_n if c > 2] or cop_n or [1]

        for l in range(self.n_layers):
            # 1) Amplitude upload
            self._amplitude_upload_layer(x=x, l=l, d=d)

            # 2) Axis-twirled multi-scale RZ stacks
            fam = self._family_signals(x=x, l=l)
            self._apply_axis_twirled_stacks(x=x, l=l, fam=fam)

            # 3) Sparse CR parity layer
            self._apply_sparse_CR_layer(x=x, l=l)

            # 5) Wire permutation Π_l (after CR to diversify neighborhoods)
            if self.use_permute and n >= 2:
                stride = cop_n[l % len(cop_n)] if len(cop_n) > 0 else 1
                perm = [int((i * stride) % n) for i in range(n)]
                qml.Permute(permutation=perm, wires=list(range(n)))

            # 4) Echo ladder Z -> X -> Y
            alpha_l = 1.0 + 0.25 * l
            sigmaZ = sigma_pool[l % len(sigma_pool)]

            phis_Z: List[float] = []
            phis_X: List[float] = []
            phis_Y: List[float] = []
            for q in range(n):
                rD = (q + self._hops_f["D"] * l) % d
                rL = (q + self._hops_f["L"] * l) % d
                rG = (q + self._hops_f["G"] * l) % d
                z_sum = 0.0
                x_sum = 0.0
                y_sum = 0.0
                for s in (1, 2, 4):
                    beta = self._beta_scale[s]
                    z_sum += beta * float(fam[("D", s)][rD])
                    x_sum += beta * float(fam[("L", s)][rL])
                    y_sum += beta * float(fam[("G", s)][rG])
                phis_Z.append(self.gamma_phase * alpha_l * z_sum)
                phis_X.append(self.gamma_phase * alpha_l * x_sum)
                phis_Y.append(self.gamma_phase * alpha_l * y_sum)

            self._apply_echo_block(axis="Z", phis=phis_Z, sigmaZ=sigmaZ)
            self._apply_echo_block(axis="X", phis=phis_X, sigmaZ=sigmaZ)
            self._apply_echo_block(axis="Y", phis=phis_Y, sigmaZ=sigmaZ)
