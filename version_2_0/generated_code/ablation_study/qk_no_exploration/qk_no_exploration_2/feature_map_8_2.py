import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import Dict, List, Tuple


class TriAxisAXDECEPEV9PalSwapTripleCycle(BaseFeatureMap):
    """TriAxis-AXDEC-EPE v9-PalSwap-TripleCycle feature map (reproducible + scalable defaults).

    - Linear-only data encoding via single-qubit rotations and echoed-palindromic ZZ entanglers.
    - Palindromic singles with basis swap between the two halves (A/B blocks).
    - Triple-cycle entangler basis pairing across sublayers: (C,U)->(U,V)->(V,C)->...
    - Deterministic Cayley-style perfect matchings with optional controlled echo mismatch.

    Args:
        n_qubits (int): number of qubits.
        n_layers (int, optional): number of EPE sublayers. Defaults to 3 (one full triple-cycle).
        alpha (float, optional): echo scaling for the forward ZZ block. Defaults to 1.0.
        beta (float, optional): frequency exponent for single-qubit angle scaling. Defaults to 0.85.
        single_scale (float, optional): global scale for single-qubit rotations (Theta_B). Defaults to np.pi/6.
        zz_scale (float, optional): global scale for ZZ angles (Theta_ZZ). Defaults to np.pi/8.
        gamma_pairs (float, optional): fraction of pairs deterministically mismatched in echo (0 exact echo). Defaults to 0.0.
        epsilon_pairs (float, optional): small deterministic per-pair basis scaling for ZZ. Defaults to 0.02.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        alpha: float = 1.0,
        beta: float = 0.85,
        single_scale: float = np.pi / 6.0,
        zz_scale: float = np.pi / 8.0,
        gamma_pairs: float = 0.0,
        epsilon_pairs: float = 0.02,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.single_scale: float = float(single_scale)
        self.zz_scale: float = float(zz_scale)
        self.gamma_pairs: float = float(np.clip(gamma_pairs, 0.0, 1.0))
        self.epsilon_pairs: float = float(epsilon_pairs)

        # Deterministic basis labels for tri-axis logic
        self._bases = ("C", "U", "V")
        # Deterministic triple-cycle of entangler basis pairs per layer index t
        self._pair_cycle: List[Tuple[str, str]] = [("C", "U"), ("U", "V"), ("V", "C")]
        # Per-basis offsets (chosen distinct, co-prime friendly w.r.t. typical N=80)
        self._basis_offsets: Dict[str, int] = {"C": 0, "U": 11, "V": 23}
        # Frequency sets for rotation scaling (normalized by max per axis)
        self._freq_sets: Dict[str, List[int]] = {
            "Z": [1, 3, 5, 7],
            "X": [2, 11, 13, 17],
            "Y": [1, 6, 10, 15],
        }
        self._freq_max: Dict[str, float] = {k: float(max(v)) for k, v in self._freq_sets.items()}

    # ---------------------- helpers ----------------------
    @staticmethod
    def _coprime_step(N: int, seed: int = 31) -> int:
        if N <= 1:
            return 1
        r = max(1, seed | 1)  # ensure odd
        while gcd(r, N) != 1:
            r += 2
        return r

    def _index_for(self, basis: str, t: int, q: int, N: int) -> int:
        # i^B_{t,q} = (q + t*R + offset_B) mod N, with gcd(R,N)=1
        if N <= 0:
            return 0
        R = self._coprime_step(N)
        off = self._basis_offsets[basis]
        return (q + t * R + off) % N

    def _s_basis(self, x: np.ndarray, basis: str, t: int, q: int) -> float:
        N = x.shape[0]
        idx = self._index_for(basis=basis, t=t, q=q, N=N)
        return float(x[idx])

    def _freq_hat(self, gate_axis: str, t: int, q: int) -> float:
        fs = self._freq_sets[gate_axis]
        f = fs[(q + 3 * t) % len(fs)]
        return float(f) / self._freq_max[gate_axis]

    def _single_angles_A(self, x: np.ndarray, t: int, q: int) -> Tuple[float, float, float]:
        # A-block: Z<-C, X<-U, Y<-V
        fz = self._freq_hat("Z", t, q) ** self.beta
        fx = self._freq_hat("X", t, q) ** self.beta
        fy = self._freq_hat("Y", t, q) ** self.beta
        thZ = self.single_scale * fz * self._s_basis(x, "C", t, q)
        thX = self.single_scale * fx * self._s_basis(x, "U", t, q)
        thY = self.single_scale * fy * self._s_basis(x, "V", t, q)
        return thZ, thX, thY

    def _single_angles_B(self, x: np.ndarray, t: int, q: int) -> Tuple[float, float, float]:
        # B-block (palindromic swap): Z<-U, X<-V, Y<-C
        fz = self._freq_hat("Z", t, q) ** self.beta
        fx = self._freq_hat("X", t, q) ** self.beta
        fy = self._freq_hat("Y", t, q) ** self.beta
        thZ = self.single_scale * fz * self._s_basis(x, "U", t, q)
        thX = self.single_scale * fx * self._s_basis(x, "V", t, q)
        thY = self.single_scale * fy * self._s_basis(x, "C", t, q)
        return thZ, thX, thY

    def _zz_theta(self, x: np.ndarray, t: int, q: int, r: int, pair: Tuple[str, str]) -> float:
        b1, b2 = pair
        s1 = self._s_basis(x, b1, t, q)
        s2 = self._s_basis(x, b2, t, r)
        # small deterministic per-pair scaling
        eps = self.epsilon_pairs
        if (b1, b2) == ("C", "U"):
            scale = 1.0 + eps
        elif (b1, b2) == ("U", "V"):
            scale = 1.0 - eps
        else:  # ("V","C")
            scale = 1.0 + 0.5 * eps
        return self.zz_scale * scale * (s1 + s2)

    def _matching(self, t: int) -> List[Tuple[int, int]]:
        # Deterministic perfect matching using cyclic shift to ensure coverage diversity
        pairs: List[Tuple[int, int]] = []
        Q = self.n_qubits
        if Q < 2:
            return pairs
        # shift in [1, Q-1]
        shift = ((t % (Q - 1)) + 1)
        used = [False] * Q
        for i in range(Q):
            if used[i]:
                continue
            j = (i + shift) % Q
            if i == j or used[j]:
                continue
            pairs.append((i, j))
            used[i] = True
            used[j] = True
        return pairs

    def _mismatch_pairs(self, pairs: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        # Deterministic controlled mismatch for echo: permute first k pairs by shifting first endpoint
        if self.gamma_pairs <= 0.0 or self.n_qubits <= 1:
            return list(pairs)
        Q = self.n_qubits
        L = 1  # gcd(1,Q)=1 always
        k = int(round(self.gamma_pairs * len(pairs)))
        out: List[Tuple[int, int]] = []
        seen = set()
        for idx, (a, b) in enumerate(pairs):
            if idx < k:
                a2 = (a + L) % Q
                cand = (min(a2, b), max(a2, b))
            else:
                cand = (min(a, b), max(a, b))
            # avoid duplicates/self-pairs; if conflict, fallback to original
            if cand[0] != cand[1] and cand not in seen:
                out.append(cand)
                seen.add(cand)
            else:
                fallback = (min(a, b), max(a, b))
                if fallback[0] != fallback[1] and fallback not in seen:
                    out.append(fallback)
                    seen.add(fallback)
        return out

    def _apply_singles(self, angles: List[Tuple[float, float, float]]) -> None:
        # Apply RZ, RX, RY per qubit with provided angles
        for q, (thZ, thX, thY) in enumerate(angles):
            qml.RZ(phi=thZ, wires=q)
            qml.RX(phi=thX, wires=q)
            qml.RY(phi=thY, wires=q)

    def _epe_layer(self, t: int, x: np.ndarray) -> None:
        # Choose basis pair for this layer from triple-cycle
        pair = self._pair_cycle[t % len(self._pair_cycle)]
        # Build base matching and pre/post (with optional mismatch on pre)
        M = self._matching(t)
        M_pre = self._mismatch_pairs(M)
        # Pre entangler: exp(+i (alpha/2) * theta ZZ) -> IsingZZ(theta = -alpha * theta)
        for (q, r) in M_pre:
            theta = self._zz_theta(x=x, t=t, q=q, r=r, pair=pair)
            qml.IsingZZ(phi=-self.alpha * theta, wires=[q, r])
        # B-block singles (palindromic swap)
        angles_B = [self._single_angles_B(x, t, q) for q in range(self.n_qubits)]
        self._apply_singles(angles_B)
        # Post entangler: exp(-i (1/2) * theta ZZ) -> IsingZZ(theta = +theta)
        for (q, r) in M:
            theta = self._zz_theta(x=x, t=t, q=q, r=r, pair=pair)
            qml.IsingZZ(phi=theta, wires=[q, r])
        # A-block singles
        angles_A = [self._single_angles_A(x, t, q) for q in range(self.n_qubits)]
        self._apply_singles(angles_A)

    # ---------------------- main API ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x).ravel()
        if self.n_qubits <= 0:
            return
        for t in range(self.n_layers):
            self._epe_layer(t=t, x=x)

        # No measurements here (feature map only).
