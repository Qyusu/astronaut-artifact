import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import List, Tuple, Optional


class RRPalEchoXYZQ95FeatureMap(BaseFeatureMap):
    """RR-PalEcho-XYZ-Q95 feature map (deterministic, bank-compressed, palindromic echoes).

    This implementation is number-of-qubits agnostic and builds a layered feature map with:
    - initial H^\otimes n
    - per-layer fixed mixers (optional)
    - single-qubit RZ encodings from deterministic 3-row bank composites (bank A)
    - palindromic 5-segment pair echoes via basis-conjugated ZZ exponentials (bank B)
    - optional XYZ-cycling triads via conjugated ZZZ exponentials (bank C)

    All angles are linear in x and non-trainable. Banks are deterministically generated
    and compressed with truncated SVD (energy >= comp_energy). Layer-wise permutations
    are realized by coprime-stride indexings for decorrelation.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of layers L. Defaults to 4.
        pair_segments (int, optional): palindromic micro-segment count (recommended 5). Defaults to 5.
        include_triads (bool, optional): enable ZZZ triads. Defaults to True.
        triad_density (float, optional): fraction of disjoint triples per layer in [0,1]. Defaults to 0.5.
        use_mixers (bool, optional): enable fixed RX/RY mixers. Defaults to True.
        mixer_rx (float, optional): RX angle for mixers. Defaults to 0.25*np.pi.
        mixer_ry (float, optional): RY angle for mixers. Defaults to 0.125*np.pi.
        periodic_H (bool, optional): apply H^\otimes n periodically (even/odd layers). Defaults to True.
        seed (int, optional): deterministic seed for banks/schedules. Defaults to 13.
        bank_rows (Optional[int], optional): base number of rows per full bank before compression. Defaults to None (auto).
        comp_energy (float, optional): retained energy threshold for SVD compression. Defaults to 0.99.
        s_phi (Optional[float], optional): singles scale. If None, set to 0.35/sqrt(D). Defaults to None.
        s_gamma (Optional[float], optional): pairs scale. If None, set to 0.55/sqrt(D). Defaults to None.
        s_3 (Optional[float], optional): triads scale. If None, set to 0.25/sqrt(D). Defaults to None.
        angle_clip (Optional[float], optional): symmetric clip for all data-derived angles (pre-seg). Defaults to 0.3.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 4,
        pair_segments: int = 5,
        include_triads: bool = True,
        triad_density: float = 0.5,
        use_mixers: bool = True,
        mixer_rx: float = 0.25 * np.pi,
        mixer_ry: float = 0.125 * np.pi,
        periodic_H: bool = True,
        seed: int = 13,
        bank_rows: Optional[int] = None,
        comp_energy: float = 0.99,
        s_phi: Optional[float] = None,
        s_gamma: Optional[float] = None,
        s_3: Optional[float] = None,
        angle_clip: Optional[float] = 0.3,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(n_layers)
        self.pair_segments: int = int(max(1, pair_segments))
        self.include_triads: bool = bool(include_triads)
        self.triad_density: float = float(np.clip(triad_density, 0.0, 1.0))
        self.use_mixers: bool = bool(use_mixers)
        self.mixer_rx: float = float(mixer_rx)
        self.mixer_ry: float = float(mixer_ry)
        self.periodic_H: bool = bool(periodic_H)
        self.seed: int = int(seed)
        self.bank_rows: Optional[int] = bank_rows
        self.comp_energy: float = float(np.clip(comp_energy, 0.5, 1.0))
        self.s_phi_user: Optional[float] = s_phi
        self.s_gamma_user: Optional[float] = s_gamma
        self.s_3_user: Optional[float] = s_3
        self.angle_clip: Optional[float] = float(angle_clip) if angle_clip is not None else None

        # internal, lazy-initialized with input dimension D
        self.D: Optional[int] = None
        self._rng = np.random.default_rng(self.seed)

        # Banks and composites (set on first call when D known)
        self._A_comp: Optional[np.ndarray] = None  # shape (rA, D)
        self._B_comp: Optional[np.ndarray] = None  # shape (rB, D)
        self._C_comp: Optional[np.ndarray] = None  # shape (rC, D)

        # 3-row composite vectors per (layer, qubit)
        self._A_lq: Optional[np.ndarray] = None  # (L, n, D)
        self._B_lq: Optional[np.ndarray] = None  # (L, n, D)
        self._C_lq: Optional[np.ndarray] = None  # (L, n, D)

        # schedules
        self._matchings: List[List[Tuple[int, int]]] = self._build_layer_matchings()
        self._triads: List[List[Tuple[int, int, int]]] = self._build_layer_triads()

        # weights for 3-row composites (fixed, deterministic)
        self._wA = np.array([1.0, 0.85, 0.7], dtype=float)
        self._wB = np.array([1.0, 0.8, 0.6], dtype=float)
        self._wC = np.array([1.0, 0.75, 0.5], dtype=float)

        # scale placeholders (set when D known)
        self._s_phi: Optional[float] = None
        self._s_gamma: Optional[float] = None
        self._s_3: Optional[float] = None

    # -------------------- internal helpers --------------------
    def _clip(self, val: float) -> float:
        if self.angle_clip is None:
            return val
        return float(np.clip(val, -self.angle_clip, self.angle_clip))

    def _coprime_stride(self, n: int, base: int) -> int:
        # find stride in {base, base+1, ...} that is coprime to n
        s = max(1, base)
        while gcd(s, n) != 1:
            s += 1
        return s

    def _perm_by_stride(self, n: int, stride: int) -> List[int]:
        return [(k * stride) % n for k in range(n)]

    def _build_layer_matchings(self) -> List[List[Tuple[int, int]]]:
        # perfect matchings per layer via coprime stride permutation
        pairs_per_layer: List[List[Tuple[int, int]]] = []
        n = self.n_qubits
        for l in range(self.n_layers):
            s = self._coprime_stride(n, 2 * l + 1)
            P = self._perm_by_stride(n, s)
            layer_pairs: List[Tuple[int, int]] = []
            for m in range(n // 2):
                i = P[2 * m]
                j = P[2 * m + 1]
                if i != j:
                    layer_pairs.append((i, j))
            pairs_per_layer.append(layer_pairs)
        return pairs_per_layer

    def _build_layer_triads(self) -> List[List[Tuple[int, int, int]]]:
        triads_per_layer: List[List[Tuple[int, int, int]]] = []
        n = self.n_qubits
        max_triples = n // 3
        K_base = int(np.floor(self.triad_density * max_triples)) if self.include_triads else 0
        for l in range(self.n_layers):
            if K_base <= 0:
                triads_per_layer.append([])
                continue
            s = self._coprime_stride(n, 2 * l + 3)
            P = self._perm_by_stride(n, s)
            triples: List[Tuple[int, int, int]] = []
            for k in range(K_base):
                i, j, kq = P[3 * k], P[3 * k + 1], P[3 * k + 2]
                if len({i, j, kq}) == 3:
                    triples.append((i, j, kq))
            triads_per_layer.append(triples)
        return triads_per_layer

    def _trunc_svd_rows(self, M: np.ndarray, energy: float) -> np.ndarray:
        # compress rows with truncated SVD -> use top-k right singular vectors as rows
        U, S, Vh = np.linalg.svd(M, full_matrices=False)
        s2 = S ** 2
        cs = np.cumsum(s2) / (s2.sum() + 1e-12)
        k = int(np.searchsorted(cs, energy) + 1)
        k = max(1, min(k, Vh.shape[0]))
        # use scaled principal directions for stability
        Bc = (S[:k, None] * Vh[:k, :])
        # normalize rows to unit L2 for predictable scales
        row_norms = np.linalg.norm(Bc, axis=1, keepdims=True) + 1e-12
        Bc = Bc / row_norms
        return Bc

    def _build_banks(self, D: int) -> None:
        r_auto = self.bank_rows if self.bank_rows is not None else max(3 * self.n_qubits + 16, D)
        # Rademacher rows -> deterministic
        A_full = self._rng.integers(low=0, high=2, size=(r_auto, D), endpoint=False).astype(float)
        A_full[A_full == 0.0] = -1.0
        B_full = self._rng.integers(low=0, high=2, size=(r_auto, D), endpoint=False).astype(float)
        B_full[B_full == 0.0] = -1.0
        C_full = self._rng.integers(low=0, high=2, size=(r_auto, D), endpoint=False).astype(float)
        C_full[C_full == 0.0] = -1.0
        # compress
        self._A_comp = self._trunc_svd_rows(A_full, self.comp_energy)
        self._B_comp = self._trunc_svd_rows(B_full, self.comp_energy)
        self._C_comp = self._trunc_svd_rows(C_full, self.comp_energy)

    def _composite_vectors(self, Bank: np.ndarray, w: np.ndarray) -> np.ndarray:
        # produce (L, n, D) composites as normalized weighted sums of 3 rows
        L, n, D = self.n_layers, self.n_qubits, Bank.shape[1]
        r = Bank.shape[0]
        comps = np.zeros((L, n, D), dtype=float)
        # offsets for evenly spaced indices
        off1 = 0
        off2 = r // 3
        off3 = (2 * r) // 3
        for l in range(L):
            stride = self._coprime_stride(r, 2 * l + 1)
            for q in range(n):
                i1 = (q * stride + l + off1) % r
                i2 = (q * stride + l + off2) % r
                i3 = (q * stride + l + off3) % r
                v = w[0] * Bank[i1] + w[1] * Bank[i2] + w[2] * Bank[i3]
                norm = np.linalg.norm(v) + 1e-12
                comps[l, q] = v / norm
        return comps

    def _ensure_setup(self, D: int) -> None:
        if self.D == D and self._A_lq is not None:
            return
        self.D = D
        self._build_banks(D)
        assert self._A_comp is not None and self._B_comp is not None and self._C_comp is not None
        # composites per (layer, qubit)
        self._A_lq = self._composite_vectors(self._A_comp, self._wA)
        self._B_lq = self._composite_vectors(self._B_comp, self._wB)
        self._C_lq = self._composite_vectors(self._C_comp, self._wC)
        # scales
        self._s_phi = self.s_phi_user if self.s_phi_user is not None else 0.35 / np.sqrt(float(D))
        self._s_gamma = self.s_gamma_user if self.s_gamma_user is not None else 0.55 / np.sqrt(float(D))
        self._s_3 = self.s_3_user if self.s_3_user is not None else 0.25 / np.sqrt(float(D))

    # -------------------- gate templates --------------------
    def _apply_basis_change(self, basis: str, wires: List[int], inverse: bool = False) -> None:
        # basis in {"X","Y","Z"}; apply U such that U Z U^\dagger = basis
        # X: U=H; Y: U=S^\dagger H; Z: U=I
        for w in wires:
            if basis == "X":
                qml.H(wires=w)
            elif basis == "Y":
                qml.H(wires=w)
                qml.adjoint(qml.S)(wires=w)
            elif basis == "Z":
                pass
        if inverse:
            # inverse of [H] is H; inverse of [H, S^\dagger] is [S, H]
            # We achieve this by re-applying in the correct order externally where needed
            pass

    def _apply_pair_echo(self, i: int, j: int, gamma: float) -> None:
        # palindromic 5-segment: XX -> YY -> ZZ -> YY -> XX by conjugating ZZ
        # IsingZZ in PennyLane implements exp(-i phi/2 Z.Z), so use phi = 2 * (gamma/5)
        seg_phi = 2.0 * (gamma / float(self.pair_segments))
        basis_seq = ["X", "Y", "Z", "Y", "X"]
        for b in basis_seq:
            # pre-basis
            if b == "X":
                qml.H(wires=i)
                qml.H(wires=j)
            elif b == "Y":
                qml.H(wires=i)
                qml.adjoint(qml.S)(wires=i)
                qml.H(wires=j)
                qml.adjoint(qml.S)(wires=j)
            # ZZ in the rotated basis
            qml.IsingZZ(phi=seg_phi, wires=[i, j])
            # uncompute basis
            if b == "X":
                qml.H(wires=i)
                qml.H(wires=j)
            elif b == "Y":
                qml.S(wires=i)
                qml.H(wires=i)
                qml.S(wires=j)
                qml.H(wires=j)

    def _apply_triad(self, i: int, j: int, k: int, eta: float, basis: str) -> None:
        # apply U e^{-i eta ZZZ} U^\dagger using conjugations with U in {I, H^\otimes3, (S^\dagger H)^\otimes3}
        # qml.PauliRot(theta, wires, pauli_word) implements exp(-i theta/2 P)
        phi = 2.0 * eta
        if basis == "Z":
            qml.PauliRot(theta=phi, wires=[i, j, k], pauli_word="ZZZ")
        elif basis == "X":
            qml.H(wires=i)
            qml.H(wires=j)
            qml.H(wires=k)
            qml.PauliRot(theta=phi, wires=[i, j, k], pauli_word="ZZZ")
            qml.H(wires=i)
            qml.H(wires=j)
            qml.H(wires=k)
        elif basis == "Y":
            qml.H(wires=i)
            qml.adjoint(qml.S)(wires=i)
            qml.H(wires=j)
            qml.adjoint(qml.S)(wires=j)
            qml.H(wires=k)
            qml.adjoint(qml.S)(wires=k)
            qml.PauliRot(theta=phi, wires=[i, j, k], pauli_word="ZZZ")
            qml.S(wires=i)
            qml.H(wires=i)
            qml.S(wires=j)
            qml.H(wires=j)
            qml.S(wires=k)
            qml.H(wires=k)

    # -------------------- public API --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # lazy setup with actual feature dimension
        D = int(x.shape[0])
        self._ensure_setup(D)
        assert self._A_lq is not None and self._B_lq is not None and self._C_lq is not None
        assert self._s_phi is not None and self._s_gamma is not None and self._s_3 is not None

        # initial H^\otimes n
        for q in range(self.n_qubits):
            qml.H(wires=q)

        for l in range(self.n_layers):
            # periodic global H layers to reduce coherence across layers
            if self.periodic_H and (l % 2 == 0):
                for q in range(self.n_qubits):
                    qml.H(wires=q)

            # pre-mixers
            if self.use_mixers:
                for q in range(self.n_qubits):
                    qml.RX(phi=self.mixer_rx, wires=q)
                    qml.RY(phi=self.mixer_ry, wires=q)

            # Singles: U_Z^{(l)}(x)
            for q in range(self.n_qubits):
                a_lq = self._A_lq[l, q]
                phi = self._s_phi * float(np.dot(a_lq, x))
                phi = self._clip(phi)
                qml.RZ(phi=phi, wires=q)

            # Palindromic pair echoes E^{(2-pal)}_l(x)
            pairs = self._matchings[l]
            for (i, j) in pairs:
                bi = self._B_lq[l, i]
                bj = self._B_lq[l, j]
                sign = -1 if ((i + j + l) % 2) else 1
                gamma = self._s_gamma * (float(np.dot(bi, x)) + sign * float(np.dot(bj, x))) / np.sqrt(2.0)
                gamma = self._clip(gamma)
                self._apply_pair_echo(i, j, gamma)

            # Triads E^{(3)}_l(x) with XYZ cycling (optional)
            if self.include_triads and len(self._triads[l]) > 0:
                triples = self._triads[l]
                for idx, (i, j, k) in enumerate(triples):
                    ci = self._C_lq[l, i]
                    cj = self._C_lq[l, j]
                    ck = self._C_lq[l, k]
                    eta = self._s_3 * (float(np.dot(ci, x)) + float(np.dot(cj, x)) + float(np.dot(ck, x))) / np.sqrt(3.0)
                    eta = self._clip(eta)
                    # cycle bases deterministically among {Z, X, Y}
                    basis_cycle = ["Z", "X", "Y"]
                    bsel = basis_cycle[(l + idx) % 3]
                    self._apply_triad(i, j, k, eta, bsel)

            # post-mixers
            if self.use_mixers:
                for q in range(self.n_qubits):
                    qml.RY(phi=self.mixer_ry, wires=q)
                    qml.RX(phi=self.mixer_rx, wires=q)

            if self.periodic_H and (l % 2 == 1):
                for q in range(self.n_qubits):
                    qml.H(wires=q)
