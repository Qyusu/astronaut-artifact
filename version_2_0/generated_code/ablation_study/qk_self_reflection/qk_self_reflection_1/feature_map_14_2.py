import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Optional, Set, Deque, Dict
from collections import deque, defaultdict
import pennylane as qml


class TripletAxisTriMix2CH(BaseFeatureMap):
    """Triplet-Axis Budget TriMix-2CH (RotAux, Repeat-Guard, Dual-Prime Pass-Split).

    Deterministic, device-agnostic quantum feature map with:
    - Orthonormal prefilter + diagonal envelope (linear, invertible)
    - Linear single-qubit embedding (angles = const * y_f)
    - TriMix block per layer: A -> H -> B -> H -> C -> H
    - C-block triplet axis schedule: even ZZ; odd alternating XX, YY
    - Dual-prime offset engine with repeat-guard; rotating auxiliary channel

    Args:
        n_qubits (int): number of qubits
        gamma0 (float, optional): base C-block phase budget scale. Default: pi/8
        lam (float, optional): depth attenuation factor per layer. Default: 0.93
        phi_max (float, optional): cap for any single two-qubit rotation. Default: 0.55
        k_max_offsets (Optional[int], optional): max ring offsets per layer; if None, set to max(2, min(4, n_qubits//2)).
        use_dct (bool, optional): use orthonormal DCT-II as prefilter (fallback if Hadamard size not power of two). Default: True
    """

    def __init__(
        self,
        n_qubits: int,
        gamma0: float = math.pi / 8.0,
        lam: float = 0.93,
        phi_max: float = 0.55,
        k_max_offsets: Optional[int] = None,
        use_dct: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.gamma0: float = float(gamma0)
        self.lam: float = float(lam)
        self.phi_max: float = float(phi_max)
        self.k_max_offsets: int = (
            max(2, min(4, n_qubits // 2)) if k_max_offsets is None else int(k_max_offsets)
        )
        self.use_dct: bool = bool(use_dct)

        # fixed constants (non-trainable)
        self._eps_embed: float = 0.10     # multiplicative dither for main embeddings
        self._eps_aux: float = 0.07       # multiplicative dither for auxiliary channel
        self._eta_env: float = 0.10       # diagonal envelope strength in prefilter
        self._delta_c: float = 0.10       # C-layer weight chirp amplitude
        self._chi0: float = 0.19          # small RX wrapper
        self._theta0_B: float = math.pi / 9.0  # B-mixer base scale
        self._R_guard: int = 3            # repeat-guard horizon in layers

    # -------------------- utilities --------------------
    @staticmethod
    def _is_power_of_two(n: int) -> bool:
        return n > 0 and (n & (n - 1) == 0)

    @staticmethod
    def _frac(x: float) -> float:
        return x - math.floor(x)

    @staticmethod
    def _coprime_step(n: int, preferred: List[int]) -> int:
        for p in preferred:
            if math.gcd(p, n) == 1:
                return p
        for p in range(1, n):
            if math.gcd(p, n) == 1:
                return p
        return 1

    @staticmethod
    def _env_diag(N: int, eta: float) -> np.ndarray:
        k = np.arange(N)
        g = np.cos(2.0 * np.pi * k / max(1, N))
        return 1.0 + eta * g

    @staticmethod
    def _hadamard_orth(x: np.ndarray) -> np.ndarray:
        # Walsh-Hadamard transform for power-of-two length (orthonormal)
        N = x.shape[0]
        if not TripletAxisTriMix2CH._is_power_of_two(N):
            raise ValueError("Hadamard prefilter requires power-of-two length.")
        y = x.astype(float).copy()
        h = 1
        while h < N:
            for i in range(0, N, h * 2):
                for j in range(i, i + h):
                    u = y[j]
                    v = y[j + h]
                    y[j] = u + v
                    y[j + h] = u - v
            h *= 2
        y /= math.sqrt(N)
        return y

    @staticmethod
    def _dct2_orth(x: np.ndarray) -> np.ndarray:
        # Orthonormal DCT-II for arbitrary length
        N = x.shape[0]
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        M = np.cos(np.pi * (n + 0.5) * k / N)
        scale = np.sqrt(2.0 / N) * np.ones((N, 1))
        scale[0, 0] = np.sqrt(1.0 / N)
        return (scale * (M @ x.reshape(-1, 1))).ravel()

    @staticmethod
    def _nearest_prime_1mod4(n: int) -> int:
        def is_prime(m: int) -> bool:
            if m < 2:
                return False
            if m % 2 == 0:
                return m == 2
            r = int(math.sqrt(m))
            for t in range(3, r + 1, 2):
                if m % t == 0:
                    return False
            return True
        p = max(5, n)
        while True:
            if (p % 4 == 1) and is_prime(p):
                return p
            p += 1

    @staticmethod
    def _quadratic_residues(p: int) -> Set[int]:
        # set of quadratic residues mod prime p
        return { (a * a) % p for a in range(1, p) }

    @staticmethod
    def _edge_pairs(W: int, s: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for j in range(W):
            a = j
            b = (j + s) % W
            if a < b:
                pairs.append((a, b))
        return pairs

    def _apply_h_layer(self, W: int) -> None:
        for w in range(W):
            qml.Hadamard(wires=w)

    def _apply_small_rx_wrapper(self, W: int) -> None:
        for w in range(W):
            qml.RX(phi=self._chi0, wires=w)

    def _dual_prime_candidates(self, W: int, P: str, recent: Set[int]) -> List[int]:
        # Base arithmetic candidates
        base = list(range(1, (W // 2) + 1))
        # Dual-prime residue candidates
        p0 = self._nearest_prime_1mod4(W + (3 if P == "X" else 7))
        QR = self._quadratic_residues(p0)
        cand_set: Set[int] = set()
        # use first few residues and non-residues deterministically
        lim = min(3 * max(1, self.k_max_offsets), p0 - 1)
        count = 0
        for a in range(1, p0):
            if count >= lim:
                break
            is_qr = a in QR
            if (P == "X" and is_qr) or (P == "Y" and not is_qr):
                s = a % W
                if s == 0:
                    continue
                s = s if s <= W // 2 else W - s
                if s > 0:
                    cand_set.add(s)
                    count += 1
        cand = base + sorted(cand_set)
        # remove recent
        cand = [s for s in cand if s not in recent and s > 0]
        if not cand:
            cand = base
        return cand

    def _select_offsets(self, W: int, P: str, recent_mem: Deque[Set[int]]) -> List[int]:
        recent: Set[int] = set().union(*list(recent_mem)) if len(recent_mem) > 0 else set()
        cand = self._dual_prime_candidates(W=W, P=P, recent=recent)
        chosen: List[int] = []
        # greedy max-min circular spacing in offset space 1..W//2
        if 1 in cand:
            chosen.append(1)
        while len(chosen) < self.k_max_offsets and len(chosen) < len(cand):
            best, best_score = None, -1
            for s in cand:
                if s in chosen:
                    continue
                if not chosen:
                    score = W  # any
                else:
                    score = min(abs(s - t) for t in chosen)
                if score > best_score:
                    best, best_score = s, score
            if best is None:
                break
            chosen.append(best)
        return chosen if chosen else cand[: max(1, self.k_max_offsets)]

    def _prefilter(self, x_slice: np.ndarray) -> np.ndarray:
        W = x_slice.shape[0]
        env = self._env_diag(N=W, eta=self._eta_env)
        xw = env * x_slice
        if self.use_dct:
            return self._dct2_orth(xw)
        # Use Hadamard only if power of two; otherwise fallback to DCT
        if self._is_power_of_two(W):
            return self._hadamard_orth(xw)
        return self._dct2_orth(xw)

    def _upload_indices(self, F: int, Q: int, base: int, stride: int) -> np.ndarray:
        idx = (base + stride * np.arange(Q, dtype=int)) % F
        return idx

    def _embedding_single_qubit(
        self,
        P: str,
        ell: int,
        y: np.ndarray,
        fidx: np.ndarray,
        aux_sel_j: Optional[int],
        L_tap: int,
    ) -> None:
        # base scales (deterministic, data-independent)
        alpha_X = math.pi / 2.25
        alpha_Y = math.pi / 2.25
        beta_X = math.pi / 3.4
        beta_Y = math.pi / 3.0

        Q = y.shape[0]
        for j in range(Q):
            f = int(fidx[j])
            yf = float(y[j])
            # deterministic dithers
            sZ = math.sin((f + 1) * math.pi / 7.0)
            sR = math.cos((f + 1) * math.pi / 11.0)

            if P == "X":
                qml.RZ(phi=beta_X * yf * (1.0 + self._eps_embed * sZ), wires=j)
                qml.RX(phi=alpha_X * yf * (1.0 + self._eps_embed * sR), wires=j)
                if aux_sel_j is not None and ell <= L_tap and j == aux_sel_j:
                    # early auxiliary RY with linear taper
                    alpha_aux = (math.pi / (4.0 * math.sqrt(6.0))) * (
                        1.0 - float(ell - 1) / float(max(1, L_tap))
                    )
                    s_aux = math.sin((f + 3) * math.pi / 13.0)
                    qml.RY(phi=alpha_aux * yf * (1.0 + self._eps_aux * s_aux), wires=j)
            else:
                qml.RZ(phi=beta_Y * yf * (1.0 + self._eps_embed * sZ), wires=j)
                qml.RY(phi=alpha_Y * yf * (1.0 + self._eps_embed * sR), wires=j)
                if aux_sel_j is not None and ell <= L_tap and j == aux_sel_j:
                    # early auxiliary RX with linear taper
                    alpha_aux = (math.pi / (4.0 * math.sqrt(5.0))) * (
                        1.0 - float(ell - 1) / float(max(1, L_tap))
                    )
                    s_aux = math.cos((f + 5) * math.pi / 17.0)
                    qml.RX(phi=alpha_aux * yf * (1.0 + self._eps_aux * s_aux), wires=j)

    def _B_mixer(self, W: int, ell: int) -> None:
        theta = self._theta0_B * (self.lam ** max(0, ell - 1)) * math.sqrt(1.0 / max(1, W))
        # even-odd pairs
        for a in range(0, W - 1, 2):
            b = a + 1
            qml.IsingXX(phi=theta, wires=[a, b])
        # odd-even pairs
        for a in range(1, W - 1, 2):
            b = a + 1
            qml.IsingXX(phi=theta, wires=[a, b])

    def _A_mixer(self, W: int, offsets: List[int]) -> None:
        phi_a = 0.12
        for s in offsets:
            for (a, b) in self._edge_pairs(W=W, s=s):
                qml.IsingZZ(phi=phi_a, wires=[a, b])

    def _c_axis(self, ell: int) -> str:
        # even layers -> ZZ; odd layers alternate XX, YY, XX, YY, ...
        if ell % 2 == 0:
            return "ZZ"
        return "XX" if ((ell - 1) // 2) % 2 == 0 else "YY"

    def _C_block(self, W: int, ell: int, offsets: List[int]) -> None:
        k = max(1, len(offsets))
        phi_budget = 2.0 * self.gamma0 * (self.lam ** max(0, ell - 1)) * math.sqrt(k / max(1, W))

        def w_s(s: int) -> float:
            b_cls = 1.0 if s == 1 else 1.0 / math.sqrt(2.0)
            h = 2.0 * self._frac(s * math.sqrt(2.0) + ell * math.sqrt(3.0)) - 1.0
            return b_cls * (1.0 + self._delta_c * h)

        weights = np.array([w_s(s) for s in offsets], dtype=float)
        weights = np.clip(weights, 1e-6, None)
        weights /= float(np.sum(weights))

        axis = self._c_axis(ell)
        for s, w in zip(offsets, weights):
            phi = min(w * phi_budget, self.phi_max)
            for (a, b) in self._edge_pairs(W=W, s=s):
                if axis == "ZZ":
                    qml.IsingZZ(phi=phi, wires=[a, b])
                elif axis == "XX":
                    qml.IsingXX(phi=phi, wires=[a, b])
                else:
                    qml.IsingYY(phi=phi, wires=[a, b])

    # -------------------- main feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        F = int(x.shape[0])
        Q = int(self.n_qubits)
        assert F > 0 and Q > 0

        # two passes with distinct coprime base steps for coverage
        passes = ["X", "Y"]
        nu_X = self._coprime_step(F, preferred=[3, 5, 7, 9, 11])
        nu_Y = self._coprime_step(F, preferred=[5, 7, 9, 11, 13])
        steps = {"X": nu_X, "Y": nu_Y}
        o0 = {"X": 0, "Y": max(1, F // 4)}

        # stride per layer mapping (coprime to F)
        stride = self._coprime_step(F, preferred=[F // max(1, Q) + 1, 2 * Q + 1, Q + 1, 3 * Q + 1])

        for P in passes:
            L_P = int(math.ceil(F / max(1, Q)))  # per-pass layers; total 2*L_P*Q >= 2F (coverage)
            # auxiliary rotating wire during early layers
            L_tap = max(1, int(math.ceil(0.25 * L_P)))
            nu_aux = self._coprime_step(Q, preferred=[3, 2, 5, 7, 9])
            j0_aux = max(0, Q // 3)

            # offset repeat-guard & YY coverage book-keeping
            recent_offsets: Deque[Set[int]] = deque(maxlen=self._R_guard)

            for ell in range(1, L_P + 1):
                # sliding-pack base index
                base = int((o0[P] + (ell - 1) * steps[P]) % F)
                fidx = self._upload_indices(F=F, Q=Q, base=base, stride=stride)
                x_slice = x[fidx]
                y = self._prefilter(x_slice=x_slice)

                # rotating auxiliary selection
                aux_sel_j = int((j0_aux + (ell - 1) * nu_aux) % Q) if ell <= L_tap else None

                # single-qubit linear embedding
                self._embedding_single_qubit(
                    P=P, ell=ell, y=y, fidx=fidx, aux_sel_j=aux_sel_j, L_tap=L_tap
                )

                # TriMix A -> H -> B -> H -> C -> H
                # offsets with repeat-guard
                offsets = self._select_offsets(W=Q, P=P, recent_mem=recent_offsets)
                recent_offsets.append(set(offsets))

                # A-mixer (small ZZ across selected offsets)
                self._apply_small_rx_wrapper(W=Q)
                self._A_mixer(W=Q, offsets=offsets)

                # H layer
                self._apply_h_layer(W=Q)

                # B-mixer (XX brickwork)
                self._apply_small_rx_wrapper(W=Q)
                self._B_mixer(W=Q, ell=ell)

                # H layer
                self._apply_h_layer(W=Q)

                # C-block (triplet axis with per-layer phase budget)
                self._apply_small_rx_wrapper(W=Q)
                self._C_block(W=Q, ell=ell, offsets=offsets)

                # H layer
                self._apply_h_layer(W=Q)
