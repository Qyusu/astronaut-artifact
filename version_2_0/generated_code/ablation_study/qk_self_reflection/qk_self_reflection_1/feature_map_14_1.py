import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Optional, Deque, Dict, Set
from collections import deque, defaultdict
import pennylane as qml


class PhaseBudgetTriMix2CH(BaseFeatureMap):
    """PhaseBudget+ TriMix-2CH (Rotating-Aux, YY-Spice, Repeat-Guard)

    Deterministic, device-independent quantum feature map implementing the
    TriMix A->H->B->H->C->H block with per-layer phase budgets and a
    coverage-guaranteed sliding upload schedule.

    Key properties:
    - Strictly linear data embedding (angles proportional to prefiltered inputs)
    - No trainable parameters inside the encoding pipeline
    - Dynamic in number of qubits

    Args:
        n_qubits (int): number of qubits
        gamma0 (float, optional): base two-qubit phase budget scale. Default: pi/8
        lam (float, optional): depth attenuation factor per layer. Default: 0.93
        rho (float, optional): fraction of C-layer budget allocated to YY on odd layers. Default: 0.25
        phi_max (float, optional): cap for any single two-qubit axis rotation. Default: 0.55
        k_max_offsets (Optional[int], optional): max number of ring offsets per layer. If None, set to max(2, min(4, n_qubits//2)).
        use_dct (bool, optional): use orthonormal DCT-II prefilter. Default: True
    """

    def __init__(
        self,
        n_qubits: int,
        gamma0: float = math.pi / 8.0,
        lam: float = 0.93,
        rho: float = 0.25,
        phi_max: float = 0.55,
        k_max_offsets: Optional[int] = None,
        use_dct: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.gamma0: float = float(gamma0)
        self.lam: float = float(lam)
        self.rho: float = float(rho)
        self.phi_max: float = float(phi_max)
        self.k_max_offsets: int = (
            max(2, min(4, n_qubits // 2)) if k_max_offsets is None else int(k_max_offsets)
        )
        self.use_dct: bool = bool(use_dct)

        # fixed constants (non-essential knobs)
        self._eps_embed: float = 0.10  # multiplicative dither for main angles
        self._eps_aux: float = 0.07    # multiplicative dither for auxiliary channel
        self._eta_env: float = 0.10    # envelope strength in prefilter
        self._delta_c: float = 0.10    # C-layer weight dither
        self._chi0: float = 0.19       # small RX wrapper
        self._theta0_B: float = math.pi / 9.0  # B-mixer base scale
        self._R_guard: int = 3         # repeat-guard horizon (layers)

    # --------------- helpers ---------------
    @staticmethod
    def _coprime_step(n: int, preferred: List[int]) -> int:
        for p in preferred:
            if math.gcd(p, n) == 1:
                return p
        # fallback search
        for p in range(1, n):
            if math.gcd(p, n) == 1:
                return p
        return 1

    @staticmethod
    def _dct2_orth(x: np.ndarray) -> np.ndarray:
        # Orthonormal DCT-II (type-II) for arbitrary length N
        N = x.shape[0]
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        M = np.cos(np.pi * (n + 0.5) * k / N)
        scale = np.sqrt(2.0 / N) * np.ones((N, 1))
        scale[0, 0] = np.sqrt(1.0 / N)
        return (scale * (M @ x.reshape(-1, 1))).ravel()

    @staticmethod
    def _env_diag(N: int, eta: float) -> np.ndarray:
        k = np.arange(N)
        g = np.cos(2.0 * np.pi * k / max(1, N))
        return 1.0 + eta * g

    @staticmethod
    def _frac(x: float) -> float:
        return x - math.floor(x)

    @staticmethod
    def _ring_distance(a: int, b: int, W: int) -> int:
        d = abs(a - b)
        return min(d, W - d)

    def _select_offsets(self, W: int, k_max: int, recent: Set[int]) -> List[int]:
        # candidate offsets on ring (undirected): 1..floor(W/2)
        cand = [s for s in range(1, (W // 2) + 1) if s not in recent]
        if not cand:
            cand = list(range(1, (W // 2) + 1))
        chosen: List[int] = []
        if 1 in cand:
            chosen.append(1)
        elif cand:
            chosen.append(cand[0])
        while len(chosen) < k_max and len(chosen) < len(cand):
            best_s = None
            best_score = -1
            for s in cand:
                if s in chosen:
                    continue
                # maximize min distance in offset-space (circular)
                score = min(self._ring_distance(s, t, W) for t in chosen)
                if score > best_score:
                    best_score = score
                    best_s = s
            if best_s is None:
                break
            chosen.append(best_s)
        return chosen

    def _edge_pairs(self, W: int, s: int) -> List[Tuple[int, int]]:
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

    def _apply_small_rx_wrapper(self, W: int, sign: float = 1.0) -> None:
        angle = sign * self._chi0
        for w in range(W):
            qml.RX(phi=angle, wires=w)

    def _apply_A_mixer(self, W: int, offsets: List[int]) -> None:
        # small, constant-strength ZZ mixers across selected offsets
        phi_a = 0.12
        for s in offsets:
            for (a, b) in self._edge_pairs(W=W, s=s):
                qml.IsingZZ(phi=phi_a, wires=[a, b])

    def _apply_B_mixer(self, W: int, layer_idx: int) -> None:
        # brickwork XX mixer with attenuation
        k_eff = 1.0
        theta = self._theta0_B * (self.lam ** max(0, layer_idx - 1)) * math.sqrt(k_eff / max(1, W))
        # even-odd pairs
        for a in range(0, W - 1, 2):
            b = a + 1
            qml.PauliRot(theta=theta, pauli_word="XX", wires=[a, b])
        # odd-even pairs
        for a in range(1, W - 1, 2):
            b = a + 1
            qml.PauliRot(theta=theta, pauli_word="XX", wires=[a, b])

    def _apply_C_block(
        self,
        W: int,
        layer_idx: int,
        offsets: List[int],
        yy_coverage: Dict[int, int],
    ) -> None:
        # per-layer budget
        k = max(1, len(offsets))
        phi_budget = 2.0 * self.gamma0 * (self.lam ** max(0, layer_idx - 1)) * math.sqrt(k / max(1, W))

        # weights
        def w_s(s: int) -> float:
            b_cls = 1.0 if s == 1 else 1.0 / math.sqrt(2.0)
            h = 2.0 * self._frac(s * math.sqrt(2.0) + layer_idx * math.sqrt(3.0)) - 1.0
            return b_cls * (1.0 + self._delta_c * h)

        weights = np.array([w_s(s) for s in offsets], dtype=float)
        weights = np.clip(weights, 1e-6, None)

        if layer_idx % 2 == 0:
            # even layer: ZZ allocations
            w_norm = weights / float(np.sum(weights))
            for s, w in zip(offsets, w_norm):
                phi = min(w * phi_budget, self.phi_max)
                for (a, b) in self._edge_pairs(W=W, s=s):
                    qml.IsingZZ(phi=phi, wires=[a, b])
        else:
            # odd layer: split into XX and YY
            phi_xx_tot = (1.0 - self.rho) * phi_budget
            phi_yy_tot = self.rho * phi_budget

            # choose YY offsets with lowest historical coverage
            yy_sorted = sorted(offsets, key=lambda s: (yy_coverage.get(s, 0), s))
            n_yy = max(1, int(math.ceil(self.rho * len(offsets))))
            yy_set = set(yy_sorted[:n_yy])

            # XX allocations
            w_x = np.array([w for s, w in zip(offsets, weights) if s not in yy_set], dtype=float)
            if w_x.size > 0:
                w_x = w_x / float(np.sum(w_x))
            idx_x = 0
            for s in offsets:
                if s in yy_set:
                    continue
                phi = min((w_x[idx_x] if w_x.size > 0 else 1.0) * phi_xx_tot, self.phi_max)
                idx_x += 1
                for (a, b) in self._edge_pairs(W=W, s=s):
                    qml.PauliRot(theta=phi, pauli_word="XX", wires=[a, b])

            # YY allocations
            w_y = np.array([w for s, w in zip(offsets, weights) if s in yy_set], dtype=float)
            if w_y.size > 0:
                w_y = w_y / float(np.sum(w_y))
            idx_y = 0
            for s in offsets:
                if s not in yy_set:
                    continue
                phi = min((w_y[idx_y] if w_y.size > 0 else 1.0) * phi_yy_tot, self.phi_max)
                idx_y += 1
                for (a, b) in self._edge_pairs(W=W, s=s):
                    qml.PauliRot(theta=phi, pauli_word="YY", wires=[a, b])
                yy_coverage[s] = yy_coverage.get(s, 0) + 1

    def _embedding_single_qubit(
        self,
        P: str,
        layer_idx: int,
        y: np.ndarray,
        fidx: np.ndarray,
        aux_sel_j: Optional[int],
    ) -> None:
        # deterministic base scales
        alpha_X = math.pi / 2.2
        alpha_Y = math.pi / 2.2
        beta_X = math.pi / 3.4
        beta_Y = math.pi / 3.0

        for j, f in enumerate(fidx.tolist()):
            yf = float(y[j])
            # simple deterministic sequences for dithers
            sZ = math.sin((f + 1) * math.pi / 7.0)
            sR = math.cos((f + 1) * math.pi / 11.0)

            if P == "X":
                qml.RZ(phi=beta_X * yf * (1.0 + self._eps_embed * sZ), wires=j)
                qml.RX(phi=alpha_X * yf * (1.0 + self._eps_embed * sR), wires=j)
                # auxiliary early taper RY
                if aux_sel_j is not None and j == aux_sel_j:
                    L_tap = max(1, int(math.ceil(0.25 * len(y))))
                    alpha_aux = (math.pi / (4.0 * math.sqrt(6.0))) * (
                        1.0 - float(max(0, layer_idx - 1)) / float(max(1, L_tap))
                    )
                    s_aux = math.sin((f + 1) * math.pi / 13.0)
                    qml.RY(phi=alpha_aux * yf * (1.0 + self._eps_aux * s_aux), wires=j)
            else:
                qml.RZ(phi=beta_Y * yf * (1.0 + self._eps_embed * sZ), wires=j)
                qml.RY(phi=alpha_Y * yf * (1.0 + self._eps_embed * sR), wires=j)
                # auxiliary early taper RX
                if aux_sel_j is not None and j == aux_sel_j:
                    L_tap = max(1, int(math.ceil(0.25 * len(y))))
                    alpha_aux = (math.pi / (4.0 * math.sqrt(5.0))) * (
                        1.0 - float(max(0, layer_idx - 1)) / float(max(1, L_tap))
                    )
                    s_aux = math.cos((f + 1) * math.pi / 17.0)
                    qml.RX(phi=alpha_aux * yf * (1.0 + self._eps_aux * s_aux), wires=j)

    def _prefilter(self, x_slice: np.ndarray) -> np.ndarray:
        W = x_slice.shape[0]
        d = self._env_diag(N=W, eta=self._eta_env)
        xw = d * x_slice
        if self.use_dct:
            return self._dct2_orth(xw)
        return xw.copy()

    def _upload_mapping(self, F: int, Q: int, base: int) -> np.ndarray:
        # map each wire j to feature index: base + j * stride (mod F)
        stride = max(1, F // max(1, Q))
        idx = (base + stride * np.arange(Q, dtype=int)) % F
        return idx

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a PCA-compressed MNIST sample with shape (80,) and values in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # basic checks
        F = int(x.shape[0])
        Q = int(self.n_qubits)
        assert F > 0 and Q > 0

        # two passes
        passes = ["X", "Y"]
        # choose steps coprime to F for coverage
        nu_X = self._coprime_step(F, preferred=[1, 3, 5, 7])
        nu_Y = self._coprime_step(F, preferred=[3, 5, 7, 9])
        steps = {"X": nu_X, "Y": nu_Y}
        # initial offsets per pass (deterministic)
        o0 = {"X": 0, "Y": max(1, Q // 3)}

        # aux channel rotation index parameters (wire selection)
        nu_aux = self._coprime_step(Q, preferred=[3, 2, 5, 7])
        j0_aux = max(0, (Q // 3))

        for P in passes:
            L_P = int(math.ceil(F / max(1, Q)))
            recent_offsets: Deque[Set[int]] = deque(maxlen=self._R_guard)
            yy_coverage: Dict[int, int] = defaultdict(int)

            for ell in range(1, L_P + 1):
                base = int((o0[P] + (ell - 1) * steps[P]) % F)
                fidx = self._upload_mapping(F=F, Q=Q, base=base)
                x_slice = x[fidx]
                # prefilter
                y = self._prefilter(x_slice=x_slice)

                # auxiliary rotating wire (only active during first quarter of layers)
                L_tap = max(1, int(math.ceil(0.25 * L_P)))
                aux_sel_j = None
                if ell <= L_tap:
                    aux_sel_j = int((j0_aux + (ell - 1) * nu_aux) % Q)

                # linear single-qubit embedding for pass P
                self._embedding_single_qubit(P=P, layer_idx=ell, y=y, fidx=fidx, aux_sel_j=aux_sel_j)

                # TriMix block: A -> H -> B -> H -> C -> H
                # Offset engine with repeat-guard
                used_recent = set().union(*list(recent_offsets)) if len(recent_offsets) > 0 else set()
                offsets = self._select_offsets(W=Q, k_max=self.k_max_offsets, recent=used_recent)
                recent_offsets.append(set(offsets))

                # A mixer (small ZZ entanglers)
                self._apply_small_rx_wrapper(W=Q, sign=+1.0)
                self._apply_A_mixer(W=Q, offsets=offsets)

                # H layer
                self._apply_h_layer(W=Q)

                # B mixer (XX brickwork)
                self._apply_small_rx_wrapper(W=Q, sign=+1.0)
                self._apply_B_mixer(W=Q, layer_idx=ell)

                # H layer
                self._apply_h_layer(W=Q)

                # C block with per-layer budget and YY spice
                self._apply_C_block(W=Q, layer_idx=ell, offsets=offsets, yy_coverage=yy_coverage)

                # H layer
                self._apply_h_layer(W=Q)
