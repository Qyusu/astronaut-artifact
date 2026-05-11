import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Dict, Tuple


class GAxisCEFeatureMap(BaseFeatureMap):
    """G-AXIS-CE: Graph Multi-Scale Hetero-Twirl with Asymmetric Echo and Deterministic Sparse NSI.

    Deterministic, size-agnostic feature map implementing:
      - Sparse NSI injection with bounded delta using fixed supports and signs
      - Multi-channel linear encodings with heterogenous twirl (I/H/HS)
      - Two-stage entanglers (local ring + chord by affine permutation)
      - Asymmetric echo between entanglers

    Args:
        n_qubits (int): number of qubits
        L (int, optional): number of feature-map layers. Defaults to 3.
        alpha_y (float, optional): RY encoding scale. Defaults to 0.45*pi.
        beta_scale (float, optional): global multiplier for RZ channel scales. Defaults to 1.0.
        gamma (float, optional): echo rotation scale. Defaults to 0.18*pi.
        delta (float, optional): NSI scale before capping. Defaults to 0.03*pi.
        w (int, optional): NSI Hamming weight per injected row. Defaults to 4.
        k_inject (int, optional): number of NSI rows per layer. Defaults to 3.
        channels (str, optional): 'reduced' uses s in {1,4}, tau in {D,G}. Defaults to 'reduced'.
        ent_mode (str, optional): 'perm' uses ent_offset_l = perm(l) mod n; 'palette' uses O_ent cycle. Defaults to 'perm'.

    Notes:
        - Designed for d=80 PCA-normalized inputs in [0,1], but works for any d=len(x).
        - No measurements are performed in the feature_map.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 3,
        alpha_y: float = 0.45 * np.pi,
        beta_scale: float = 1.0,
        gamma: float = 0.18 * np.pi,
        delta: float = 0.03 * np.pi,
        w: int = 4,
        k_inject: int = 3,
        channels: str = "reduced",
        ent_mode: str = "perm",
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L: int = int(max(1, L))
        self.alpha_y: float = float(alpha_y)
        self.gamma: float = float(gamma)
        self.delta: float = float(delta)
        self.delta_cap: float = 0.12 * np.pi
        self.w: int = int(max(1, w))
        self.k_inject: int = int(max(1, k_inject))
        self.ent_mode: str = ent_mode

        # Affine permutation params (reproducible)
        self.aff_a: int = 17
        self.aff_b: int = 3

        # Entangler palette (alternative deterministic offsets)
        self.O_ent: List[int] = [1, 3, 5, 8]

        # Channel sets
        if channels not in {"reduced", "full"}:
            channels = "reduced"
        if channels == "reduced":
            self.s_set: List[int] = [1, 4]
            self.tau_set: List[str] = ["D", "G"]
        else:
            # Full set available for experiments; here we keep D/G implemented
            self.s_set = [1, 2, 4]
            self.tau_set = ["D", "G"]

        # Offsets for channels (published, deterministic)
        self.o_y: int = 11
        self.o_e: int = 29
        # (s, tau) -> offset
        self.o_dict: Dict[Tuple[int, str], int] = {
            (1, "D"): 5,
            (1, "G"): 23,
            (4, "D"): 37,
            (4, "G"): 61,
        }

        # Base betas per channel, scaled by beta_scale (chosen for good conditioning/expressivity)
        base_beta: Dict[Tuple[int, str], float] = {
            (1, "D"): 0.45 * np.pi,
            (1, "G"): 0.40 * np.pi,
            (4, "D"): 0.42 * np.pi,
            (4, "G"): 0.38 * np.pi,
        }
        self.beta: Dict[Tuple[int, str], float] = {
            k: float(beta_scale) * v for k, v in base_beta.items()
        }

        # Precompute r_k = ||u||_1 for sparse NSI rows
        self.r_k: float = float(np.sqrt(self.w))

    # ---------------------- utilities ----------------------
    @staticmethod
    def _perm_apply(i: int, a: int, b: int, mod: int) -> int:
        return (a * i + b) % mod

    def _perm_power_index(self, idx: int, l: int, d: int) -> int:
        # apply affine permutation l times
        out = idx % d
        for _ in range(l):
            out = self._perm_apply(out, self.aff_a, self.aff_b, d)
        return out

    def _select_index(self, q: int, offset: int, l: int, d: int) -> int:
        base = (q + offset) % d
        return self._perm_power_index(base, l, d)

    @staticmethod
    def _sign_from_seed(token: int) -> int:
        # Deterministic pseudo-random-like sign using LCG parity
        val = (1103515245 * (token + 2025) + 12345) & 0x7FFFFFFF
        return 1 if (val & 1) == 0 else -1

    def _nsi_supports(self, d: int, l: int) -> List[List[int]]:
        # Deterministic, near-disjoint supports of size w per injected row
        step = max(1, d // (self.k_inject * self.w))
        base = (7 * l + 3) % d
        supports: List[List[int]] = []
        for k in range(self.k_inject):
            S = [int((base + k * step * self.w + j * step) % d) for j in range(self.w)]
            supports.append(S)
        return supports

    def _twirl_pre(self, idx: int, q: int) -> None:
        mode = idx % 3
        if mode == 1:
            qml.Hadamard(wires=int(q))
        elif mode == 2:
            qml.Hadamard(wires=int(q))
            qml.S(wires=int(q))

    def _twirl_post(self, idx: int, q: int) -> None:
        mode = idx % 3
        if mode == 1:
            qml.Hadamard(wires=int(q))
        elif mode == 2:
            qml.adjoint(qml.S)(wires=int(q))
            qml.Hadamard(wires=int(q))

    def _ent_offset(self, l: int, d: int, n: int) -> int:
        if self.ent_mode == "palette":
            return int(self.O_ent[l % len(self.O_ent)] % n)
        # ent_offset_l = perm(l) mod n, with perm over modulus d
        off_raw = self._perm_apply(l % d, self.aff_a, self.aff_b, d)
        off = int(off_raw % n)
        if off == 0:
            off = int(self.O_ent[l % len(self.O_ent)] % n)
            if off == 0 and n > 1:
                off = 1
        return off

    # ---------------------- feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0,1].
        """
        d = int(x.shape[0])
        n = int(self.n_qubits)

        for l in range(self.L):
            m_l = 1.0 + 0.25 * float(l + 1)

            # ---- Sparse NSI injection (k_inject rotations per layer) ----
            # Enforce delta cap per layer: delta_eff <= delta_cap / (m_l * r_k)
            delta_layer = min(self.delta, self.delta_cap / (m_l * self.r_k))
            supports = self._nsi_supports(d=d, l=l)
            for k, S in enumerate(supports):
                # u_k . x with u_k[i] = sgn_i / sqrt(w) on S, 0 elsewhere
                acc = 0.0
                for i in S:
                    sgn = self._sign_from_seed(int(i + l * 131 + k * 977))
                    acc += float(sgn) * float(x[int(i)])
                dot_ukx = acc / float(np.sqrt(self.w))
                phi_nsi = float(delta_layer * m_l * dot_ukx)
                # map to a deterministic wire
                qk = int((self._perm_power_index((k * 7 + 3) % d, l, d) + 2 * k + l) % n)
                t_idx = (qk + l) % 3
                self._twirl_pre(t_idx, qk)
                qml.RZ(phi=phi_nsi, wires=int(qk))
                self._twirl_post(t_idx, qk)

            # ---- Primary amplitude embedding via RY ----
            for q in range(n):
                idx_y = self._select_index(q=q, offset=self.o_y, l=l, d=d)
                theta_y = float(self.alpha_y * m_l * float(x[int(idx_y)]))
                qml.RY(phi=theta_y, wires=int(q))

            # ---- Multi-channel RZ with hetero-twirl ----
            for s in self.s_set:
                for tau in self.tau_set:
                    beta = self.beta[(s, tau)]
                    offset = self.o_dict[(s, tau)]
                    for q in range(n):
                        idx = self._select_index(q=q, offset=offset, l=l, d=d)
                        if tau == "D":
                            val = float(x[int(idx)])
                        else:  # tau == "G"
                            stride = int(s)
                            val = (
                                0.25 * float(x[int((idx - stride) % d)])
                                + 0.5 * float(x[int(idx)])
                                + 0.25 * float(x[int((idx + stride) % d)])
                            )
                        phi = float(beta * m_l * val)
                        t_idx = (q + l + 2 * int(s)) % 3
                        self._twirl_pre(t_idx, q)
                        qml.RZ(phi=phi, wires=int(q))
                        self._twirl_post(t_idx, q)

            # ---- Entangler E1: nearest-neighbor ring of CZ ----
            if n >= 2:
                for q in range(n):
                    qml.CZ(wires=[int(q), int((q + 1) % n)])

            # ---- Asymmetric Echo (single-qubit RX) ----
            for q in range(n):
                idx_e = self._select_index(q=q, offset=self.o_e, l=l, d=d)
                theta_e = float(self.gamma * m_l * float(x[int(idx_e)]))
                if (q % 2) == 1:
                    theta_e = -theta_e
                qml.RX(phi=theta_e, wires=int(q))

            # ---- Entangler E2: chord pattern from ent_offset_l ----
            if n >= 2:
                offset_e2 = self._ent_offset(l=l, d=d, n=n)
                pairs = set()
                for q in range(n):
                    t = int((q + offset_e2) % n)
                    if t == q:
                        continue
                    a, b = (q, t) if q < t else (t, q)
                    pairs.add((int(a), int(b)))
                for a, b in pairs:
                    qml.CZ(wires=[int(a), int(b)])
