import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple


class LoPEACEv3FeatureMap(BaseFeatureMap):
    """LoPE-ACE v3: Local Parity Echo + Asymmetric CZ Echo with L2-normalized low-coherence projections.

    Deterministic, size-agnostic feature map implementing:
      - L2-orthonormal DCT-II row projections with global scaling s = 1/sqrt(d)
      - Multi-channel linear encodings (RY and RZ) with HS twirl
      - Deterministic parity phase gadgets on wire blocks (fan-in/uncompute)
      - Asymmetric CZ echo (two CZ layers with RX in between)

    Args:
        n_qubits (int): number of qubits
        L (int, optional): number of layers. Defaults to 4.
        alpha_y (float, optional): amplitude-encoding scale for RY. Defaults to 0.5*pi.
        beta_scale (float, optional): global multiplier for RZ channel scales. Defaults to 1.0.
        beta_block (float, optional): phase-gadget (parity) rotation scale. Defaults to 0.40*pi.
        gamma (float, optional): echo RX scale. Defaults to 0.18*pi.
        rho (float, optional): layerwise ramp factor m_l = 1 + rho*(L-l)/L. Defaults to 0.125.
        f_block (float, optional): fraction of candidate parity blocks to activate per layer in [0,1]. Defaults to 0.5.
        ent_mode (str, optional): 'perm' or 'palette' for second CZ offset rule. Defaults to 'perm'.
        channels (str, optional): 'reduced' uses s in {1,4}, tau in {D,G}; 'full' also includes s=2. Defaults to 'reduced'.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 4,
        alpha_y: float = 0.5 * np.pi,
        beta_scale: float = 1.0,
        beta_block: float = 0.40 * np.pi,
        gamma: float = 0.18 * np.pi,
        rho: float = 0.125,
        f_block: float = 0.5,
        ent_mode: str = "perm",
        channels: str = "reduced",
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.L: int = int(max(1, L))
        self.alpha_y: float = float(alpha_y)
        self.beta_block: float = float(beta_block)
        self.gamma: float = float(gamma)
        self.rho: float = float(max(0.0, rho))
        self.f_block: float = float(min(1.0, max(0.0, f_block)))
        self.ent_mode: str = ent_mode

        # Channel set and base betas (per s,tau), scaled by beta_scale
        if channels not in {"reduced", "full"}:
            channels = "reduced"
        if channels == "reduced":
            self.s_set: List[int] = [1, 4]
            self.tau_set: List[str] = ["D", "G"]
        else:
            self.s_set = [1, 2, 4]
            self.tau_set = ["D", "G"]
        base_beta: Dict[Tuple[int, str], float] = {
            (1, "D"): 0.33 * np.pi,
            (1, "G"): 0.30 * np.pi,
            (2, "D"): 0.30 * np.pi,
            (2, "G"): 0.28 * np.pi,
            (4, "D"): 0.33 * np.pi,
            (4, "G"): 0.30 * np.pi,
        }
        self.beta: Dict[Tuple[int, str], float] = {
            k: float(beta_scale) * v for k, v in base_beta.items()
        }

        # Offsets for channel row selection (deterministic)
        self.o_y: int = 7
        self.o_e: int = 23
        self.o_rz: Dict[Tuple[int, str], int] = {
            (1, "D"): 11,
            (1, "G"): 31,
            (2, "D"): 19,
            (2, "G"): 37,
            (4, "D"): 43,
            (4, "G"): 59,
        }

        # Entangler palette fallback
        self.O_ent: List[int] = [1, 3, 5, 8]

        # Internal caches
        self._basis_cache: Dict[int, np.ndarray] = {}
        self._scale_cache: Dict[int, float] = {}

    # ---------------------- math utilities ----------------------
    @staticmethod
    def _coprime_a(mod: int) -> int:
        # choose small odd a that is coprime to mod
        for a in [3, 5, 7, 9, 11, 13, 17, 19, 23, 29]:
            if np.gcd(a, mod) == 1:
                return a
        return 1 if mod % 2 == 0 else 2  # fallback (should rarely hit)

    def _perm_apply(self, i: int, a: int, b: int, mod: int) -> int:
        return (a * i + b) % mod

    def _perm_power(self, idx: int, l: int, d: int, a: int, b: int) -> int:
        out = idx % d
        for _ in range(l):
            out = self._perm_apply(out, a, b, d)
        return out

    def _ent_offset(self, l: int, n: int, d: int) -> int:
        if self.ent_mode == "palette":
            off = int(self.O_ent[l % len(self.O_ent)] % max(1, n))
            return 1 if (off == 0 and n > 1) else off
        # perm-derived offset (affine over d, reduced mod n)
        a = self._coprime_a(d)
        b = 5
        off_raw = self._perm_apply(l % d, a, b, d)
        off = int(off_raw % max(1, n))
        if off == 0 and n > 1:
            off = 1
        return off

    def _get_dct2_basis(self, d: int) -> Tuple[np.ndarray, float]:
        if d in self._basis_cache:
            return self._basis_cache[d], self._scale_cache[d]
        n = np.arange(d, dtype=float)
        k = np.arange(d, dtype=float)[:, None]
        # DCT-II orthonormal basis rows
        B = np.cos(np.pi / d * (n + 0.5) * k)
        B[0, :] *= np.sqrt(1.0 / d)
        for kk in range(1, d):
            B[kk, :] *= np.sqrt(2.0 / d)
        self._basis_cache[d] = B
        self._scale_cache[d] = 1.0 / float(np.sqrt(d))
        return B, self._scale_cache[d]

    # projection helpers
    def _row_index(self, q: int, l: int, d: int, offset: int = 0) -> int:
        a = self._coprime_a(d)
        b = 5
        idx = (q + offset) % d
        return self._perm_power(idx, l, d, a, b)

    def _proj_row(self, x: np.ndarray, row: int, B: np.ndarray, s_scale: float) -> float:
        return float(s_scale * float(np.dot(B[row, :], x)))

    def _smooth_val(self, x: np.ndarray, idx: int, stride: int, d: int) -> float:
        # 3-tap symmetric smoothing around idx with stride
        return float(
            0.25 * float(x[(idx - stride) % d])
            + 0.5 * float(x[idx % d])
            + 0.25 * float(x[(idx + stride) % d])
        )

    # HS-twirl: mode 0: I, mode 1: H, mode 2: H S^dagger
    def _twirl_pre(self, mode: int, wire: int) -> None:
        if mode == 1:
            qml.Hadamard(wires=int(wire))
        elif mode == 2:
            qml.Hadamard(wires=int(wire))
            qml.adjoint(qml.S)(wires=int(wire))

    def _twirl_post(self, mode: int, wire: int) -> None:
        if mode == 1:
            qml.Hadamard(wires=int(wire))
        elif mode == 2:
            qml.S(wires=int(wire))
            qml.Hadamard(wires=int(wire))

    # ---------------------- parity gadgets ----------------------
    @staticmethod
    def _cnot_fanin_then_uncompute(block: List[int], angle: float) -> None:
        if len(block) == 0:
            return
        if len(block) == 1:
            qml.RZ(phi=float(angle), wires=int(block[0]))
            return
        root = int(block[-1])
        # fan-in
        for q in block[:-1]:
            qml.CNOT(wires=[int(q), root])
        # phase at root
        qml.RZ(phi=float(angle), wires=root)
        # uncompute
        for q in reversed(block[:-1]):
            qml.CNOT(wires=[int(q), root])

    def _candidate_blocks(self, n: int) -> List[List[int]]:
        # Sliding windows with k in {3,4,5}, stride 2 on a ring
        ks = [3, 4, 5]
        stride = 2
        blocks: List[List[int]] = []
        for start in range(0, n, stride):
            k = ks[(start // stride) % len(ks)]
            blk = [int((start + t) % n) for t in range(min(k, n))]
            if len(blk) >= 2:
                blocks.append(blk)
        return blocks

    @staticmethod
    def _greedy_color(blocks: List[List[int]]) -> List[List[int]]:
        # Return list of color classes, each is list of indices into blocks
        color_classes: List[List[int]] = []
        # deterministic order by (min_wire, len)
        order = sorted(range(len(blocks)), key=lambda i: (min(blocks[i]), len(blocks[i])))
        colors: List[int] = [-1] * len(blocks)
        for i in order:
            used = set()
            for j, c in enumerate(colors):
                if c == -1:
                    continue
                if set(blocks[i]).intersection(blocks[j]):
                    used.add(c)
            # assign smallest non-used color
            c_assigned = 0
            while c_assigned in used:
                c_assigned += 1
            colors[i] = c_assigned
            if c_assigned >= len(color_classes):
                color_classes.append([])
            color_classes[c_assigned].append(i)
        return color_classes

    # ---------------------- feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        d = int(x.shape[0])
        n = int(self.n_qubits)
        B, s_scale = self._get_dct2_basis(d)

        # Precompute candidate parity blocks and select active subset per layer deterministically
        base_blocks = self._candidate_blocks(n=n)
        n_active = int(np.floor(self.f_block * len(base_blocks)))

        for l in range(self.L):
            # layer ramp (higher at early layers)
            m_l = 1.0 + self.rho * float(self.L - l) / float(self.L)

            # ---- RY amplitude embedding (per-qubit) ----
            for q in range(n):
                ridx = self._row_index(q=q % d, l=l, d=d, offset=self.o_y)
                proj = self._proj_row(x=x, row=ridx, B=B, s_scale=s_scale)
                theta = float(self.alpha_y * m_l * proj)
                qml.RY(phi=theta, wires=int(q))

            # ---- Multi-channel RZ with HS twirl ----
            for s in self.s_set:
                for tau in self.tau_set:
                    beta = self.beta[(s, tau)]
                    offset = self.o_rz[(s, tau)]
                    for q in range(n):
                        ridx = self._row_index(q=q % d, l=l, d=d, offset=offset)
                        if tau == "D":
                            val = float(x[ridx])
                        else:  # tau == 'G'
                            val = self._smooth_val(x=x, idx=ridx, stride=int(s), d=d)
                        phi = float(beta * m_l * val)
                        mode = (q + l + 2 * int(s)) % 3
                        self._twirl_pre(mode=mode, wire=int(q))
                        qml.RZ(phi=phi, wires=int(q))
                        self._twirl_post(mode=mode, wire=int(q))

            # ---- Parity phase gadgets (deterministic subset, colored scheduling) ----
            if n >= 2 and n_active > 0:
                # deterministic order per layer
                a = self._coprime_a(len(base_blocks) if len(base_blocks) > 0 else 1)
                order = sorted(
                    range(len(base_blocks)),
                    key=lambda i: (self._perm_apply(i, a, 3 + l, max(1, len(base_blocks))))
                )
                sel_idx = order[:n_active]
                blocks = [base_blocks[i] for i in sel_idx]
                color_classes = self._greedy_color(blocks)
                for class_ids in color_classes:
                    for bi in class_ids:
                        blk = blocks[bi]
                        # projection row index tied to block start
                        ridx = self._row_index(q=min(blk) % d, l=l, d=d, offset=19)
                        proj = self._proj_row(x=x, row=ridx, B=B, s_scale=s_scale)
                        angle = float(self.beta_block * m_l * proj)
                        self._cnot_fanin_then_uncompute(block=blk, angle=angle)

            # ---- Entangler E1: nearest-neighbor CZ ring ----
            if n >= 2:
                for q in range(n):
                    qml.CZ(wires=[int(q), int((q + 1) % n)])

            # ---- Asymmetric RX echo ----
            for q in range(n):
                ridx_e = self._row_index(q=q % d, l=l, d=d, offset=self.o_e)
                proj_e = self._proj_row(x=x, row=ridx_e, B=B, s_scale=s_scale)
                theta_e = float(self.gamma * m_l * proj_e)
                if (q % 2) == 1:
                    theta_e = -theta_e
                qml.RX(phi=theta_e, wires=int(q))

            # ---- Entangler E2: chord CZ from deterministic offset ----
            if n >= 2:
                off = self._ent_offset(l=l, n=n, d=d)
                seen: set = set()
                for q in range(n):
                    t = int((q + off) % n)
                    if t == q:
                        continue
                    a_pair, b_pair = (q, t) if q < t else (t, q)
                    if (a_pair, b_pair) in seen:
                        continue
                    seen.add((a_pair, b_pair))
                    qml.CZ(wires=[int(a_pair), int(b_pair)])
