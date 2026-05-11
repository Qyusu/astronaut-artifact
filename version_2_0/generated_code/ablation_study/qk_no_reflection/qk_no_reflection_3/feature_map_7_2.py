import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple


class SBPH128EchoCZ3LRAMFeatureMap(BaseFeatureMap):
    """SB‑PH128 Echo CZ‑TriCycle with Layer‑Rotated Axis Masks and Row‑Pair Decorrelation (SB‑PH128‑Echo‑CZ3‑LRAM).

    Deterministic, qubit‑agnostic feature map with:
      - Sign‑balanced sparse projections from Paley‑modulated H_128 rows.
      - Layer‑rotated RX/RY axis masks from an m‑sequence (period 127).
      - Echo halves with row‑pair decorrelation r_B = r_A XOR 64.
      - Tri‑cycle commuting CZ entangler with logical reindexing.

    All angles are linear in x with fixed scales (gamma=pi, eta=pi/2). No trainable parameters.

    Args:
        n_qubits (int): number of qubits (Q)
        layers (int | None, optional): number of layers L; if None, set to ceil(80/(2*Q)). Defaults to None.
        heads (int, optional): number of sequential heads H (shared entangler). Defaults to 3.
        fan_in (int, optional): per-slot sparsity m (even), number of selected features. Defaults to 6.
    """

    def __init__(self, n_qubits: int, layers: int | None = None, heads: int = 3, fan_in: int = 6) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.input_dim: int = 80
        self.heads: int = int(heads)
        self.fan_in: int = int(fan_in if fan_in is not None else 6)
        if self.fan_in % 2 != 0:
            self.fan_in += 1  # enforce even m for exact sign balance
        self.layers: int = int(layers) if layers is not None else int(math.ceil(self.input_dim / (2 * max(1, self.n_qubits))))

        # fixed scales (half-angles applied per half)
        self.gamma: float = math.pi       # Z total scale
        self.eta: float = math.pi / 2.0   # X/Y total scale

        # Precompute Paley-modulated H_128, prune to 80 columns
        self._F: np.ndarray = self._build_paley_modulated_F128()[:, : self.input_dim]

        # Coprime strides with 80 for Latin scheduling
        self._coprimes80: List[int] = [k for k in range(1, 80) if math.gcd(k, 80) == 1]

        # Maximal-length LFSR m-sequence (period 127) for axis masks
        self._mseq: np.ndarray = self._lfsr_mseq(period=127, taps=(7, 1), seed=0b1010111)

        # Deterministic full-period permutation over 128 rows (LCG: a=5, c=1, m=128)
        self._row_perm: List[int] = self._row_perm128()

    # ---------- helpers ----------
    def _build_paley_modulated_F128(self) -> np.ndarray:
        """Construct Paley-modulated Sylvester-Hadamard H_128 and return F in {±1}^{128x128}."""
        H = np.array([[1]], dtype=int)
        H2 = np.array([[1, 1], [1, -1]], dtype=int)
        while H.shape[0] < 128:
            H = np.kron(H, H2)
        # Paley modulation via quadratic residues mod 127
        q = 127
        residues = {pow(a, 2, q) for a in range(1, (q + 1) // 2)}
        paley = np.ones(128, dtype=int)
        for j in range(1, 127):
            paley[j] = 1 if (j % q) in residues else -1
        paley[127] = 1
        F = H.copy()
        for j in range(128):
            F[:, j] *= paley[j]
        return F.astype(int)

    def _lfsr_mseq(self, period: int, taps: Tuple[int, int], seed: int) -> np.ndarray:
        """Generate a 7-bit LFSR m-sequence of given period using primitive poly x^7 + x + 1.
        taps=(7,1) denotes feedback from bit 7 and bit 1 (1-indexed)."""
        n = 7
        reg = seed & ((1 << n) - 1)
        if reg == 0:
            reg = 0b1
        seq = []
        for _ in range(period):
            bit = reg & 1
            seq.append(bit)
            new_bit = ((reg >> (n - 1)) ^ (reg >> (taps[1] - 1))) & 1
            reg = (reg >> 1) | (new_bit << (n - 1))
        return np.array(seq, dtype=int)

    def _row_perm128(self) -> List[int]:
        """Deterministic permutation of 0..127 using full-period LCG (a=5, c=1, m=128)."""
        a, c, m = 5, 1, 128
        x = 0
        perm = []
        for _ in range(m):
            perm.append(x)
            x = (a * x + c) % m
        return perm

    def _permute_wires(self, Q: int, layer: int) -> List[int]:
        """Logical reindexing pi_l: reverse on odd layers and rotate by 3*l."""
        p = list(range(Q))
        if Q <= 1:
            return p
        if (layer % 2) == 1:
            p.reverse()
        shift = (3 * layer) % Q
        if shift:
            p = p[shift:] + p[:shift]
        return p

    def _matching_edges(self, wires_perm: List[int], pattern: int) -> List[Tuple[int, int]]:
        """Build disjoint CZ pairs for pattern: 0=ring, 1=distance-2, 2=half-split (expander-like)."""
        Q = len(wires_perm)
        edges: List[Tuple[int, int]] = []
        if Q < 2:
            return edges
        p = wires_perm
        if pattern == 0:
            for k in range(0, Q - 1, 2):
                edges.append((p[k], p[k + 1]))
        elif pattern == 1:
            for i in range(0, Q - 2, 4):
                edges.append((p[i], p[i + 2]))
            for i in range(1, Q - 2, 4):
                edges.append((p[i], p[i + 2]))
        else:
            half = Q // 2
            for k in range(0, half):
                j = k + half
                if j < Q:
                    edges.append((p[k], p[j]))
        return edges

    def _latin_sparse_weight(self, row_vec: np.ndarray, m: int, stride: int, offset: int, half_bit: int) -> np.ndarray:
        """Create sign-balanced sparse weight w in {−1,0,+1}^{D}.
        Use Latin ordering i_t = (offset + t*stride) mod D, and pick even (A) / odd (B) positions to ensure disjoint halves."""
        D = self.input_dim
        idx_seq = [ (offset + t * stride) % D for t in range(D) ]
        pos = [i for i in idx_seq if row_vec[i] > 0]
        neg = [i for i in idx_seq if row_vec[i] < 0]
        need = m // 2
        # even indices for A, odd for B
        pos_pick = [pos[j] for j in range(half_bit, min(len(pos), 2 * need), 2)][:need]
        neg_pick = [neg[j] for j in range(half_bit, min(len(neg), 2 * need), 2)][:need]
        # fallback (unlikely) if not enough due to ordering
        if len(pos_pick) < need:
            for i in pos:
                if i not in pos_pick:
                    pos_pick.append(i)
                if len(pos_pick) == need:
                    break
        if len(neg_pick) < need:
            for i in neg:
                if i not in neg_pick:
                    neg_pick.append(i)
                if len(neg_pick) == need:
                    break
        w = np.zeros(D, dtype=float)
        for i in pos_pick:
            w[i] = 1.0
        for i in neg_pick:
            w[i] = -1.0
        return w

    # ---------- feature map ----------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the SB‑PH128‑Echo‑CZ3‑LRAM feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        H = self.heads
        L = self.layers
        m = self.fan_in
        D = self.input_dim

        # prepare input vector
        x = np.asarray(x).reshape(-1)
        if x.shape[0] != D:
            if x.shape[0] > D:
                x = x[:D]
            else:
                pad = np.zeros(D, dtype=x.dtype)
                pad[: x.shape[0]] = x
                x = pad

        # half scales (apply directly)
        z_half_scale = 0.5 * self.gamma     # = pi/2
        xy_half_scale = 0.5 * self.eta      # = pi/4
        period = int(self._mseq.shape[0])

        for l in range(L):
            # Half A: RZ then RX/RY (axis mask rotated by +l)
            for h in range(H):
                for q in range(Q):
                    # axis selection via layer-rotated m-seq
                    bit = int(self._mseq[(q + h + l) % period])
                    use_rx = (bit == 0)
                    axis_bit = 0 if use_rx else 1

                    # global slot index for reuse ledger across heads/layers/axes
                    slot_index = (((l * H) + h) * Q + q) * 2 + axis_bit

                    # assign base row for Half A; Half B derived by XOR 64
                    rA = self._row_perm[slot_index % 128]

                    # Latin scheduling parameters (shared A/B; disjoint via half_bit)
                    stride = self._coprimes80[slot_index % len(self._coprimes80)]
                    offset = (17 * slot_index + 19) % D

                    # weights for Half A (same row used for Z and XY encoders in this half)
                    wA = self._latin_sparse_weight(self._F[rA, :], m=m, stride=stride, offset=offset, half_bit=0)

                    theta_A = z_half_scale * float(np.dot(wA, x)) / float(m)
                    phi_A = xy_half_scale * float(np.dot(wA, x)) / float(m)

                    qml.RZ(phi=theta_A, wires=int(q))
                    if use_rx:
                        qml.RX(phi=phi_A, wires=int(q))
                    else:
                        qml.RY(phi=phi_A, wires=int(q))

            # Shared entangler (tri-cycle CZ) with logical reindexing
            perm = self._permute_wires(Q=Q, layer=l)
            pattern = l % 3
            for (i, j) in self._matching_edges(wires_perm=perm, pattern=pattern):
                qml.CZ(wires=[int(i), int(j)])

            # Half B: RX/RY then RZ using row-pair decorrelation rB = rA ^ 64
            for h in range(H):
                for q in range(Q):
                    bit = int(self._mseq[(q + h + l) % period])
                    use_rx = (bit == 0)
                    axis_bit = 0 if use_rx else 1

                    slot_index = (((l * H) + h) * Q + q) * 2 + axis_bit
                    rA = self._row_perm[slot_index % 128]
                    rB = rA ^ 64  # row-pair decorrelation between halves

                    stride = self._coprimes80[slot_index % len(self._coprimes80)]
                    # small offset dither for Half B to further decorrelate support
                    offset = (17 * slot_index + 19 + 7) % D

                    wB = self._latin_sparse_weight(self._F[rB, :], m=m, stride=stride, offset=offset, half_bit=1)

                    phi_B = xy_half_scale * float(np.dot(wB, x)) / float(m)
                    theta_B = z_half_scale * float(np.dot(wB, x)) / float(m)

                    if use_rx:
                        qml.RX(phi=phi_B, wires=int(q))
                    else:
                        qml.RY(phi=phi_B, wires=int(q))
                    qml.RZ(phi=theta_B, wires=int(q))
