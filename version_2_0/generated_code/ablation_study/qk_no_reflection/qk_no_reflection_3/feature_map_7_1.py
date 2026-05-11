import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple


class SBPH128EchoCZTriCycleHOMFeatureMap(BaseFeatureMap):
    """SB‑PH128 Echo CZ‑TriCycle with Head‑Orthogonal m‑Seq Masks (SB‑PH128‑Echo‑CZ3‑HOM).

    Qubit-agnostic feature map using Paley-modulated Hadamard sign-balanced sparse encodings,
    echo-complement halves, head-orthogonal m-sequence axis masks, and a tri-cycle CZ entangler.

    Args:
        n_qubits (int): number of qubits (Q)
        layers (int | None, optional): number of layers L; if None, set to ceil(80/(2*Q)). Defaults to None.
        heads (int, optional): number of coherent heads H (implemented as sequential head blocks sharing the entangler). Defaults to 3.
        fan_in (int, optional): per-slot sparsity m (even), number of selected features. Defaults to 6.
    """

    def __init__(self, n_qubits: int, layers: int | None = None, heads: int = 3, fan_in: int = 6) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.input_dim: int = 80  # PCA-compressed input dimension
        self.heads: int = int(heads)
        self.fan_in: int = int(fan_in if fan_in is not None else 6)
        if self.fan_in % 2 != 0:
            # enforce even fan-in for exact sign balance
            self.fan_in += 1
        # layer count per coverage rule L = ceil(80/(2Q)) if not provided
        self.layers: int = int(layers) if layers is not None else int(math.ceil(self.input_dim / (2 * max(1, self.n_qubits))))

        # fixed angle scales (no trainable params)
        self.gamma: float = math.pi       # Z-angle total scale
        self.eta: float = math.pi / 2.0   # X/Y-angle total scale

        # Precompute Paley-modulated H_128 and prune to 80 columns
        self._F: np.ndarray = self._build_paley_modulated_F128()[:, : self.input_dim]

        # coprimes with 80 for Latin scheduling strides
        self._coprimes80: List[int] = [k for k in range(1, 80) if math.gcd(k, 80) == 1]

        # maximal-length m-sequence (period 127) using LFSR taps for x^7 + x + 1 (primitive)
        self._mseq: np.ndarray = self._lfsr_mseq(period=127, taps=(7, 1), seed=0b1010111)

    def _build_paley_modulated_F128(self) -> np.ndarray:
        """Construct Paley-modulated Sylvester-Hadamard H_128 and return matrix F in {±1}^{128x128}.
        Then caller will prune to first 80 columns.
        """
        # Sylvester-Hadamard of size 128
        H = np.array([[1]], dtype=int)
        H2 = np.array([[1, 1], [1, -1]], dtype=int)
        while H.shape[0] < 128:
            H = np.kron(H, H2)
        # Paley modulation vector of length 128 using Legendre symbol modulo 127
        q = 127
        residues = {pow(a, 2, q) for a in range(1, (q + 1) // 2)}
        paley = np.ones(128, dtype=int)
        for j in range(1, 127):
            paley[j] = 1 if (j % q) in residues else -1
        paley[127] = 1  # index 127 corresponds to 0 mod 127
        # modulate columns
        F = H.copy()
        for j in range(128):
            F[:, j] *= paley[j]
        return F.astype(int)

    def _lfsr_mseq(self, period: int, taps: Tuple[int, int], seed: int) -> np.ndarray:
        """Generate maximal-length LFSR m-sequence of given period (127) using 7-bit LFSR.
        taps: (tap1, tap2) with degrees relative to x^n + x^{tap2} + 1 primitive.
        seed must be non-zero and within n bits.
        """
        n = 7
        reg = seed & ((1 << n) - 1)
        if reg == 0:
            reg = 0b1
        seq = []
        for _ in range(period):
            bit = reg & 1
            seq.append(bit)
            # feedback from taps positions (1-indexed degrees): x^n + x^{tap2} + 1
            # Implement taps=(7,1) means feedback = bit(n) XOR bit(1)
            new_bit = ((reg >> (n - 1)) ^ (reg >> (taps[1] - 1))) & 1
            reg = (reg >> 1) | (new_bit << (n - 1))
        return np.array(seq, dtype=int)

    def _permute_wires(self, Q: int, layer: int) -> List[int]:
        """Permutation pi_l for logical reindexing: reverse on odd layers and rotate by 3*l."""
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
        """Build disjoint CZ pairs per pattern: 0=ring, 1=distance-2, 2=expander-like."""
        Q = len(wires_perm)
        edges: List[Tuple[int, int]] = []
        if Q < 2:
            return edges
        p = wires_perm
        if pattern == 0:  # ring adjacent pairs
            for k in range(0, Q - 1, 2):
                edges.append((p[k], p[k + 1]))
        elif pattern == 1:  # distance-2 pairs (two disjoint parity groups)
            # group A: indices 0,4,8,... paired with +2
            for i in range(0, Q - 2, 4):
                edges.append((p[i], p[i + 2]))
            # group B: indices 1,5,9,... paired with +2
            for i in range(1, Q - 2, 4):
                edges.append((p[i], p[i + 2]))
        else:  # pattern == 2, expander-like far pairs via half split
            half = Q // 2
            for k in range(0, half):
                j = k + half
                if j < Q:
                    edges.append((p[k], p[j]))
        return edges

    def _latin_sparse_weight(self, row_vec: np.ndarray, m: int, stride: int, offset: int, half_bit: int) -> np.ndarray:
        """Construct sign-balanced sparse weight vector w in {−1,0,+1}^{80} for a slot half.
        Uses Latin ordering via sequence i_t = (offset + t*stride) mod 80 and disjoint A/B via even/odd picks.
        half_bit: 0 for A, 1 for B.
        """
        D = self.input_dim
        idx_seq = [ (offset + t * stride) % D for t in range(D) ]
        # order-preserving lists per sign
        s_pos = [i for i in idx_seq if row_vec[i] > 0]
        s_neg = [i for i in idx_seq if row_vec[i] < 0]
        need = m // 2
        # pick even positions for A, odd for B to guarantee disjointness
        pos_pick = [s_pos[j] for j in range(half_bit, min(len(s_pos), 2 * need), 2)][:need]
        neg_pick = [s_neg[j] for j in range(half_bit, min(len(s_neg), 2 * need), 2)][:need]
        # defensive fallback if extremely unbalanced (should not occur for m=6, D=80)
        if len(pos_pick) < need:
            for i in s_pos:
                if i not in pos_pick:
                    pos_pick.append(i)
                if len(pos_pick) == need:
                    break
        if len(neg_pick) < need:
            for i in s_neg:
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

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        H = self.heads
        L = self.layers
        m = self.fan_in
        D = self.input_dim

        # ensure x is 1D np.ndarray of expected length
        x = np.asarray(x).reshape(-1)
        if x.shape[0] != D:
            # best-effort: if dimension mismatch, crop or pad with zeros to length D
            if x.shape[0] > D:
                x = x[:D]
            else:
                pad = np.zeros(D, dtype=x.dtype)
                pad[: x.shape[0]] = x
                x = pad

        # constants for angle halves
        z_half_scale = 0.5 * self.gamma   # = pi/2
        xy_half_scale = 0.5 * self.eta    # = pi/4

        period = int(self._mseq.shape[0])

        # iterate layers
        for l in range(L):
            # Half A: per head encoders (RZ then RX/RY)
            for h in range(H):
                for q in range(Q):
                    # axis mask via m-seq, head-shifted
                    bit = int(self._mseq[(q + h) % period])
                    use_rx = (bit == 0)

                    # slot indexing including head, layer, qubit, axis and half
                    axis_bit = 0 if use_rx else 1
                    # half A -> half_bit=0
                    half_bit = 0
                    s_ind = ((((l * H) + h) * Q + q) * 2 + axis_bit) * 2 + half_bit

                    # stride and offset (Latin scheduling)
                    stride = self._coprimes80[s_ind % len(self._coprimes80)]
                    offset = (13 * s_ind) % D

                    # rows for Z and axis encoders (decorrelated by +64 offset)
                    rZ = s_ind % 128
                    rXY = (s_ind + 64) % 128

                    # build sparse, sign-balanced weights
                    wZ = self._latin_sparse_weight(self._F[rZ, :], m=m, stride=stride, offset=offset, half_bit=half_bit)
                    wXY = self._latin_sparse_weight(self._F[rXY, :], m=m, stride=stride, offset=offset, half_bit=half_bit)

                    # angles with l1 normalization by m
                    theta_A = z_half_scale * float(np.dot(wZ, x)) / float(m)
                    phi_A = xy_half_scale * float(np.dot(wXY, x)) / float(m)

                    # apply gates: RZ then RX/RY
                    qml.RZ(phi=theta_A, wires=int(q))
                    if use_rx:
                        qml.RX(phi=phi_A, wires=int(q))
                    else:
                        qml.RY(phi=phi_A, wires=int(q))

            # Entangler (shared across heads): tri-cycle CZ pattern
            perm = self._permute_wires(Q=Q, layer=l)
            pattern = l % 3  # 0=ring,1=d2,2=expander-like
            for (i, j) in self._matching_edges(wires_perm=perm, pattern=pattern):
                qml.CZ(wires=[int(i), int(j)])

            # Half B: per head encoders (RX/RY then RZ)
            for h in range(H):
                for q in range(Q):
                    bit = int(self._mseq[(q + h) % period])
                    use_rx = (bit == 0)

                    axis_bit = 0 if use_rx else 1
                    # half B -> half_bit=1
                    half_bit = 1
                    s_ind = ((((l * H) + h) * Q + q) * 2 + axis_bit) * 2 + half_bit

                    stride = self._coprimes80[s_ind % len(self._coprimes80)]
                    offset = (13 * s_ind) % D

                    rZ = s_ind % 128
                    rXY = (s_ind + 64) % 128

                    wZ = self._latin_sparse_weight(self._F[rZ, :], m=m, stride=stride, offset=offset, half_bit=half_bit)
                    wXY = self._latin_sparse_weight(self._F[rXY, :], m=m, stride=stride, offset=offset, half_bit=half_bit)

                    theta_B = z_half_scale * float(np.dot(wZ, x)) / float(m)
                    phi_B = xy_half_scale * float(np.dot(wXY, x)) / float(m)

                    # apply gates: RX/RY then RZ
                    if use_rx:
                        qml.RX(phi=phi_B, wires=int(q))
                    else:
                        qml.RY(phi=phi_B, wires=int(q))
                    qml.RZ(phi=theta_B, wires=int(q))
