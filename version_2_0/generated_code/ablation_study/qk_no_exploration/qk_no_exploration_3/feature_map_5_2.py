import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple
import pennylane as qml


class ICB_AXY6_X3_v3_FeatureMap(BaseFeatureMap):
    """ICB-AXY6-X3_v3: Incidence-Balanced AXY with Six-Pauli Palette.

    - Deterministic Scheme B chunking of 80 PCA features across layers.
    - Six-Pauli two-qubit palette via qml.PauliRot on {XX,YY,ZZ,ZX,XY,YZ}.
    - Optional 3-body Pauli rotations (default sparse ZZZ/XXX/YYY).
    - Global phase-safety rescale to cap worst-case phase at phi_thresh.
    - Per-row tempering for single-qubit encoders.

    Defaults target strong accuracy on n=10 noiseless statevector while remaining safe.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): total layers (repetitions). Defaults to 16.
        triad_density (float, optional): triads per layer as fraction of n_qubits. Defaults to 0.25.
        seed (int, optional): deterministic seed controlling mapping and palettes. Defaults to 20251007.
        phi_thresh (float, optional): global worst-case phase cap. Defaults to math.pi/2.
        s_phi (float, optional): base scale for single-qubit encoders. Defaults to pi/(4*sqrt(80)).
        s_gamma (float, optional): base scale for pair encoders. Defaults to pi/(6*sqrt(160)).
        s_triad (float, optional): base scale for triad encoders. Defaults to pi/(8*sqrt(240)).
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = None,
        triad_density: float = 0.25,
        seed: int = 20251007,
        phi_thresh: float = math.pi / 2,
        s_phi: float = None,
        s_gamma: float = None,
        s_triad: float = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        # choose a depth that provides multi-incidence while small for simulators
        if n_layers is None:
            # two macrocycles by default
            macro = max(1, math.ceil(80 / max(1, n_qubits)))
            n_layers = max(8, 2 * macro)
        self.n_layers: int = int(n_layers)
        self.triad_density: float = float(triad_density)
        self.seed: int = int(seed)
        self.phi_thresh: float = float(phi_thresh)
        # conservative/nominal scales from idea formulas
        self._feat_dim: int = 80
        if s_phi is None:
            s_phi = math.pi / (4.0 * math.sqrt(self._feat_dim))
        if s_gamma is None:
            s_gamma = math.pi / (6.0 * math.sqrt(2.0 * self._feat_dim))
        if s_triad is None:
            s_triad = math.pi / (8.0 * math.sqrt(3.0 * self._feat_dim))
        self.s_phi: float = float(s_phi)
        self.s_gamma: float = float(s_gamma)
        self.s_triad: float = float(s_triad)

        # palette for pairs and triads
        self._pair_words: List[str] = ["XX", "YY", "ZZ", "ZX", "XY", "YZ"]
        self._triad_words: List[str] = ["ZZZ", "XXX", "YYY"]

        # select permutation stride s with gcd(s, n)==1 when possible
        self._stride_s: int = self._select_stride(self.seed, self.n_qubits)

        # Hadamard sign bank for low coherence
        self._had_order: int = 1
        while self._had_order < self._feat_dim:
            self._had_order *= 2  # -> 128 for feat_dim=80
        self._H: np.ndarray = self._build_hadamard(self._had_order)

        # amplifier sets
        self._singles_set: List[float] = [1.0, 1.1, 1.2]
        self._pairs_set: List[float] = [1.0, 1.05, 1.1, 1.2, 1.5]
        self._triad_set: List[float] = [1.0, 1.15, 1.35]

        # precompute banks and connectivity according to Scheme B (chunking)
        (
            self._A_rows,               # (L, n, 80) per-wire coefficient rows (masked to chunk)
            self._amp_row_orig,         # (L, n) per-wire amplifiers (zeros on inactive wires)
            self._pairs_per_layer,      # List[List[Tuple[int,int]]] physical wire pairs per layer
            self._pair_signs,           # List[List[int]] sign +/-1 for each pair
            self._pair_words_l,         # List[List[str]] Pauli words per pair
            self._amp_pairs,            # List[np.ndarray] amplifiers per pair
            self._triads_per_layer,     # List[List[Tuple[int,int,int]]] physical wire triads per layer
            self._triad_words_l,        # List[List[str]] Pauli words per triad
            self._amp_triads,           # List[np.ndarray] amplifiers per triad
            self._chunk_sizes,          # (L,) active chunk sizes
        ) = self._precompute_scheme_b()

        # apply deterministic global rescale for phase safety
        self._apply_global_rescale()
        # per-row tempering for RZ channels
        self._amp_row: np.ndarray = self._temper_rows()

    # ----------------- helpers -----------------
    def _select_stride(self, seed: int, n: int) -> int:
        candidates = [1, 3, 5, 7, 9, 11, 13]
        s = candidates[seed % len(candidates)]
        # find next with gcd(s,n)==1
        i = 0
        while math.gcd(s, n) != 1 and i < len(candidates):
            i += 1
            s = candidates[(seed + i) % len(candidates)]
        if math.gcd(s, n) != 1:
            s = 1  # fallback
        return s

    def _build_hadamard(self, order: int) -> np.ndarray:
        if order == 1:
            return np.array([[1]], dtype=np.int8)
        H = np.array([[1, 1], [1, -1]], dtype=np.int8)
        cur = 2
        while cur < order:
            H = np.block([[H, H], [H, -H]])
            cur *= 2
        return H

    def _had_row_signs(self, idx: int) -> np.ndarray:
        idx_mod = idx % self._had_order
        row = self._H[idx_mod, : self._feat_dim].astype(float)
        return row  # entries are +/-1

    def _hash(self, *vals: int) -> int:
        acc = 0x9E3779B97F4A7C15
        for v in vals:
            acc ^= (int(v) + 0x9E3779B97F4A7C15 + ((acc << 6) & 0xFFFFFFFFFFFFFFFF) + (acc >> 2))
            acc &= 0xFFFFFFFFFFFFFFFF
        return int(acc % 2147483647)

    def _scheme_b_chunks(self) -> List[Tuple[int, int]]:
        n = self.n_qubits
        G = math.ceil(self._feat_dim / max(1, n))
        chunks: List[Tuple[int, int]] = []
        for g in range(G):
            start = g * n
            end = min(self._feat_dim, (g + 1) * n)
            chunks.append((start, end))
        return chunks

    def _gen_pairs_for_m(self, m: int, l: int) -> List[Tuple[int, int]]:
        # generate pairs among local indices [0..m-1] using offset cycle
        if m < 2:
            return []
        base_offsets = [1, 2, 3]
        # restrict to valid (< m)
        offs = [d for d in base_offsets if d < m]
        if not offs:
            offs = [1]
        d = offs[l % len(offs)]
        pairs_t: List[Tuple[int, int]] = []
        for t in range(m):
            u = (t + d) % m
            if t < u:
                pairs_t.append((t, u))
        return pairs_t

    def _gen_triads_for_m(self, m: int, count: int, l: int) -> List[Tuple[int, int, int]]:
        if m < 3 or count <= 0:
            return []
        d1 = 2 if m > 2 else 1
        d2 = 5 if m > 5 else (d1 + 1) % m or 1
        triads = []
        seen = set()
        step = 1 + ((self.seed + l) % max(1, m - 1))
        t = 0
        tries = 0
        while len(triads) < count and tries < 5 * m:
            a = t % m
            b = (a + d1) % m
            c = (a + d2) % m
            tri = tuple(sorted((a, b, c)))
            if tri[0] != tri[1] and tri[1] != tri[2] and tri not in seen:
                seen.add(tri)
                triads.append(tri)
            t += step
            tries += 1
        return triads

    def _precompute_scheme_b(self):
        L = self.n_layers
        n = self.n_qubits
        chunks = self._scheme_b_chunks()
        G = len(chunks)

        A_rows = np.zeros((L, n, self._feat_dim), dtype=float)
        amp_row_orig = np.zeros((L, n), dtype=float)
        pairs_per_layer: List[List[Tuple[int, int]]] = []
        pair_signs: List[List[int]] = []
        pair_words_l: List[List[str]] = []
        amp_pairs: List[np.ndarray] = []
        triads_per_layer: List[List[Tuple[int, int, int]]] = []
        triad_words_l: List[List[str]] = []
        amp_triads: List[np.ndarray] = []
        chunk_sizes = np.zeros((L,), dtype=int)

        for l in range(L):
            g = l % G
            start, end = chunks[g]
            m = end - start
            chunk_sizes[l] = m

            # active wire mapping: local index t -> physical wire p = (t + s*l) % n
            active_p = [((t + self._stride_s * l) % n) for t in range(m)]

            # build per-wire rows (masked to chunk) and amplitudes
            for t in range(m):
                p = active_p[t]
                # deterministic hadamard row index per (layer, local t, seed)
                hidx = self._hash(37 * l + 11, 19 * t + 7, self.seed) % self._had_order
                signs = self._had_row_signs(hidx)
                # fill masked vector: entries in [start:end) get +/- 1/sqrt(m), else 0
                if m > 0:
                    scale = 1.0 / math.sqrt(m)
                else:
                    scale = 0.0
                row = np.zeros((self._feat_dim,), dtype=float)
                row[start:end] = signs[start:end] * scale
                A_rows[l, p] = row
                amp_row_orig[l, p] = self._singles_set[
                    self._hash(13 * l + 5, 29 * t + 3, self.seed) % len(self._singles_set)
                ]

            # Inactive wires keep zero row and zero amplitude

            # Pairs within active wires using local indices and then map to physical wires
            pairs_t = self._gen_pairs_for_m(m, l)
            layer_pairs: List[Tuple[int, int]] = []
            layer_signs: List[int] = []
            layer_words: List[str] = []
            layer_amp = np.zeros((len(pairs_t),), dtype=float)
            for idx, (ta, tb) in enumerate(pairs_t):
                pa = active_p[ta]
                pb = active_p[tb]
                if pa == pb:
                    continue
                layer_pairs.append((pa, pb))
                sgn = 1 if (self._hash(53 * l + 17, 31 * pa + 23 * pb, self.seed) % 2 == 0) else -1
                layer_signs.append(sgn)
                word = self._pair_words[self._hash(7 * l + 1, 5 * pa + 3 * pb, self.seed) % len(self._pair_words)]
                layer_words.append(word)
                layer_amp[idx] = self._pairs_set[
                    self._hash(5 * l + 9, 7 * pa + 11 * pb, self.seed) % len(self._pairs_set)
                ]
            pairs_per_layer.append(layer_pairs)
            pair_signs.append(layer_signs)
            pair_words_l.append(layer_words)
            amp_pairs.append(layer_amp[: len(layer_pairs)])

            # Triads within active wires
            triad_target = int(round(self.triad_density * n))
            triads_t = self._gen_triads_for_m(m, triad_target, l)
            layer_triads: List[Tuple[int, int, int]] = []
            layer_t_words: List[str] = []
            layer_t_amp = np.zeros((len(triads_t),), dtype=float)
            for tidx, (ta, tb, tc) in enumerate(triads_t):
                pa = active_p[ta]
                pb = active_p[tb]
                pc = active_p[tc]
                tri = tuple(sorted((pa, pb, pc)))
                layer_triads.append(tri)
                tword = self._triad_words[self._hash(97 * l + 13, 41 * pa + 43 * pb + 47 * pc, self.seed) % len(self._triad_words)]
                layer_t_words.append(tword)
                layer_t_amp[tidx] = self._triad_set[
                    self._hash(37 * l + 21, 59 * pa + 61 * pb + 67 * pc, self.seed) % len(self._triad_set)
                ]
            triads_per_layer.append(layer_triads)
            triad_words_l.append(layer_t_words)
            amp_triads.append(layer_t_amp[: len(layer_triads)])

        return (
            A_rows,
            amp_row_orig,
            pairs_per_layer,
            pair_signs,
            pair_words_l,
            amp_pairs,
            triads_per_layer,
            triad_words_l,
            amp_triads,
            chunk_sizes,
        )

    def _apply_global_rescale(self) -> None:
        # Worst-case bound using chunk-size-aware L1 norms
        total = 0.0
        for l in range(self.n_layers):
            m = int(self._chunk_sizes[l])
            if m <= 0:
                continue
            # singles: |theta| <= s_phi * amp * sqrt(m)
            total += float(np.sum(self._amp_row_orig[l])) * self.s_phi * math.sqrt(m)
            # pairs: <= s_gamma * amp * sqrt(2m)
            if len(self._pairs_per_layer[l]) > 0:
                total += float(np.sum(self._amp_pairs[l])) * self.s_gamma * math.sqrt(2.0 * m)
            # triads: <= s_triad * amp * sqrt(3m)
            if len(self._triads_per_layer[l]) > 0:
                total += float(np.sum(self._amp_triads[l])) * self.s_triad * math.sqrt(3.0 * m)
        if total <= 0:
            self._alpha = 1.0
        else:
            self._alpha = min(1.0, float(self.phi_thresh) / float(total))
        # apply
        self.s_phi *= self._alpha
        self.s_gamma *= self._alpha
        self.s_triad *= self._alpha

    def _temper_rows(self) -> np.ndarray:
        # Cap single-qubit per-row worst-case to phi_thresh/2
        amp_row = np.array(self._amp_row_orig, copy=True)
        for l in range(self.n_layers):
            m = int(self._chunk_sizes[l])
            if m <= 0:
                continue
            denom = self.s_phi * math.sqrt(m)
            if denom <= 0:
                continue
            cap = (self.phi_thresh / 2.0) / denom
            amp_row[l] = np.minimum(amp_row[l], cap)
        return amp_row

    # ----------------- circuit -----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # shape safety: pad/truncate deterministically to 80
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] < self._feat_dim:
            x = np.pad(x, (0, self._feat_dim - x.shape[0]))
        elif x.shape[0] > self._feat_dim:
            x = x[: self._feat_dim]

        n = self.n_qubits
        L = self.n_layers

        # initial superposition
        for q in range(n):
            qml.Hadamard(wires=q)

        # mixer angle cycle (deterministic)
        mix_cycle = [math.pi / 4.0, math.pi / 3.0, math.pi / 2.0]

        for l in range(L):
            # pre-mix
            ang_pre = mix_cycle[l % len(mix_cycle)] * 0.5
            for q in range(n):
                qml.RX(phi=ang_pre, wires=q)

            # singles
            A_l = self._A_rows[l]
            for q in range(n):
                if self._amp_row[l, q] == 0.0:
                    continue
                theta = self.s_phi * self._amp_row[l, q] * float(np.dot(A_l[q], x))
                if theta != 0.0:
                    qml.RZ(phi=theta, wires=q)

            # pairs (six-Pauli palette)
            pairs = self._pairs_per_layer[l]
            if pairs:
                signs = self._pair_signs[l]
                words = self._pair_words_l[l]
                amps = self._amp_pairs[l]
                for idx, (qa, qb) in enumerate(pairs):
                    # combine two row functionals per formula
                    d1 = float(np.dot(A_l[qa], x))
                    d2 = float(np.dot(A_l[qb], x))
                    gamma = self.s_gamma * float(amps[idx]) * (d1 + signs[idx] * d2) / math.sqrt(2.0)
                    if gamma != 0.0:
                        qml.PauliRot(theta=gamma, pauli_word=words[idx], wires=[qa, qb])

            # triads (sparse)
            triads = self._triads_per_layer[l]
            if triads:
                twords = self._triad_words_l[l]
                tamps = self._amp_triads[l]
                for tidx, (qa, qb, qc) in enumerate(triads):
                    d1 = float(np.dot(A_l[qa], x))
                    d2 = float(np.dot(A_l[qb], x))
                    d3 = float(np.dot(A_l[qc], x))
                    eta = self.s_triad * float(tamps[tidx]) * (d1 + d2 + d3) / math.sqrt(3.0)
                    if eta != 0.0:
                        qml.PauliRot(theta=eta, pauli_word=twords[tidx], wires=[qa, qb, qc])

            # post-mix (RY + CZ ring)
            ang_post = mix_cycle[(l + 1) % len(mix_cycle)] * 0.4
            for q in range(n):
                qml.RY(phi=ang_post, wires=q)
            for q in range(n):
                qml.CZ(wires=[q, (q + 1) % n])

    # -------------- optional accessors --------------
    @property
    def alpha_rescale(self) -> float:
        return getattr(self, "_alpha", 1.0)

    @property
    def stride_s(self) -> int:
        return self._stride_s

    @property
    def pairs_layout(self) -> List[List[Tuple[int, int]]]:
        return [list(layer) for layer in self._pairs_per_layer]

    @property
    def triads_layout(self) -> List[List[Tuple[int, int, int]]]:
        return [list(layer) for layer in self._triads_per_layer]
