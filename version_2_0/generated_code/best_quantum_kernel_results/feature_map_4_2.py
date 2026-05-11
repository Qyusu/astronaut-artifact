import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple, Dict


class TriMix2PassXXBExpanderAffine(BaseFeatureMap):
    """TriMix-2Pass-XXB-ExpanderAffine feature map.

    - Two passes (A: ZZ, B: XX via H-conjugated ZZ) with re-uploading.
    - Logical template on F features with deterministic streaming onto Q qubits.
    - Matchings derived from multiplicative-generator strides (primary) with
      parity-restricted indices to ensure disjoint pairs on even F; Walecki
      fallback used if needed.

    This class defines only a feature-embedding circuit (no measurements).
    Works for any number of qubits; defaults tuned for Q≈10.

    Args:
        n_qubits (int): number of qubits (Q)
        n_strides (int, optional): number of logical stride matchings per pass. Defaults to 4.
        gamma_A (float, optional): ZZ encoding strength in Pass A. Defaults to pi/4.
        gamma_B (float, optional): XX encoding strength in Pass B (implemented via H-H RZZ H-H). Defaults to pi/4.
        alpha_A (float, optional): RX coefficient for Pass A encoders. Defaults to pi/2.
        beta_A (float, optional): RZ coefficient for Pass A encoders. Defaults to pi.
        alpha_B (float, optional): RY coefficient for Pass B encoders. Defaults to pi/sqrt(2).
        beta_B (float, optional): RZ coefficient for Pass B encoders. Defaults to pi/sqrt(3).
        epsilon (float, optional): small RZ doping factor. Defaults to 1/16.
        p_xx (float, optional): fraction of available XX edges to apply in Pass B (cost lever). Defaults to 0.75.
        use_mixer (bool, optional): apply a light CZ ring mixer per streamed window. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        n_strides: int = 4,
        gamma_A: float = np.pi / 4.0,
        gamma_B: float = np.pi / 4.0,
        alpha_A: float = np.pi / 2.0,
        beta_A: float = np.pi,
        alpha_B: float = np.pi / np.sqrt(2.0),
        beta_B: float = np.pi / np.sqrt(3.0),
        epsilon: float = 1.0 / 16.0,
        p_xx: float = 0.75,
        use_mixer: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.n_strides: int = int(max(1, n_strides))
        self.gamma_A: float = float(gamma_A)
        self.gamma_B: float = float(gamma_B)
        self.alpha_A: float = float(alpha_A)
        self.beta_A: float = float(beta_A)
        self.alpha_B: float = float(alpha_B)
        self.beta_B: float = float(beta_B)
        self.epsilon: float = float(epsilon)
        self.p_xx: float = float(np.clip(p_xx, 0.0, 1.0))
        self.use_mixer: bool = bool(use_mixer)

    # ---------------------------- number-theoretic tools ---------------------------- #
    def _units_mod(self, F: int) -> List[int]:
        return [a for a in range(1, F) if math.gcd(a, F) == 1]

    def _mult_order(self, a: int, mod: int) -> int:
        if math.gcd(a, mod) != 1:
            return 0
        x = a % mod
        t = 1
        # Upper bound: phi(mod) <= mod-1; safe cap 2*mod
        cap = 2 * max(2, mod)
        while x != 1:
            x = (x * a) % mod
            t += 1
            if t > cap:
                break
        return t

    def _best_generator(self, F: int) -> Tuple[int, int]:
        # Return element of U(F) with maximal multiplicative order (not necessarily a true generator if group non-cyclic)
        units = self._units_mod(F)
        if not units:
            return 1, 1
        best_g, best_ord = units[0], 1
        for a in units:
            o = self._mult_order(a, F)
            if o > best_ord:
                best_g, best_ord = a, o
        return best_g, best_ord

    def _build_deltas(self, F: int, Ls: int) -> List[int]:
        # Primary: powers of best_g; fill with remaining coprimes if required
        if F <= 1:
            return [1] * Ls
        g, ord_g = self._best_generator(F)
        deltas: List[int] = []
        k = 0
        while len(deltas) < Ls and k < max(Ls, ord_g + 1):
            d = pow(g, k, F)
            if d % 2 == 1 and math.gcd(d, F) == 1 and d not in deltas:
                deltas.append(d)
            k += 1
        if len(deltas) < Ls:
            for a in range(1, F, 2):
                if math.gcd(a, F) == 1 and a not in deltas:
                    deltas.append(a)
                if len(deltas) >= Ls:
                    break
        if not deltas:
            deltas = [1]
        return deltas[:Ls]

    # ---------------------------- combinatorial constructions ---------------------------- #
    def _matching_from_delta(self, F: int, delta: int, offset_parity: int) -> List[Tuple[int, int]]:
        # For even F and odd delta coprime to F, pairs (i, i+delta) with i over one parity class form a perfect matching
        edges: List[Tuple[int, int]] = []
        start = offset_parity % 2
        for i in range(start, F, 2):
            u = i
            v = (i + delta) % F
            if u == v:
                continue
            a, b = (u, v) if u < v else (v, u)
            edges.append((a, b))
        # Deduplicate just in case (should be unique)
        edges = sorted(list(set(edges)))
        return edges

    def _walecki_matchings_even(self, F: int) -> List[List[Tuple[int, int]]]:
        # Standard round-robin 1-factorization for even F
        arr = list(range(F))
        matchings: List[List[Tuple[int, int]]] = []
        for _ in range(F - 1):
            pairs: List[Tuple[int, int]] = []
            for i in range(F // 2):
                u = arr[i]
                v = arr[-(i + 1)]
                a, b = (u, v) if u < v else (v, u)
                pairs.append((a, b))
            matchings.append(sorted(pairs))
            # rotate all but first element to the right by 1
            arr = [arr[0]] + [arr[-1]] + arr[1:-1]
        return matchings

    def _select_matchings(self, F: int, Ls: int) -> Tuple[List[List[Tuple[int, int]]], List[List[Tuple[int, int]]]]:
        # Build two sequences of Ls matchings for Pass A and Pass B
        if F % 2 == 1:
            # odd F: Walecki on F+1 then drop dummy (F assumed 80 in main use; this path rarely used)
            Fp = F + 1
            wal = self._walecki_matchings_even(Fp)
            wal_trim: List[List[Tuple[int, int]]] = []
            for m in wal:
                filt = [(u, v) for (u, v) in m if u < F and v < F]
                if filt:
                    wal_trim.append(sorted(filt))
            if not wal_trim:
                wal_trim = [[(i, (i + 1) % F) for i in range(0, F, 2)]]
            # Take alternating slices for A and B
            A_seq = [wal_trim[i % len(wal_trim)] for i in range(Ls)]
            B_seq = [wal_trim[(i + 1) % len(wal_trim)] for i in range(Ls)]
            return A_seq, B_seq
        # even F (typical)
        deltas = self._build_deltas(F, Ls=max(1, Ls))
        A_seq: List[List[Tuple[int, int]]] = []
        B_seq: List[List[Tuple[int, int]]] = []
        for l in range(Ls):
            dA = deltas[l % len(deltas)]
            dB = deltas[(l + 1) % len(deltas)] if len(deltas) > 1 else deltas[0]
            A_seq.append(self._matching_from_delta(F=F, delta=dA, offset_parity=l % 2))
            B_seq.append(self._matching_from_delta(F=F, delta=dB, offset_parity=(l + 1) % 2))
        # If any is empty (degenerate), fallback to Walecki
        if any(len(m) == 0 for m in A_seq + B_seq):
            wal = self._walecki_matchings_even(F)
            A_seq = [wal[i % len(wal)] for i in range(Ls)]
            B_seq = [wal[(i + 1) % len(wal)] for i in range(Ls)]
        return A_seq, B_seq

    # ---------------------------- streaming helpers ---------------------------- #
    def _coprime_step(self, F: int, start_from: int = 1) -> int:
        a = max(1, start_from)
        while math.gcd(a, F) != 1:
            a += 1
        return a

    def _window_indices(self, F: int, Q: int, s: int) -> List[int]:
        return [int((s + j) % F) for j in range(Q)]

    def _edges_in_window(self, edges: List[Tuple[int, int]], idx2wire: Dict[int, int]) -> List[Tuple[int, int, int, int]]:
        inside: List[Tuple[int, int, int, int]] = []
        for (u, v) in edges:
            if u in idx2wire and v in idx2wire:
                inside.append((idx2wire[u], idx2wire[v], u, v))
        return inside

    def _tri_color(self, key: int) -> float:
        m = key % 3
        return 1.0 if m == 0 else (0.0 if m == 1 else -1.0)

    def _select_evenly(self, n: int, k: int) -> List[int]:
        if k <= 0:
            return []
        if k >= n:
            return list(range(n))
        # Even spacing over [0, n-1]
        return list(sorted(set(np.linspace(0, n - 1, num=k, dtype=int).tolist())))

    # --------------------------------- main circuit --------------------------------- #
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (F,), F typically 80 in [0,1].
        """
        Q = int(self.n_qubits)
        if Q <= 0:
            return
        F = int(x.shape[0])
        if F <= 0:
            return

        # Build logical matchings for both passes
        Ls = int(max(1, self.n_strides))
        A_matchings, B_matchings = self._select_matchings(F=F, Ls=Ls)

        # Streaming parameters
        windows = int(np.ceil(F / max(1, Q)))
        W_shift = self._coprime_step(F=F, start_from=1)

        # Two-pass execution: Pass A then Pass B
        for pass_id in ("A", "B"):
            matchings = A_matchings if pass_id == "A" else B_matchings

            for l in range(Ls):
                for w in range(windows):
                    # Linear streaming window start s_t
                    s_t = int((l * W_shift + w * Q) % F)
                    logical_indices = self._window_indices(F=F, Q=Q, s=s_t)
                    # Map logical index -> physical wire
                    idx2wire: Dict[int, int] = {logical_indices[j]: j for j in range(Q)}

                    # Light mixer M_ell: CZ ring
                    if self.use_mixer and Q > 1:
                        for q in range(Q):
                            qml.CZ(wires=(q, (q + 1) % Q))

                    # Pairwise injections
                    edges_logical = matchings[l]
                    inside = self._edges_in_window(edges=edges_logical, idx2wire=idx2wire)

                    if pass_id == "A":
                        for (pu, pv, iu, iv) in inside:
                            sgn = 1.0 if ((iu + iv + l) % 2 == 0) else -1.0
                            theta = float(self.gamma_A * (float(x[iu]) + sgn * float(x[iv])))
                            qml.IsingZZ(phi=theta, wires=(pu, pv))
                    else:
                        # Select a deterministic subset according to p_xx
                        m = len(inside)
                        k_keep = int(np.floor(self.p_xx * m))
                        keep_idx = self._select_evenly(n=m, k=k_keep)
                        for idx in keep_idx:
                            pu, pv, iu, iv = inside[idx]
                            sgn = 1.0 if ((iu + iv + l + 1) % 2 == 0) else -1.0
                            theta = float(self.gamma_B * (float(x[iu]) + sgn * float(x[iv])))
                            # H-H, ZZ, H-H to realize XX-style channel
                            qml.Hadamard(wires=pu)
                            qml.Hadamard(wires=pv)
                            qml.IsingZZ(phi=theta, wires=(pu, pv))
                            qml.Hadamard(wires=pu)
                            qml.Hadamard(wires=pv)

                    # Single-qubit encoders E_ell(x) for this window
                    for j in range(Q):
                        i_log = logical_indices[j]
                        xj = float(x[i_log])
                        if pass_id == "A":
                            # color-doped RZ
                            cz = self._tri_color(key=i_log + l)
                            rz_scale = 1.0 + self.epsilon * cz
                            if (l % 2) == 0:
                                qml.RX(phi=(self.alpha_A * xj), wires=j)
                                qml.RZ(phi=(self.beta_A * rz_scale * xj), wires=j)
                            else:
                                qml.RZ(phi=(self.beta_A * rz_scale * xj), wires=j)
                                qml.RX(phi=(self.alpha_A * xj), wires=j)
                        else:
                            czp = self._tri_color(key=i_log + l + 1)
                            rz_scale_b = 1.0 + self.epsilon * czp
                            if (l % 2) == 0:
                                qml.RY(phi=(self.alpha_B * xj), wires=j)
                                qml.RZ(phi=(self.beta_B * rz_scale_b * xj), wires=j)
                            else:
                                qml.RZ(phi=(self.beta_B * rz_scale_b * xj), wires=j)
                                qml.RY(phi=(self.alpha_B * xj), wires=j)
        # end of feature map (no measurements)
