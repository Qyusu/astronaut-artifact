import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import statistics
import pennylane as qml


class TriMixODV12FeatureMap(BaseFeatureMap):
    """TriMix-OD v1.2 feature map (Mixer-aware two-stride orthogonalization).

    - L = 2 * ceil(F / Q) logical blocks (F = len(x), Q = n_qubits).
    - Pass A: RX-RZ staggered encoders + pairwise RZZ injections using Sum/Diff linear forms.
    - Pass B: RY-RZ staggered encoders; pairwise layer disabled; mixers alternate (Ising-XY / ZZ).
    - Brickwork mixers per block: M_A (CZ), M_B (IsingXY with phi=-pi), M_C (IsingZZ with phi=pi/2).
    - Two-stride circulant pairings with diagnostics and deterministic 1-factorization fallback.

    Args:
        n_qubits (int): number of qubits (Q). The circuit adapts to any Q >= 1.
        alpha_A (float, optional): RX scale for Pass A. Defaults to np.pi/2.
        alpha_B (float, optional): RY scale for Pass B. Defaults to np.pi/2.
        beta_A (float, optional): RZ scale for Pass A. Defaults to np.pi/3.
        beta_B (float, optional): RZ scale for Pass B. Defaults to np.pi/3.
        epsilon (float, optional): small deterministic Z-scale dither magnitude. Defaults to 1.0/16.0.
        enable_fallback (bool, optional): enable deterministic 1-factorization fallback for pairings. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        alpha_A: float = np.pi / 2,
        alpha_B: float = np.pi / 2,
        beta_A: float = np.pi / 3,
        beta_B: float = np.pi / 3,
        epsilon: float = 1.0 / 16.0,
        enable_fallback: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        # encoding scales
        self.alpha_A: float = float(alpha_A)
        self.alpha_B: float = float(alpha_B)
        self.beta_A: float = float(beta_A)
        self.beta_B: float = float(beta_B)
        # dithering for Z encoders
        self.epsilon: float = float(epsilon)
        # deterministic fallback flag
        self.enable_fallback: bool = bool(enable_fallback)
        # fixed gamma cycle for A-type layers
        self._gamma_cycle = (np.pi / 8.0, np.pi / 4.0, 3.0 * np.pi / 8.0)

    # ----------------- scheduling helpers -----------------
    @staticmethod
    def _feature_index(ell: int, q: int, Q: int, F: int) -> int:
        # windowed sequential mapping with wrap-around
        return ((ell - 1) * Q + q) % F

    @staticmethod
    def _z_scale(ell: int, epsilon: float) -> float:
        # deterministic Z-scale cycle: [1, 1+e, 1-e, 1+3e]
        cycle = (1.0, 1.0 + epsilon, 1.0 - epsilon, 1.0 + 3.0 * epsilon)
        return float(cycle[(ell - 1) % len(cycle)])

    @staticmethod
    def _brick_pairs(Q: int, ell: int):
        # staggered disjoint neighbor pairs
        start = 0 if (ell % 2 == 1) else 1
        for i in range(start, max(0, Q - 1), 2):
            yield (i, i + 1)

    @staticmethod
    def _circulant_matching(Q: int, stride: int):
        # perfect (or near-perfect for odd Q) matching using a greedy walk with stride
        used = [False] * Q
        edges = []
        for i in range(Q):
            if used[i]:
                continue
            j = (i + stride) % Q
            if i == j or used[j]:
                continue
            used[i] = True
            used[j] = True
            u, v = (i, j) if i < j else (j, i)
            edges.append((u, v))
        return edges

    @staticmethod
    def _one_factorization_matchings(Q: int):
        # round-robin 1-factorization; supports odd Q via dummy (-1)
        N = Q if Q % 2 == 0 else Q + 1
        nodes = list(range(N))
        if Q % 2 == 1:
            nodes[-1] = -1  # dummy
        rounds = []
        for _ in range(N - 1):
            pairs = []
            for i in range(N // 2):
                u = nodes[i]
                v = nodes[N - 1 - i]
                if u != -1 and v != -1:
                    a, b = (u, v) if u < v else (v, u)
                    pairs.append((a, b))
            rounds.append(pairs)
            # rotate nodes[1:] right by 1
            nodes = [nodes[0]] + [nodes[-1]] + nodes[1:-1]
        return rounds

    @staticmethod
    def _coprime_strides(Q: int):
        return [s for s in range(1, max(1, Q)) if math.gcd(s, max(1, Q)) == 1]

    def _build_pairing_schedule(self, Q: int, F: int):
        # Determine total blocks and A/B partition
        L = 2 * math.ceil(F / max(1, Q))
        LA = L // 2  # number of A-type layers
        if Q <= 1 or LA == 0:
            return L, [], []  # no pairs possible

        coprimes = self._coprime_strides(Q)
        sum_sched = []
        diff_sched = []
        # primary circulant construction
        for k in range(LA):
            s = coprimes[k % len(coprimes)]
            # choose delta to ensure distinct and coprime
            d = 2 + (k % 2)
            sp = (s + d) % Q
            if sp == 0:
                sp = 1
            while sp == s or math.gcd(sp, Q) != 1:
                sp = (sp + 1) % Q
                if sp == 0:
                    sp = 1
            sum_sched.append(self._circulant_matching(Q, s))
            diff_sched.append(self._circulant_matching(Q, sp))

        # diagnostics across all A layers
        def diagnostics_ok(sum_s, diff_s) -> bool:
            edge_counts = {}
            partners = {u: set() for u in range(Q)}
            for k in range(len(sum_s)):
                for (u, v) in sum_s[k]:
                    key = (u, v)
                    edge_counts[key] = edge_counts.get(key, 0) + 1
                    partners[u].add(v)
                    partners[v].add(u)
                for (u, v) in diff_s[k]:
                    key = (u, v)
                    edge_counts[key] = edge_counts.get(key, 0) + 1
                    partners[u].add(v)
                    partners[v].add(u)
            if not edge_counts:
                return True
            counts = list(edge_counts.values())
            ratio = max(counts) / max(1, min(counts))
            uniq = [len(partners[u]) for u in range(Q)]
            median_uniq = statistics.median(uniq) if uniq else 0.0
            expected = min(Q - 1, 2 * len(sum_s))
            return (ratio <= 3.0) and (median_uniq >= 0.6 * expected)

        if self.enable_fallback and not diagnostics_ok(sum_sched, diff_sched):
            rr = self._one_factorization_matchings(Q)
            m = len(rr)
            sum_sched = [rr[(2 * k) % m] for k in range(LA)]
            diff_sched = [rr[(2 * k + 1) % m] for k in range(LA)]

        return L, sum_sched, diff_sched

    # ----------------- circuit primitives -----------------
    def _apply_mixer(self, Q: int, ell: int, is_pass_A: bool) -> None:
        if Q <= 1:
            return
        if is_pass_A:
            # M_A: CZ expander
            for (u, v) in self._brick_pairs(Q, ell):
                qml.CZ(wires=[u, v])
        else:
            # alternate M_B and M_C on Pass B
            use_B = (ell % 2 == 0)
            if use_B:
                for (u, v) in self._brick_pairs(Q, ell):
                    qml.IsingXY(phi=-np.pi, wires=[u, v])  # exp(-i (pi/4)(XX+YY))
            else:
                for (u, v) in self._brick_pairs(Q, ell):
                    qml.IsingZZ(phi=np.pi / 2.0, wires=[u, v])  # exp(-i (pi/4) ZZ)

    def _apply_pairwise_injections(
        self,
        x: np.ndarray,
        Q: int,
        F: int,
        ell: int,
        a_index: int,
        sum_sched_layer,
        diff_sched_layer,
    ) -> None:
        # gamma cycles over A-type layers
        gamma = float(self._gamma_cycle[a_index % len(self._gamma_cycle)])
        # RZZ with Sum form
        for (u, v) in sum_sched_layer:
            fu = self._feature_index(ell=ell, q=u, Q=Q, F=F)
            fv = self._feature_index(ell=ell, q=v, Q=Q, F=F)
            angle = gamma * (float(x[fu]) + float(x[fv]))
            qml.IsingZZ(phi=angle, wires=[u, v])
        # RZZ with Diff form
        for (u, v) in diff_sched_layer:
            fu = self._feature_index(ell=ell, q=u, Q=Q, F=F)
            fv = self._feature_index(ell=ell, q=v, Q=Q, F=F)
            angle = gamma * (float(x[fu]) - float(x[fv]))
            qml.IsingZZ(phi=angle, wires=[u, v])

    def _apply_encoder(self, x: np.ndarray, Q: int, F: int, ell: int, is_pass_A: bool) -> None:
        z_scale = self._z_scale(ell=ell, epsilon=self.epsilon)
        for q in range(Q):
            f_idx = self._feature_index(ell=ell, q=q, Q=Q, F=F)
            xv = float(x[f_idx])
            if is_pass_A:
                if ell % 2 == 1:
                    qml.RX(phi=self.alpha_A * xv, wires=q)
                    qml.RZ(phi=self.beta_A * z_scale * xv, wires=q)
                else:
                    qml.RZ(phi=self.beta_A * z_scale * xv, wires=q)
                    qml.RX(phi=self.alpha_A * xv, wires=q)
            else:
                if ell % 2 == 1:
                    qml.RY(phi=self.alpha_B * xv, wires=q)
                    qml.RZ(phi=self.beta_B * z_scale * xv, wires=q)
                else:
                    qml.RZ(phi=self.beta_B * z_scale * xv, wires=q)
                    qml.RY(phi=self.alpha_B * xv, wires=q)

    # ----------------- public API -----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the TriMix-OD v1.2 feature-map circuit.

        Args:
            x (np.ndarray): input feature vector of shape (F,), values in [0,1].
        """
        Q = int(self.n_qubits)
        if Q <= 0:
            return
        F = int(x.shape[0])
        # build pairing schedule once per call (depends on F and Q)
        L, sum_sched, diff_sched = self._build_pairing_schedule(Q=Q, F=F)
        LA = L // 2

        # iterate logical blocks
        A_layer_index = 0
        for ell in range(1, L + 1):
            # superposition seeding
            for q in range(Q):
                qml.Hadamard(wires=q)

            is_pass_A = (ell <= (L // 2))
            # mixer
            self._apply_mixer(Q=Q, ell=ell, is_pass_A=is_pass_A)

            # pairwise injections only on Pass A
            if is_pass_A and Q > 1 and LA > 0:
                self._apply_pairwise_injections(
                    x=x,
                    Q=Q,
                    F=F,
                    ell=ell,
                    a_index=A_layer_index,
                    sum_sched_layer=sum_sched[A_layer_index],
                    diff_sched_layer=diff_sched[A_layer_index],
                )
                A_layer_index += 1

            # per-qubit encoder
            self._apply_encoder(x=x, Q=Q, F=F, ell=ell, is_pass_A=is_pass_A)
