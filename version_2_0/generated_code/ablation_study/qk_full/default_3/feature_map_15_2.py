import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class CanonHISPermRoleRobustScaleV152FeatureMap(BaseFeatureMap):
    """Canon-HIS-PermRole-RobustScale-v15.2 feature map.

    Key elements
    - Small-diameter permutation family across roles (sigma, tau, tau2) with deterministic repair.
    - Deterministic low-coherence sign mask over (block, qubit) using greedy WHT row selection.
    - Robust linear scaling hooks (r, s_test) with safe defaults (identity) for test-time.
    - Circulant expander mixers: E_b (between H layers) and U_M (parity mixer in main body).

    Args:
        n_qubits (int): number of qubits Q.
        blocks (Optional[int]): number of HIS blocks B; if None, uses ceil(2*80/(3Q)). Defaults to None.
        kappa (float): global angle scale. Defaults to np.pi/2.
        gamma_sigma (float): per-role scale for sigma (A upload). Defaults to 0.9.
        gamma_tau (float): per-role scale for first RZ. Defaults to 0.9.
        gamma_tau2 (float): per-role scale for second RZ. Defaults to 0.9.
        mu_target (float): target mutual coherence for sign mask selection. Defaults to 0.20.
        diam_coeff_c (float): diameter target coefficient c (require D <= c*B). Defaults to 2.0.
        e_mixer (str): E_b mixer type: 'identity'|'circulant'|'brickwork'. Defaults to 'circulant'.
        mixer_shifts (Optional[List[int]]): shifts for U_M stages. Defaults to [1, 2, 4].
        e_shifts (Optional[List[int]]): shifts for E_b if circulant. Defaults to [1, 3].
        r_vec (Optional[np.ndarray]): length-80 rescaler r_j (default ones).
        s_test_vec (Optional[np.ndarray]): length-80 test shrink s_j^test (default ones).
    """

    def __init__(
        self,
        n_qubits: int,
        blocks: Optional[int] = None,
        kappa: float = float(np.pi / 2.0),
        gamma_sigma: float = 0.9,
        gamma_tau: float = 0.9,
        gamma_tau2: float = 0.9,
        mu_target: float = 0.20,
        diam_coeff_c: float = 2.0,
        e_mixer: str = "circulant",
        mixer_shifts: Optional[List[int]] = None,
        e_shifts: Optional[List[int]] = None,
        r_vec: Optional[np.ndarray] = None,
        s_test_vec: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = 80
        self.blocks: int = int(np.ceil(2 * self.n_features / (3 * max(1, n_qubits)))) if blocks is None else int(blocks)
        self.kappa: float = float(kappa)
        self.gamma_sigma: float = float(gamma_sigma)
        self.gamma_tau: float = float(gamma_tau)
        self.gamma_tau2: float = float(gamma_tau2)
        self.mu_target: float = float(mu_target)
        self.diam_coeff_c: float = float(diam_coeff_c)
        self.e_mixer: str = e_mixer.lower()
        if self.e_mixer not in {"identity", "circulant", "brickwork"}:
            self.e_mixer = "circulant"
        self.mixer_shifts: List[int] = [1, 2, 4] if mixer_shifts is None else list(mixer_shifts)
        self.e_shifts: List[int] = [1, 3] if e_shifts is None else list(e_shifts)

        # robust scaling vectors (dataset-dependent; default to identity scaling)
        self._r_vec = np.ones(self.n_features, dtype=float) if r_vec is None else np.asarray(r_vec, dtype=float).reshape(-1)[: self.n_features]
        if self._r_vec.size < self.n_features:
            self._r_vec = np.pad(self._r_vec, (0, self.n_features - self._r_vec.size), mode="edge")
        self._s_test_vec = (
            np.ones(self.n_features, dtype=float)
            if s_test_vec is None
            else np.asarray(s_test_vec, dtype=float).reshape(-1)[: self.n_features]
        )
        if self._s_test_vec.size < self.n_features:
            self._s_test_vec = np.pad(self._s_test_vec, (0, self.n_features - self._s_test_vec.size), mode="edge")

        # role-dependent block signs (deterministic palettes)
        self._s_sigma = np.array([1.0 if (b % 2 == 0) else -1.0 for b in range(self.blocks)], dtype=float)
        self._s_tau = np.array([1.0 if (b % 4 < 2) else -1.0 for b in range(self.blocks)], dtype=float)
        self._s_tau2 = np.array([1.0 if (b % 4 in (0, 3)) else -1.0 for b in range(self.blocks)], dtype=float)

        # deterministic low-coherence sign mask M (B x Q) with entries in {-1, +1}
        self._M = self._build_low_coherence_mask(self.blocks, self.n_qubits, self.mu_target)

        # build role permutations with deterministic small-diameter repair
        self._sigma, self._tau, self._tau2 = self._build_role_permutations(
            B=self.blocks, Q=self.n_qubits, N=self.n_features, c=self.diam_coeff_c
        )

        # precompute U_M and E_b pairing stages
        self._um_stages = self._build_circulant_stages(self.n_qubits, self.mixer_shifts)
        self._eb_stages = self._build_circulant_stages(self.n_qubits, self.e_shifts)

    # -------------------- utilities --------------------
    @staticmethod
    def _walsh_hadamard(n: int) -> np.ndarray:
        # Sylvester construction; n must be power of two
        H = np.array([[1]], dtype=int)
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        return H

    def _build_low_coherence_mask(self, B: int, Q: int, mu_target: float) -> np.ndarray:
        # Select B rows of length Q with low mutual coherence deterministically.
        Hn = 1
        while Hn < max(Q, 2):
            Hn <<= 1
        H = self._walsh_hadamard(Hn)  # shape (Hn, Hn)
        # deterministic ordering (Walsh sequency-ish via bit-reversal)
        def bitrev(i: int, bits: int) -> int:
            r = 0
            for _ in range(bits):
                r = (r << 1) | (i & 1)
                i >>= 1
            return r
        order = [bitrev(i, int(np.log2(Hn))) for i in range(Hn)]
        candidates = H[order, :Q].astype(float)
        # normalize rows to unit norm for coherence test
        norms = np.linalg.norm(candidates, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        cand_unit = candidates / norms
        selected: List[int] = []
        for idx in range(cand_unit.shape[0]):
            if len(selected) == 0:
                selected.append(idx)
            else:
                c = cand_unit[idx]
                S = cand_unit[selected]
                coh = np.max(np.abs(S @ c))
                if coh <= mu_target:
                    selected.append(idx)
            if len(selected) >= B:
                break
        # fallback: chirp-like rows if needed
        if len(selected) < B:
            need = B - len(selected)
            extra = []
            for k in range(1, 4 * need + 1):
                row = np.sign(np.cos(2.0 * np.pi * (k * (np.arange(Q) ** 2) / max(1, Q) + 0.123)))
                row[row == 0] = 1.0
                extra.append(row)
            extra = np.array(extra)
            # greedily append from extra under coherence constraint
            ext_unit = extra / np.linalg.norm(extra, axis=1, keepdims=True)
            for idx in range(ext_unit.shape[0]):
                if len(selected) >= B:
                    break
                c = ext_unit[idx]
                if len(selected) == 0:
                    selected.append(cand_unit.shape[0] + idx)
                    cand_unit = np.vstack([cand_unit, c[None, :]])
                    candidates = np.vstack([candidates, extra[idx][None, :]])
                else:
                    S = cand_unit[selected]
                    coh = np.max(np.abs(S @ c))
                    if coh <= mu_target:
                        selected.append(cand_unit.shape[0])
                        cand_unit = np.vstack([cand_unit, c[None, :]])
                        candidates = np.vstack([candidates, extra[idx][None, :]])
        # if still short, tile deterministically
        if len(selected) < B:
            sel = selected.copy()
            while len(selected) < B and len(sel) > 0:
                selected.append(sel[len(selected) % len(sel)])
        M = candidates[selected[:B], :]
        # binarize strictly to {-1,+1}
        M = np.where(M >= 0.0, 1.0, -1.0)
        return M

    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _shift_sequence(self, T: int, role_seed: int) -> List[int]:
        # Deterministic small co-prime shifts modulo 79 for roles
        seq: List[int] = []
        s = 1 + 2 * role_seed  # distinct odd start per role
        while len(seq) < T:
            if self._gcd(s, 79) == 1:
                seq.append(s % 79)
            s += 2
        return seq

    def _compose_circulant(self, i: int, shifts: List[int]) -> int:
        # Shift on 0..78 modulo 79; fix 79
        if i == 79:
            return 79
        total = sum(shifts) % 79
        return (i + total) % 79

    def _build_role_permutations(
        self, B: int, Q: int, N: int, c: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Build permutations pi_{role,b}(q) = C_role((q+b) mod 80), with repair loop on T until diameter bound satisfied.
        # Three roles with distinct shift sets via distinct seeds.
        T = 2
        T_max = 20
        while True:
            S_sigma = self._shift_sequence(T, role_seed=0)
            S_tau = self._shift_sequence(T, role_seed=1)
            S_tau2 = self._shift_sequence(T, role_seed=2)

            def C_role(idx: int, role: str) -> int:
                if role == "sigma":
                    return self._compose_circulant(idx, S_sigma)
                if role == "tau":
                    return self._compose_circulant(idx, S_tau)
                return self._compose_circulant(idx, S_tau2)

            # build full 80-slot permutations per block and role
            pi_sigma_full = np.zeros((B, N), dtype=int)
            pi_tau_full = np.zeros((B, N), dtype=int)
            pi_tau2_full = np.zeros((B, N), dtype=int)
            for b in range(B):
                for slot in range(N):
                    base = (slot + b) % N
                    pi_sigma_full[b, slot] = C_role(base, "sigma")
                    pi_tau_full[b, slot] = C_role(base, "tau")
                    pi_tau2_full[b, slot] = C_role(base, "tau2")

            # compute permutation-action graph diameter
            D = self._compute_diameter(pi_sigma_full, pi_tau_full, pi_tau2_full)
            if D <= c * B or T >= T_max:
                # project to Q wires by taking first Q slots for each block
                sigma = pi_sigma_full[:, :Q].copy()
                tau = pi_tau_full[:, :Q].copy()
                tau2 = pi_tau2_full[:, :Q].copy()
                return sigma, tau, tau2
            T += 1

    @staticmethod
    def _compute_diameter(pi_sigma: np.ndarray, pi_tau: np.ndarray, pi_tau2: np.ndarray) -> int:
        # Graph on 80 nodes; edges between features that appear at same slot across roles within a block,
        # and between block b role r to block b+1 role r' at same slot.
        B, N = pi_sigma.shape
        adj = [set() for _ in range(N)]
        roles = [pi_sigma, pi_tau, pi_tau2]
        # within-block, cross-role edges
        for b in range(B):
            for s in range(N):
                vals = [r[b, s] for r in roles]
                for i in range(3):
                    for j in range(i + 1, 3):
                        a, c = int(vals[i]), int(vals[j])
                        if a != c:
                            adj[a].add(c)
                            adj[c].add(a)
        # across adjacent blocks, all role pairs at same slot
        for b in range(B - 1):
            for s in range(N):
                for a_src in roles:
                    i = int(a_src[b, s])
                    for a_dst in roles:
                        j = int(a_dst[b + 1, s])
                        if i != j:
                            adj[i].add(j)
                            adj[j].add(i)
        # BFS diameter
        def bfs(start: int) -> int:
            dist = [-1] * N
            q = [start]
            dist[start] = 0
            head = 0
            while head < len(q):
                u = q[head]
                head += 1
                for v in adj[u]:
                    if dist[v] == -1:
                        dist[v] = dist[u] + 1
                        q.append(v)
            return max([d for d in dist if d >= 0] or [0])
        D = 0
        for v in range(N):
            D = max(D, bfs(v))
        return D

    @staticmethod
    def _build_circulant_stages(Q: int, shifts: List[int]) -> List[List[Tuple[int, int]]]:
        # For each shift s, build a disjoint matching of pairs (i, (i+s) mod Q)
        stages: List[List[Tuple[int, int]]] = []
        if Q <= 1:
            return stages
        for s in shifts:
            used = [False] * Q
            pairs: List[Tuple[int, int]] = []
            for i in range(Q):
                if used[i]:
                    continue
                j = (i + s) % Q
                if i == j or used[j]:
                    continue
                pairs.append((i, j))
                used[i] = used[j] = True
            if pairs:
                stages.append(pairs)
        return stages

    def _apply_E_b(self, b: int) -> None:
        if self.e_mixer == "identity" or self.n_qubits <= 1:
            return
        if self.e_mixer == "brickwork":
            # classic brickwork: alternating nearest-neighbor CNOTs
            for parity in (0, 1):
                for i in range(parity, self.n_qubits - 1, 2):
                    ctrl, tgt = (i, i + 1) if ((b + parity) % 2 == 0) else (i + 1, i)
                    qml.CNOT(wires=[ctrl, tgt])
            return
        # circulant expander using precomputed stages
        orient = (b % 2 == 0)
        for pairs in self._eb_stages:
            for (i, j) in pairs:
                if orient:
                    qml.CNOT(wires=[i, j])
                else:
                    qml.CNOT(wires=[j, i])
            orient = not orient

    def _apply_U_M(self, b: int, adjoint: bool = False) -> None:
        if self.n_qubits <= 1:
            return
        stages = self._um_stages[::-1] if adjoint else self._um_stages
        orient = (b % 2 == 0)
        for pairs in stages:
            for (i, j) in pairs:
                if orient:
                    qml.CNOT(wires=[i, j])
                else:
                    qml.CNOT(wires=[j, i])
            orient = not orient

    # -------------------- main feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the v15.2 feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        if Q <= 0:
            return
        # prepare feature vector with robust rescalers (frozen). Defaults are identity.
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size < self.n_features:
            xin = np.pad(x, (0, self.n_features - x.size), mode="wrap")
        else:
            xin = x[: self.n_features]
        xr = self._s_test_vec * self._r_vec * xin

        for b in range(self.blocks):
            # H sandwich with small-budget E_b
            for q in range(Q):
                qml.Hadamard(wires=q)
            self._apply_E_b(b)
            for q in range(Q):
                qml.Hadamard(wires=q)

            # A_{b,q}(theta_sigma)
            s_block = self._s_sigma[b]
            for q in range(Q):
                feat = int(self._sigma[b, q])
                theta = self.kappa * self.gamma_sigma * s_block * self._M[b, q] * float(xr[feat])
                if ((b + q) % 2) == 0:
                    qml.RX(phi=theta, wires=q)
                else:
                    qml.RY(phi=theta, wires=q)

            # First phase RZ with tau
            s_block_tau = self._s_tau[b]
            for q in range(Q):
                feat = int(self._tau[b, q])
                phi = self.kappa * self.gamma_tau * s_block_tau * self._M[b, q] * float(xr[feat])
                qml.RZ(phi=phi, wires=q)

            # U_M^\dagger
            self._apply_U_M(b, adjoint=True)

            # Second phase RZ with tau2
            s_block_tau2 = self._s_tau2[b]
            for q in range(Q):
                feat = int(self._tau2[b, q])
                phi2 = self.kappa * self.gamma_tau2 * s_block_tau2 * self._M[b, q] * float(xr[feat])
                qml.RZ(phi=phi2, wires=q)

            # U_M
            self._apply_U_M(b, adjoint=False)
