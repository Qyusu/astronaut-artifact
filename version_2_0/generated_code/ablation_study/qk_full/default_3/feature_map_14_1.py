import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Optional, List, Tuple


class CanonHISLCGSignV16FeatureMap(BaseFeatureMap):
    """Canon-HIS-LCG-Sign v16 feature map.

    Deterministic, audit-ready canonical map with linear encoding, parity compute–uncompute,
    and diffuser. Works for any qubit count Q; defaults tuned for Q=10.

    Args:
        n_qubits (int): number of qubits (Q)
        R_target (int, optional): target coverage rounds. Defaults to 2.
        gamma (float, optional): global encoding strength multiplier. Defaults to 1.0.
        alpha (int, optional): linear mapping coefficient for block index. Defaults to 11.
        beta (Optional[int], optional): linear mapping coefficient for qubit index. If None or
            degeneracy is detected, a coprime value to 80 is chosen deterministically. Defaults to None.
    """

    def __init__(self, n_qubits: int, R_target: int = 2, gamma: float = 1.0, alpha: int = 11, beta: Optional[int] = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.R_target: int = int(R_target)
        self.gamma: float = float(gamma)
        self.alpha: int = int(alpha)
        self.beta: Optional[int] = None if beta is None else int(beta)

        # fixed constants
        self.F: int = 80  # PCA feature length
        self.kappa: float = math.pi / 2.0
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        self.tones = (1.0, 1.0 / math.sqrt(2.0), 0.5, 1.0 / phi)
        self.use_sign_mask: bool = True  # sign mask enabled by default
        self.hadamard_size: int = 128
        self._H128: np.ndarray = self._hadamard_matrix(self.hadamard_size)

        # role offsets (deterministic, well-spaced)
        self.o_sigma: int = 0
        self.o_tau: int = 27
        self.o_tau2: int = 57

        # block count B (coverage)
        self.B: int = int(math.ceil(self.R_target * self.F / max(1, self.n_qubits)))

        # choose beta deterministically with diagnostics; optionally apply permutation repair
        self.beta = self._select_beta(self.beta)
        self.permutation: Optional[List[int]] = None
        # if still flagged, apply Repair B (LCG permutation)
        _, flagged = self._degeneracy_metrics(self.beta, permutation=None)
        if flagged:
            self.permutation = self._lcg_permutation(self.F, a=21, c=1)

    # =============== public API ===============
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Canon-HIS-LCG-Sign v16 feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # safety: ensure 1D and correct length (modulo if needed)
        x = np.asarray(x).reshape(-1)
        F = self.F  # designed for 80; modulo F if different length provided

        Q = self.n_qubits
        if Q <= 0:
            return

        for b in range(self.B):
            s_b = self.tones[b % len(self.tones)]

            # Upload block: A_{b,q} followed by RZ (tau)
            for q in range(Q):
                sign = self._sign_for(b=b, q=q)
                base = self.kappa * self.gamma * s_b * sign

                i_sigma = self._feature_index(b=b, q=q, offset=self.o_sigma)
                angle_sigma = base * x[i_sigma % F]
                if (b + q) % 2 == 0:
                    qml.RX(phi=angle_sigma, wires=q)
                else:
                    qml.RY(phi=angle_sigma, wires=q)

                i_tau = self._feature_index(b=b, q=q, offset=self.o_tau)
                angle_tau = base * x[i_tau % F]
                qml.RZ(phi=angle_tau, wires=q)

            # Parity mixer U_M (compute)
            self._um_layer()

            # Diagonal phase in mixed basis (tau2)
            for q in range(Q):
                sign = self._sign_for(b=b, q=q)
                base = self.kappa * self.gamma * s_b * sign
                i_tau2 = self._feature_index(b=b, q=q, offset=self.o_tau2)
                angle_tau2 = base * x[i_tau2 % F]
                qml.RZ(phi=angle_tau2, wires=q)

            # Uncompute parity
            self._um_layer()

            # Diffuser: H^{⊗Q} E_b H^{⊗Q}
            self._diffuser_layer(b=b)

    # =============== helpers ===============
    def _feature_index(self, b: int, q: int, offset: int) -> int:
        idx = (self.alpha * b + self.beta * q + offset) % self.F
        if self.permutation is not None:
            idx = self.permutation[idx]
        return int(idx)

    def _sign_for(self, b: int, q: int) -> float:
        if not self.use_sign_mask:
            return 1.0
        return float(self._H128[b % self.hadamard_size, q % self.hadamard_size])

    def _um_layer(self) -> None:
        # two-layer neighbor CNOT brickwork (self-inverse)
        Q = self.n_qubits
        # even layer: (0->1), (2->3), ...
        for i in range(0, max(0, Q - 1), 2):
            qml.CNOT(wires=[i, i + 1])
        # odd layer: (1->2), (3->4), ...
        for i in range(1, max(0, Q - 1), 2):
            qml.CNOT(wires=[i, i + 1])

    def _diffuser_layer(self, b: int) -> None:
        Q = self.n_qubits
        for w in range(Q):
            qml.Hadamard(wires=w)
        # E_b: alternating CZ brickwork with parity depending on b
        start = b % 2
        for i in range(start, max(0, Q - 1), 2):
            qml.CZ(wires=[i, i + 1])
        for w in range(Q):
            qml.Hadamard(wires=w)

    # =============== diagnostics & repairs ===============
    def _select_beta(self, beta_in: Optional[int]) -> int:
        # if provided beta is valid coprime, start with it; otherwise search
        if beta_in is not None and math.gcd(beta_in, self.F) == 1:
            # still test degeneracy; if flagged, fall back to argmin search
            _, flagged = self._degeneracy_metrics(beta_in, permutation=None)
            if not flagged:
                return int(beta_in)
        # enumerate coprime candidates
        candidates = [b for b in range(1, self.F) if math.gcd(b, self.F) == 1]
        best_beta = candidates[0]
        best_score = float("inf")
        for bval in candidates:
            score, _ = self._degeneracy_metrics(bval, permutation=None)
            if score < best_score:
                best_score = score
                best_beta = bval
        return int(best_beta)

    def _degeneracy_metrics(self, beta: int, permutation: Optional[List[int]]) -> Tuple[float, bool]:
        # compute visitation histograms V_r and partner-frequency P for role pairs
        F = self.F
        Q = self.n_qubits
        B = self.B

        # visit counts per role
        V_sigma = np.zeros(F, dtype=int)
        V_tau = np.zeros(F, dtype=int)
        V_tau2 = np.zeros(F, dtype=int)

        # partner frequency for pairs (sigma, tau), (sigma, tau2), (tau, tau2)
        P_st = np.zeros((F, F), dtype=int)
        P_su = np.zeros((F, F), dtype=int)
        P_tu = np.zeros((F, F), dtype=int)

        for b in range(B):
            for q in range(Q):
                i_s = (self.alpha * b + beta * q + self.o_sigma) % F
                i_t = (self.alpha * b + beta * q + self.o_tau) % F
                i_u = (self.alpha * b + beta * q + self.o_tau2) % F
                if permutation is not None:
                    i_s = permutation[i_s]
                    i_t = permutation[i_t]
                    i_u = permutation[i_u]

                V_sigma[i_s] += 1
                V_tau[i_t] += 1
                V_tau2[i_u] += 1

                a, b_ = (i_s, i_t) if i_s <= i_t else (i_t, i_s)
                P_st[a, b_] += 1
                a, b_ = (i_s, i_u) if i_s <= i_u else (i_u, i_s)
                P_su[a, b_] += 1
                a, b_ = (i_t, i_u) if i_t <= i_u else (i_u, i_t)
                P_tu[a, b_] += 1

        def _visit_ratio(v: np.ndarray) -> float:
            med = float(np.median(v))
            if med <= 0.0:
                med = 1.0
            return float(np.max(v)) / med

        def _pair_ratio(P: np.ndarray) -> float:
            # consider upper triangle including diagonal
            vals = P[np.triu_indices(F)]
            mean_val = float(np.mean(vals)) if vals.size > 0 else 1.0
            if mean_val <= 0.0:
                mean_val = 1.0
            return float(np.max(vals)) / mean_val

        r_vis = max(_visit_ratio(V_sigma), _visit_ratio(V_tau), _visit_ratio(V_tau2))
        r_pair = max(_pair_ratio(P_st), _pair_ratio(P_su), _pair_ratio(P_tu))
        score = max(r_vis, r_pair)
        # degeneracy flags
        flagged = (r_vis > 2.0) or (r_pair > 5.0)
        return score, flagged

    @staticmethod
    def _lcg_permutation(m: int, a: int, c: int) -> List[int]:
        # direct permutation mapping: pi[i] = (a*i + c) mod m; requires gcd(a, m) = 1
        return [int((a * i + c) % m) for i in range(m)]

    @staticmethod
    def _hadamard_matrix(n: int) -> np.ndarray:
        # Sylvester construction, returns +1/-1 entries
        assert (n & (n - 1)) == 0 and n > 0, "n must be a power of two"
        H = np.array([[1]], dtype=int)
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        return H
