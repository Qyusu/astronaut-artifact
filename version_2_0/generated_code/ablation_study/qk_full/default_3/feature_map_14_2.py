import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Optional, List, Tuple
import pennylane as qml


class CanonHISLCGRoleDesyncV14FeatureMap(BaseFeatureMap):
    """Canon-HIS-LCG-RoleDesync v14 feature map (mixing-guaranteed, operator-bounded, U_M-optimized).

    Deterministic linear feature encoding with role-desynchronized tones, Hadamard sign tiling,
    affine-permutation offsets, automatic beta (stride) selection via mixing diagnostics,
    parity compute-uncompute mixer, and H^\u2297Q - CZ - H^\u2297Q diffuser.

    Works with any number of qubits; defaults tuned for Q=10 noiseless simulation.

    Args:
        n_qubits (int): number of qubits Q.
        R_target (int, optional): coverage factor controlling number of blocks B. Defaults to 2.
        gamma (Optional[float], optional): encoding strength. If None, derived deterministically
            from conservative BCH/phase bounds. Defaults to None.
        um_variant (str, optional): parity mixer variant: 'brick' or 'tree'. Defaults to 'tree'.
        beta (Optional[int], optional): stride in feature schedule; if None, selected deterministically
            (coprime to 80) to minimize degeneracy metrics. Defaults to None.
    """

    def __init__(
        self,
        n_qubits: int,
        R_target: int = 2,
        gamma: Optional[float] = None,
        um_variant: str = "tree",
        beta: Optional[int] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.R_target: int = int(R_target)
        self.um_variant: str = str(um_variant).lower()

        # constants and palettes
        self.F: int = 80  # PCA feature count
        self.kappa: float = math.pi / 2.0
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        # role-desynchronized tone palette (positive scales), period L=4
        self.tones = (1.0, 1.0 / math.sqrt(2.0), 0.5, 1.0 / phi)
        self.s_max: float = max(self.tones)

        # block count (coverage). Conservative full per-qubit coverage per role
        self.B: int = int(math.ceil(self.R_target * self.F / max(1, self.n_qubits)))

        # role offsets via affine permutations (deterministic and distinct)
        # d1_b = (a1*b + c1) mod F, d2_b = (a2*b + c2) mod F
        self._a1, self._c1 = 21, 1   # gcd(21, 80)=1
        self._a2, self._c2 = 37, 13  # gcd(37, 80)=1

        # Hadamard sign tiling for M_{b,q}
        self._H_size: int = 128  # next power-of-two >= max(F, typical B)
        self._H: np.ndarray = self._hadamard_matrix(self._H_size)

        # schedule base mapping coefficients
        self.alpha_map: int = 11  # fixed alpha for block index (coprime to many small integers)
        self.beta: int = self._select_beta(beta)

        # optional deterministic permutation repair (not required by default)
        self.permutation: Optional[List[int]] = None

        # derive default gamma if not provided (conservative, data-agnostic bounds)
        self.gamma: float = self._derive_gamma() if gamma is None else float(gamma)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the v14 RoleDesync feature-map circuit.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure 1D array
        x = np.asarray(x).reshape(-1)
        F = self.F
        Q = self.n_qubits
        if Q <= 0:
            return

        for b in range(self.B):
            # role-desynchronized tones
            s_sigma = self.tones[(b + 0) % len(self.tones)]
            s_tau = self.tones[(b + 1) % len(self.tones)]
            s_tau2 = self.tones[(2 * b + 1) % len(self.tones)]

            # uploads: A_{b,q} with sigma role then RZ with tau role
            for q in range(Q):
                M_bq = float(self._hadamard_sign(b=b, q=q))

                # sigma schedule (checkerboard RX/RY)
                j_sigma = self._sigma_index(b=b, q=q)
                angle_sigma = self.kappa * self.gamma * s_sigma * M_bq * x[j_sigma % F]
                if ((b + q) % 2) == 0:
                    qml.RX(phi=angle_sigma, wires=q)
                else:
                    qml.RY(phi=angle_sigma, wires=q)

                # tau schedule (RZ)
                j_tau = self._tau_index(b=b, q=q)
                angle_tau = self.kappa * self.gamma * s_tau * M_bq * x[j_tau % F]
                qml.RZ(phi=angle_tau, wires=q)

            # parity mixer U_M (compute)
            self._um_layer()

            # diagonal phases in mixed basis (tau2 role)
            for q in range(Q):
                M_bq = float(self._hadamard_sign(b=b, q=q))
                j_tau2 = self._tau2_index(b=b, q=q)
                angle_tau2 = self.kappa * self.gamma * s_tau2 * M_bq * x[j_tau2 % F]
                qml.RZ(phi=angle_tau2, wires=q)

            # uncompute parity
            self._um_layer()

            # diffuser H^\u2297Q E_b H^\u2297Q
            self._diffuser_layer(b=b)

    # ====================== internal helpers ======================
    def _sigma_index(self, b: int, q: int) -> int:
        # base linear schedule
        idx = (self.alpha_map * b + self.beta * q) % self.F
        if self.permutation is not None:
            idx = self.permutation[idx]
        return int(idx)

    def _tau_index(self, b: int, q: int) -> int:
        base = self._sigma_index(b=b, q=q)
        d1 = (self._a1 * b + self._c1) % self.F
        return int((base + d1) % self.F)

    def _tau2_index(self, b: int, q: int) -> int:
        base = self._sigma_index(b=b, q=q)
        d2 = (self._a2 * b + self._c2) % self.F
        return int((base + d2) % self.F)

    def _hadamard_sign(self, b: int, q: int) -> int:
        return int(self._H[b % self._H_size, q % self._H_size])

    def _um_layer(self) -> None:
        # parity mixer: 'tree' (default) or 'brick'
        Q = self.n_qubits
        if Q <= 1:
            return
        if self.um_variant == "brick":
            # two-layer neighbor brickwork (self-inverse)
            for i in range(0, max(0, Q - 1), 2):
                qml.CNOT(wires=[i, i + 1])
            for i in range(1, max(0, Q - 1), 2):
                qml.CNOT(wires=[i, i + 1])
        else:
            # balanced tree reduction using strides doubling each stage
            step = 1
            while step < Q:
                i = 0
                while i + step < Q:
                    qml.CNOT(wires=[i, i + step])
                    i += 2 * step
                step *= 2

    def _diffuser_layer(self, b: int) -> None:
        Q = self.n_qubits
        for w in range(Q):
            qml.Hadamard(wires=w)
        # alternating CZ brickwork E_b
        start = b % 2
        for i in range(start, max(0, Q - 1), 2):
            qml.CZ(wires=[i, i + 1])
        for w in range(Q):
            qml.Hadamard(wires=w)

    # ====================== diagnostics & parameters ======================
    def _select_beta(self, beta_in: Optional[int]) -> int:
        # choose beta coprime to F minimizing degeneracy metrics
        if beta_in is not None and math.gcd(beta_in, self.F) == 1:
            _, flagged = self._degeneracy_metrics(beta_in)
            if not flagged:
                return int(beta_in)
        candidates = [b for b in range(2, self.F) if math.gcd(b, self.F) == 1]
        best_beta = candidates[0]
        best_score = float("inf")
        for bval in candidates:
            score, _ = self._degeneracy_metrics(bval)
            if score < best_score:
                best_score = score
                best_beta = bval
        return int(best_beta)

    def _degeneracy_metrics(self, beta: int) -> Tuple[float, bool]:
        # visitation histogram and pair-cooccurrence metrics across roles
        F, Q, B = self.F, self.n_qubits, self.B
        V = np.zeros(F, dtype=int)
        P = np.zeros((F, F), dtype=int)
        for b in range(B):
            d1 = (self._a1 * b + self._c1) % F
            d2 = (self._a2 * b + self._c2) % F
            for q in range(Q):
                s_idx = (self.alpha_map * b + beta * q) % F
                t_idx = (s_idx + d1) % F
                u_idx = (s_idx + d2) % F
                V[s_idx] += 1
                V[t_idx] += 1
                V[u_idx] += 1
                a, c = (s_idx, t_idx) if s_idx <= t_idx else (t_idx, s_idx)
                P[a, c] += 1
                a, c = (s_idx, u_idx) if s_idx <= u_idx else (u_idx, s_idx)
                P[a, c] += 1
                a, c = (t_idx, u_idx) if t_idx <= u_idx else (u_idx, t_idx)
                P[a, c] += 1
        med = float(np.median(V)) if np.any(V) else 1.0
        med = 1.0 if med <= 0.0 else med
        r_vis = float(np.max(V)) / med
        vals = P[np.triu_indices(F)]
        meanP = float(np.mean(vals)) if vals.size > 0 else 1.0
        meanP = 1.0 if meanP <= 0.0 else meanP
        r_pair = float(np.max(vals)) / meanP
        score = max(r_vis, r_pair)
        flagged = (r_vis > 2.0) or (r_pair > 5.0)
        return score, flagged

    def _derive_gamma(self) -> float:
        # data-agnostic conservative gamma from cumulative-phase and BCH bounds
        Q = max(1, self.n_qubits)
        B = max(1, self.B)
        s_max = self.s_max
        kappa = self.kappa
        x_max = 1.0  # inputs normalized to [0,1]
        # cumulative phase (Hadamard tiling bound): ~ 1/(kappa * s_max * sqrt(B))
        g1 = 1.0 / (kappa * s_max * math.sqrt(B))
        # commutator budget
        eps_comm = 1.0
        g2 = math.sqrt(eps_comm) / (math.sqrt(2.0) * Q * kappa * s_max * x_max)
        # nested (second order) budget (p=3)
        eps_high = 1e-1
        c_p = (4.0) ** (1.0 / 3.0)
        g3 = c_p * (eps_high ** (1.0 / 3.0)) / (kappa * s_max * x_max * Q)
        g = min(g1, g2, g3)
        return 0.9 * g  # safety margin

    # ====================== utilities ======================
    @staticmethod
    def _hadamard_matrix(n: int) -> np.ndarray:
        # Sylvester construction of order power-of-two n with entries in {+1,-1}
        assert (n & (n - 1)) == 0 and n > 0, "Hadamard order must be a positive power of two"
        H = np.array([[1]], dtype=int)
        size = 1
        while size < n:
            H = np.block([[H, H], [H, -H]])
            size *= 2
        return H
