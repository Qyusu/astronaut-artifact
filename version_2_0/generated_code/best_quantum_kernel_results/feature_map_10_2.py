import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Optional, Dict, List, Tuple


class EC3XXAltAffineExpander(BaseFeatureMap):
    """EC3-XXAlt-AffineExpander feature map (deterministic schedules, reproducible, depth-scalable).

    - Number-of-qubits independent; works for any n_qubits.
    - Deterministic affine feature-to-qubit mapping using a prime modulus and primitive root schedule.
    - Two-pass single-qubit EC3 tri-color uploads and an XX-alternative data-dependent two-qubit block.
    - Data-independent mixers and entanglers for symmetry breaking.

    Args:
        n_qubits (int): number of qubits.
        n_layers (Optional[int], optional): number of layers L. If None, use L = 2*ceil(F/Q) dynamically.
        alpha_A (float, optional): single-qubit scale for Pass-A EC3 uploads.
        alpha_E (float, optional): single-qubit scale for Pass-E uploads.
        gamma_xx (float, optional): two-qubit IsingXX scale for XX-alt uploads.
        mix_angle (float, optional): small data-independent mixer angle per layer.
    """

    # fixed internal design choices
    _PASS_OFFSETS: Dict[str, int] = {"A": 0, "B": 1, "E": 2}  # distinct offsets for passes

    def __init__(
        self,
        n_qubits: int,
        n_layers: Optional[int] = None,
        alpha_A: float = 1.2,
        alpha_E: float = 0.9,
        gamma_xx: float = 0.8,
        mix_angle: float = 0.08,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers_user: Optional[int] = n_layers
        self.alpha_A: float = float(alpha_A)
        self.alpha_E: float = float(alpha_E)
        self.gamma_xx: float = float(gamma_xx)
        self.mix_angle: float = float(mix_angle)

        # caches per feature dimension F
        self._compiled: Dict[int, Dict[str, object]] = {}

    # ----------------- number theory helpers (deterministic schedules) -----------------
    def _is_prime(self, p: int) -> bool:
        if p <= 1:
            return False
        if p <= 3:
            return True
        if p % 2 == 0 or p % 3 == 0:
            return False
        i = 5
        while i * i <= p:
            if p % i == 0 or p % (i + 2) == 0:
                return False
        
            i += 6
        return True

    def _next_prime(self, n: int) -> int:
        p = max(2, n)
        while not self._is_prime(p):
            p += 1
        return p

    def _factorize(self, n: int) -> List[int]:
        fac: List[int] = []
        x = n
        d = 2
        while d * d <= x:
            if x % d == 0:
                fac.append(d)
                while x % d == 0:
                    x //= d
            d += 1 if d == 2 else 2  # skip even after 2
        if x > 1:
            fac.append(x)
        return fac

    def _primitive_root(self, p: int) -> int:
        # works for prime p
        if p == 2:
            return 1
        phi = p - 1
        factors = self._factorize(phi)
        for g in range(2, p):
            ok = True
            for q in factors:
                if pow(g, phi // q, p) == 1:
                    ok = False
                    break
            if ok:
                return g
        return 2  # fallback (should not happen for prime p)

    # ----------------- schedule builders -----------------
    def _pair_list(self, Q: int, step: int) -> List[Tuple[int, int]]:
        if Q <= 1:
            return []
        pairs: List[Tuple[int, int]] = []
        seen = set()
        for u in range(Q):
            v = (u + step) % Q
            if u == v:
                continue
            a, b = (u, v) if u < v else (v, u)
            if (a, b) not in seen:
                seen.add((a, b))
                pairs.append((a, b))
        return pairs

    def _build_maps(self, F: int, Q: int, L: int) -> Dict[str, List[List[int]]]:
        # prime modulus and primitive root schedule
        P = self._next_prime(max(F, 3))
        g = self._primitive_root(P)

        def pass_maps(pass_tag: str) -> List[List[int]]:
            offset = self._PASS_OFFSETS[pass_tag]
            maps: List[List[int]] = []
            for layer in range(1, L + 1):
                a = pow(g, layer + offset, P)
                b = (layer + offset) % P
                idxs: List[int] = []
                for j in range(Q):
                    base = (layer - 1) * Q + j
                    r = (a * (base % P) + b) % P
                    f = int(r % F) if F > 0 else 0
                    idxs.append(f)
                maps.append(idxs)
            return maps

        return {
            "maps_A": pass_maps("A"),  # for J^(A-EC3)
            "maps_B": pass_maps("B"),  # for J^(B-XX-alt)
            "maps_E": pass_maps("E"),  # for E_ℓ(x)
            "prime": P,
            "g": g,
        }

    def _ensure_compiled(self, F: int) -> None:
        if F in self._compiled:
            return
        Q = self.n_qubits
        L = int(self.n_layers_user) if self.n_layers_user is not None else 2 * math.ceil(F / max(1, Q))
        L = max(1, int(L))

        maps = self._build_maps(F=F, Q=Q, L=L)

        # deterministic data-independent mixers and entanglers per layer
        mix_angles: List[np.ndarray] = []
        C_pairs: List[List[Tuple[int, int]]] = []
        B_pairs: List[List[Tuple[int, int]]] = []
        D_pairs: List[List[Tuple[int, int]]] = []

        for layer in range(1, L + 1):
            # small single-qubit mixer angles per wire
            m = np.array([self.mix_angle * math.sin(0.37 * (layer + 1) * (w + 1)) for w in range(Q)], dtype=float)
            mix_angles.append(m)

            if Q <= 1:
                C_pairs.append([])
                B_pairs.append([])
                D_pairs.append([])
            else:
                step_c = 1 + ((2 * layer) % (Q - 1))
                step_b = 1 + ((3 * layer + 1) % (Q - 1))
                step_d = 1 + ((5 * layer + 2) % (Q - 1))
                C_pairs.append(self._pair_list(Q=Q, step=step_c))
                B_pairs.append(self._pair_list(Q=Q, step=step_b))
                D_pairs.append(self._pair_list(Q=Q, step=step_d))

        self._compiled[F] = {
            "L": L,
            "maps_A": maps["maps_A"],
            "maps_B": maps["maps_B"],
            "maps_E": maps["maps_E"],
            "mix": mix_angles,
            "C_pairs": C_pairs,
            "B_pairs": B_pairs,
            "D_pairs": D_pairs,
        }

    # ----------------- quantum circuit -----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the EC3-XXAlt-AffineExpander feature map circuit.

        Args:
            x (np.ndarray): input data shape is (F,), values in [0, 1].
        """
        x = np.asarray(x, dtype=float).ravel()
        F = int(x.size)
        Q = self.n_qubits

        self._ensure_compiled(F=F)
        comp = self._compiled[F]
        L: int = int(comp["L"])  # layers

        # axis colorings (EC3 tri-color) for passes A and E
        axes_A = (qml.RZ, qml.RX, qml.RY)
        axes_E = (qml.RX, qml.RY, qml.RZ)

        for layer in range(1, L + 1):
            # H^{\otimes Q}
            for w in range(Q):
                qml.Hadamard(wires=w)

            # M_ℓ: lightweight single-qubit mixer
            mix = comp["mix"][layer - 1]
            for w in range(Q):
                qml.RY(phi=float(mix[w]), wires=w)

            # C_ℓ: static entanglers (CZ ring-like with deterministic step)
            for (u, v) in comp["C_pairs"][layer - 1]:
                qml.CZ(wires=[u, v])

            # J^{(B-XX-alt)}_ℓ(x): data-dependent IsingXX over scheduled pairs using affine maps_B
            mapB: List[int] = comp["maps_B"][layer - 1]
            for (u, v) in comp["B_pairs"][layer - 1]:
                fu = mapB[u] if F > 0 else 0
                fv = mapB[v] if F > 0 else 0
                # alternate +/- combination to diversify linear forms
                sgn = 1 if ((u + 3 * v + layer) % 2 == 0) else -1
                phi_xx = self.gamma_xx * (float(x[fu] if F > 0 else 0.0) + sgn * float(x[fv] if F > 0 else 0.0))
                qml.IsingXX(phi=float(phi_xx), wires=[u, v])

            # J^{(A-EC3)}_ℓ(x): single-qubit tri-color uploads with maps_A
            mapA: List[int] = comp["maps_A"][layer - 1]
            for j in range(Q):
                f = mapA[j] if F > 0 else 0
                angle = self.alpha_A * float(x[f] if F > 0 else 0.0)
                color = (j + layer) % 3
                axes_A[color](phi=float(angle), wires=j)

            # D_ℓ: additional static entanglers (CZ with a different schedule)
            for (u, v) in comp["D_pairs"][layer - 1]:
                qml.CZ(wires=[u, v])

            # E_ℓ(x): second single-qubit upload with distinct axis schedule and maps_E
            mapE: List[int] = comp["maps_E"][layer - 1]
            for j in range(Q):
                f = mapE[j] if F > 0 else 0
                angle = self.alpha_E * float(x[f] if F > 0 else 0.0)
                color = (j + layer + 1) % 3
                axes_E[color](phi=float(angle), wires=j)
