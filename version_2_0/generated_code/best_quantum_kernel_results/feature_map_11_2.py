import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List, Tuple
import math


class EC3PrePostAffineExpanderV12(BaseFeatureMap):
    """EC3‑PrePost‑AffineExpander v1.2 feature map.

    - Modular/CRT-like data placement with circulant expander mixers.
    - Pre/Post alternation of EC3 pairwise encodings around the fixed mixer.
    - Deterministic linear encodings with conservative, high-performing defaults.

    Works for any number of qubits. Evaluated primarily on n_qubits=10.
    """

    def __init__(
        self,
        n_qubits: int,
        d: int = 3,
        theta_target: float = math.pi / 3.0,
        rho: float = 0.9,
        gamma: float = math.pi / 4.0,
        mixer_xx_angle: float = 0.6,
        fixed_phase: float = 0.22,
        use_global_H: bool = True,
        tri_color: bool = True,
        prepost_alternation: bool = True,
        x_max: float = 1.0,
    ) -> None:
        """Initialize EC3‑PrePost‑AffineExpander v1.2.

        Args:
            n_qubits (int): number of qubits.
            d (int): expander degree (count of circulant steps per layer). Default: 3.
            theta_target (float): target single-qubit angle scale Θ_target (rad). Default: π/3.
            rho (float): global safety multiplier for kappa (0<rho≤1). Default: 0.9.
            gamma (float): pairwise data coupling scale (rad). Default: π/4.
            mixer_xx_angle (float): mixer IsingXX angle (rad). Default: 0.6.
            fixed_phase (float): fixed expander ZZ phase (rad). Default: 0.22.
            use_global_H (bool): apply global H per layer. Default: True.
            tri_color (bool): enable tri-colour (ZZ/ZX/XZ) for EC3 pairs. Default: True.
            prepost_alternation (bool): alternate EC3 location around mixer. Default: True.
            x_max (float): assumed max of features |x_f| for scaling. Default: 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.d: int = int(d)
        self.theta_target: float = float(theta_target)
        self.rho: float = float(rho)
        self.gamma: float = float(gamma)
        self.mixer_xx_angle: float = float(mixer_xx_angle)
        self.fixed_phase: float = float(fixed_phase)
        self.use_global_H: bool = bool(use_global_H)
        self.tri_color: bool = bool(tri_color)
        self.prepost_alternation: bool = bool(prepost_alternation)
        self.x_max: float = max(float(x_max), 1e-12)

        # Derived, lazily initialized on first call
        self._F: Optional[int] = None
        self._L: Optional[int] = None
        self._kappa: Optional[np.ndarray] = None  # per-feature scale (here constant by default)
        self._A_cycle: Optional[List[int]] = None  # multiplicative residues modulo F
        self._r_step: Optional[int] = None  # rotation step for expander edge rotation
        self._base_steps: Optional[List[int]] = None  # base step set for expander (length d)

    # --------------------------- Helpers (deterministic) ---------------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
            
        return abs(a)

    def _units_mod_n_odd(self, n: int) -> List[int]:
        # odd integers in [1, n-1] coprime to n
        res = [a for a in range(1, n) if (a % 2 == 1 and self._gcd(a, n) == 1)]
        if not res:
            # fallback to any units
            res = [a for a in range(1, n) if self._gcd(a, n) == 1]
        return res

    def _choose_r_step(self, Q: int) -> int:
        # prefer small odd r coprime to Q
        for r in [3, 5, 7, 9, 11, 13]:
            if 1 <= r < Q and self._gcd(r, Q) == 1:
                return r
        for r in range(1, max(2, Q)):
            if self._gcd(r, Q) == 1:
                return r
        return 1

    def _choose_base_steps(self, Q: int, d: int) -> List[int]:
        # choose first d odd steps < Q
        steps = []
        for s in range(1, Q):
            if s % 2 == 1:
                steps.append(s)
            if len(steps) >= max(1, d):
                break
        if not steps:
            steps = [1]
        # ensure unique count d if possible
        return steps[: max(1, d)]

    def _layer_feature_indices(self, F: int, Q: int, L: int, layer: int, a_l: int, b_l: int) -> List[int]:
        # base_t(j) = ((layer*Q) + j) mod F; f_l(j) = (a_l * base_t(j) + b_l) mod F
        idxs: List[int] = []
        for j in range(Q):
            base_t = ((layer * Q) + j) % F
            fidx = (a_l * base_t + b_l) % F
            idxs.append(int(fidx))
        return idxs

    def _expander_edges_for_layer(self, Q: int, steps: List[int], r: int) -> List[Tuple[int, int]]:
        # circulant edges: (i, i + s + r mod Q) for each s in steps; deduplicate with i<j
        seen = set()
        edges: List[Tuple[int, int]] = []
        for s in steps:
            for i in range(Q):
                j = (i + s + r) % Q
                if i == j:
                    continue
                a, b = (i, j) if i < j else (j, i)
                if (a, b) not in seen:
                    seen.add((a, b))
                    edges.append((a, b))
        return edges

    def _calibrate_if_needed(self, x: np.ndarray) -> None:
        F = int(x.size)
        if self._F == F and self._kappa is not None and self._L is not None:
            return

        Q = self.n_qubits
        L = int(np.ceil(F / max(1, Q)))

        # per-feature scales (constant by default)
        kappa_val = self.rho * (self.theta_target / self.x_max)
        self._kappa = np.full((F,), float(kappa_val), dtype=float)

        # CRT-like scheduler components
        A_units = self._units_mod_n_odd(F)
        if len(A_units) < L:
            # extend by cycling deterministically
            reps = int(np.ceil(L / max(1, len(A_units))))
            A_units = (A_units * reps)[:L]
        else:
            A_units = A_units[:L]
        self._A_cycle = A_units

        # rotation step for circulant edge offset
        self._r_step = self._choose_r_step(Q)
        # base steps for expander degree
        self._base_steps = self._choose_base_steps(Q, self.d)

        self._F = F
        self._L = L

    # --------------------------- Gate building blocks ---------------------------
    def _apply_single_qubit_block(self, x: np.ndarray, idxs: List[int], layer: int) -> None:
        # Alternate RX/RY by layer; add an RZ phase per wire for diversity
        for q, f in enumerate(idxs):
            phi = self._kappa[f] * x[f]
            if layer % 2 == 0:
                qml.RX(phi=phi, wires=q)
            else:
                qml.RY(phi=phi, wires=q)
            qml.RZ(phi=0.5 * phi, wires=q)

    def _apply_ec3_pairwise(self, x: np.ndarray, idxs: List[int], layer: int) -> None:
        Q = self.n_qubits
        if Q < 2:
            return
        offset = layer % 2  # disjoint pair offset
        colour = layer % 3  # 0: ZZ, 1: ZX, 2: XZ
        for p, i in enumerate(range(offset, Q - 1, 2)):
            j = i + 1
            fi, fj = idxs[i], idxs[j]
            kpair = 0.5 * (self._kappa[fi] + self._kappa[fj])
            # alternate +/- combination
            sgn = -1.0 if (p % 2 == 1) else 1.0
            comb = x[fi] + sgn * x[fj]
            ang = self.gamma * kpair * comb

            if not self.tri_color or colour == 0:
                qml.IsingZZ(phi=ang, wires=[i, j])
            elif colour == 1:  # ZX via H on second
                qml.Hadamard(wires=j)
                qml.IsingZZ(phi=ang, wires=[i, j])
                qml.Hadamard(wires=j)
            else:  # XZ via H on first
                qml.Hadamard(wires=i)
                qml.IsingZZ(phi=ang, wires=[i, j])
                qml.Hadamard(wires=i)

    def _apply_expander_block(self, layer: int) -> None:
        Q = self.n_qubits
        if Q < 2:
            if self.use_global_H:
                for q in range(Q):
                    qml.Hadamard(wires=q)
            return
        r = (layer * int(self._r_step)) % Q
        edges = self._expander_edges_for_layer(Q=Q, steps=self._base_steps, r=r)
        # Fixed ZZ phases
        for (i, j) in edges:
            qml.IsingZZ(phi=self.fixed_phase, wires=[i, j])
        # Mixer XX
        for (i, j) in edges:
            qml.IsingXX(phi=self.mixer_xx_angle, wires=[i, j])
        if self.use_global_H:
            for q in range(Q):
                qml.Hadamard(wires=q)

    # -------------------------------- Main API --------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).ravel()
        self._calibrate_if_needed(x)

        F = self._F
        Q = self.n_qubits
        L = self._L

        # Layer loop with Pre/Post alternation around mixer
        for layer in range(L):
            a_l = int(self._A_cycle[layer % len(self._A_cycle)])
            b_l = int((layer * Q) % F)
            idxs = self._layer_feature_indices(F=F, Q=Q, L=L, layer=layer, a_l=a_l, b_l=b_l)

            if self.prepost_alternation and (layer % 2 == 0):
                # Pre: EC3, then single-qubit, then expander+mixer
                self._apply_ec3_pairwise(x=x, idxs=idxs, layer=layer)
                self._apply_single_qubit_block(x=x, idxs=idxs, layer=layer)
                self._apply_expander_block(layer=layer)
            else:
                # Pre: single-qubit, then expander+mixer, then Post: EC3
                self._apply_single_qubit_block(x=x, idxs=idxs, layer=layer)
                self._apply_expander_block(layer=layer)
                self._apply_ec3_pairwise(x=x, idxs=idxs, layer=layer)
