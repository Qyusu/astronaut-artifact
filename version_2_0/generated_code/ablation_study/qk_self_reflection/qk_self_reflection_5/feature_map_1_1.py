import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Dict


class MuSCATCEFeatureMap(BaseFeatureMap):
    """MuSCAT-CE: Multi-Scale Contrast Axis-Twirl with Commutator Echo feature map.

    Design highlights:
    - Multi-scale local differences (D_s), Laplacians (L_s), smoothed gradients (G_s)
      with s in {1,2,4}.
    - Deterministic wire permutation per layer (virtual, via index mapping), dilated CZ entanglers,
      and a commutator-echo micro-layer using overlapping local CZ chains.
    - Rotation angles are linear in the input x and are range-normalized to prevent saturation.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of layers L. Default 6.
        alpha0 (float, optional): base amplitude for the RY pre-rotation. Default 0.9*pi.
        beta0 (float, optional): base amplitude for multi-scale axis-twirl rotations. Default 0.5*pi.
        gamma0 (float, optional): base amplitude for commutator-echo micro-layer. Default 0.25*pi.

    Notes:
        - The implementation is independent of n_qubits and scales to any device size.
        - No measurements are performed; only state preparation is implemented.
        - Optional supervised/class-aware projections can be injected externally by
          pre-multiplying x before passing to feature_map.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 6,
        alpha0: float = None,
        beta0: float = None,
        gamma0: float = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        # base amplitude scalars with safe defaults (angles kept <= pi by normalization)
        self.alpha0: float = float(0.9 * np.pi) if alpha0 is None else float(alpha0)
        self.beta0: float = float(0.5 * np.pi) if beta0 is None else float(beta0)
        self.gamma0: float = float(0.25 * np.pi) if gamma0 is None else float(gamma0)
        # scale weights per stride s
        self._w_s: Dict[int, float] = {1: 1.0, 2: 1.15, 4: 1.3}
        # multi-scale set and operators per scale
        self._scales: List[int] = [1, 2, 4]
        # cosine frequency set (deterministic spectral rows)
        self._K: List[int] = [0, 1, 2, 4, 8, 16]
        # cache for cosine rows per input dimension d
        self._cos_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    # --------------------
    # Utility: layer scheduling and wiring
    # --------------------
    def _layer_wire_order(self, l: int, n: int) -> List[int]:
        """Deterministic permutation P_l: rotate by stride r_l and reverse on odd layers.
        Implemented as virtual reindexing (no SWAP gates).
        """
        if n <= 1:
            return list(range(n))
        r_l = 1 + (l % (n - 1))
        base = list(range(n))
        # left rotate by r_l
        order = base[r_l:] + base[:r_l]
        if (l % 2) == 1:
            order = list(reversed(order))
        return order

    def _dilated_pairs(self, order: List[int], step: int) -> List[Tuple[int, int]]:
        """Create unique CZ pairs with a dilated chord step on a ring.
        """
        n = len(order)
        if n < 2:
            return []
        step = step % n
        if step == 0:
            step = 1
        pairs_set = set()
        for i in range(n):
            j = (i + step) % n
            a, b = order[i], order[j]
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            pairs_set.add(key)
        pairs = sorted(list(pairs_set))
        return pairs

    def _E_loc_pairs(self, order: List[int]) -> List[Tuple[int, int]]:
        """Overlapping local CZ chains: windows width w=5, stride 2 on a ring.
        Reduced automatically if n < 5.
        """
        n = len(order)
        if n < 2:
            return []
        w = min(5, n)
        stride = 2 if n >= 3 else 1
        pairs_set = set()
        for s in range(0, n, stride):
            for k in range(w - 1):
                i = (s + k) % n
                j = (s + k + 1) % n
                a, b = order[i], order[j]
                if a == b:
                    continue
                key = (a, b) if a < b else (b, a)
                pairs_set.add(key)
        pairs = sorted(list(pairs_set))
        return pairs

    # --------------------
    # Utility: spectral rows cache (cosine rows and normalization bounds)
    # --------------------
    def _ensure_cos_cache(self, d: int) -> None:
        if d in self._cos_cache:
            return
        # cos_table[k_idx, i] = cos(2*pi*k*i/d)
        cos_table = np.zeros((len(self._K), d), dtype=float)
        l2 = np.zeros((len(self._K),), dtype=float)
        l1_over_l2 = np.zeros((len(self._K),), dtype=float)
        two_pi_over_d = 2.0 * np.pi / float(d)
        for idx, k in enumerate(self._K):
            row = np.cos(two_pi_over_d * k * np.arange(d))
            norm2 = np.linalg.norm(row) + 1e-12
            cos_table[idx] = row
            l2[idx] = norm2
            l1_over_l2[idx] = (np.sum(np.abs(row)) / norm2)
        self._cos_cache[d] = (cos_table, l1_over_l2 * l2)  # store (table, denom = l1(r_hat)*||r||_2)

    def _cos_normed(self, x: np.ndarray) -> np.ndarray:
        """Return normalized cosine inner-products over K, each in [-1, 1]."""
        d = int(x.shape[0])
        self._ensure_cos_cache(d)
        cos_table, denom = self._cos_cache[d]
        dots = cos_table @ x
        # denom = ||r||_2 * L1(r_hat) ensures bound in [-1,1]
        vals = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0.0)
        return vals  # shape (len(K),)

    # --------------------
    # Utility: local row evaluators (all return values in [-1,1])
    # --------------------
    @staticmethod
    def _mod(i: int, d: int) -> int:
        return int(i % d)

    @staticmethod
    def _D_s(x: np.ndarray, p: int, s: int) -> float:
        d = x.shape[0]
        return float(x[p] - x[(p - s) % d])  # in [-1,1]

    @staticmethod
    def _L_s(x: np.ndarray, p: int, s: int) -> float:
        d = x.shape[0]
        val = float(x[(p + s) % d] - 2.0 * x[p] + x[(p - s) % d])
        return val / 2.0  # in [-1,1]

    @staticmethod
    def _G_s(x: np.ndarray, p: int, s: int) -> float:
        d = x.shape[0]
        v = 0.25 * (x[(p - 1) % d] - x[(p - 1 - s) % d])
        v += 0.50 * (x[p] - x[(p - s) % d])
        v += 0.25 * (x[(p + 1) % d] - x[(p + 1 - s) % d])
        return float(v)  # in [-1,1]

    @staticmethod
    def _triad_centered(x: np.ndarray, p: int) -> float:
        d = x.shape[0]
        # smooth local average around p, centered and scaled to [-1,1]
        avg = 0.25 * x[(p - 1) % d] + 0.5 * x[p] + 0.25 * x[(p + 1) % d]
        return float(2.0 * (avg - 0.5))

    # --------------------
    # Utility: feature tiling (deterministic coverage of all d features)
    # --------------------
    @staticmethod
    def _tile_index(l: int, slot: int, d: int, n: int) -> int:
        """Map layer l and wire slot to a feature index in [0, d).
        r_{l,q} = (offset_l + q * ceil(d/n) + s_l) mod d, with s_l = l mod ceil(d/n)
        """
        if d <= 0:
            return 0
        chunk = int(np.ceil(d / max(1, n)))
        s_l = l % max(1, chunk)
        offset_l = (l * chunk) % d
        idx = (offset_l + slot * chunk + s_l) % d
        return int(idx)

    # --------------------
    # Angle schedules
    # --------------------
    def _alpha_l(self, l: int) -> float:
        return self.alpha0 * (1.0 + 0.12 * float(l))

    def _beta_s_l(self, s: int, l: int) -> float:
        return self.beta0 * self._w_s.get(int(s), 1.0) * (1.0 + 0.12 * float(l))

    def _gamma_l(self, l: int) -> float:
        return self.gamma0 * (1.0 + 0.12 * float(l))

    # --------------------
    # Gates: entanglers
    # --------------------
    @staticmethod
    def _apply_cz_pairs(pairs: List[Tuple[int, int]]) -> None:
        for a, b in pairs:
            qml.CZ(wires=[a, b])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the MuSCAT-CE feature map.
        The input data is a sample vector x with shape (d,) and values in [0,1].
        """
        # ensure numpy array
        x = np.asarray(x, dtype=float)
        d = int(x.shape[0])
        n = int(self.n_qubits)
        if n <= 0:
            return

        # Precompute cosine features (normalized to [-1,1]) for this x
        cos_vals = self._cos_normed(x)  # shape (len(K),)
        mean_cos_all = float(np.mean(cos_vals)) if cos_vals.size > 0 else 0.0
        # subset for echo micro-layer (use mid/high frequencies if available)
        echo_cos_subset = []
        for k in [2, 8]:
            if k in self._K:
                idx = self._K.index(k)
                echo_cos_subset.append(cos_vals[idx])
        mean_cos_echo = float(np.mean(echo_cos_subset)) if len(echo_cos_subset) > 0 else mean_cos_all

        # Layer loop
        for l in range(self.n_layers):
            # virtual permutation P_l
            order = self._layer_wire_order(l=l, n=n)

            # RY pre-rotation with multi-component linear feature per wire (W^(l))
            alpha_l = self._alpha_l(l)
            for slot, wire in enumerate(order):
                p = self._tile_index(l=l, slot=slot, d=d, n=n)
                # combine centered triad with global cosine projection
                tri = self._triad_centered(x, p)
                y_val = 0.6 * tri + 0.4 * mean_cos_all
                theta = alpha_l * y_val
                qml.RY(phi=theta, wires=wire)

            # Multi-scale axis-twirl rotations (efficiently realized as direct RX/RY)
            # For each s in {1,2,4} apply three contrast forms: D, L, G
            for s in self._scales:
                beta_l = self._beta_s_l(s=s, l=l)
                for slot, wire in enumerate(order):
                    p = self._tile_index(l=l, slot=slot, d=d, n=n)
                    # D_s
                    vD = self._D_s(x, p, s)
                    # L_s
                    vL = self._L_s(x, p, s)
                    # G_s
                    vG = self._G_s(x, p, s)

                    # axis assignment per scale: s=1 -> X, s=2 -> Y, s=4 -> alternate by parity
                    if s == 1:
                        # apply RX with three sub-layers
                        qml.RX(phi=beta_l * vD, wires=wire)
                        qml.RX(phi=beta_l * vL, wires=wire)
                        qml.RX(phi=beta_l * vG, wires=wire)
                    elif s == 2:
                        qml.RY(phi=beta_l * vD, wires=wire)
                        qml.RY(phi=beta_l * vL, wires=wire)
                        qml.RY(phi=beta_l * vG, wires=wire)
                    else:  # s == 4
                        if (slot % 2) == 0:
                            qml.RX(phi=beta_l * vD, wires=wire)
                            qml.RX(phi=beta_l * vL, wires=wire)
                            qml.RX(phi=beta_l * vG, wires=wire)
                        else:
                            qml.RY(phi=beta_l * vD, wires=wire)
                            qml.RY(phi=beta_l * vL, wires=wire)
                            qml.RY(phi=beta_l * vG, wires=wire)

            # Commutator-echo micro-layer C_echo^{(l)}
            # E_loc · (⊗ R_ξ(Θ_e)) · E_loc
            E_pairs = self._E_loc_pairs(order)
            self._apply_cz_pairs(E_pairs)
            gamma_l = self._gamma_l(l)
            # choose axis ξ alternating per layer
            use_rx = (l % 2) == 0
            for slot, wire in enumerate(order):
                p = self._tile_index(l=l, slot=slot, d=d, n=n)
                val_local = self._D_s(x, p, 1)  # local contrast
                val_echo = 0.5 * val_local + 0.5 * mean_cos_echo
                theta_e = gamma_l * val_echo
                if use_rx:
                    qml.RX(phi=theta_e, wires=wire)
                else:
                    qml.RY(phi=theta_e, wires=wire)
            self._apply_cz_pairs(E_pairs)

            # Dilated CZ entanglers with step sizes {ceil(n/2), ceil(n/3), ceil(n/4)} cycling
            steps = [int(np.ceil(n / 2.0)), int(np.ceil(n / 3.0)), int(np.ceil(n / 4.0))]
            step = steps[l % len(steps)] if len(steps) > 0 else 1
            dilated_pairs = self._dilated_pairs(order, step)
            self._apply_cz_pairs(dilated_pairs)

        # End of feature map (no measurements)
