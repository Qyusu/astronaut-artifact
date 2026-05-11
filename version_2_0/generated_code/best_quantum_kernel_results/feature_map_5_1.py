import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional
import pennylane as qml


class TriMix2PassQC3BExpander(BaseFeatureMap):
    """TriMix-2Pass-QC3B-Expander feature map (Resource-Explicit, Symmetry-Hardened, Compiler-Aware).

    Design summary:
    - Two-pass uploading of features with layer count L = 2 * ceil(F / Q), F=len(x), Q=n_qubits.
    - Per-layer block: H^⊗Q -> CZ expander mixer (d_exp rounds) -> optional 3-body MultiRZ (cadence K)
      -> pairwise ZZ entanglers (Pass A) -> basis dithering via S/S† -> local encoders (Pass-dependent).
    - Local encoders:
        Pass A: RX(alpha_a * x_j) then RZ(beta_a * (1+eps_A) * x_j)
        Pass B: RY(alpha_b * x_j) then RZ(beta_b * (1+eps_B) * x_j)
      with deterministic micro-dither eps palette tiled across layers/qubits.
    - Entanglers use deterministic linear angles of the (pass-local) feature assigned to each qubit.

    Args:
        n_qubits (int): number of qubits (Q).
        depth_expander (int, optional): mixer rounds per layer (d_exp). Defaults to 3.
        alpha_a (float, optional): RX coefficient for Pass A. Defaults to pi.
        beta_a (float, optional): RZ coefficient for Pass A. Defaults to 2*pi.
        alpha_b (float, optional): RY coefficient for Pass B. Defaults to pi/2.
        beta_b (float, optional): RZ coefficient for Pass B. Defaults to pi.
        gamma_pair (float, optional): pairwise ZZ (RZZ/MultiRZ-2) strength. Defaults to pi/2.
        gamma_triplet (float, optional): triplet MultiRZ-3 strength. Defaults to pi/4.
        triplet_cadence (int, optional): apply 3-body layer every K-th layer. Defaults to 3.
        mixer_shifts (Optional[Tuple[int, ...]], optional): per-round ring shifts for CZ matchings.
            If None, uses (1, 2, 3). Shift index is layer-rotated for diversity.
    """

    def __init__(
        self,
        n_qubits: int,
        depth_expander: int = 3,
        alpha_a: float = float(np.pi),
        beta_a: float = float(2.0 * np.pi),
        alpha_b: float = float(0.5 * np.pi),
        beta_b: float = float(np.pi),
        gamma_pair: float = float(0.5 * np.pi),
        gamma_triplet: float = float(0.25 * np.pi),
        triplet_cadence: int = 3,
        mixer_shifts: Optional[Tuple[int, ...]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth_expander: int = int(max(1, depth_expander))
        self.alpha_a: float = float(alpha_a)
        self.beta_a: float = float(beta_a)
        self.alpha_b: float = float(alpha_b)
        self.beta_b: float = float(beta_b)
        self.gamma_pair: float = float(gamma_pair)
        self.gamma_triplet: float = float(gamma_triplet)
        self.triplet_cadence: int = int(max(1, triplet_cadence))
        self.mixer_shifts: Tuple[int, ...] = mixer_shifts if mixer_shifts is not None else (1, 2, 3)

        # micro-dither palettes (deterministic, symmetry-hardened)
        self._eps_palette_a: Tuple[float, ...] = (1.0 / 64.0, -1.0 / 48.0, 1.0 / 32.0, -1.0 / 96.0)
        self._eps_palette_b: Tuple[float, ...] = tuple((-e for e in self._eps_palette_a[::-1]))

    def _layer_feature_values(self, x: np.ndarray, pass_offset: int, layer_in_pass: int) -> List[float]:
        """Map features to qubits for a given pass-layer.

        Args:
            x (np.ndarray): input feature vector (F,)
            pass_offset (int): 0 for Pass A, F for Pass B scheduling start (conceptual)
            layer_in_pass (int): layer index within the pass, starting at 0

        Returns:
            List[float]: feature value assigned to each qubit j in this pass-layer
        """
        Q = self.n_qubits
        F = int(x.shape[0])
        base = layer_in_pass * Q
        vals: List[float] = []
        for j in range(Q):
            idx = base + j
            vals.append(float(x[idx]) if idx < F else 0.0)
        return vals

    def _rotated_wires(self, layer_idx: int) -> List[int]:
        Q = self.n_qubits
        if Q == 0:
            return []
        shift = layer_idx % Q
        return [((j + shift) % Q) for j in range(Q)]

    def _matching_pairs_consecutive(self, wires: List[int]) -> List[Tuple[int, int]]:
        # Disjoint consecutive pairs: (w0,w1), (w2,w3), ...
        pairs: List[Tuple[int, int]] = []
        for k in range(0, len(wires) - 1, 2):
            pairs.append((wires[k], wires[k + 1]))
        return pairs

    def _matching_pairs_with_shift(self, Q: int, shift: int) -> List[Tuple[int, int]]:
        # Disjoint pairs (j, j+shift mod Q), greedy without reuse
        if Q <= 1:
            return []
        shift = shift % Q
        if shift == 0:
            shift = 1
        used = [False] * Q
        pairs: List[Tuple[int, int]] = []
        for j in range(Q):
            if used[j]:
                continue
            t = (j + shift) % Q
            if t == j or used[t]:
                continue
            pairs.append((j, t))
            used[j] = True
            used[t] = True
        return pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the TriMix-2Pass-QC3B-Expander feature map.
        The input data is a sample of MNIST image data compressed to 80 PCA features in [0,1].

        Args:
            x (np.ndarray): input data, shape typically (80,).
        """
        Q = int(self.n_qubits)
        if Q <= 0:
            return
        x = np.asarray(x, dtype=float)
        F = int(x.shape[0])
        layers_per_pass = int(np.ceil(F / max(1, Q)))
        total_layers = 2 * layers_per_pass

        for layer_idx in range(total_layers):
            is_pass_a = layer_idx < layers_per_pass
            layer_in_pass = layer_idx if is_pass_a else (layer_idx - layers_per_pass)

            # Feature assignment for this layer/pass
            feat_vals = self._layer_feature_values(x=x, pass_offset=(0 if is_pass_a else F), layer_in_pass=layer_in_pass)

            # H^⊗Q
            for w in range(Q):
                qml.Hadamard(wires=w)

            # Expander-style CZ mixers: d_exp rounds with rotating shifts
            for r in range(self.depth_expander):
                shift = (self.mixer_shifts[r % len(self.mixer_shifts)] + layer_idx) % Q if Q > 0 else 0
                if shift == 0 and Q > 1:
                    shift = 1
                for (u, v) in self._matching_pairs_with_shift(Q=Q, shift=shift):
                    qml.CZ(wires=[u, v])

            # 3-body MultiRZ on cadence K
            if (layer_idx % self.triplet_cadence) == 0 and Q >= 3:
                rotated = self._rotated_wires(layer_idx=layer_idx)
                # disjoint triplets from rotated order
                for k in range(0, Q - (Q % 3), 3):
                    a, b, c = rotated[k], rotated[k + 1], rotated[k + 2]
                    xa, xb, xc = feat_vals[a], feat_vals[b], feat_vals[c]
                    # deterministic sign pattern toggled by layer parity
                    if ((layer_idx + k) % 2) == 0:
                        s1, s2, s3 = 1.0, -1.0, 1.0
                    else:
                        s1, s2, s3 = 1.0, 1.0, -1.0
                    theta_abc = self.gamma_triplet * (s1 * xa + s2 * xb + s3 * xc)
                    if theta_abc != 0.0:
                        qml.MultiRZ(theta=theta_abc, wires=[a, b, c])

            # Pairwise ZZ entanglers (Pass A only) as a single perfect matching per layer
            if is_pass_a and Q >= 2:
                rotated = self._rotated_wires(layer_idx=layer_idx)
                pairs = self._matching_pairs_consecutive(rotated)
                for e_idx, (u, v) in enumerate(pairs):
                    xu, xv = feat_vals[u], feat_vals[v]
                    # alternate (+,+) and (+,-) across pair index for diversity
                    if (e_idx + layer_idx) % 2 == 0:
                        su, sv = 1.0, 1.0
                    else:
                        su, sv = 1.0, -1.0
                    phi_uv = self.gamma_pair * (su * xu + sv * xv)
                    if phi_uv != 0.0:
                        # RZZ via 2-qubit MultiRZ(theta)
                        qml.MultiRZ(theta=phi_uv, wires=[u, v])

            # Basis dithering D_ℓ via S/S† pattern
            for j in range(Q):
                t = (layer_idx + j) % 3
                if t == 0:
                    qml.S(wires=j)
                elif t == 1:
                    qml.adjoint(qml.S)(wires=j)
                # t == 2 -> identity

            # Local encoders E_ℓ(x)
            if is_pass_a:
                # Pass A: RX then RZ with epsilon A
                for j in range(Q):
                    xj = feat_vals[j]
                    if xj != 0.0:
                        qml.RX(phi=self.alpha_a * xj, wires=j)
                        eps = self._eps_palette_a[(layer_idx + j) % len(self._eps_palette_a)]
                        qml.RZ(phi=self.beta_a * (1.0 + eps) * xj, wires=j)
                    else:
                        # still apply with zero to keep circuit structure stable if desired
                        qml.RX(phi=0.0, wires=j)
                        qml.RZ(phi=0.0, wires=j)
            else:
                # Pass B: RY then RZ with epsilon B
                for j in range(Q):
                    xj = feat_vals[j]
                    if xj != 0.0:
                        qml.RY(phi=self.alpha_b * xj, wires=j)
                        eps = self._eps_palette_b[(layer_idx + j) % len(self._eps_palette_b)]
                        qml.RZ(phi=self.beta_b * (1.0 + eps) * xj, wires=j)
                    else:
                        qml.RY(phi=0.0, wires=j)
                        qml.RZ(phi=0.0, wires=j)
