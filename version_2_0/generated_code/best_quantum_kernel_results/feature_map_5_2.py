import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional
import pennylane as qml


class TriMix2PassDBHexa(BaseFeatureMap):
    """TriMix-2Pass-DB-Hexa feature map.

    Two-pass upload with expander mixers, hexa-axis pairwise couplings, and
    constructive triplet covers. Angles are deterministic linear functions of x.

    Args:
        n_qubits (int): number of qubits Q.
        depth_expander (int, optional): mixer (CZ) rounds per layer. Defaults to 3.
        alpha_a (float, optional): RX coefficient for Pass A. Defaults to pi.
        beta_a (float, optional): RZ coefficient for Pass A. Defaults to 2*pi.
        alpha_b (float, optional): RY coefficient for Pass B. Defaults to pi/2.
        beta_b (float, optional): RZ coefficient for Pass B. Defaults to pi.
        gamma_pair_a (float, optional): pairwise strength for block A (narrow axes cycle). Defaults to pi/2.
        gamma_pair_b (float, optional): pairwise strength for block B (hexa axes). Defaults to pi/3.
        gamma_triplet (float, optional): 3-body strength. Defaults to 0.6*pi.
        triplet_cadence (int, optional): apply triplet block every K-th layer. Defaults to 3.
        schedule_mode (str, optional): 'cover' for sliding-chain triplet cover, 'disjoint' for vertex-disjoint.
            Defaults to 'cover'.
        mixer_shifts (Optional[Tuple[int, ...]], optional): per-round ring shifts for CZ matchings.
            Defaults to (1, 2, 3).
        cover_density (float, optional): in cover mode, fraction in (0,1] of Q sliding triplets used per triplet layer.
            Defaults to 1.0.
    """

    def __init__(
        self,
        n_qubits: int,
        depth_expander: int = 3,
        alpha_a: float = float(np.pi),
        beta_a: float = float(2.0 * np.pi),
        alpha_b: float = float(0.5 * np.pi),
        beta_b: float = float(np.pi),
        gamma_pair_a: float = float(0.5 * np.pi),
        gamma_pair_b: float = float(np.pi / 3.0),
        gamma_triplet: float = float(0.6 * np.pi),
        triplet_cadence: int = 3,
        schedule_mode: str = "cover",
        mixer_shifts: Optional[Tuple[int, ...]] = None,
        cover_density: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.depth_expander: int = int(max(1, depth_expander))
        self.alpha_a: float = float(alpha_a)
        self.beta_a: float = float(beta_a)
        self.alpha_b: float = float(alpha_b)
        self.beta_b: float = float(beta_b)
        self.gamma_pair_a: float = float(gamma_pair_a)
        self.gamma_pair_b: float = float(gamma_pair_b)
        self.gamma_triplet: float = float(gamma_triplet)
        self.triplet_cadence: int = int(max(1, triplet_cadence))
        self.schedule_mode: str = schedule_mode if schedule_mode in {"cover", "disjoint"} else "cover"
        self.mixer_shifts: Tuple[int, ...] = mixer_shifts if mixer_shifts is not None else (1, 2, 3)
        self.cover_density: float = float(np.clip(cover_density, 1e-9, 1.0))

        # deterministic micro-dither palettes
        self._eps_palette_a: Tuple[float, ...] = (1.0 / 64.0, -1.0 / 48.0, 1.0 / 32.0, -1.0 / 96.0)
        self._eps_palette_b: Tuple[float, ...] = tuple((-e for e in self._eps_palette_a[::-1]))

        # hexa-axis cycle for two-body couplings
        self._hexa_axes: Tuple[Tuple[str, str], ...] = (
            ("Z", "Z"),
            ("X", "X"),
            ("Y", "Y"),
            ("X", "Y"),
            ("Y", "Z"),
            ("Z", "X"),
        )

    # ---------- helpers ----------
    def _layer_feature_values(self, x: np.ndarray, layer_in_pass: int) -> List[float]:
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
        pairs: List[Tuple[int, int]] = []
        for k in range(0, len(wires) - 1, 2):
            pairs.append((wires[k], wires[k + 1]))
        return pairs

    def _matching_pairs_with_shift(self, Q: int, shift: int) -> List[Tuple[int, int]]:
        if Q <= 1:
            return []
        s = shift % Q
        if s == 0:
            s = 1
        used = [False] * Q
        pairs: List[Tuple[int, int]] = []
        for j in range(Q):
            if used[j]:
                continue
            t = (j + s) % Q
            if t == j or used[t]:
                continue
            pairs.append((j, t))
            used[j] = True
            used[t] = True
        return pairs

    def _pre_basis(self, axis: str, wire: int) -> None:
        if axis == "X":
            qml.Hadamard(wires=wire)
        elif axis == "Y":
            qml.S(wires=wire)
            qml.Hadamard(wires=wire)
        # Z -> identity

    def _post_basis(self, axis: str, wire: int) -> None:
        if axis == "X":
            qml.Hadamard(wires=wire)
        elif axis == "Y":
            qml.Hadamard(wires=wire)
            qml.adjoint(qml.S)(wires=wire)
        # Z -> identity

    def _two_body_rotation(self, u: int, v: int, theta: float, axes: Tuple[str, str]) -> None:
        ax_u, ax_v = axes
        self._pre_basis(ax_u, u)
        self._pre_basis(ax_v, v)
        qml.MultiRZ(theta=theta, wires=[u, v])
        self._post_basis(ax_v, v)
        self._post_basis(ax_u, u)

    # ---------- main circuit ----------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for TriMix-2Pass-DB-Hexa.

        Args:
            x (np.ndarray): input data, shape typically (80,), values in [0,1].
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

            # Assign features to qubits for this layer
            feat_vals = self._layer_feature_values(x=x, layer_in_pass=layer_in_pass)

            # H^⊗Q
            for w in range(Q):
                qml.Hadamard(wires=w)

            # Expander CZ mixers: d rounds with rotating shifts
            for r in range(self.depth_expander):
                shift = (self.mixer_shifts[r % len(self.mixer_shifts)] + layer_idx) % max(Q, 1)
                if shift == 0 and Q > 1:
                    shift = 1
                for (u, v) in self._matching_pairs_with_shift(Q=Q, shift=shift):
                    qml.CZ(wires=[u, v])

            # 3-body MultiRZ on cadence
            if (layer_idx % self.triplet_cadence) == 0 and Q >= 3:
                if self.schedule_mode == "cover":
                    # Sliding-chain cover, optionally thinned by cover_density
                    k_trip = int(np.ceil(self.cover_density * Q))
                    step = max(1, Q // max(1, k_trip))
                    start0 = layer_idx % step
                    count = 0
                    s = start0
                    while count < k_trip and count < Q:
                        a = s % Q
                        b = (a + 1) % Q
                        c = (a + 2) % Q
                        xa, xb, xc = feat_vals[a], feat_vals[b], feat_vals[c]
                        pat = (layer_idx + a) % 4
                        if pat == 0:
                            s1, s2, s3 = 1.0, 1.0, 1.0
                        elif pat == 1:
                            s1, s2, s3 = 1.0, -1.0, 1.0
                        elif pat == 2:
                            s1, s2, s3 = 1.0, 1.0, -1.0
                        else:
                            s1, s2, s3 = 1.0, -1.0, -1.0
                        phi_abc = self.gamma_triplet * (s1 * xa + s2 * xb + s3 * xc)
                        if phi_abc != 0.0:
                            qml.MultiRZ(theta=phi_abc, wires=[a, b, c])
                        s += step
                        count += 1
                else:
                    # Vertex-disjoint triplets in rotated order
                    rotated = self._rotated_wires(layer_idx=layer_idx)
                    for k in range(0, Q - (Q % 3), 3):
                        a, b, c = rotated[k], rotated[k + 1], rotated[k + 2]
                        xa, xb, xc = feat_vals[a], feat_vals[b], feat_vals[c]
                        if ((layer_idx + k) % 2) == 0:
                            s1, s2, s3 = 1.0, -1.0, 1.0
                        else:
                            s1, s2, s3 = 1.0, 1.0, -1.0
                        phi_abc = self.gamma_triplet * (s1 * xa + s2 * xb + s3 * xc)
                        if phi_abc != 0.0:
                            qml.MultiRZ(theta=phi_abc, wires=[a, b, c])

            # Pairwise block A (narrow axis cycle): one perfect matching from rotated order
            if Q >= 2:
                rotated = self._rotated_wires(layer_idx=layer_idx)
                pairs_a = self._matching_pairs_consecutive(rotated)
                for e_idx, (u, v) in enumerate(pairs_a):
                    xu, xv = feat_vals[u], feat_vals[v]
                    # signs alternate with edge and layer
                    su, sv = (1.0, 1.0) if ((e_idx + layer_idx) % 2 == 0) else (1.0, -1.0)
                    theta = self.gamma_pair_a * (su * xu + sv * xv)
                    # Axis cycle: ZZ -> XX -> YY -> ...
                    ax_cycle = (("Z", "Z"), ("X", "X"), ("Y", "Y"))
                    axes = ax_cycle[(e_idx + layer_idx) % len(ax_cycle)]
                    if theta != 0.0:
                        self._two_body_rotation(u=u, v=v, theta=theta, axes=axes)

            # Pairwise block B (hexa-axis cycle) using a different matching (shifted ring)
            if Q >= 2:
                shift_b = (1 + layer_idx) % max(Q, 1)
                if shift_b == 0 and Q > 1:
                    shift_b = 1
                pairs_b = self._matching_pairs_with_shift(Q=Q, shift=shift_b)
                for e_idx, (u, v) in enumerate(pairs_b):
                    xu, xv = feat_vals[u], feat_vals[v]
                    su, sv = (1.0, 1.0) if ((e_idx + 2 * layer_idx) % 3 != 0) else (1.0, -1.0)
                    theta = self.gamma_pair_b * (su * xu + sv * xv)
                    axes = self._hexa_axes[(e_idx + layer_idx) % len(self._hexa_axes)]
                    if theta != 0.0:
                        self._two_body_rotation(u=u, v=v, theta=theta, axes=axes)

            # Basis dithering D_ell via S / S† pattern
            for j in range(Q):
                t = (layer_idx + 2 * j) % 3
                if t == 0:
                    qml.S(wires=j)
                elif t == 1:
                    qml.adjoint(qml.S)(wires=j)
                # t==2: identity

            # Local encoders E_ell(x)
            if is_pass_a:
                for j in range(Q):
                    xj = float(feat_vals[j])
                    qml.RX(phi=self.alpha_a * xj, wires=j)
                    eps = self._eps_palette_a[(layer_idx + j) % len(self._eps_palette_a)]
                    qml.RZ(phi=self.beta_a * (1.0 + eps) * xj, wires=j)
            else:
                for j in range(Q):
                    xj = float(feat_vals[j])
                    qml.RY(phi=self.alpha_b * xj, wires=j)
                    eps = self._eps_palette_b[(layer_idx + j) % len(self._eps_palette_b)]
                    qml.RZ(phi=self.beta_b * (1.0 + eps) * xj, wires=j)
