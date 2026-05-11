from typing import List, Tuple, Optional, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OV_SX_SplitLR_Lite_v3(BaseVQEAnsatz):
    """OV-SX-SplitLR-Lite v3: Budget-aware Split Low-Rank with robust Householder and
    shot-aware default scalings. Independent of qubit number (ring two-color matchings).

    Defaults aim for high accuracy at modest cost:
      - L = ceil(log2(N_s)) macro layers (N_s: spatial orbitals = n_qubits/2).
      - Start/end Z phases (tied across spins per orbital).
      - Same-spin ORF0 ring XY pre-layer.
      - OV seed between occupied and virtual orbitals with XY+ZZ.
      - Cross-spin XY ring layer.
      - Spin-scalar Jastrow (Z_a Z_b and Z singles) in a spin-complemented orbital basis
        (default: fixed per-orbital Hadamards). Trainable fFFT can be enabled.
      - Macro layers use split low-rank bilinear forms for XY and ZZ; ZZ uses a robust
        Householder map to ensure orthogonality of (x,y) to (u,v).

    No measurements are included.

    Args:
        device: QXMT device wrapper
        hamiltonian: MolecularHamiltonian
        layers_L: number of macro layers (default: ceil(log2(N_s)))
        use_start_end_z: include per-orbital Z at start and end (shared across spins)
        use_pre_orf0_xy: include same-spin pre-XY ring layer
        use_ov_seed: include OV seed layer using XY+ZZ (same spin)
        use_sx_cross: include cross-spin XY ring layer
        use_jastrow_pre: include Jastrow block before macro layers
        use_jastrow_post: include Jastrow block after macro layers
        trainable_ffft: if True, each Jastrow block uses N_s trainable angles for the
            spin-complemented orbital rotation; else a fixed Hadamard per orbital is used
        scale_xy: global scaling for XY-type angles (shot-aware default)
        scale_zz: global scaling for ZZ-type angles (shot-aware default)
        scale_cross: scaling for cross-spin XY layer
        scale_jastrow: scaling for Jastrow parameters
        scale_bins: scaling for bin ZZ entanglers
        start_end_scale: scaling for start/end Z phases
        use_bins: include two parity-entangler bins (ZZ phases) on the two color matchings
        house_eps_abs: epsilon clamp used in Householder normalization
        house_floor_n: softplus floor for vector norms to avoid collapse
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers_L: Optional[int] = None,
        use_start_end_z: bool = True,
        use_pre_orf0_xy: bool = True,
        use_ov_seed: bool = True,
        use_sx_cross: bool = True,
        use_jastrow_pre: bool = True,
        use_jastrow_post: bool = False,
        trainable_ffft: bool = False,
        scale_xy: float = 0.10,
        scale_zz: float = 0.08,
        scale_cross: float = 0.08,
        scale_jastrow: float = 0.05,
        scale_bins: float = 0.06,
        start_end_scale: float = 0.05,
        use_bins: bool = True,
        house_eps_abs: float = 1.0e-6,
        house_floor_n: float = 1.0e-4,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.N_s: int = max(1, self.n_qubits // 2)  # spatial orbitals
        self.N_e: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.use_start_end_z = bool(use_start_end_z)
        self.use_pre_orf0_xy = bool(use_pre_orf0_xy)
        self.use_ov_seed = bool(use_ov_seed)
        self.use_sx_cross = bool(use_sx_cross)
        self.use_jastrow_pre = bool(use_jastrow_pre)
        self.use_jastrow_post = bool(use_jastrow_post)
        self.trainable_ffft = bool(trainable_ffft)
        self.scale_xy = float(scale_xy)
        self.scale_zz = float(scale_zz)
        self.scale_cross = float(scale_cross)
        self.scale_jastrow = float(scale_jastrow)
        self.scale_bins = float(scale_bins)
        self.start_end_scale = float(start_end_scale)
        self.use_bins = bool(use_bins)
        self.house_eps_abs = float(house_eps_abs)
        self.house_floor_n = float(house_floor_n)

        # Macro layers
        self.L: int = int(layers_L) if layers_L is not None else max(1, int(math.ceil(math.log2(self.N_s))))

        # Precompute sparse edge sets (independent of qubit count)
        self.ring_edges: List[Tuple[int, int]] = self._build_ring_edges(self.N_s)
        self.color0_edges, self.color1_edges = self._build_two_color_matchings(self.N_s)
        self.M_OV: List[Tuple[int, int]] = self._build_ov_pairs(self.N_s, self.N_e)

        # Parameter counting
        n_params = 0
        if self.use_start_end_z:
            n_params += self.N_s  # start
        if self.use_pre_orf0_xy:
            n_params += len(self.ring_edges)  # ORF0 XY per edge
        if self.use_ov_seed:
            n_params += 2 * len(self.M_OV)  # theta_ov and phi_ov per OV pair
        if self.use_sx_cross:
            n_params += len(self.ring_edges)  # cross-spin XY per edge
        if self.use_jastrow_pre:
            if self.trainable_ffft:
                n_params += self.N_s  # per-orbital rotation angle
            n_params += 2 * self.N_s  # phi_k, psi_k
        if self.use_bins:
            n_params += 2  # gamma_bin1, gamma_bin2
        # Macro layers (per layer, per color): 2 base + (2N_s+2) XY + (2N_s+2) ZZ = 4N_s+6 + 2 = 4N_s+8
        n_params += self.L * 2 * (4 * self.N_s + 8)
        if self.use_jastrow_post:
            if self.trainable_ffft:
                n_params += self.N_s
            n_params += 2 * self.N_s
        if self.use_start_end_z:
            n_params += self.N_s  # end

        self.n_params = max(1, n_params)

    # ----------------------------
    # Wire helpers
    # ----------------------------
    def _wa(self, p: int) -> int:
        return 2 * p

    def _wb(self, p: int) -> int:
        return 2 * p + 1

    # ----------------------------
    # Graph builders
    # ----------------------------
    @staticmethod
    def _build_ring_edges(N_s: int) -> List[Tuple[int, int]]:
        if N_s < 2:
            return []
        edges: List[Tuple[int, int]] = []
        for i in range(N_s):
            j = (i + 1) % N_s
            if i < j:
                edges.append((i, j))
        return edges

    @staticmethod
    def _build_two_color_matchings(N_s: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        c0: List[Tuple[int, int]] = []
        c1: List[Tuple[int, int]] = []
        for i in range(0, N_s - 1, 2):
            c0.append((i, i + 1))
        for i in range(1, N_s - 1, 2):
            c1.append((i, i + 1))
        if N_s % 2 == 1 and N_s > 1:
            # wrap edge, avoid self-loop
            if 0 < N_s - 1:
                c1.append((0, N_s - 1))
        return c0, c1

    @staticmethod
    def _build_ov_pairs(N_s: int, N_e: int) -> List[Tuple[int, int]]:
        n_occ_spatial = max(0, min(N_s, N_e // 2))
        n_vir_spatial = max(0, N_s - n_occ_spatial)
        n_pairs = min(n_occ_spatial, n_vir_spatial)
        return [(o, n_occ_spatial + o) for o in range(n_pairs)]

    # ----------------------------
    # Math helpers (qml.numpy based)
    # ----------------------------
    @staticmethod
    def _softplus(x):
        return qml.numpy.log1p(qml.numpy.exp(x))

    @staticmethod
    def _softmax(logits):
        m = qml.numpy.max(logits)
        z = qml.numpy.exp(logits - m)
        return z / qml.numpy.sum(z)

    # ----------------------------
    # Orbital rotation for Jastrow (spin-complemented)
    # ----------------------------
    def _apply_orbital_rotation(self, angles: Optional[List[float]] = None) -> None:
        if angles is None:
            # fixed Hadamard per orbital
            for p in range(self.N_s):
                qml.Hadamard(wires=self._wa(p))
                qml.Hadamard(wires=self._wb(p))
        else:
            # trainable, identical angles for alpha/beta per orbital
            for p in range(self.N_s):
                th = angles[p]
                qml.Rot(phi=0.0, theta=th, omega=0.0, wires=self._wa(p))
                qml.Rot(phi=0.0, theta=th, omega=0.0, wires=self._wb(p))

    def _apply_orbital_rotation_dagger(self, angles: Optional[List[float]] = None) -> None:
        if angles is None:
            self._apply_orbital_rotation(None)
        else:
            for p in range(self.N_s):
                th = -angles[p]
                qml.Rot(phi=0.0, theta=th, omega=0.0, wires=self._wa(p))
                qml.Rot(phi=0.0, theta=th, omega=0.0, wires=self._wb(p))

    # ----------------------------
    # Jastrow block
    # ----------------------------
    def _jastrow_block(self, phi_list: List[float], psi_list: List[float], angles: Optional[List[float]]) -> None:
        self._apply_orbital_rotation(angles)
        for k in range(self.N_s):
            wa, wb = self._wa(k), self._wb(k)
            qml.IsingZZ(phi=2.0 * self.scale_jastrow * phi_list[k], wires=[wa, wb])
            qml.RZ(phi=2.0 * self.scale_jastrow * psi_list[k], wires=wa)
            qml.RZ(phi=2.0 * self.scale_jastrow * psi_list[k], wires=wb)
        self._apply_orbital_rotation_dagger(angles)

    # ----------------------------
    # HF preparation |HF>
    # ----------------------------
    def _prepare_hf(self) -> None:
        n_doubly = min(self.N_s, self.N_e // 2)
        rem = self.N_e - 2 * n_doubly
        for p in range(n_doubly):
            qml.X(wires=self._wa(p))
            qml.X(wires=self._wb(p))
        if rem == 1 and n_doubly < self.N_s:
            qml.X(wires=self._wa(n_doubly))

    # ----------------------------
    # Macro layer parameter decoding (split low-rank + Householder)
    # ----------------------------
    def _decode_xy_vectors(self, params, idx: int) -> Tuple[qml.numpy.ndarray, qml.numpy.ndarray, int]:
        # u = softplus(rho_u)+floor * softmax(dir_u); same for v
        N = self.N_s
        dir_u = params[idx : idx + N]
        idx += N
        dir_v = params[idx : idx + N]
        idx += N
        rho_u = params[idx]
        idx += 1
        rho_v = params[idx]
        idx += 1
        u = (self._softplus(rho_u) + self.house_floor_n) * self._softmax(dir_u)
        v = (self._softplus(rho_v) + self.house_floor_n) * self._softmax(dir_v)
        return u, v, idx

    def _decode_zz_householder(self, params, idx: int, u: qml.numpy.ndarray, v: qml.numpy.ndarray) -> Tuple[qml.numpy.ndarray, qml.numpy.ndarray, int]:
        # Build w from two parts with softplus-norm and softmax direction
        N = self.N_s
        dir_w1 = params[idx : idx + N]
        idx += N
        dir_w2 = params[idx : idx + N]
        idx += N
        rho_w1 = params[idx]
        idx += 1
        rho_w2 = params[idx]
        idx += 1
        w1 = (self._softplus(rho_w1) + self.house_floor_n) * self._softmax(dir_w1)
        w2 = (self._softplus(rho_w2) + self.house_floor_n) * self._softmax(dir_w2)
        U = qml.numpy.concatenate([u, v])
        W = qml.numpy.concatenate([w1, w2])
        denom = qml.numpy.sqrt(qml.numpy.sum(U * U) + (self.house_eps_abs ** 2))
        U_hat = U / denom
        proj = qml.numpy.sum(W * U_hat)
        Xvec = W - 2.0 * proj * U_hat
        x = Xvec[:N]
        y = Xvec[N:]
        return x, y, idx

    # ----------------------------
    # Circuit
    # ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        idx = 0
        self._prepare_hf()

        # Start Z layer
        if self.use_start_end_z:
            for p in range(self.N_s):
                th = self.start_end_scale * params[idx]
                idx += 1
                qml.RZ(phi=th, wires=self._wa(p))
                qml.RZ(phi=th, wires=self._wb(p))

        # ORF0: same-spin XY ring
        if self.use_pre_orf0_xy and len(self.ring_edges) > 0:
            for (p, q) in self.ring_edges:
                th = self.scale_xy * params[idx]
                idx += 1
                qml.IsingXY(phi=-2.0 * th, wires=[self._wa(p), self._wa(q)])
                qml.IsingXY(phi=-2.0 * th, wires=[self._wb(p), self._wb(q)])

        # OV seed: same-spin XY+ZZ on occupied-virtual pairs
        if self.use_ov_seed:
            for (o, v) in self.M_OV:
                th = self.scale_xy * params[idx]
                idx += 1
                ph = self.scale_zz * params[idx]
                idx += 1
                qml.IsingXY(phi=-2.0 * th, wires=[self._wa(o), self._wa(v)])
                qml.IsingXY(phi=-2.0 * th, wires=[self._wb(o), self._wb(v)])
                qml.IsingZZ(phi=0.5 * ph, wires=[self._wa(o), self._wa(v)])
                qml.IsingZZ(phi=0.5 * ph, wires=[self._wb(o), self._wb(v)])

        # Cross-spin XY ring (untied)
        if self.use_sx_cross and len(self.ring_edges) > 0:
            for (p, q) in self.ring_edges:
                et = self.scale_cross * params[idx]
                idx += 1
                qml.IsingXY(phi=-2.0 * et, wires=[self._wa(p), self._wb(q)])
                qml.IsingXY(phi=-2.0 * et, wires=[self._wb(p), self._wa(q)])

        # Jastrow pre
        if self.use_jastrow_pre:
            angles_ffft_pre: Optional[List[float]] = None
            if self.trainable_ffft:
                angles_ffft_pre = [params[idx + k] for k in range(self.N_s)]
                # Do not scale the fFFT angles; already modest by optimizer init
                idx += self.N_s
            phi_list = [params[idx + k] for k in range(self.N_s)]
            psi_list = [params[idx + self.N_s + k] for k in range(self.N_s)]
            idx += 2 * self.N_s
            self._jastrow_block(phi_list=phi_list, psi_list=psi_list, angles=angles_ffft_pre)

        # Parity-entangler bins (ZZ on matchings)
        if self.use_bins:
            if len(self.color0_edges) > 0:
                g1 = self.scale_bins * params[idx]
                idx += 1
                for (p, q) in self.color0_edges:
                    qml.IsingZZ(phi=g1, wires=[self._wa(p), self._wa(q)])
                    qml.IsingZZ(phi=g1, wires=[self._wb(p), self._wb(q)])
            else:
                # still consume parameter for determinism
                g1 = self.scale_bins * params[idx]
                idx += 1
            if len(self.color1_edges) > 0:
                g2 = self.scale_bins * params[idx]
                idx += 1
                for (p, q) in self.color1_edges:
                    qml.IsingZZ(phi=g2, wires=[self._wa(p), self._wa(q)])
                    qml.IsingZZ(phi=g2, wires=[self._wb(p), self._wb(q)])
            else:
                g2 = self.scale_bins * params[idx]
                idx += 1

        # Macro layers: per layer, two colors
        for _ in range(self.L):
            # Color 0
            # base offsets
            base_th = self.scale_xy * params[idx]
            idx += 1
            base_ph = self.scale_zz * params[idx]
            idx += 1
            u, v, idx = self._decode_xy_vectors(params, idx)
            x, y, idx = self._decode_zz_householder(params, idx, u, v)
            for (p, q) in self.color0_edges:
                th_pq = base_th + (u[p] * v[q] + u[q] * v[p])
                ph_pq = base_ph + (x[p] * y[q] + x[q] * y[p])
                qml.IsingXY(phi=-2.0 * th_pq, wires=[self._wa(p), self._wa(q)])
                qml.IsingXY(phi=-2.0 * th_pq, wires=[self._wb(p), self._wb(q)])
                qml.IsingZZ(phi=0.5 * ph_pq, wires=[self._wa(p), self._wa(q)])
                qml.IsingZZ(phi=0.5 * ph_pq, wires=[self._wb(p), self._wb(q)])

            # Color 1
            base_th = self.scale_xy * params[idx]
            idx += 1
            base_ph = self.scale_zz * params[idx]
            idx += 1
            u, v, idx = self._decode_xy_vectors(params, idx)
            x, y, idx = self._decode_zz_householder(params, idx, u, v)
            for (p, q) in self.color1_edges:
                th_pq = base_th + (u[p] * v[q] + u[q] * v[p])
                ph_pq = base_ph + (x[p] * y[q] + x[q] * y[p])
                qml.IsingXY(phi=-2.0 * th_pq, wires=[self._wa(p), self._wa(q)])
                qml.IsingXY(phi=-2.0 * th_pq, wires=[self._wb(p), self._wb(q)])
                qml.IsingZZ(phi=0.5 * ph_pq, wires=[self._wa(p), self._wa(q)])
                qml.IsingZZ(phi=0.5 * ph_pq, wires=[self._wb(p), self._wb(q)])

        # Jastrow post
        if self.use_jastrow_post:
            angles_ffft_post: Optional[List[float]] = None
            if self.trainable_ffft:
                angles_ffft_post = [params[idx + k] for k in range(self.N_s)]
                idx += self.N_s
            phi_list2 = [params[idx + k] for k in range(self.N_s)]
            psi_list2 = [params[idx + self.N_s + k] for k in range(self.N_s)]
            idx += 2 * self.N_s
            self._jastrow_block(phi_list=phi_list2, psi_list=psi_list2, angles=angles_ffft_post)

        # End Z layer
        if self.use_start_end_z:
            for p in range(self.N_s):
                th = self.start_end_scale * params[idx]
                idx += 1
                qml.RZ(phi=th, wires=self._wa(p))
                qml.RZ(phi=th, wires=self._wb(p))
