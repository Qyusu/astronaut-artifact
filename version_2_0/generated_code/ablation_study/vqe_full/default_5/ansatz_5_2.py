from typing import List, Tuple, cast

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FSN_ONB_SU2_Echorho_AGP(BaseVQEAnsatz):
    """FSN‑Scheduled ONB‑Compiled SU(2)‑Scalar XY+Jastrow with Learnable Echo Ratios
    and Pair‑Logical Network (FSN‑ONB‑SU2‑Echoρ‑AGP).

    Layer structure per iteration ℓ:
      1) FSN-scheduled XY on spatial nearest neighbors (alpha and beta spins),
         with ONB-compressed amplitudes and learnable per-bin echo ratios ρ.
      2) SU(2)-scalar diagonal Jastrow exp(i λ_d (n_p-1)(n_q-1)) grouped by distance bins +
         on-site pairing phase exp(i η (n_p-1)^2).
      3) Pair-logical network using DoubleExcitation on distance-binned spatial pairs.

    Defaults scale with system size to remain practical and accurate by design.

    Args:
        device (BaseDevice): Device wrapper.
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian (only get_* used).
        n_layers (int | None): number of layers L. Default: 2 (M<=8) else 3.
        D_bins (int | None): number of distance/position bins D. Default: 2 (M<=8) else 3.
        r_xy (int | None): number of XY ONB modes. Default: min(6, ceil(0.2*M)).
        pair_cap_per_bin (int | None): cap of spatial pairs per bin for diagonal and pair network.
            Default: min(4*M, 200).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int | None = None,
        D_bins: int | None = None,
        r_xy: int | None = None,
        pair_cap_per_bin: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (strictly via allowed getters)
        n_qubits = int(self.hamiltonian.get_n_qubits())
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_elec = int(self.hamiltonian.get_electrons())
        if n_elec <= 0:
            n_elec = int(self.hamiltonian.get_electrons())
        n_elec = max(0, min(n_elec, n_qubits))

        self.n_qubits = n_qubits
        self.wires = list(range(self.n_qubits))

        # Spatial orbitals and spin rails (interleaved mapping assumption)
        M = max(1, n_qubits // 2)
        self.M = M
        self.alpha = [2 * p for p in range(M) if 2 * p < n_qubits]
        self.beta = [2 * p + 1 for p in range(M) if 2 * p + 1 < n_qubits]
        M_effective = min(len(self.alpha), len(self.beta))
        if M_effective <= 0:
            M_effective = len(self.alpha) + len(self.beta)
        self.M_eff = max(1, M_effective)

        # Defaults
        if n_layers is None:
            n_layers = 2 if self.M_eff <= 8 else 3
        if D_bins is None:
            D_bins = 2 if self.M_eff <= 8 else 3
        if r_xy is None:
            r_xy = max(1, min(6, math.ceil(0.2 * self.M_eff)))
        if pair_cap_per_bin is None:
            pair_cap_per_bin = min(4 * self.M_eff, 200)

        self.n_layers = int(n_layers)
        self.D_bins = int(D_bins)
        self.r_xy = int(r_xy)
        self.pair_cap_per_bin = int(pair_cap_per_bin)

        # FSN schedule: T = M-1 brickwork of adjacent spatial pairs (no explicit swaps here)
        def fsn_schedule(Ms: int) -> List[List[Tuple[int, int]]]:
            if Ms <= 1:
                return []
            sched: List[List[Tuple[int, int]]] = []
            for t in range(Ms - 1):
                offset = t % 2
                stage = [(u, u + 1) for u in range(offset, Ms - 1, 2)]
                sched.append(stage)
            return sched

        self.fsn: List[List[Tuple[int, int]]] = fsn_schedule(self.M_eff)
        # Unique adjacent spatial pairs for XY
        xy_pairs: List[Tuple[int, int]] = []
        seen = set()
        for stage in self.fsn:
            for (u, v) in stage:
                key = (min(u, v), max(u, v))
                if key not in seen:
                    seen.add(key)
                    xy_pairs.append(key)
        self.xy_pairs = xy_pairs  # size E = M_eff-1 (if M_eff>1)
        E = len(self.xy_pairs)

        # Position-binned indices for XY deltas and rhos (distribute edges along chain)
        # This keeps XY per-bin parameters useful even though distance=1 for all adjacent pairs.
        def xy_pos_bin(edge_index: int) -> int:
            if E <= 0 or self.D_bins <= 1:
                return 0
            return min(self.D_bins - 1, (edge_index * self.D_bins) // max(1, E))

        self.xy_pair_bins = [xy_pos_bin(e) for e in range(E)]

        # XY ONB weights over adjacent edges: cosine modes along position index m
        # w_j(e) = cos( (j+1) * pi * (m+0.5) / M_eff ), normalized to max|w|=1
        if E > 0:
            mpos = np.array([min(u, v) for (u, v) in self.xy_pairs], dtype=float)
            denom = float(self.M_eff)
            w_list = []
            for j in range(self.r_xy):
                mode = np.cos((j + 1) * np.pi * (mpos + 0.5) / max(1.0, denom))
                m = float(np.max(np.abs(mode)))
                if m > 0:
                    mode = mode / m
                w_list.append(mode)
            self.w_xy = qml.numpy.array(np.stack(w_list, axis=0))  # (r_xy, E)
        else:
            self.w_xy = qml.numpy.zeros((self.r_xy, 0))

        # Distance binning function for spatial pairs
        def dist_bin(p: int, q: int) -> int:
            d = abs(int(q) - int(p))
            if self.M_eff <= 1 or self.D_bins <= 1:
                return 0
            # uniform over [1, M_eff-1]
            b = (d - 1) * self.D_bins // max(1, self.M_eff - 1)
            return int(min(self.D_bins - 1, max(0, b)))

        # Diagonal Jastrow pairs by distance bins (with cap per bin)
        self.diag_pairs_by_bin: List[List[Tuple[int, int]]] = [[] for _ in range(self.D_bins)]
        for p in range(self.M_eff):
            for q in range(p + 1, self.M_eff):
                b = dist_bin(p, q)
                self.diag_pairs_by_bin[b].append((p, q))
        for b in range(self.D_bins):
            sel = self.diag_pairs_by_bin[b]
            if len(sel) > self.pair_cap_per_bin:
                stride = max(1, len(sel) // self.pair_cap_per_bin)
                sel = sel[::stride][: self.pair_cap_per_bin]
            self.diag_pairs_by_bin[b] = sel

        # Pair-logical network pairs by bins: representative disjoint pairs per bin distance
        self.swap_pairs_by_bin: List[List[Tuple[int, int]]] = [[] for _ in range(self.D_bins)]
        for b in range(self.D_bins):
            # representative distance near bin center
            if self.D_bins > 0 and self.M_eff > 1:
                d_mid = int(round((b + 0.5) * (self.M_eff - 1) / self.D_bins))
                d_mid = max(1, d_mid)
            else:
                d_mid = 1
            pairs: List[Tuple[int, int]] = []
            for offset in [0, 1]:
                p = offset
                while p + d_mid < self.M_eff:
                    pairs.append((p, p + d_mid))
                    p += 2
            if len(pairs) > self.pair_cap_per_bin:
                stride = max(1, len(pairs) // self.pair_cap_per_bin)
                pairs = pairs[::stride][: self.pair_cap_per_bin]
            self.swap_pairs_by_bin[b] = pairs

        # Parameter count per layer:
        # phi_xy[r_xy] + delta_xy[D] + rho_bins[D] + lambda_bins[D] + eta + kappa_bins[D]
        per_layer = self.r_xy + 4 * self.D_bins + 1
        self.n_params = self.n_layers * per_layer

        # Hartree-Fock state init (fill lowest spin-orbitals)
        hf = np.zeros((self.n_qubits,), dtype=int)
        if n_elec > 0:
            hf[:n_elec] = 1
        self.hf_state = hf

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the FSN-ONB-SU2-Echoρ-AGP circuit.

        Parameter order per layer:
            [ phi_xy (r_xy), delta_xy (D), rho_bins (D), lambda_bins (D), eta (1), kappa_bins (D) ]
        """
        # HF reference
        qml.BasisState(state=self.hf_state, wires=self.wires)

        if self.n_layers <= 0:
            return None

        E = len(self.xy_pairs)
        idx = 0
        for _L in range(self.n_layers):
            phi_xy = params[idx : idx + self.r_xy]
            idx += self.r_xy
            delta_xy = params[idx : idx + self.D_bins]
            idx += self.D_bins
            rho_bins = params[idx : idx + self.D_bins]
            idx += self.D_bins
            lambda_bins = params[idx : idx + self.D_bins]
            idx += self.D_bins
            eta = params[idx]
            idx += 1
            kappa_bins = params[idx : idx + self.D_bins]
            idx += self.D_bins

            # 1) FSN-scheduled XY with DAH-style echo using per-bin rho
            if E > 0:
                # theta_eff for each adjacent edge
                # t_eff[e] = sum_j phi_j * w_j(e) + delta_xy[bin_pos(e)]
                t_eff = qml.numpy.tensordot(self.w_xy.T, phi_xy, axes=1) if self.r_xy > 0 else qml.numpy.zeros((E,))
                if self.D_bins > 0:
                    db = qml.numpy.array([delta_xy[self.xy_pair_bins[e]] for e in range(E)])
                    t_eff = t_eff + db
                for e_idx, (u, v) in enumerate(self.xy_pairs):
                    # wires for alpha/beta
                    if u < len(self.alpha) and v < len(self.alpha):
                        ua = self.alpha[u]
                        ub = self.beta[u] if u < len(self.beta) else None
                        va = self.alpha[v]
                        vb = self.beta[v] if v < len(self.beta) else None
                    else:
                        # fallback indexing if incomplete rails
                        ua = 2 * u if 2 * u < self.n_qubits else None
                        va = 2 * v if 2 * v < self.n_qubits else None
                        ub = 2 * u + 1 if 2 * u + 1 < self.n_qubits else None
                        vb = 2 * v + 1 if 2 * v + 1 < self.n_qubits else None

                    theta = t_eff[e_idx]
                    bpos = self.xy_pair_bins[e_idx] if self.D_bins > 0 else 0
                    zeta = rho_bins[bpos] * theta

                    # Echo half: exp(i zeta/2 (n_u + n_v - 1)) -> product of RZ(zeta/2) on uα,uβ,vα,vβ up to global phase
                    phi_echo = zeta / 2.0
                    if ua is not None:
                        qml.RZ(phi=phi_echo, wires=ua)
                    if va is not None:
                        qml.RZ(phi=phi_echo, wires=va)
                    if ub is not None:
                        qml.RZ(phi=phi_echo, wires=ub)
                    if vb is not None:
                        qml.RZ(phi=phi_echo, wires=vb)

                    # XY on alpha and beta rails: exp(i theta (XX+YY)) via IsingXY(phi=4*theta)
                    if ua is not None and va is not None:
                        qml.IsingXY(phi=4.0 * theta, wires=[ua, va])
                    if ub is not None and vb is not None:
                        qml.IsingXY(phi=4.0 * theta, wires=[ub, vb])

                    # Echo second half
                    if ua is not None:
                        qml.RZ(phi=phi_echo, wires=ua)
                    if va is not None:
                        qml.RZ(phi=phi_echo, wires=va)
                    if ub is not None:
                        qml.RZ(phi=phi_echo, wires=ub)
                    if vb is not None:
                        qml.RZ(phi=phi_echo, wires=vb)

            # 2) SU(2)-scalar diagonal sector
            # Jastrow: for each bin b, over spatial pairs (p,q), apply ZZ on all spin combos with phi=-lambda/2
            for b in range(self.D_bins):
                lam = lambda_bins[b]
                if lam == 0:
                    continue
                phi_b = -0.5 * lam
                for (p, q) in self.diag_pairs_by_bin[b]:
                    # alpha-alpha, alpha-beta, beta-alpha, beta-beta
                    if p < len(self.alpha) and q < len(self.alpha):
                        qml.IsingZZ(phi=phi_b, wires=[self.alpha[p], self.alpha[q]])
                    if p < len(self.alpha) and q < len(self.beta):
                        qml.IsingZZ(phi=phi_b, wires=[self.alpha[p], self.beta[q]])
                    if p < len(self.beta) and q < len(self.alpha):
                        qml.IsingZZ(phi=phi_b, wires=[self.beta[p], self.alpha[q]])
                    if p < len(self.beta) and q < len(self.beta):
                        qml.IsingZZ(phi=phi_b, wires=[self.beta[p], self.beta[q]])

            # On-site pairing phase: exp(i eta (n_p-1)^2) -> IsingZZ(phi=-eta) on (pα,pβ)
            if self.M_eff > 0 and eta != 0:
                for p in range(self.M_eff):
                    if p < len(self.alpha) and p < len(self.beta):
                        qml.IsingZZ(phi=-eta, wires=[self.alpha[p], self.beta[p]])

            # 3) Pair-logical network via DoubleExcitation on binned pairs
            for b in range(self.D_bins):
                kap = kappa_bins[b]
                if kap == 0:
                    continue
                for (p, q) in self.swap_pairs_by_bin[b]:
                    if p < len(self.alpha) and p < len(self.beta) and q < len(self.alpha) and q < len(self.beta):
                        qml.DoubleExcitation(phi=kap, wires=[self.alpha[p], self.beta[p], self.alpha[q], self.beta[q]])
        return None
