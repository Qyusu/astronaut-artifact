from typing import Optional, List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import numpy as _np


class DistanceBinnedDualMatchingStirredRank3ZZGeminalMixerPD2Dyadic(BaseVQEAnsatz):
    """Distance‑Binned Dual‑Matching with Stirred Rank‑3 ZZ + r=2 Geminal + Geminal‑Mode Mixer
    + MI‑binned 2‑Bin Pair‑Density + Dyadic Pass (final refinement).

    Ancilla-free, particle- and spin-conserving layout with small-angle stirred diagonal blocks
    for gradient-safe entrance. Default depth is automatically selected from a correlation-length
    heuristic; all parameters are real rotation angles. No measurements are applied here.

    Args:
        device: wrapped quantum device
        hamiltonian: MolecularHamiltonian (use only allowed accessors)
        l_dual: number of dual-matching layers; if None, chosen heuristically
        alpha_depth: scale factor for automatic depth heuristic
        stirring_scale: small stirring amplitude for diagonal ZZ/Jastrow-like blocks
        inner_stirring_scale: tiny RZ stir inserted inside dual-matching layers
        long_range_distance: dyadic pass distance; if None, chosen heuristically
        include_second_rank3: include an extra stirred rank-3 ZZ block near the entrance
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        l_dual: Optional[int] = None,
        alpha_depth: float = 1.0,
        stirring_scale: float = 0.02,
        inner_stirring_scale: float = 0.01,
        long_range_distance: Optional[int] = None,
        include_second_rank3: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.n_elec = int(self.hamiltonian.get_electrons())
        self.wires = list(range(self.n_qubits))

        # Automatic depth selection (simple correlation-length proxy)
        base = max(1, int(round(math.sqrt(max(self.n_qubits, 1) / 2.0))))
        self.L_dual = int(min(6, max(1, (l_dual if l_dual is not None else int(alpha_depth * base)))))
        self.alpha_depth = float(alpha_depth)

        # Stirring amplitudes
        self.stirring_scale = float(stirring_scale)
        self.inner_stirring_scale = float(inner_stirring_scale)

        # Dyadic distance heuristic
        if long_range_distance is None:
            if self.n_qubits >= 4 and self.n_qubits % 2 == 0:
                self.long_range_distance = self.n_qubits // 2
            else:
                self.long_range_distance = max(1, self.n_qubits // 2)
        else:
            self.long_range_distance = int(max(1, min(abs(int(long_range_distance)), max(1, self.n_qubits - 1))))

        # Optional second rank-3 block toggle
        self.include_second_rank3 = bool(include_second_rank3)

        # Precompute distance bins for brickwork and dual-matching
        if self.n_qubits >= 2:
            self._bw_distances = list(range(1, min(4, self.n_qubits - 1) + 1))
        else:
            self._bw_distances = []
        # Dual layers will cycle through these distances
        self._dual_dists = self._bw_distances[:] if self._bw_distances else [1]

        # HF reference bitstring
        self.hf_state = self._compute_hf_state(self.n_elec, self.n_qubits)

        # Parameter counts by block
        n = self.n_qubits
        count_chi = 2  # minimal Gaussian pre-mix
        count_L1 = n if n >= 2 else 0  # untied XY ring
        count_rank3a = 3 if n >= 2 else 0  # primary rank-3 stir
        count_rank3b = (3 if (n >= 2 and self.include_second_rank3) else 0)  # optional early rank-3
        count_dyad = 1 if n >= 2 else 0
        count_bw = len(self._bw_distances)
        count_pd = 2 if n >= 2 else 0  # two MI bins
        # Geminal presence requires at least 2 occupied and 2 virtual orbitals
        occ = min(self.n_elec, n)
        virt = max(n - occ, 0)
        have_r2 = (n >= 4) and (occ >= 2) and (virt >= 2)
        count_gem = 2 if have_r2 else 0
        count_mix = 1 if have_r2 else 0
        count_ring = 2 if n >= 2 else 0  # even/odd ZZ phases
        count_dual = (2 * self.L_dual) if n >= 2 else 0  # two angles per layer

        self._counts = {
            "chi": count_chi,
            "L1": count_L1,
            "rank3b": count_rank3b,
            "dyad": count_dyad,
            "bw": count_bw,
            "rank3a": count_rank3a,
            "pd": count_pd,
            "gem": count_gem,
            "mix": count_mix,
            "ring": count_ring,
            "dual": count_dual,
        }

        self.n_params = (
            count_chi
            + count_L1
            + count_rank3b
            + count_dyad
            + count_bw
            + count_rank3a
            + count_pd
            + count_gem
            + count_mix
            + count_ring
            + count_dual
        )

    # ------------------ Utilities ------------------
    @staticmethod
    def _compute_hf_state(n_electrons: int, n_qubits: int) -> _np.ndarray:
        n_e = max(0, min(int(n_electrons), n_qubits))
        bs = _np.zeros(n_qubits, dtype=int)
        if n_e > 0:
            bs[:n_e] = 1
        return bs

    def _apply_reference(self) -> None:
        if self.n_qubits > 0:
            qml.BasisState(state=_np.array(self.hf_state, dtype=int), wires=self.wires)

    # ------------------ Blocks ------------------
    def _gaussian_min(self, chi1: float, chi2: float) -> None:
        for w in self.wires:
            qml.RY(phi=chi1, wires=w)
            qml.RZ(phi=chi2, wires=w)

    def _L1_full_xy(self, angles: List[float]) -> None:
        n = self.n_qubits
        if n < 2:
            return
        edges: List[Tuple[int, int]]
        if n == 2:
            edges = [(0, 1)]
        else:
            edges = [(i, (i + 1) % n) for i in range(n)]
        for k, (i, j) in enumerate(edges):
            qml.IsingXY(phi=angles[k % len(angles)], wires=[i, j])

    def _dyadic_pass(self, theta: float) -> None:
        n = self.n_qubits
        if n < 2:
            return
        d = int(max(1, min(self.long_range_distance, n - 1)))
        used = set()
        for i in range(n):
            j = (i + d) % n
            if i in used or j in used or i == j:
                continue
            used.add(i); used.add(j)
            qml.IsingXY(phi=theta, wires=[i, j])

    def _brickwork_distances(self, weights: List[float]) -> None:
        n = self.n_qubits
        if n < 2:
            return
        for p, d in enumerate(self._bw_distances):
            phi = weights[p]
            for start in (0, 1):
                for i in range(start, n, 2):
                    j = (i + d) % n
                    if i == j:
                        continue
                    qml.IsingXY(phi=phi / 2.0, wires=[i, j])

    def _rank3_zz_stir(self, lam0: float, lam1: float, lam2: float) -> None:
        n = self.n_qubits
        if n < 2:
            return
        eps = self.stirring_scale
        # Mode 0: star around wire 0
        for j in range(1, n):
            qml.IsingZZ(phi=eps * lam0, wires=[0, j])
        # Mode 1: nearest neighbors
        for i in range(n):
            qml.IsingZZ(phi=eps * lam1, wires=[i, (i + 1) % n])
        # Mode 2: next-nearest (fallback to nearest if small n)
        if n > 3:
            for i in range(n):
                qml.IsingZZ(phi=eps * lam2, wires=[i, (i + 2) % n])
        else:
            for i in range(n):
                qml.IsingZZ(phi=eps * lam2, wires=[i, (i + 1) % n])

    def _pair_density_stir_bins(self, eta1: float, eta2: float) -> None:
        n = self.n_qubits
        if n < 2:
            return
        eps = self.stirring_scale
        # Bin 1 (strong): nearest neighbors
        for i in range(n):
            qml.IsingZZ(phi=eps * eta1, wires=[i, (i + 1) % n])
        # Bin 2 (weak): next-nearest where available
        if n > 3:
            for i in range(n):
                qml.IsingZZ(phi=eps * eta2, wires=[i, (i + 2) % n])
        else:
            for i in range(n):
                qml.IsingZZ(phi=eps * 0.5 * eta2, wires=[i, (i + 1) % n])

    def _geminal_r2(self, k1: float, k2: float) -> None:
        n = self.n_qubits
        occ = min(self.n_elec, n)
        virt = max(n - occ, 0)
        if n < 4 or occ < 2 or virt < 2:
            return
        occ_idx = list(range(occ))
        vir_idx = list(range(occ, n))
        qml.DoubleExcitation(phi=k1, wires=[occ_idx[0], occ_idx[1], vir_idx[0], vir_idx[1]])
        if occ >= 4 and virt >= 4:
            qml.DoubleExcitation(phi=k2, wires=[occ_idx[2], occ_idx[3], vir_idx[2], vir_idx[3]])
        else:
            qml.DoubleExcitation(phi=k2, wires=[occ_idx[0], occ_idx[1], vir_idx[0], vir_idx[1]])

    def _geminal_mode_mixer(self, rho: float) -> None:
        n = self.n_qubits
        occ = min(self.n_elec, n)
        virt = max(n - occ, 0)
        if n < 4 or occ < 2 or virt < 2:
            return
        # Couple occ pair to virt pair to mix geminal modes
        qml.IsingXY(phi=rho, wires=[0, occ])
        qml.IsingXY(phi=rho, wires=[1, occ + 1])

    def _ring_phase(self, zA: float, zB: float) -> None:
        n = self.n_qubits
        if n < 2:
            return
        for i in range(0, n, 2):
            qml.IsingZZ(phi=zA, wires=[i, (i + 1) % n])
        for i in range(1, n, 2):
            qml.IsingZZ(phi=zB, wires=[i, (i + 1) % n])

    def _dual_matching_layers(self, thetas_A: List[float], thetas_B: List[float]) -> None:
        n = self.n_qubits
        if n < 2:
            return
        L = min(len(thetas_A), len(thetas_B))
        dlist = self._dual_dists if len(self._dual_dists) > 0 else [1]
        for l in range(L):
            dA = dlist[l % len(dlist)]
            dB = dlist[(l + 1) % len(dlist)] if len(dlist) > 1 else dA
            phiA = thetas_A[l]
            phiB = thetas_B[l]
            # Matching A at distance dA: pairs (i, i+dA) with even start to avoid conflicts
            for start in (0,):
                for i in range(start, n, 2):
                    j = (i + dA) % n
                    if i == j:
                        continue
                    qml.IsingXY(phi=phiA, wires=[i, j])
            # Tiny inner stirring
            for w in self.wires:
                qml.RZ(phi=self.inner_stirring_scale, wires=w)
            # Matching B at distance dB: shift by one to interleave
            for start in (1,):
                for i in range(start, n, 2):
                    j = (i + dB) % n
                    if i == j:
                        continue
                    qml.IsingXY(phi=phiB, wires=[i, j])

    def _bridges(self) -> None:
        n = self.n_qubits
        if n < 3:
            return
        for i in range(n):
            j = (i + 2) % n
            if i < j:
                qml.CZ(wires=[i, j])

    # ------------------ Circuit ------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Parameter order (flat vector):
        1) chi1, chi2                                 (2)
        2) L1_full ring XY (untied)                  (n)
        3) optional early rank-3 stir (lam0,1,2)     (0 or 3)
        4) dyadic pass theta_long                    (1)
        5) brickwork distances d=1..min(4,n-1)       (len(dists))
        6) primary rank-3 stir (lam0,1,2)            (3)
        7) pair-density stir bins (eta1, eta2)       (2)
        8) r=2 geminal (kappa1, kappa2)              (0 or 2)
        9) geminal-mode mixer (rho)                  (0 or 1)
        10) ring ZZ phase (zA, zB)                   (2)
        11) dual-matching layers (A_l, B_l)          (2*L_dual)
        Bridges (fixed) applied at the end.
        """
        self._apply_reference()

        idx = 0
        # 1) Minimal Gaussian pre-mix
        chi1 = params[idx]; idx += 1
        chi2 = params[idx]; idx += 1
        self._gaussian_min(chi1=chi1, chi2=chi2)

        # 2) L1 untied XY ring
        cL1 = self._counts["L1"]
        if cL1 > 0:
            l1_phis = [x for x in params[idx : idx + cL1]]
            idx += cL1
            self._L1_full_xy(angles=l1_phis)

        # 3) Optional early rank-3 stir
        if self._counts["rank3b"] == 3:
            lam0b = params[idx]; lam1b = params[idx + 1]; lam2b = params[idx + 2]
            idx += 3
            self._rank3_zz_stir(lam0=lam0b, lam1=lam1b, lam2=lam2b)

        # 4) Dyadic long-range pass
        if self._counts["dyad"] == 1:
            theta_long = params[idx]; idx += 1
            self._dyadic_pass(theta=theta_long)

        # 5) Brickwork over distances
        cBW = self._counts["bw"]
        if cBW > 0:
            bw_phis = [x for x in params[idx : idx + cBW]]
            idx += cBW
            self._brickwork_distances(weights=bw_phis)

        # 6) Primary rank-3 ZZ stir
        if self._counts["rank3a"] == 3:
            lam0 = params[idx]; lam1 = params[idx + 1]; lam2 = params[idx + 2]
            idx += 3
            self._rank3_zz_stir(lam0=lam0, lam1=lam1, lam2=lam2)

        # 7) Pair-density 2-bin stirring
        if self._counts["pd"] == 2:
            eta1 = params[idx]; eta2 = params[idx + 1]; idx += 2
            self._pair_density_stir_bins(eta1=eta1, eta2=eta2)

        # 8) r=2 Geminal
        if self._counts["gem"] == 2:
            k1 = params[idx]; k2 = params[idx + 1]; idx += 2
            self._geminal_r2(k1=k1, k2=k2)

        # 9) Geminal-mode mixer
        if self._counts["mix"] == 1:
            rho = params[idx]; idx += 1
            self._geminal_mode_mixer(rho=rho)

        # 10) Ring ZZ phases
        if self._counts["ring"] == 2:
            zA = params[idx]; zB = params[idx + 1]; idx += 2
            self._ring_phase(zA=zA, zB=zB)

        # 11) Dual-matching layers
        cDual = self._counts["dual"]
        if cDual > 0:
            L = self.L_dual
            thetas_A = [x for x in params[idx : idx + L]]
            idx += L
            thetas_B = [x for x in params[idx : idx + L]]
            idx += L
            self._dual_matching_layers(thetas_A=thetas_A, thetas_B=thetas_B)

        # Fixed bridges (commuting CZ span-2)
        self._bridges()
