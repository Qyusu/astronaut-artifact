from typing import Optional, List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import numpy as _np


class StirredRank3GlobalZZGeminalICMPD2DyadicDualSandwich(BaseVQEAnsatz):
    """Stirred Rank-3 Global ZZ (ancilla-free) + r=2 Geminal with Inter-Channel Mixer +
    2-bin Pair-Density + Dyadic Long-Range Pass inside Dual-Matching Sandwich Core (final-refined).

    This implementation follows the fixed-generator design with physics-guided defaults and
    scalable wiring. All parameters are real rotation angles. No measurements are included.

    Args:
        device: target device wrapper
        hamiltonian: MolecularHamiltonian wrapper (use only allowed accessors)
        l_dual: number of dual-sandwich layers; if None, computed via a heuristic
        alpha_depth: scalar to scale the heuristic depth
        stirring_scale: small stirring amplitude for diagonal commuting blocks
        inner_stirring_scale: smaller stirring amplitude within dual-sandwich layers
        long_range_distance: dyadic long-range distance; if None, chosen heuristically

    Notes:
        - HF reference state is prepared from electron count and number of spin-orbitals.
        - Parameter vector ordering is fixed and described inline.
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
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.electrons = int(self.hamiltonian.get_electrons())

        # Wires used by the ansatz (assumes the device provides at least n_qubits wires)
        self.wires = list(range(self.n_qubits))

        # Heuristic for dual-sandwich layers (depth) based on system size and filling
        filling = 0.0
        if self.n_qubits > 0:
            filling = self.electrons / float(self.n_qubits)
        xi_base = max(1, int(round(math.sqrt(max(self.n_qubits, 1) / 2.0))))
        xi_base = min(xi_base + (1 if filling > 0.5 else 0), 6)
        self.alpha_depth = float(alpha_depth)
        self.L_dual = int(min(6, max(1, (l_dual if l_dual is not None else int(self.alpha_depth * xi_base)))))

        # Stirring amplitudes (small angles that keep gradients well-behaved)
        self.stirring_scale = float(stirring_scale)
        self.inner_stirring_scale = float(inner_stirring_scale)

        # Dyadic long-range distance selection
        if long_range_distance is None:
            if self.n_qubits >= 4 and self.n_qubits % 2 == 0:
                self.long_range_distance = self.n_qubits // 2
            elif self.n_qubits >= 3:
                self.long_range_distance = max(1, self.n_qubits // 2)
            else:
                self.long_range_distance = 1
        else:
            self.long_range_distance = int(max(1, min(abs(int(long_range_distance)), max(1, self.n_qubits - 1))))

        # Precompute parameter counts by block
        n = self.n_qubits
        # Entrance Gaussian pre-mix (global single-qubit rotations)
        count_chi = 2
        # Fully untied nearest-neighbor (ring) XY exchange layer
        count_L1 = n if n > 2 else (1 if n == 2 else 0)
        # Dyadic long-range pass
        count_dyad = 1 if n >= 2 else 0
        # Brickwork at distances 1..min(4, n-1)
        self._bw_distances = list(range(1, max(1, min(4, max(0, n - 1))) + 1)) if n >= 2 else []
        count_bw = len(self._bw_distances)
        # Rank-3 global ZZ stirring
        count_rank3 = 3
        # Pair-density stirring (2 bins)
        count_pd = 2 if n >= 2 else 0
        # r=2 Geminal channels (requires >= 2 occ and >= 2 virt)
        occ = self.electrons
        virt = max(n - occ, 0)
        have_two_two = (occ >= 2) and (virt >= 2) and (n >= 4)
        count_gem = 2 if have_two_two else 0
        # Inter-channel mixer (only if geminals present)
        count_mix = 1 if have_two_two else 0
        # Ring ZZ phase (even/odd edges)
        count_ring_phase = 2 if n >= 2 else 0
        # Dual-sandwich layers (two shared angles per layer)
        count_dual = (2 * self.L_dual) if n >= 2 else 0

        self._counts = {
            "chi": count_chi,
            "L1": count_L1,
            "dyad": count_dyad,
            "bw": count_bw,
            "rank3": count_rank3,
            "pd": count_pd,
            "gem": count_gem,
            "mix": count_mix,
            "ring": count_ring_phase,
            "dual": count_dual,
        }

        self.n_params = (
            count_chi
            + count_L1
            + count_dyad
            + count_bw
            + count_rank3
            + count_pd
            + count_gem
            + count_mix
            + count_ring_phase
            + count_dual
        )

        # Precompute HF state bitstring
        self.hf_state = self._compute_hf_state(self.electrons, self.n_qubits)

    # ------------------------------
    # Utilities
    # ------------------------------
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

    # ------------------------------
    # Blocks
    # ------------------------------
    def _gaussian_premix(self, chi1: float, chi2: float) -> None:
        for w in self.wires:
            qml.RY(phi=chi1, wires=w)
            qml.RZ(phi=chi2, wires=w)

    def _L1_full_exchange(self, angles: List[float]) -> None:
        n = self.n_qubits
        if n < 2:
            return
        edges: List[Tuple[int, int]]
        if n == 2:
            edges = [(0, 1)]
        else:
            edges = [(i, (i + 1) % n) for i in range(n)]
        for k, (i, j) in enumerate(edges):
            phi = angles[k % len(angles)]
            qml.IsingXY(phi=phi, wires=[i, j])

    def _dyadic_long_range_pass(self, theta: float) -> None:
        n = self.n_qubits
        if n < 2:
            return
        d = int(max(1, min(self.long_range_distance, n - 1)))
        # form disjoint pairs (i, i+d) modulo n without duplication
        used = set()
        for i in range(n):
            j = (i + d) % n
            if i in used or j in used or i == j:
                continue
            used.add(i)
            used.add(j)
            qml.IsingXY(phi=theta, wires=[i, j])

    def _brickwork(self, varthetas: List[float]) -> None:
        n = self.n_qubits
        if n < 2:
            return
        for p, d in enumerate(self._bw_distances):
            phi = varthetas[p]
            # two submatchings to avoid collisions
            for start in (0, 1):
                for i in range(start, n, 2):
                    j = (i + d) % n
                    if i == j:
                        continue
                    qml.IsingXY(phi=phi / 2.0, wires=[i, j])

    def _rank3_global_zz_stir(self, lam0: float, lam1: float, lam2: float) -> None:
        n = self.n_qubits
        if n < 2:
            return
        eps = self.stirring_scale
        # Component 0: star coupling to wire 0
        for j in range(1, n):
            qml.IsingZZ(phi=eps * lam0, wires=[0, j])
        # Component 1: ring nearest-neighbor
        for i in range(n):
            qml.IsingZZ(phi=eps * lam1, wires=[i, (i + 1) % n])
        # Component 2: next-nearest (if available), else reuse nearest
        if n > 3:
            for i in range(n):
                qml.IsingZZ(phi=eps * lam2, wires=[i, (i + 2) % n])
        else:
            for i in range(n):
                qml.IsingZZ(phi=eps * lam2, wires=[i, (i + 1) % n])

    def _pair_fixed(self) -> None:
        n = self.n_qubits
        if n < 2:
            return
        # Lightweight fixed-strength iSWAP-like pre-entangler on ring
        phi = _np.pi / 8.0
        for i in range(n):
            qml.IsingXY(phi=phi, wires=[i, (i + 1) % n])

    def _pair_density_stir(self, eta1: float, eta2: float) -> None:
        n = self.n_qubits
        if n < 2:
            return
        eps = self.stirring_scale
        # Bin 1: strongest (nearest neighbors)
        for i in range(n):
            qml.IsingZZ(phi=eps * eta1, wires=[i, (i + 1) % n])
        # Bin 2: weaker (next-nearest if any)
        if n > 3:
            for i in range(n):
                qml.IsingZZ(phi=eps * eta2, wires=[i, (i + 2) % n])
        else:
            # fallback reuse nearest with reduced angle
            for i in range(n):
                qml.IsingZZ(phi=eps * eta2 * 0.5, wires=[i, (i + 1) % n])

    def _geminal_r2(self, kappa1: float, kappa2: float) -> None:
        n = self.n_qubits
        occ = min(self.electrons, n)
        virt = max(n - occ, 0)
        if n < 4 or occ < 2 or virt < 2:
            return
        occ_idx = list(range(occ))
        vir_idx = list(range(occ, n))
        # Channel 1
        qml.DoubleExcitation(phi=kappa1, wires=[occ_idx[0], occ_idx[1], vir_idx[0], vir_idx[1]])
        # Channel 2 (use next available if possible; otherwise mirror channel 1)
        if occ >= 4 and virt >= 4:
            qml.DoubleExcitation(phi=kappa2, wires=[occ_idx[2], occ_idx[3], vir_idx[2], vir_idx[3]])
        else:
            qml.DoubleExcitation(phi=kappa2, wires=[occ_idx[0], occ_idx[1], vir_idx[0], vir_idx[1]])

    def _geminal_inter_channel_mixer(self, rho: float) -> None:
        n = self.n_qubits
        occ = min(self.electrons, n)
        virt = max(n - occ, 0)
        if n < 4 or occ < 2 or virt < 2:
            return
        a, b = 0, 1
        c, d = occ, occ + 1
        # Mix occupied pair and virtual pair across channels
        qml.IsingXY(phi=rho, wires=[a, c])
        qml.IsingXY(phi=rho, wires=[b, d])

    def _ring_phase(self, zeta_A: float, zeta_B: float) -> None:
        n = self.n_qubits
        if n < 2:
            return
        # Even edges
        for i in range(0, n, 2):
            qml.IsingZZ(phi=zeta_A, wires=[i, (i + 1) % n])
        # Odd edges
        for i in range(1, n, 2):
            qml.IsingZZ(phi=zeta_B, wires=[i, (i + 1) % n])

    def _dual_sandwich_core(self, thetas_A: List[float], thetas_B: List[float]) -> None:
        n = self.n_qubits
        if n < 2 or len(thetas_A) != len(thetas_B):
            return
        L = len(thetas_A)
        for l in range(L):
            # Matching A: (0,1), (2,3), ...
            for i in range(0, n - 1, 2):
                qml.IsingXY(phi=thetas_A[l], wires=[i, i + 1])
            # Small inner stirring (diagonal)
            for w in self.wires:
                qml.RZ(phi=self.inner_stirring_scale, wires=w)
            # Matching B: (1,2), (3,4), ... with wrap if n even
            for i in range(1, n - 1, 2):
                qml.IsingXY(phi=thetas_B[l], wires=[i, i + 1])
            if n % 2 == 0:
                qml.IsingXY(phi=thetas_B[l], wires=[n - 1, 0])

    def _bridges(self) -> None:
        n = self.n_qubits
        if n < 3:
            return
        # Lightweight commuting bridges with CZ at distance 2 (fixed, ancilla-free)
        for i in range(n):
            j = (i + 2) % n
            if i < j:
                qml.CZ(wires=[i, j])

    # ------------------------------
    # Circuit
    # ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit. The parameter vector has the following order:

        1) chi1, chi2                                 (2)
        2) L1_full nearest-neighbor XY (untied)      (n or 1)
        3) dyadic long-range pass theta_long         (1)
        4) brickwork distances d=1..min(4,n-1)       (len(dists))
        5) rank-3 global ZZ lambdas (lam0,1,2)       (3)
        6) pair-density stir (eta1, eta2)            (2)
        7) r=2 geminal (kappa1, kappa2)              (0 or 2)
        8) inter-channel mixer (rho)                  (0 or 1)
        9) ring ZZ phase (zeta_A, zeta_B)            (2)
        10) dual-sandwich layers (A_l, B_l)          (2*L_dual)
        """
        # Prepare HF reference
        self._apply_reference()

        idx = 0
        # 1) Gaussian pre-mix
        chi1 = params[idx]; idx += 1
        chi2 = params[idx]; idx += 1
        self._gaussian_premix(chi1=chi1, chi2=chi2)

        # 2) L1 full exchange (untied per edge)
        cL1 = self._counts["L1"]
        if cL1 > 0:
            phis_L1 = list(params[idx : idx + cL1])
            idx += cL1
            self._L1_full_exchange(angles=phis_L1)

        # 3) Dyadic long-range pass
        if self._counts["dyad"] == 1:
            theta_long = params[idx]; idx += 1
            self._dyadic_long_range_pass(theta=theta_long)

        # 4) Brickwork distances
        cBW = self._counts["bw"]
        if cBW > 0:
            varthetas = list(params[idx : idx + cBW])
            idx += cBW
            self._brickwork(varthetas=varthetas)

        # 5) Rank-3 global ZZ stirring
        lam0 = params[idx]; lam1 = params[idx + 1]; lam2 = params[idx + 2]
        idx += 3
        self._rank3_global_zz_stir(lam0=lam0, lam1=lam1, lam2=lam2)

        # 6) Fixed pair pre-entangler and pair-density stirring
        self._pair_fixed()
        if self._counts["pd"] == 2:
            eta1 = params[idx]; eta2 = params[idx + 1]; idx += 2
            self._pair_density_stir(eta1=eta1, eta2=eta2)

        # 7) r=2 Geminal channels
        if self._counts["gem"] == 2:
            k1 = params[idx]; k2 = params[idx + 1]; idx += 2
            self._geminal_r2(kappa1=k1, kappa2=k2)
        # 8) Inter-channel mixer
        if self._counts["mix"] == 1:
            rho = params[idx]; idx += 1
            self._geminal_inter_channel_mixer(rho=rho)

        # 9) Ring ZZ phase (two passes)
        if self._counts["ring"] == 2:
            zA = params[idx]; zB = params[idx + 1]; idx += 2
            self._ring_phase(zeta_A=zA, zeta_B=zB)

        # 10) Dual-sandwich core
        cDual = self._counts["dual"]
        if cDual > 0:
            L = self.L_dual
            thetas_A = list(params[idx : idx + L])
            idx += L
            thetas_B = list(params[idx : idx + L])
            idx += L
            self._dual_sandwich_core(thetas_A=thetas_A, thetas_B=thetas_B)

        # Final bridges (fixed CZ network)
        self._bridges()
