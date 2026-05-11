from typing import cast, Optional, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class XREdgefFFTPlus(BaseVQEAnsatz):
    """XR-EDGE-fFFT+: Per-Edge Expressive SU(2) Interaction Graph with Dual fFFT–Jastrow Frames.

    Qubit-count-agnostic SU(2)-anchored ansatz with per-edge exchange and Jastrow terms,
    cross-spin exchange, optional geminal pair excitation, truncated fFFT-inspired Gaussian
    mixing and dual diagonal Jastrow frames, plus a small commutator-boost echo.

    Defaults are conservative and tuned for accuracy and robust trainability.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        depth_L (int, optional): number of macro layers (per-edge blocks). Default: 2
        micro_depth (int, optional): include a pre-Gaussian micro exchange layer (shared angle). Default: 1
        include_spin_exchange (bool, optional): include cross-spin XY per edge. Default: True
        include_pair_excitation (bool, optional): include geminal/pair-excitation per edge. Default: True
        epsilon (float, optional): commutator-boost step size. Default: 3e-3
        ffft_rank (Optional[int], optional): truncated Gaussian rank (number of staggered Givens sweeps).
            If None, uses ceil(sqrt(N_s)). Set 0 to disable. Default: None
        ffft_select_fraction (float, optional): fraction of spatial modes to phase in fFFT frame. Default: 1.0
        star_d (int, optional): star expansion degree from each occupied to nearest virtuals (shared angle). Default: 1
        recouple_bins (int, optional): number of long-range recouple bins (shared angles). 0 disables. Default: 1
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth_L: int = 2,
        micro_depth: int = 1,
        include_spin_exchange: bool = True,
        include_pair_excitation: bool = True,
        epsilon: float = 3e-3,
        ffft_rank: Optional[int] = None,
        ffft_select_fraction: float = 1.0,
        star_d: int = 1,
        recouple_bins: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # sizes via allowed methods only
        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        n_so_active = self.hamiltonian.get_active_spin_orbitals()
        if not n_so_active or n_so_active <= 0:
            n_so_active = self.hamiltonian.get_spin_orbitals()
        n_e_active = self.hamiltonian.get_active_electrons()
        if not n_e_active or n_e_active <= 0:
            n_e_active = self.hamiltonian.get_electrons()
        self.n_spin_orbitals = int(n_so_active)
        self.n_electrons = int(n_e_active)
        self.n_spatial = max(1, self.n_spin_orbitals // 2)

        # hyperparameters
        self.depth_L = int(max(0, depth_L))
        self.micro_depth = int(max(0, micro_depth))
        self.include_spin_exchange = bool(include_spin_exchange)
        self.include_pair_excitation = bool(include_pair_excitation)
        self.epsilon = float(abs(epsilon))
        self.star_d = int(max(0, star_d))
        self.recouple_bins = int(max(0, recouple_bins))

        # fFFT truncation defaults
        if ffft_rank is None:
            default_rank = int(np.ceil(np.sqrt(self.n_spatial)))
        else:
            default_rank = int(max(0, ffft_rank))
        self.ffft_rank = int(min(default_rank, self.n_spatial))
        self.ffft_select_fraction = float(np.clip(ffft_select_fraction, 0.0, 1.0))
        self.ffft_sel_count = int(
            max(0, min(self.n_spatial, int(np.ceil(self.ffft_select_fraction * self.n_spatial))))
        )

        # geometry: chain edges as default per-edge interaction graph
        self.edges: List[Tuple[int, int]] = [(s, s + 1) for s in range(max(0, self.n_spatial - 1))]
        n_edges = len(self.edges)

        # parameter count
        n_params = 0
        # start RZ per spatial orbital (applied to both spins)
        n_params += self.n_spatial
        # micro exchange layer (shared)
        if self.micro_depth > 0 and self.n_spatial >= 2:
            n_params += 1
        # first fFFT block (mix + diagonal phases)
        if self.ffft_rank > 0 and self.n_spatial >= 2:
            n_params += self.ffft_rank
            n_params += 2 * self.ffft_sel_count
        # star expansion (shared)
        if self.star_d > 0 and self.n_spatial >= 2:
            n_params += 1
        # recouple bins (shared)
        if self.recouple_bins > 0 and self.n_spatial >= 3:
            n_params += self.recouple_bins
        # macro layers: per-edge expressive parameters
        per_edge = 2  # theta (exchange) + phi (Jastrow)
        if self.include_spin_exchange:
            per_edge += 1  # eta
        if self.include_pair_excitation:
            per_edge += 1  # gamma
        n_params += self.depth_L * n_edges * per_edge
        # second fFFT diagonal phases (reuse U, new phases)
        if self.ffft_rank > 0 and self.n_spatial >= 2:
            n_params += 2 * self.ffft_sel_count
        # end RZ per spatial orbital
        n_params += self.n_spatial

        self.n_params = int(n_params)

    # ---- helpers ----
    def _alpha(self, s: int) -> int:
        return 2 * s

    def _beta(self, s: int) -> int:
        return 2 * s + 1

    def _prepare_hf(self) -> None:
        occ = np.zeros(self.n_qubits, dtype=int)
        fill = int(min(self.n_electrons, self.n_qubits))
        occ[:fill] = 1
        qml.BasisState(state=occ, wires=list(range(self.n_qubits)))

    def _apply_E(self, s: int, t: int, theta: float) -> None:
        # spin-summed exchange: exp(-i theta/2 (XX+YY)) on alpha and beta
        for (i, j) in ((self._alpha(s), self._alpha(t)), (self._beta(s), self._beta(t))):
            qml.PauliRot(theta=theta, pauli_word="XX", wires=[i, j])
            qml.PauliRot(theta=theta, pauli_word="YY", wires=[i, j])

    def _apply_sx(self, s: int, t: int, eta: float) -> None:
        # cross-spin exchange between (sα,tβ) and (sβ,tα)
        for (i, j) in ((self._alpha(s), self._beta(t)), (self._beta(s), self._alpha(t))):
            qml.PauliRot(theta=eta, pauli_word="XX", wires=[i, j])
            qml.PauliRot(theta=eta, pauli_word="YY", wires=[i, j])

    def _apply_npnq(self, p: int, q: int, phi: float) -> None:
        # e^{-i phi n_p n_q} with n_p = 1 - (Z_{pα}+Z_{pβ})/2
        pa, pb, qa, qb = self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)
        for w in (pa, pb, qa, qb):
            qml.RZ(phi=-phi, wires=w)
        half = 0.5 * phi  # PauliRot theta for ZZ terms
        for (i, j) in ((pa, qa), (pa, qb), (pb, qa), (pb, qb)):
            qml.PauliRot(theta=half, pauli_word="ZZ", wires=[i, j])

    def _gaussian_mix(self, thetas: List[float]) -> None:
        # staggered nearest-neighbor Givens via E_{s,s+1}
        R = len(thetas)
        for r in range(R):
            theta = thetas[r]
            offset = r % 2
            for s in range(offset, self.n_spatial - 1, 2):
                self._apply_E(s, s + 1, theta)

    def _commutator_echo(self) -> None:
        if self.n_spatial < 3:
            return
        eps = self.epsilon
        a0, a1, a2 = 0, 1, 2
        self._apply_E(a0, a1, +eps)
        self._apply_E(a1, a2, +eps)
        self._apply_E(a0, a1, -eps)
        self._apply_E(a1, a2, -eps)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """XR-EDGE-fFFT+ circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters with shape (n_params,).
        """
        # reference state
        self._prepare_hf()

        k = 0  # cursor

        # start per-orbital Z phases
        for p in range(self.n_spatial):
            alpha_p = params[k]
            k += 1
            qml.RZ(phi=alpha_p, wires=self._alpha(p))
            qml.RZ(phi=alpha_p, wires=self._beta(p))

        # small commutator-boost echo
        self._commutator_echo()

        # micro exchange layer (shared)
        if self.micro_depth > 0 and self.n_spatial >= 2:
            vartheta = params[k]
            k += 1
            for (s, t) in self.edges:
                self._apply_E(s, t, vartheta)

        # first fFFT block
        mix_thetas: List[float] = []
        if self.ffft_rank > 0 and self.n_spatial >= 2:
            for _ in range(self.ffft_rank):
                mix_thetas.append(params[k])
                k += 1

            def gaussian_block(ts: List[float]) -> None:
                self._gaussian_mix(ts)

            gaussian_block(mix_thetas)
            for idx in range(self.ffft_sel_count):
                phi_k = params[k]
                psi_k = params[k + 1]
                k += 2
                rot = -(phi_k + psi_k)
                qml.RZ(phi=rot, wires=self._alpha(idx))
                qml.RZ(phi=rot, wires=self._beta(idx))
            qml.adjoint(gaussian_block)(mix_thetas)

        # star expansion from occupied to nearby virtuals (shared)
        if self.star_d > 0 and self.n_spatial >= 2:
            theta_star = params[k]
            k += 1
            n_occ_spatial = min(self.n_spatial, self.n_electrons // 2)
            for o in range(n_occ_spatial):
                for dv in range(1, self.star_d + 1):
                    v = o + dv
                    if v < self.n_spatial:
                        self._apply_E(o, v, theta_star)

        # long-range recouple bins (shared)
        if self.recouple_bins > 0 and self.n_spatial >= 3:
            long_pairs: List[Tuple[int, int]] = []
            for s in range(self.n_spatial - 2):
                long_pairs.append((s, s + 2))
            if long_pairs:
                bins: List[List[Tuple[int, int]]] = [[] for _ in range(self.recouple_bins)]
                for idx, pr in enumerate(long_pairs):
                    bins[idx % self.recouple_bins].append(pr)
                for b in range(self.recouple_bins):
                    zeta = params[k]
                    k += 1
                    for (s, t) in bins[b]:
                        self._apply_E(s, t, zeta)

        # macro layers: per-edge expressive blocks
        for _layer in range(self.depth_L):
            for (s, t) in self.edges:
                # exchange
                theta_st = params[k]
                k += 1
                self._apply_E(s, t, theta_st)
                # Jastrow density-density
                phi_st = params[k]
                k += 1
                self._apply_npnq(s, t, phi_st)
                # cross-spin exchange (optional)
                if self.include_spin_exchange:
                    eta_st = params[k]
                    k += 1
                    self._apply_sx(s, t, eta_st)
                # pair (geminal) excitation (optional)
                if self.include_pair_excitation:
                    gamma_st = params[k]
                    k += 1
                    qml.DoubleExcitation(
                        gamma_st,
                        wires=[self._alpha(s), self._beta(s), self._alpha(t), self._beta(t)],
                    )

        # second fFFT diagonal phases with same mixing U
        if self.ffft_rank > 0 and self.n_spatial >= 2:
            def gaussian_block2(ts: List[float]) -> None:
                self._gaussian_mix(ts)

            gaussian_block2(mix_thetas)
            for idx in range(self.ffft_sel_count):
                phi_k2 = params[k]
                psi_k2 = params[k + 1]
                k += 2
                rot2 = -(phi_k2 + psi_k2)
                qml.RZ(phi=rot2, wires=self._alpha(idx))
                qml.RZ(phi=rot2, wires=self._beta(idx))
            qml.adjoint(gaussian_block2)(mix_thetas)

        # end per-orbital Z phases
        for p in range(self.n_spatial):
            alpha_p_end = params[k]
            k += 1
            qml.RZ(phi=alpha_p_end, wires=self._alpha(p))
            qml.RZ(phi=alpha_p_end, wires=self._beta(p))

        return
