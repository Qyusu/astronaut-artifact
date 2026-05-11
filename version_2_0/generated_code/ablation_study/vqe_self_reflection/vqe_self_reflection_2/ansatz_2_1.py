from typing import List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class IGPE2pFRefinedAnsatz(BaseVQEAnsatz):
    """Irrep-Givens + Plaquette-Echo + Two-Level pFSWAP (IG-PE-2pF) — Refined (Round 2).

    Fixed-depth, number-independent ansatz implementing:
      - Spin-adapted Givens tree via OrbitalRotation on neighboring spatial orbitals
      - Backbone JZZ echo around XY mixers (spin-tied)
      - Scored (non-overlapping) plaquette echo blocks
      - Two-level FermionicSWAP butterfly mixing
      - Optional tiny symmetry-break channel (bounded by eps_cap)

    Assumptions/notes:
      - Interleaved spin ordering per spatial orbital is assumed: wires [2k, 2k+1] = (alpha_k, beta_k).
      - |HF> reference state is prepared using active (or total) electron count.
      - Parameter initialization (values of `params`) is handled externally by the optimization stack.

    Args:
        device: execution device wrapper
        hamiltonian: molecular hamiltonian wrapper (methods used via get_* only)
        layers (int, optional): number of IG-PE-2pF layers (L). If None, a heuristic is used.
        plaquette_stride (int, optional): spacing between starting indices of plaquettes. Default 2.
        use_symmetry_break (bool, optional): include a bounded, tiny symmetry-break gate per layer. Default False.
        zeta_cap (float, optional): cap applied to all zeta parameters in JZZ echoes. Default 0.8.
        eps_cap (float, optional): cap for symmetry-break angles per layer. Default 0.02.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int | None = None,
        plaquette_stride: int = 2,
        use_symmetry_break: bool = False,
        zeta_cap: float = 0.8,
        eps_cap: float = 0.02,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spatial: int = max(self.n_qubits // 2, 0)

        # Choose a conservative default layer count (no adaptive growth in-run)
        if layers is None:
            if self.n_spatial <= 2:
                layers = 2
            elif self.n_spatial <= 6:
                layers = 3
            else:
                layers = 4
        self.layers: int = max(int(layers), 0)

        # Hyperparameters
        self.plaquette_stride: int = max(int(plaquette_stride), 1)
        self.use_symmetry_break: bool = bool(use_symmetry_break)
        self.zeta_cap: float = float(zeta_cap)
        self.eps_cap: float = float(eps_cap)

        # Precompute connectivity patterns (independent of params)
        self.neighbor_pairs: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(max(self.n_spatial - 1, 0))
        ]

        # Non-overlapping plaquettes: each is a pair of adjacent spatial orbitals (i, i+1)
        self.plaquettes: List[Tuple[int, int]] = []
        i = 0
        while i + 1 < self.n_spatial:
            self.plaquettes.append((i, i + 1))
            i += self.plaquette_stride

        # Two-level pFSWAP butterfly pairings (on spatial indices)
        self.pfswap_lvl1: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(0, max(self.n_spatial - 1, 0), 2)
        ]
        self.pfswap_lvl2: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(1, max(self.n_spatial - 1, 0), 2)
        ]

        # Parameter counts per layer
        num_tree = max(self.n_spatial - 1, 0)  # OrbitalRotation on neighboring spatial pairs
        num_backbone_zeta = 1 if self.n_spatial >= 1 else 0  # single global zeta per layer
        num_mixer = max(self.n_spatial - 1, 0)  # XY mixers on neighboring spatial pairs (spin-tied)
        num_plaquettes = len(self.plaquettes)  # each has (zeta_P, eta_P)
        num_pfswap = 2  # eta1, eta2 per layer
        num_break = 1 if self.use_symmetry_break and self.n_spatial >= 2 else 0

        self._num_tree = num_tree
        self._num_backbone_zeta = num_backbone_zeta
        self._num_mixer = num_mixer
        self._num_plaquettes = num_plaquettes
        self._num_pfswap = num_pfswap
        self._num_break = num_break

        params_per_layer = (
            num_tree
            + num_backbone_zeta
            + num_mixer
            + 2 * num_plaquettes
            + num_pfswap
            + num_break
        )
        self._params_per_layer = params_per_layer
        self.n_params = self.layers * params_per_layer

    # ------------------------- helper utilities -------------------------
    def _alpha(self, s: int) -> int:
        return 2 * s

    def _beta(self, s: int) -> int:
        return 2 * s + 1

    def _apply_orbital_rotation(self, a: int, b: int, phi: float) -> None:
        # Spin-adapted Givens on spatial orbitals a and b
        wa = self._alpha(a)
        wb = self._beta(a)
        wc = self._alpha(b)
        wd = self._beta(b)
        if wd < self.n_qubits:
            qml.OrbitalRotation(phi=phi, wires=[wa, wb, wc, wd])

    def _xy(self, i: int, j: int, theta: float) -> None:
        # XY(i,j; theta) = exp[-i theta/2 (XX + YY)] = IsingXX(theta) then IsingYY(theta)
        qml.IsingXX(phi=theta, wires=[i, j])
        qml.IsingYY(phi=theta, wires=[i, j])

    def _jzz(self, i: int, j: int, zeta: float) -> None:
        # JZZ(i,j; zeta) = exp[-i zeta (Z_i Z_j - Z_i - Z_j)/4]
        qml.IsingZZ(phi=zeta / 2.0, wires=[i, j])
        qml.RZ(phi=-zeta / 2.0, wires=i)
        qml.RZ(phi=-zeta / 2.0, wires=j)

    def _prepare_hf(self) -> None:
        # Prepare the Hartree-Fock reference state with interleaved spin ordering
        n_qubits = self.n_qubits
        if n_qubits == 0:
            return
        # prefer active electrons if available
        n_e = self.hamiltonian.get_active_electrons()
        if not isinstance(n_e, int) or n_e <= 0:
            n_e = self.hamiltonian.get_electrons()
        n_e = int(max(min(n_e, n_qubits), 0))
        bits = [0] * n_qubits
        filled = 0
        s = 0
        while filled < n_e and s < self.n_spatial:
            # fill alpha
            if filled < n_e:
                ai = self._alpha(s)
                if ai < n_qubits:
                    bits[ai] = 1
                    filled += 1
            # fill beta
            if filled < n_e:
                bi = self._beta(s)
                if bi < n_qubits:
                    bits[bi] = 1
                    filled += 1
            s += 1
        qml.BasisState(state=qml.numpy.array(bits, dtype=int), wires=range(n_qubits))

    # ---------------------------- circuit ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the IG-PE-2pF circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Updated externally by optimizer.
        """
        # Reference state
        self._prepare_hf()

        if self.layers == 0 or self._params_per_layer == 0:
            return

        n_spatial = self.n_spatial
        # Early exit if trivial system
        if n_spatial <= 0:
            return

        for layer in range(self.layers):
            base = layer * self._params_per_layer
            idx = base

            # 1) Givens tree: OrbitalRotation on neighbor pairs across the chain
            for k, (a, b) in enumerate(self.neighbor_pairs):
                phi = params[idx + k]
                self._apply_orbital_rotation(a=a, b=b, phi=phi)
            idx += self._num_tree

            # 2) Backbone JZZ echo pre-rotation on each spatial orbital (alpha-beta within-orbital)
            if self._num_backbone_zeta == 1:
                zeta_raw = params[idx]
                zeta = qml.numpy.clip(zeta_raw, -self.zeta_cap, self.zeta_cap)
                idx += 1
                for s in range(n_spatial):
                    ai = self._alpha(s)
                    bi = self._beta(s)
                    if bi < self.n_qubits:
                        self._jzz(i=ai, j=bi, zeta=zeta)

            # 3) U_mix: XY on neighbor spatial pairs, spin-tied (alpha-alpha and beta-beta)
            for k, (a, b) in enumerate(self.neighbor_pairs):
                theta = params[idx + k]
                ai, bi = self._alpha(a), self._beta(a)
                aj, bj = self._alpha(b), self._beta(b)
                if aj < self.n_qubits:
                    self._xy(i=ai, j=aj, theta=theta)  # alpha-alpha
                if bj < self.n_qubits:
                    self._xy(i=bi, j=bj, theta=theta)  # beta-beta
            idx += self._num_mixer

            # 4) Backbone JZZ echo post-rotation (inverse)
            if self._num_backbone_zeta == 1:
                # reuse same clipped zeta from this layer (recompute deterministically)
                zeta_raw_echo = params[base + self._num_tree]
                zeta_echo = qml.numpy.clip(zeta_raw_echo, -self.zeta_cap, self.zeta_cap)
                for s in range(n_spatial):
                    ai = self._alpha(s)
                    bi = self._beta(s)
                    if bi < self.n_qubits:
                        self._jzz(i=ai, j=bi, zeta=-zeta_echo)

            # 5) Plaquette echo blocks (non-overlapping)
            for p in range(self._num_plaquettes):
                zetaP_raw = params[idx]
                idx += 1
                etaP = params[idx]
                idx += 1
                zetaP = qml.numpy.clip(zetaP_raw, -self.zeta_cap, self.zeta_cap)
                i, j = self.plaquettes[p]
                # wires
                p_w, q_w = self._alpha(i), self._alpha(j)
                r_w, s_w = self._beta(i), self._beta(j)
                if s_w < self.n_qubits:
                    # echo in
                    self._jzz(i=p_w, j=r_w, zeta=zetaP)
                    self._jzz(i=q_w, j=s_w, zeta=zetaP)
                    # mixers on diagonals (spin-conserving within spin channels here)
                    self._xy(i=p_w, j=q_w, theta=etaP)
                    self._xy(i=r_w, j=s_w, theta=etaP)
                    # echo out
                    self._jzz(i=p_w, j=r_w, zeta=-zetaP)
                    self._jzz(i=q_w, j=s_w, zeta=-zetaP)

            # 6) Two-level pFSWAP butterfly
            if self._num_pfswap == 2:
                eta1 = params[idx]
                idx += 1
                for a, b in self.pfswap_lvl1:
                    ai, aj = self._alpha(a), self._alpha(b)
                    bi, bj = self._beta(a), self._beta(b)
                    if aj < self.n_qubits:
                        qml.FermionicSWAP(phi=eta1, wires=[ai, aj])
                    if bj < self.n_qubits:
                        qml.FermionicSWAP(phi=eta1, wires=[bi, bj])

                eta2 = params[idx]
                idx += 1
                for a, b in self.pfswap_lvl2:
                    ai, aj = self._alpha(a), self._alpha(b)
                    bi, bj = self._beta(a), self._beta(b)
                    if aj < self.n_qubits:
                        qml.FermionicSWAP(phi=eta2, wires=[ai, aj])
                    if bj < self.n_qubits:
                        qml.FermionicSWAP(phi=eta2, wires=[bi, bj])

            # 7) Optional small symmetry-break channel (bounded)
            if self._num_break == 1:
                eps_raw = params[idx]
                idx += 1
                eps = qml.numpy.clip(eps_raw, -self.eps_cap, self.eps_cap)
                # Apply a tiny extra OrbitalRotation on the central bond (if exists)
                if n_spatial >= 2:
                    mid = (n_spatial - 1) // 2
                    self._apply_orbital_rotation(a=mid, b=mid + 1, phi=eps)

            # end of layer
