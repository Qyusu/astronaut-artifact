from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple
import numpy as np


class SPJ_GC_DBphi_OS_phi0_Seed(BaseVQEAnsatz):
    """SPJ-GC-DBφ-OS-φ0+Seed (round-2 refined) ansatz.

    Design highlights (implemented subset):
    - Particle number and Sz conservation via spin-preserving excitations and α/β tying.
    - Seniority-zero pair block via tied double-excitation matchgates.
    - Diagonal Jastrow layers (same-spin global low-rank + onsite αβ ZZ).
    - Small global phases φ0 on ov-XY blocks to restore gradients.
    - Group-commutator (GC) live step and a small seed excitation per layer.

    Resource/scaling:
    - Parameters scale O(L * (R_ov + R_pair + R_J)), gates scale O(L * N^2).
    - All defaults are independent of device qubit count; adapt to Hamiltonian size.

    Note:
    - This class performs state initialization (HF reference). Trainable params are provided
      externally via the optimization loop and must be a flat array of shape (n_params,).

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular hamiltonian (uses only allowed get_* methods)
        L (int, optional): number of layers. Default: 2
        mapping (str, optional): fermion-to-qubit mapping label (for guidance only). Default: "jw-halfup"
        tie_ab (bool, optional): tie α/β ov-XY parameters. Default: True
        phi0_A (float, optional): small ZZ phase offset for α-ov XY block. Default: 0.05
        phi0_B (float, optional): small ZZ phase offset for β-ov XY block. Default: 0.05
        phi_pair (float, optional): small ZZ phase for pair-hopping compilation. Default: 0.25
        eps_live (float or List[float], optional): GC live scalar(s) per layer. Default: 0.20
        eps_seed (float or List[float], optional): seed scalar(s) per layer. Default: 0.08
        R_J (int, optional): Jastrow global rank (same-spin). If None, set to 2. Default: None

    Example:
        Instantiate and supply an initial parameter vector of size ansatz.n_params to your optimizer.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        mapping: str = "jw-halfup",
        tie_ab: bool = True,
        phi0_A: float = 0.05,
        phi0_B: float = 0.05,
        phi_pair: float = 0.25,
        eps_live: float | List[float] = 0.20,
        eps_seed: float | List[float] = 0.08,
        R_J: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Spin-orbital partition (HalfUp ordering: all alpha first, then beta)
        self.n_orb = max(1, self.n_qubits // 2)
        self.alpha_wires = list(range(self.n_orb))
        self.beta_wires = list(range(self.n_orb, 2 * self.n_orb))

        # Electron counts (closed-shell defaulting; clipped to orbital counts)
        nelec = int(self.hamiltonian.get_electrons())
        nalpha_occ = min(self.n_orb, (nelec + 1) // 2)
        nbeta_occ = min(self.n_orb, nelec // 2)
        self.occ_alpha = self.alpha_wires[:nalpha_occ]
        self.virt_alpha = self.alpha_wires[nalpha_occ:]
        self.occ_beta = self.beta_wires[:nbeta_occ]
        self.virt_beta = self.beta_wires[nbeta_occ:]

        # Hyperparameters
        self.L = max(1, int(L))
        self.mapping = mapping
        self.tie_ab = bool(tie_ab)
        self.phi0_A = float(phi0_A)
        self.phi0_B = float(phi0_B)
        self.phi_pair = float(phi_pair)

        # Per-layer GC scalars
        if isinstance(eps_live, list):
            self.eps_live_list = (eps_live + [eps_live[-1]] * self.L)[: self.L] if eps_live else [0.20] * self.L
        else:
            self.eps_live_list = [float(eps_live)] * self.L
        if isinstance(eps_seed, list):
            self.eps_seed_list = (eps_seed + [eps_seed[-1]] * self.L)[: self.L] if eps_seed else [0.08] * self.L
        else:
            self.eps_seed_list = [float(eps_seed)] * self.L

        # Automatic ranks
        def rmax(occ: int, virt: int) -> int:
            import math

            return max(0, min(4, math.ceil(self.n_orb / 8), occ, virt))

        R_A_cand = rmax(len(self.occ_alpha), self.n_orb - len(self.occ_alpha))
        R_B_cand = rmax(len(self.occ_beta), self.n_orb - len(self.occ_beta))
        self.R_ov = min(R_A_cand, R_B_cand) if self.tie_ab else (R_A_cand, R_B_cand)

        # Pair ranks from spatial occupations
        occ_spatial = min(len(self.occ_alpha), len(self.occ_beta))
        virt_spatial = self.n_orb - max(len(self.occ_alpha), len(self.occ_beta))
        self.R_pair = max(0, min(2, occ_spatial, virt_spatial))

        # Jastrow global rank (two uniform same-spin vectors by default)
        self.R_J = 2 if R_J is None else max(0, int(R_J))
        if self.R_J < 2:
            self.R_J = 2  # keep two uniform same-spin modes for stability

        # Build ov mode pairs (closest to Fermi level)
        self.ov_modes: List[Tuple[Tuple[int, int] | None, Tuple[int, int] | None]] = []
        if self.tie_ab:
            R_use = self.R_ov
            for r in range(R_use):
                a_pair = None
                b_pair = None
                if r < len(self.occ_alpha) and r < len(self.virt_alpha):
                    a_pair = (self.occ_alpha[-1 - r], self.virt_alpha[r])
                if r < len(self.occ_beta) and r < len(self.virt_beta):
                    b_pair = (self.occ_beta[-1 - r], self.virt_beta[r])
                if (a_pair is not None) or (b_pair is not None):
                    self.ov_modes.append((a_pair, b_pair))
            self.R_ov = len(self.ov_modes)
        else:
            # Separate lists if needed in future (not used by default)
            pass

        # Build pair (double-excitation) modes on spatial orbitals near Fermi
        self.pair_modes: List[Tuple[int, int, int, int]] = []
        for r in range(self.R_pair):
            p = min(occ_spatial - 1 - r, self.n_orb - 1)
            q = max(len(self.occ_alpha), len(self.occ_beta)) + r
            if 0 <= p < self.n_orb and 0 <= q < self.n_orb:
                self.pair_modes.append((p, p + self.n_orb, q, q + self.n_orb))
        self.R_pair = len(self.pair_modes)

        # Jastrow basis vectors (uniform within spin sectors)
        import math

        v_alpha = [0.0] * self.n_qubits
        v_beta = [0.0] * self.n_qubits
        norm_a = math.sqrt(max(1, len(self.alpha_wires)))
        norm_b = math.sqrt(max(1, len(self.beta_wires)))
        for i in self.alpha_wires:
            v_alpha[i] = 1.0 / norm_a
        for j in self.beta_wires:
            v_beta[j] = 1.0 / norm_b
        # pad/replicate to length R_J
        self.jastrow_basis: List[List[float]] = []
        basis_base = [v_alpha, v_beta]
        for t in range(self.R_J):
            self.jastrow_basis.append(basis_base[t % 2])

        # Parameter indexing
        self._idx_ov_a: List[List[int]] = []  # per layer: R_ov amplitudes
        self._idx_ov_f: List[List[int]] = []  # per layer: R_ov phase offsets
        self._idx_pair_c: List[List[int]] = []  # per layer: R_pair amplitudes
        self._idx_j_b: List[List[int]] = []  # per layer: R_J same-spin Jastrow scalars
        self._idx_u_on: List[int] = []  # per layer: onsite ZZ scalar

        idx = 0
        for _ in range(self.L):
            # ov XY (tied α/β): amplitudes and phase-adders
            ov_a = list(range(idx, idx + self.R_ov))
            idx += self.R_ov
            ov_f = list(range(idx, idx + self.R_ov))
            idx += self.R_ov
            self._idx_ov_a.append(ov_a)
            self._idx_ov_f.append(ov_f)

            # pair block
            pair_c = list(range(idx, idx + self.R_pair))
            idx += self.R_pair
            self._idx_pair_c.append(pair_c)

            # Jastrow globals (same-spin)
            j_b = list(range(idx, idx + self.R_J))
            idx += self.R_J
            self._idx_j_b.append(j_b)

            # onsite αβ ZZ scalar
            self._idx_u_on.append(idx)
            idx += 1

        self.n_params = idx

    def _phase_gadget(self, angle: float, i: int, j: int) -> None:
        # Compiled ZZ via CNOT-RZ-CNOT (phase-gadget)
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=2.0 * angle, wires=j)
        qml.CNOT(wires=[i, j])

    def _apply_xy_ov_layer(self, layer: int, params: np.ndarray, add: float = 0.0) -> None:
        # Tied α/β ov SingleExcitations with small ZZ phase offsets per mode
        for r, (a_pair, b_pair) in enumerate(self.ov_modes):
            theta = params[self._idx_ov_a[layer][r]] + add
            phi_add = params[self._idx_ov_f[layer][r]]
            if a_pair is not None:
                i, j = a_pair
                qml.SingleExcitation(phi=theta, wires=[i, j])
                self._phase_gadget(self.phi0_A + phi_add, i, j)
            if b_pair is not None:
                i, j = b_pair
                qml.SingleExcitation(phi=theta, wires=[i, j])
                self._phase_gadget(self.phi0_B + phi_add, i, j)

    def _apply_pair_layer(self, layer: int, params: np.ndarray) -> None:
        # Seniority-zero, number- and Sz-conserving pair hopping with optional ZZ phases
        for r, (pa, pb, qa, qb) in enumerate(self.pair_modes):
            theta = params[self._idx_pair_c[layer][r]]
            qml.DoubleExcitation(phi=theta, wires=[pa, pb, qa, qb])
            if abs(self.phi_pair) > 0.0:
                self._phase_gadget(self.phi_pair, pa, qa)
                self._phase_gadget(self.phi_pair, pb, qb)

    def _apply_jastrow_layer(self, layer: int, params: np.ndarray, add: float = 0.0) -> None:
        # Same-spin global low-rank ZZ
        for t in range(self.R_J):
            b = params[self._idx_j_b[layer][t]] + add
            v = self.jastrow_basis[t]
            # apply for i<j where both nonzero
            nz = [i for i, val in enumerate(v) if abs(val) > 0.0]
            for a in range(len(nz)):
                i = nz[a]
                for bidx in range(a + 1, len(nz)):
                    j = nz[bidx]
                    self._phase_gadget(b * v[i] * v[j], i, j)

    def _apply_onsite_layer(self, layer: int, params: np.ndarray) -> None:
        u = params[self._idx_u_on[layer]]
        for s in range(self.n_orb):
            i = s
            j = s + self.n_orb
            self._phase_gadget(u, i, j)

    def _apply_gc_live(self, layer: int, params: np.ndarray) -> None:
        eps = float(self.eps_live_list[layer])
        if abs(eps) <= 0.0:
            return
        # U_XY(+eps) U_ZZ(+eps) U_XY(-eps) U_ZZ(-eps)
        self._apply_xy_ov_layer(layer=layer, params=params, add=eps)
        self._apply_jastrow_layer(layer=layer, params=params, add=eps)
        self._apply_xy_ov_layer(layer=layer, params=params, add=-eps)
        self._apply_jastrow_layer(layer=layer, params=params, add=-eps)

    def _apply_gc_seed(self, layer: int) -> None:
        eps = float(self.eps_seed_list[layer])
        if abs(eps) <= 0.0 or len(self.ov_modes) == 0:
            return
        a_pair, b_pair = self.ov_modes[0]
        if a_pair is not None:
            qml.SingleExcitation(phi=eps, wires=list(a_pair))
        if b_pair is not None:
            qml.SingleExcitation(phi=eps, wires=list(b_pair))

    def _prepare_hf(self) -> None:
        # Prepare Hartree-Fock reference state (HalfUp ordering)
        import numpy as _np

        bitstr = _np.zeros(self.n_qubits, dtype=int)
        for w in self.occ_alpha:
            bitstr[w] = 1
        for w in self.occ_beta:
            bitstr[w] = 1
        qml.BasisState(state=bitstr, wires=list(range(self.n_qubits)))

    def circuit(self, params: np.ndarray) -> None:
        """Define the SPJ-GC-DBφ-OS-φ0+Seed ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself. Access by index only.
        """
        # 0) Reference state
        self._prepare_hf()

        # Layered structure
        for ell in range(self.L):
            # 1) ov XY with small φ0 phase offsets (tied α/β)
            if self.R_ov > 0:
                self._apply_xy_ov_layer(layer=ell, params=params, add=0.0)

            # 2) Seniority-zero pair block with small ZZ phase embedding
            if self.R_pair > 0:
                self._apply_pair_layer(layer=ell, params=params)

            # 3) Global same-spin Jastrow + 4) Onsite αβ ZZ
            self._apply_jastrow_layer(layer=ell, params=params, add=0.0)
            self._apply_onsite_layer(layer=ell, params=params)

            # 5) Group-commutator live block
            self._apply_gc_live(layer=ell, params=params)

            # 6) Seed gadget (small excitation on top ov mode)
            self._apply_gc_seed(layer=ell)
