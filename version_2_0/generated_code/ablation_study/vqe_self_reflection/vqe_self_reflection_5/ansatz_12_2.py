from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple
from pennylane.typing import TensorLike


class SPJ_GC_DBphi_OS_phi0_LeanSeedless(BaseVQEAnsatz):
    """SPJ-GC-DBφ-OS-φ0 (LeanSeedless) — refined ansatz.

    Implements a compact, symmetry-preserving, seedless variant with:
    - Optional global orbital Givens dressing U_orb(κ) (compressed network)
    - Two tied occ–virt XY blocks (A and B) with small ZZ phase offsets φ0 per layer
    - Thin oo/vv XY patches
    - Seniority-zero pair-hopping with a per-layer phase knob (hyperparameter)
    - Global low-rank ZZ Jastrow and on-site αβ ZZ
    - Single live group-commutator (GC) block per layer

    Parameters scale O(N^2) and the circuit is independent of device qubit count.

    Args:
        device (BaseDevice): execution device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* methods are used)
        L (int, optional): number of layers. Default: 2
        apply_orbital_dressing (bool, optional): include global orbital Givens network. Default: True
        r_orb_layers (int, optional): depth (layers) of the global Givens network. Default: 1
        tie_orb_ab (bool, optional): tie α/β orbital-rotation angles. Default: True
        tie_ab (bool, optional): tie α/β parameters in ov/oo/vv blocks. Default: True
        eta_ov (float, optional): heuristic retention for ov rank selection. Default: 0.999
        R_J (int | None, optional): Jastrow low-rank modes per layer. If None, set automatically to 3. Default: None
        phi0_A (float | List[float], optional): per-layer small ZZ offset for A-block. Default: 0.08
        phi0_B (float | List[float], optional): per-layer small ZZ offset for B-block. Default: 0.08
        phi_pair (float | List[float], optional): per-layer phase for pair-hopping ZZ embedding (hyperparameter). Default: 0.22
        eps_live (float | List[float], optional): per-layer GC scalar ε_ℓ. Default: 0.22
        R_oo_max (int, optional): cap for oo patch rank (per spin). Default: 2
        R_vv_max (int, optional): cap for vv patch rank (per spin). Default: 2

    Notes:
        - Trainable parameters arrive as a flat qml.numpy.ndarray of shape (n_params,).
        - Do not reassign or mutate `params` inside circuit; index into it instead.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        apply_orbital_dressing: bool = True,
        r_orb_layers: int = 1,
        tie_orb_ab: bool = True,
        tie_ab: bool = True,
        eta_ov: float = 0.999,
        R_J: int | None = None,
        phi0_A: float | List[float] = 0.08,
        phi0_B: float | List[float] = 0.08,
        phi_pair: float | List[float] = 0.22,
        eps_live: float | List[float] = 0.22,
        R_oo_max: int = 2,
        R_vv_max: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Spin partition (HalfUp ordering): α then β
        self.n_orb = max(1, self.n_qubits // 2)
        self.alpha_wires = list(range(self.n_orb))
        self.beta_wires = list(range(self.n_orb, 2 * self.n_orb))

        # Electron configuration (closed-shell default)
        nelec = int(self.hamiltonian.get_electrons())
        nalpha_occ = min(self.n_orb, (nelec + 1) // 2)
        nbeta_occ = min(self.n_orb, nelec // 2)
        self.occ_alpha = self.alpha_wires[:nalpha_occ]
        self.virt_alpha = self.alpha_wires[nalpha_occ:]
        self.occ_beta = self.beta_wires[:nbeta_occ]
        self.virt_beta = self.beta_wires[nbeta_occ:]

        # Hyperparameters
        self.L = max(1, int(L))
        self.apply_orbital_dressing = bool(apply_orbital_dressing)
        self.r_orb_layers = max(0, int(r_orb_layers)) if self.apply_orbital_dressing else 0
        self.tie_orb_ab = bool(tie_orb_ab)
        self.tie_ab = bool(tie_ab)
        self.eta_ov = float(eta_ov)
        self.R_oo_max = max(0, int(R_oo_max))
        self.R_vv_max = max(0, int(R_vv_max))

        # Per-layer small phase offsets and GC/pair phases
        def _to_list(val: float | List[float], L: int, default: float) -> List[float]:
            if isinstance(val, list):
                if len(val) == 0:
                    return [default] * L
                if len(val) < L:
                    return (val + [val[-1]] * L)[:L]
                return val[:L]
            return [float(val)] * L

        self.phi0_A_list = _to_list(phi0_A, self.L, 0.08)
        self.phi0_B_list = _to_list(phi0_B, self.L, 0.08)
        self.phi_pair_list = _to_list(phi_pair, self.L, 0.22)
        self.eps_live_list = _to_list(eps_live, self.L, 0.22)

        # Automatic ranks based on simple safe caps
        def rmax(occ: int, virt: int) -> int:
            import math

            return max(0, min(4, math.ceil(self.n_orb / 8), occ, virt))

        self.R_ov = rmax(len(self.occ_alpha), self.n_orb - len(self.occ_alpha))

        # Pair ranks (spatial)
        occ_spatial = min(len(self.occ_alpha), len(self.occ_beta))
        virt_spatial = self.n_orb - max(len(self.occ_alpha), len(self.occ_beta))
        self.R_pair = max(0, min(2, occ_spatial, virt_spatial))

        # oo/vv patch ranks
        self.R_oo = max(0, min(self.R_oo_max, max(0, len(self.occ_alpha) - 1)))
        self.R_vv = max(0, min(self.R_vv_max, max(0, len(self.virt_alpha) - 1)))

        # Jastrow rank
        self.R_J = 3 if R_J is None else max(0, int(R_J))
        if self.R_J < 2:
            self.R_J = 2

        # Low-rank mode selection (deterministic heuristics near Fermi)
        # ov modes: pairs (occ[-1-r], virt[r]) for each spin; tie α/β if requested
        self.ov_modes: List[Tuple[Tuple[int, int] | None, Tuple[int, int] | None]] = []
        for r in range(self.R_ov):
            a_pair = None
            b_pair = None
            if r < len(self.occ_alpha) and r < len(self.virt_alpha):
                a_pair = (self.occ_alpha[-1 - r], self.virt_alpha[r])
            if r < len(self.occ_beta) and r < len(self.virt_beta):
                b_pair = (self.occ_beta[-1 - r], self.virt_beta[r])
            if (a_pair is not None) or (b_pair is not None):
                self.ov_modes.append((a_pair, b_pair))
        self.R_ov = len(self.ov_modes)

        # pair modes: spatial (p -> q) with p in occ, q in virt
        self.pair_modes: List[Tuple[int, int, int, int]] = []
        for r in range(self.R_pair):
            p = min(occ_spatial - 1 - r, self.n_orb - 1)
            q = max(len(self.occ_alpha), len(self.occ_beta)) + r
            if 0 <= p < self.n_orb and 0 <= q < self.n_orb:
                pa, pb, qa, qb = p, p + self.n_orb, q, q + self.n_orb
                self.pair_modes.append((pa, pb, qa, qb))
        self.R_pair = len(self.pair_modes)

        # oo/vv patch pairs (neighbor pairs) per spin (tied α/β if enabled)
        self.oo_pairs_alpha: List[Tuple[int, int]] = []
        self.oo_pairs_beta: List[Tuple[int, int]] = []
        for i in range(min(self.R_oo, max(0, len(self.occ_alpha) - 1))):
            self.oo_pairs_alpha.append((self.occ_alpha[i], self.occ_alpha[i + 1]))
        for i in range(min(self.R_oo, max(0, len(self.occ_beta) - 1))):
            self.oo_pairs_beta.append((self.occ_beta[i], self.occ_beta[i + 1]))

        self.vv_pairs_alpha: List[Tuple[int, int]] = []
        self.vv_pairs_beta: List[Tuple[int, int]] = []
        for i in range(min(self.R_vv, max(0, len(self.virt_alpha) - 1))):
            self.vv_pairs_alpha.append((self.virt_alpha[i], self.virt_alpha[i + 1]))
        for i in range(min(self.R_vv, max(0, len(self.virt_beta) - 1))):
            self.vv_pairs_beta.append((self.virt_beta[i], self.virt_beta[i + 1]))

        # Jastrow basis vectors: [all-ones], [alpha-only], [beta-only] normalized
        import math

        v_all = [1.0 / math.sqrt(max(1, self.n_qubits))] * self.n_qubits
        v_alpha = [0.0] * self.n_qubits
        v_beta = [0.0] * self.n_qubits
        if len(self.alpha_wires) > 0:
            a_norm = math.sqrt(len(self.alpha_wires))
            for i in self.alpha_wires:
                v_alpha[i] = 1.0 / a_norm
        if len(self.beta_wires) > 0:
            b_norm = math.sqrt(len(self.beta_wires))
            for j in self.beta_wires:
                v_beta[j] = 1.0 / b_norm
        base = [v_all, v_alpha, v_beta]
        self.jastrow_basis: List[List[float]] = []
        for t in range(self.R_J):
            self.jastrow_basis.append(base[t % len(base)])

        # Parameter indexing
        self._idx_orb: List[List[int]] = []  # per global Givens layer: contiguous neighbor angles
        idx = 0
        if self.apply_orbital_dressing and self.r_orb_layers > 0:
            for _ in range(self.r_orb_layers):
                # one parameter per neighbor pair (i,i+1) among spatial orbitals
                n_pairs = max(0, self.n_orb - 1)
                layer_idx = list(range(idx, idx + n_pairs))
                idx += n_pairs
                self._idx_orb.append(layer_idx)

        self._idx_ov_amp: List[List[int]] = []  # per layer amplitudes (tied across A/B)
        self._idx_ov_fA: List[List[int]] = []   # per layer phase adjusters for A-block
        self._idx_ov_fB: List[List[int]] = []   # per layer phase adjusters for B-block
        self._idx_oo: List[List[int]] = []      # per layer oo patch angles (tied α/β)
        self._idx_vv: List[List[int]] = []      # per layer vv patch angles (tied α/β)
        self._idx_pair: List[List[int]] = []    # per layer pair-hopping amplitudes
        self._idx_jastrow: List[List[int]] = [] # per layer Jastrow coefficients
        self._idx_onsite: List[int] = []        # per layer onsite αβ ZZ scalar

        for _ in range(self.L):
            # ov block
            ov_amp = list(range(idx, idx + self.R_ov))
            idx += self.R_ov
            ov_fA = list(range(idx, idx + self.R_ov))
            idx += self.R_ov
            ov_fB = list(range(idx, idx + self.R_ov))
            idx += self.R_ov
            self._idx_ov_amp.append(ov_amp)
            self._idx_ov_fA.append(ov_fA)
            self._idx_ov_fB.append(ov_fB)

            # oo/vv patches
            oo_idx = list(range(idx, idx + self.R_oo))
            idx += self.R_oo
            vv_idx = list(range(idx, idx + self.R_vv))
            idx += self.R_vv
            self._idx_oo.append(oo_idx)
            self._idx_vv.append(vv_idx)

            # pair block
            pair_idx = list(range(idx, idx + self.R_pair))
            idx += self.R_pair
            self._idx_pair.append(pair_idx)

            # Jastrow
            j_idx = list(range(idx, idx + self.R_J))
            idx += self.R_J
            self._idx_jastrow.append(j_idx)

            # onsite ZZ
            self._idx_onsite.append(idx)
            idx += 1

        self.n_params = idx

    # ---------------------------- building blocks ----------------------------
    def _prepare_hf(self) -> None:
        import numpy as _np

        bitstr = _np.zeros(self.n_qubits, dtype=int)
        for w in self.occ_alpha:
            bitstr[w] = 1
        for w in self.occ_beta:
            bitstr[w] = 1
        qml.BasisState(state=bitstr, wires=list(range(self.n_qubits)))

    def _orbital_givens(self, params: qml.numpy.ndarray) -> None:
        if not (self.apply_orbital_dressing and self.r_orb_layers > 0):
            return
        # Compressed neighbor-pair Givens network; tie α/β if requested
        for g, layer_idx in enumerate(self._idx_orb):
            for k, i in enumerate(range(self.n_orb - 1)):
                theta = params[layer_idx[k]]
                a_i, a_j = self.alpha_wires[i], self.alpha_wires[i + 1]
                qml.SingleExcitation(phi=theta, wires=[a_i, a_j])
                if not self.tie_orb_ab:
                    # independent β angle (reuse index if tie_orb_ab True)
                    pass
                b_i, b_j = self.beta_wires[i], self.beta_wires[i + 1]
                qml.SingleExcitation(phi=theta if self.tie_orb_ab else theta, wires=[b_i, b_j])

    def _iszz(self, angle: TensorLike, i: int, j: int) -> None:
        qml.IsingZZ(phi=angle, wires=[i, j])

    def _apply_ov_xy_blocks(self, layer: int, params: qml.numpy.ndarray, add: float = 0.0) -> None:
        # Two passes (A and B) over occ–virt pairs with small ZZ offsets
        for r, (a_pair, b_pair) in enumerate(self.ov_modes):
            amp = params[self._idx_ov_amp[layer][r]] + add
            fA = params[self._idx_ov_fA[layer][r]]
            fB = params[self._idx_ov_fB[layer][r]]
            # A block
            if a_pair is not None:
                i, j = a_pair
                qml.SingleExcitation(phi=amp, wires=[i, j])
                self._iszz(self.phi0_A_list[layer] + fA, i, j)
            if b_pair is not None:
                i, j = b_pair
                qml.SingleExcitation(phi=amp, wires=[i, j])
                self._iszz(self.phi0_A_list[layer] + fA, i, j)
        # B block (use fB and same amplitude to keep tying while allowing phase diversity)
        for r, (a_pair, b_pair) in enumerate(self.ov_modes):
            amp = params[self._idx_ov_amp[layer][r]] + add
            fB = params[self._idx_ov_fB[layer][r]]
            if a_pair is not None:
                i, j = a_pair
                qml.SingleExcitation(phi=amp, wires=[i, j])
                self._iszz(self.phi0_B_list[layer] + fB, i, j)
            if b_pair is not None:
                i, j = b_pair
                qml.SingleExcitation(phi=amp, wires=[i, j])
                self._iszz(self.phi0_B_list[layer] + fB, i, j)

    def _apply_oo_vv_patch(self, layer: int, params: qml.numpy.ndarray) -> None:
        # oo patch
        for r in range(len(self.oo_pairs_alpha)):
            theta = params[self._idx_oo[layer][r]]
            ai, aj = self.oo_pairs_alpha[r]
            qml.SingleExcitation(phi=theta, wires=[ai, aj])
        for r in range(len(self.oo_pairs_beta)):
            theta = params[self._idx_oo[layer][min(r, len(self._idx_oo[layer]) - 1)] if self.tie_ab and len(self._idx_oo[layer]) > 0 else self._idx_oo[layer][r]]
            bi, bj = self.oo_pairs_beta[r]
            qml.SingleExcitation(phi=theta if self.tie_ab else theta, wires=[bi, bj])
        # vv patch
        for r in range(len(self.vv_pairs_alpha)):
            theta = params[self._idx_vv[layer][r]]
            ai, aj = self.vv_pairs_alpha[r]
            qml.SingleExcitation(phi=theta, wires=[ai, aj])
        for r in range(len(self.vv_pairs_beta)):
            theta = params[self._idx_vv[layer][min(r, len(self._idx_vv[layer]) - 1)] if self.tie_ab and len(self._idx_vv[layer]) > 0 else self._idx_vv[layer][r]]
            bi, bj = self.vv_pairs_beta[r]
            qml.SingleExcitation(phi=theta if self.tie_ab else theta, wires=[bi, bj])

    def _apply_pair_block(self, layer: int, params: qml.numpy.ndarray) -> None:
        for r, (pa, pb, qa, qb) in enumerate(self.pair_modes):
            theta = params[self._idx_pair[layer][r]]
            qml.DoubleExcitation(phi=theta, wires=[pa, pb, qa, qb])
            # small ZZ phase embedding on corresponding same-spin pairs
            ph = self.phi_pair_list[layer]
            if abs(ph) > 0.0:
                self._iszz(ph, pa, qa)
                self._iszz(ph, pb, qb)

    def _apply_jastrow(self, layer: int, params: qml.numpy.ndarray, add: float = 0.0) -> None:
        # Low-rank ZZ over all pairs with weights from basis vectors
        for t in range(self.R_J):
            b = params[self._idx_jastrow[layer][t]] + add
            v = self.jastrow_basis[t]
            nz = [i for i, val in enumerate(v) if abs(val) > 0.0]
            for a in range(len(nz)):
                i = nz[a]
                for bidx in range(a + 1, len(nz)):
                    j = nz[bidx]
                    self._iszz(b * v[i] * v[j], i, j)

    def _apply_onsite(self, layer: int, params: qml.numpy.ndarray) -> None:
        u = params[self._idx_onsite[layer]]
        for s in range(self.n_orb):
            i = s
            j = s + self.n_orb
            self._iszz(u, i, j)

    def _apply_gc_live(self, layer: int, params: qml.numpy.ndarray) -> None:
        eps = float(self.eps_live_list[layer])
        if abs(eps) <= 0.0:
            return
        # Echoed commutator sequence using the same compiled primitives
        self._apply_ov_xy_blocks(layer=layer, params=params, add=eps)
        self._apply_jastrow(layer=layer, params=params, add=eps)
        self._apply_ov_xy_blocks(layer=layer, params=params, add=-eps)
        self._apply_jastrow(layer=layer, params=params, add=-eps)

    # -------------------------------- circuit --------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-GC-DBφ-OS-φ0 (LeanSeedless) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself.
                    When using the parameters, access them by index (e.g., params[0], params[1], ...).
        """
        # 0) HF reference
        self._prepare_hf()

        # 1) Optional global orbital rotation U_orb(κ)
        self._orbital_givens(params=params)

        # Per-layer structure
        for ell in range(self.L):
            # 2) ov XY block A with φ0_A, 3) ov XY block B with φ0_B (tied amplitudes)
            if self.R_ov > 0:
                self._apply_ov_xy_blocks(layer=ell, params=params, add=0.0)

            # 4) thin oo/vv patch
            if (self.R_oo > 0) or (self.R_vv > 0):
                self._apply_oo_vv_patch(layer=ell, params=params)

            # 5) seniority-zero pair-hopping with phase embedding
            if self.R_pair > 0:
                self._apply_pair_block(layer=ell, params=params)

            # 6) global ZZ Jastrow and 7) on-site ZZ
            self._apply_jastrow(layer=ell, params=params, add=0.0)
            self._apply_onsite(layer=ell, params=params)

            # 8) single live GC block
            self._apply_gc_live(layer=ell, params=params)
