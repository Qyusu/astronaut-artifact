from typing import cast, List, Tuple, Optional

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HX_OVB_JLoc_LR_SU2_v2(BaseVQEAnsatz):
    """HX-OVB-JLoc-LR-SU2-v2: SU(2)-Exact Heisenberg IG with Givens-Orthonormal Low-Rank.

    Features (independent of n_qubits):
      - Start/End per-qubit RZ phases
      - OV-matching SU(2)-exact same-spin Heisenberg blocks + diagonal number couplings
      - Optional spin-flip (double-excitation) exchange per selected pairs
      - L macro-layers of neighbor Heisenberg + diagonal number couplings
      - Low-rank Jastrow: shared Givens rotation (SingleExcitation ladder, twin on α/β),
        diagonal ZZ and Z biases on first r rotated modes, then inverse rotation
      - Local on-site Jastrow per orbital (ZZ and symmetric Z biases)

    Args:
        device: device
        hamiltonian: molecular Hamiltonian (only get_* methods are used)
        L (int): number of macro entangling layers (default ceil(log2(n_orb)) if None)
        include_sx (bool): include spin-flip exchange (DoubleExcitation) per E_sx pair (default True)
        ring_topology (bool): wrap neighbor pairs (default False)
        spin_ordering (str): 'interleaved' or 'block' (default 'interleaved')
        include_layer_beta (bool): include number-number coupling in macro layers (default True)
        include_start_end_phases (bool): include start/end RZ phases (default True)
        include_local_jastrow (bool): include on-site ZZ + Z biases (default True)
        lr_rank (Optional[int]): low-rank modes r; if None, r = max(1, ceil(0.15*n_orb)) limited to 8 (default)
        lr_givens_depth (int): number of Givens ladder passes for LR rotation (default 2)
        prepare_hf (bool): prepare HF computational basis (default True)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        include_sx: bool = True,
        ring_topology: bool = False,
        spin_ordering: str = "interleaved",
        include_layer_beta: bool = True,
        include_start_end_phases: bool = True,
        include_local_jastrow: bool = True,
        lr_rank: Optional[int] = None,
        lr_givens_depth: int = 2,
        prepare_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Dimensions via allowed API
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        try:
            n_spin = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            n_spin = 0
        if n_spin <= 0:
            n_spin = int(self.hamiltonian.get_spin_orbitals())
        try:
            n_el = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_el = 0
        if n_el <= 0:
            n_el = int(self.hamiltonian.get_electrons())

        self.n_spin_orbitals: int = n_spin
        self.n_electrons: int = n_el
        self.n_orb: int = max(0, self.n_qubits // 2)
        self.n_occ: int = max(0, min(self.n_orb, self.n_electrons // 2))
        self.n_vir: int = max(0, self.n_orb - self.n_occ)

        # Hyperparameters
        self.ring_topology: bool = bool(ring_topology)
        self.spin_ordering: str = spin_ordering if spin_ordering in ("interleaved", "block") else "interleaved"
        self.include_layer_beta: bool = bool(include_layer_beta)
        self.include_sx: bool = bool(include_sx)
        self.include_start_end_phases: bool = bool(include_start_end_phases)
        self.include_local_jastrow: bool = bool(include_local_jastrow)
        self.prepare_hf: bool = bool(prepare_hf)
        self.lr_givens_depth: int = max(0, int(lr_givens_depth))

        # Defaults guided by idea
        if L is None:
            self.L = int(max(1, int(np.ceil(np.log2(max(1, self.n_orb))))))
        else:
            self.L = max(0, int(L))
        if lr_rank is None:
            r_auto = int(np.ceil(0.15 * max(1, self.n_orb)))
            self.lr_rank = int(max(1, min(r_auto, max(1, min(self.n_orb, 8)))))
        else:
            self.lr_rank = int(max(1, min(int(lr_rank), max(1, self.n_orb))))

        # Deterministic pair lists
        self.ov_pairs: List[Tuple[int, int]] = self._build_ov_pairs()
        self.layer_pairs: List[List[Tuple[int, int]]] = self._build_layer_pairs()
        self.sx_pairs: List[Tuple[int, int]] = self._build_sx_pairs()

        # Parameter counting
        n_params = 0
        if self.include_start_end_phases:
            n_params += 2 * self.n_qubits  # start
        # OV: per pair -> alpha (Heisenberg) + beta (number)
        n_params += 2 * len(self.ov_pairs)
        # Spin-exchange pairs (DoubleExcitation alpha + beta diag)
        if self.include_sx:
            n_params += 2 * len(self.sx_pairs)
        # Macro layers: per pair alpha + beta(optional)
        for pairs in self.layer_pairs:
            n_params += len(pairs)  # alpha
            if self.include_layer_beta:
                n_params += len(pairs)  # beta
        # Low-rank Givens rotation angles (shared α/β twin): depth * (n_orb-1)
        if self.n_orb >= 2 and self.lr_givens_depth > 0:
            n_params += self.lr_givens_depth * (self.n_orb - 1)
            # Diagonals on first r rotated modes: phi_k (ZZ) + psi_k (Z-bias)
            n_params += 2 * self.lr_rank
        # Local Jastrow per orbital: phi_p + psi_p
        if self.include_local_jastrow:
            n_params += 2 * self.n_orb
        if self.include_start_end_phases:
            n_params += 2 * self.n_qubits  # end

        self.n_params: int = int(n_params)

    # -------------------- wire helpers --------------------
    def _alpha_wire(self, orb: int) -> Optional[int]:
        if orb < 0 or orb >= self.n_orb:
            return None
        return (2 * orb) if self.spin_ordering == "interleaved" else orb

    def _beta_wire(self, orb: int) -> Optional[int]:
        if orb < 0 or orb >= self.n_orb:
            return None
        return (2 * orb + 1) if self.spin_ordering == "interleaved" else (orb + self.n_orb)

    # -------------------- pair builders -------------------
    def _build_ov_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        m = min(self.n_occ, self.n_vir)
        for i in range(m):
            o = i
            v = self.n_occ + i
            if v < self.n_orb:
                pairs.append((o, v))
        return pairs

    def _neighbor_pairs(self, parity: int = 0) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        end = self.n_orb - 1
        for i in range(parity, end, 2):
            j = i + 1
            if j < self.n_orb:
                pairs.append((i, j))
        if self.ring_topology and self.n_orb > 2:
            if (self.n_orb % 2 == 1 and parity == 1) or (self.n_orb % 2 == 0 and parity == 0):
                pairs.append((self.n_orb - 1, 0))
        return pairs

    def _build_layer_pairs(self) -> List[List[Tuple[int, int]]]:
        layers: List[List[Tuple[int, int]]] = []
        for ell in range(self.L):
            layers.append(self._neighbor_pairs(parity=ell % 2))
        return layers

    def _build_sx_pairs(self) -> List[Tuple[int, int]]:
        return self._neighbor_pairs(parity=0)

    # -------------------- blocks --------------------------
    @staticmethod
    def _heisenberg_pair(alpha: float, w1: int, w2: int) -> None:
        # exp(-i alpha S·S) with S·S=(XX+YY+ZZ)/4 -> each Ising angle = alpha/2
        ang = 0.5 * alpha
        qml.IsingXX(phi=ang, wires=[w1, w2])
        qml.IsingYY(phi=ang, wires=[w1, w2])
        qml.IsingZZ(phi=ang, wires=[w1, w2])

    def _number_coupling_pair(self, beta: float, p: int, q: int) -> None:
        wa = self._alpha_wire(p)
        wb = self._alpha_wire(q)
        wA = self._beta_wire(p)
        wB = self._beta_wire(q)
        # Four ZZ diagonals approximating n_p n_q structure (variational)
        if wa is not None and wb is not None:
            qml.IsingZZ(phi=beta, wires=[wa, wb])
        if wA is not None and wB is not None:
            qml.IsingZZ(phi=beta, wires=[wA, wB])
        if wa is not None and wB is not None:
            qml.IsingZZ(phi=beta, wires=[wa, wB])
        if wA is not None and wb is not None:
            qml.IsingZZ(phi=beta, wires=[wA, wb])

    def _sx_double_excitation(self, alpha: float, beta: float, p: int, q: int) -> None:
        wa = self._alpha_wire(p)
        wA = self._beta_wire(p)
        wb = self._alpha_wire(q)
        wB = self._beta_wire(q)
        if wa is not None and wA is not None and wb is not None and wB is not None:
            qml.DoubleExcitation(phi=alpha, wires=[wa, wA, wb, wB])
            # diagonal number coupling addon
            self._number_coupling_pair(beta=beta, p=p, q=q)

    def _givens_lr_rotation(self, angles: List[float], inverse: bool = False) -> None:
        # Apply lr_givens_depth passes of neighbor SingleExcitations on both spins with shared angles.
        # angles length = depth * (n_orb-1), arranged by [pass0 ladder, pass1 ladder, ...]
        idx = 0
        seq: List[Tuple[int, int, float]] = []
        for d in range(self.lr_givens_depth):
            for i in range(self.n_orb - 1):
                seq.append((i, i + 1, angles[idx]))
                idx += 1
        if inverse:
            seq = list(reversed([(i, j, -ang) for (i, j, ang) in seq]))
        for (i, j, ang) in seq:
            wa_i = self._alpha_wire(i)
            wa_j = self._alpha_wire(j)
            wb_i = self._beta_wire(i)
            wb_j = self._beta_wire(j)
            if wa_i is not None and wa_j is not None:
                qml.SingleExcitation(phi=ang, wires=[wa_i, wa_j])
            if wb_i is not None and wb_j is not None:
                qml.SingleExcitation(phi=ang, wires=[wb_i, wb_j])

    # -------------------- circuit ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HX-OVB-JLoc-LR-SU2-v2 ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params
        """
        # HF reference
        if self.prepare_hf:
            n1 = int(min(self.n_qubits, self.n_electrons))
            bits = np.zeros(self.n_qubits, dtype=int)
            if n1 > 0:
                bits[:n1] = 1
            qml.BasisState(state=bits, wires=range(self.n_qubits))

        p_idx = 0

        # Start phases
        if self.include_start_end_phases:
            for w in range(self.n_qubits):
                qml.RZ(phi=params[p_idx], wires=w)
                p_idx += 1

        # OV blocks
        for (o, v) in self.ov_pairs:
            wa_o = self._alpha_wire(o)
            wa_v = self._alpha_wire(v)
            wA_o = self._beta_wire(o)
            wA_v = self._beta_wire(v)
            alpha_ov = params[p_idx]
            p_idx += 1
            beta_ov = params[p_idx]
            p_idx += 1
            if wa_o is not None and wa_v is not None:
                self._heisenberg_pair(alpha=alpha_ov, w1=wa_o, w2=wa_v)
            if wA_o is not None and wA_v is not None:
                self._heisenberg_pair(alpha=alpha_ov, w1=wA_o, w2=wA_v)
            self._number_coupling_pair(beta=beta_ov, p=o, q=v)

        # Spin-exchange (double excitation) pairs
        if self.include_sx:
            for (p, q) in self.sx_pairs:
                alpha_sx = params[p_idx]
                p_idx += 1
                beta_sx = params[p_idx]
                p_idx += 1
                self._sx_double_excitation(alpha=alpha_sx, beta=beta_sx, p=p, q=q)

        # Macro IG layers
        for pairs in self.layer_pairs:
            for (p, q) in pairs:
                alpha_l = params[p_idx]
                p_idx += 1
                wa = self._alpha_wire(p)
                wb = self._alpha_wire(q)
                wA = self._beta_wire(p)
                wB = self._beta_wire(q)
                if wa is not None and wb is not None:
                    self._heisenberg_pair(alpha=alpha_l, w1=wa, w2=wb)
                if wA is not None and wB is not None:
                    self._heisenberg_pair(alpha=alpha_l, w1=wA, w2=wB)
                if self.include_layer_beta:
                    beta_l = params[p_idx]
                    p_idx += 1
                    self._number_coupling_pair(beta=beta_l, p=p, q=q)

        # Low-rank Jastrow via shared Givens rotation
        if self.n_orb >= 2 and self.lr_givens_depth > 0:
            n_giv = self.lr_givens_depth * (self.n_orb - 1)
            lr_angles = [params[p_idx + k] for k in range(n_giv)]
            p_idx += n_giv
            self._givens_lr_rotation(angles=lr_angles, inverse=False)
            # Diagonals on first r rotated modes
            for k in range(min(self.lr_rank, self.n_orb)):
                wa = self._alpha_wire(k)
                wA = self._beta_wire(k)
                phi_k = params[p_idx]
                p_idx += 1
                psi_k = params[p_idx]
                p_idx += 1
                if wa is not None and wA is not None:
                    qml.IsingZZ(phi=phi_k, wires=[wa, wA])
                if wa is not None:
                    qml.RZ(phi=psi_k, wires=wa)
                if wA is not None:
                    qml.RZ(phi=psi_k, wires=wA)
            self._givens_lr_rotation(angles=lr_angles, inverse=True)

        # Local on-site Jastrow
        if self.include_local_jastrow:
            for p in range(self.n_orb):
                wa = self._alpha_wire(p)
                wA = self._beta_wire(p)
                phi_p = params[p_idx]
                p_idx += 1
                psi_p = params[p_idx]
                p_idx += 1
                if wa is not None and wA is not None:
                    qml.IsingZZ(phi=phi_p, wires=[wa, wA])
                if wa is not None:
                    qml.RZ(phi=psi_p, wires=wa)
                if wA is not None:
                    qml.RZ(phi=psi_p, wires=wA)

        # End phases
        if self.include_start_end_phases:
            for w in range(self.n_qubits):
                qml.RZ(phi=params[p_idx], wires=w)
                p_idx += 1

        # No measurements here.
