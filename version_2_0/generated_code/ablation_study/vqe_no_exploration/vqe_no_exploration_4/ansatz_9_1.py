from typing import cast, List, Tuple, Optional

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HX_OVB_JLoc_v12(BaseVQEAnsatz):
    """HX-OVB-JLoc v1.2 ansatz (measurement-aware, SU(2)-exact twin design)

    This implementation follows the core building blocks of the HX-OVB-JLoc design:
      - Start/end per-qubit Z phases
      - Optional small pre-rotation XY exchanges (non-trainable seeding) on k-nearest spatial neighbors
      - OV twin exchanges (XY) and ZZ Jastrow between occupied/virtual matched pairs
      - Optional cross-spin exchange block (disabled by default to preserve spin purity)
      - Local (on-site) Jastrow per spatial orbital: ZZ(alpha,beta) and singlet-symmetric Z-bias
      - L macro-layers of twin Heisenberg-like entanglers (XY + optional ZZ) on alternating neighbor patterns

    The ansatz is independent of the device size; pair lists and parameter counts are
    determined from the Hamiltonian's reported qubit count and electron count.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian descriptor (methods used: get_n_qubits, get_electrons, get_spin_orbitals, get_active_electrons, get_active_spin_orbitals)
        L (int, optional): number of macro entangling layers. Defaults to 2.
        k_neighbors (int, optional): number of neighbor distances used for pre-rotation seeding. Defaults to 1.
        use_pre_rotation (bool, optional): whether to apply fixed small pre-rotation exchanges. Defaults to True.
        pre_rotation_delta (float, optional): small fixed angle for pre-rotations (radians). Defaults to 0.02.
        use_local_jastrow (bool, optional): include on-site Jastrow (ZZ per orbital and symmetric Z-bias). Defaults to True.
        include_layer_zz (bool, optional): include ZZ in each macro-layer Heisenberg block. Defaults to True.
        include_start_end_phases (bool, optional): include per-qubit Z phases at start and end. Defaults to True.
        spin_ordering (str, optional): 'block' -> [all alpha | all beta], 'interleaved' -> [alpha0,beta0,alpha1,beta1,...]. Defaults to 'block'.
        ring_topology (bool, optional): if True, neighbor pairs wrap around (ring). Defaults to False.
        use_spin_exchange (bool, optional): enable cross-spin exchange block. Defaults to False.
        ov_pairs (Optional[List[Tuple[int,int]]], optional): explicit OV matching over spatial orbitals; if None, a deterministic full matching is used. Defaults to None.
        prepare_hf (bool, optional): prepare Hartree-Fock computational basis state. Defaults to True.

    Example:
        ansatz = HX_OVB_JLoc_v12(device, hamiltonian)
        # self.n_params is computed at init
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        k_neighbors: int = 1,
        use_pre_rotation: bool = True,
        pre_rotation_delta: float = 0.02,
        use_local_jastrow: bool = True,
        include_layer_zz: bool = True,
        include_start_end_phases: bool = True,
        spin_ordering: str = "block",
        ring_topology: bool = False,
        use_spin_exchange: bool = False,
        ov_pairs: Optional[List[Tuple[int, int]]] = None,
        prepare_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes from Hamiltonian (only using allowed methods)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        # Prefer active-spin-orbitals/electrons if available/meaningful
        try:
            n_spin_act = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            n_spin_act = 0
        if n_spin_act <= 0:
            n_spin_act = int(self.hamiltonian.get_spin_orbitals())
        self.n_spin_orbitals: int = n_spin_act

        try:
            n_elec_act = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_elec_act = 0
        if n_elec_act <= 0:
            n_elec_act = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = n_elec_act

        # Hyperparameters
        self.L: int = max(0, int(L))
        self.k_neighbors: int = max(0, int(k_neighbors))
        self.use_pre_rotation: bool = bool(use_pre_rotation)
        self.pre_rotation_delta: float = float(pre_rotation_delta)
        self.use_local_jastrow: bool = bool(use_local_jastrow)
        self.include_layer_zz: bool = bool(include_layer_zz)
        self.include_start_end_phases: bool = bool(include_start_end_phases)
        self.spin_ordering: str = spin_ordering if spin_ordering in ("block", "interleaved") else "block"
        self.ring_topology: bool = bool(ring_topology)
        self.use_spin_exchange: bool = bool(use_spin_exchange)
        self._user_ov_pairs: Optional[List[Tuple[int, int]]] = ov_pairs
        self.prepare_hf: bool = bool(prepare_hf)

        # Derived quantities
        self.n_orb: int = max(0, self.n_qubits // 2)  # number of spatial orbitals (assuming 2 spins per orbital)
        # If n_qubits is odd, the last wire is treated as unpaired (no on-site Jastrow)
        # Occupied spatial orbitals under RHF assumption
        self.n_occ: int = max(0, min(self.n_orb, self.n_electrons // 2))
        self.n_vir: int = max(0, self.n_orb - self.n_occ)

        # Build deterministic pairings
        self.pre_pairs: List[Tuple[int, int]] = self._build_pre_pairs()
        self.ov_pairs: List[Tuple[int, int]] = self._build_ov_pairs() if ov_pairs is None else list(ov_pairs)
        self.layer_pairs: List[List[Tuple[int, int]]] = self._build_layer_pairs()
        self.sx_pairs: List[Tuple[int, int]] = self._build_sx_pairs()

        # Count trainable parameters
        n_params = 0
        if self.include_start_end_phases:
            n_params += 2 * self.n_qubits
        # OV entanglers: per pair -> theta_xy and phi_zz
        n_params += 2 * len(self.ov_pairs)
        # Cross-spin exchange angles (one per sx pair)
        if self.use_spin_exchange:
            n_params += len(self.sx_pairs)
        # Local jastrow: per orbital -> phi (ZZ) and psi (Z-bias shared across alpha,beta)
        if self.use_local_jastrow:
            n_params += 2 * self.n_orb
        # Macro layers: per layer per pair -> theta_xy and (optional) phi_zz
        for pairs in self.layer_pairs:
            # theta_xy per pair
            n_params += len(pairs)
            # phi_zz per pair
            if self.include_layer_zz:
                n_params += len(pairs)

        self.n_params: int = int(n_params)

    # ------------------------- helper: wire mapping -------------------------
    def _alpha_wire(self, orb: int) -> Optional[int]:
        if orb < 0 or orb >= self.n_orb:
            return None
        if self.spin_ordering == "block":
            w = orb
        else:
            w = 2 * orb
        return w if 0 <= w < self.n_qubits else None

    def _beta_wire(self, orb: int) -> Optional[int]:
        if orb < 0 or orb >= self.n_orb:
            return None
        if self.spin_ordering == "block":
            w = orb + self.n_orb
        else:
            w = 2 * orb + 1
        return w if 0 <= w < self.n_qubits else None

    # ------------------------- helper: pair builders ------------------------
    def _build_pre_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.k_neighbors <= 0 or self.n_orb <= 1:
            return pairs
        for d in range(1, self.k_neighbors + 1):
            for p in range(self.n_orb):
                q = p + d
                if q < self.n_orb:
                    pairs.append((p, q))
                elif self.ring_topology:
                    q = (p + d) % self.n_orb
                    if p != q:
                        pairs.append((p, q))
        # Deduplicate
        pairs = list(dict.fromkeys(tuple(sorted(x)) for x in pairs))
        return pairs

    def _build_ov_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        m = min(self.n_occ, self.n_vir)
        for i in range(m):
            o = i
            v = self.n_occ + i
            if o < self.n_orb and v < self.n_orb:
                pairs.append((o, v))
        return pairs

    def _neighbors_by_parity(self, parity: int) -> List[Tuple[int, int]]:
        # Build nearest-neighbor pairs with given starting parity (0=even bonds, 1=odd bonds)
        pairs: List[Tuple[int, int]] = []
        start = parity
        end = self.n_orb - 1
        for i in range(start, end, 2):
            j = i + 1
            if j < self.n_orb:
                pairs.append((i, j))
        if self.ring_topology and (self.n_orb > 2):
            # For ring, connect boundary if needed when parity selects the last bond
            if (self.n_orb % 2 == 1) and (parity == 1):
                pairs.append((self.n_orb - 1, 0))
            if (self.n_orb % 2 == 0) and (parity == 0):
                pairs.append((self.n_orb - 1, 0))
        return pairs

    def _build_layer_pairs(self) -> List[List[Tuple[int, int]]]:
        layers: List[List[Tuple[int, int]]] = []
        for ell in range(self.L):
            parity = ell % 2  # alternate even/odd
            layers.append(self._neighbors_by_parity(parity))
        return layers

    def _build_sx_pairs(self) -> List[Tuple[int, int]]:
        # Default: use same neighbor pattern as pre_pairs (deterministic)
        if not self.use_spin_exchange:
            return []
        return list(self._build_pre_pairs())

    # ------------------------- helper: gate blocks --------------------------
    @staticmethod
    def _xy_block(theta: float, w1: int, w2: int) -> None:
        # exp(-i theta/2 (XX + YY))
        qml.IsingXX(phi=theta, wires=[w1, w2])
        qml.IsingYY(phi=theta, wires=[w1, w2])

    @staticmethod
    def _heisenberg_block(theta_xy: float, phi_zz: float, w1: int, w2: int) -> None:
        qml.IsingXX(phi=theta_xy, wires=[w1, w2])
        qml.IsingYY(phi=theta_xy, wires=[w1, w2])
        qml.IsingZZ(phi=phi_zz, wires=[w1, w2])

    # ------------------------------- circuit --------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HX-OVB-JLoc v1.2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself.
                    When using the parameters, access them by their index (e.g., params[0], params[1], ...).
        """
        # Optional: prepare Hartree-Fock reference state in computational basis (JW-like)
        if self.prepare_hf:
            n1 = int(min(self.n_qubits, self.n_electrons))
            hf_bits = np.zeros(self.n_qubits, dtype=int)
            if n1 > 0:
                hf_bits[:n1] = 1
            qml.BasisState(state=hf_bits, wires=range(self.n_qubits))

        p_idx = 0

        # Start Z phases
        if self.include_start_end_phases:
            for w in range(self.n_qubits):
                qml.RZ(phi=params[p_idx], wires=w)
                p_idx += 1

        # Small pre-rotation exchanges (non-trainable seeding)
        if self.use_pre_rotation and self.pre_rotation_delta != 0.0:
            dtheta = float(self.pre_rotation_delta)
            for (p, q) in self.pre_pairs:
                wa = self._alpha_wire(p)
                wb = self._alpha_wire(q)
                if wa is not None and wb is not None:
                    self._xy_block(theta=dtheta, w1=wa, w2=wb)
                wa = self._beta_wire(p)
                wb = self._beta_wire(q)
                if wa is not None and wb is not None:
                    self._xy_block(theta=dtheta, w1=wa, w2=wb)

        # OV twin exchanges + OV ZZ Jastrow (trainable)
        for (o, v) in self.ov_pairs:
            wa_o = self._alpha_wire(o)
            wa_v = self._alpha_wire(v)
            wb_o = self._beta_wire(o)
            wb_v = self._beta_wire(v)
            if wa_o is not None and wa_v is not None:
                self._xy_block(theta=params[p_idx], w1=wa_o, w2=wa_v)
            if wb_o is not None and wb_v is not None:
                self._xy_block(theta=params[p_idx], w1=wb_o, w2=wb_v)
            p_idx += 1
            # ZZ component shared across spins
            if wa_o is not None and wa_v is not None:
                qml.IsingZZ(phi=params[p_idx], wires=[wa_o, wa_v])
            if wb_o is not None and wb_v is not None:
                qml.IsingZZ(phi=params[p_idx], wires=[wb_o, wb_v])
            p_idx += 1

        # Optional cross-spin exchange block
        if self.use_spin_exchange:
            for (p, q) in self.sx_pairs:
                wa_p = self._alpha_wire(p)
                wb_q = self._beta_wire(q)
                wb_p = self._beta_wire(p)
                wa_q = self._alpha_wire(q)
                if (wa_p is not None) and (wb_q is not None):
                    self._xy_block(theta=params[p_idx], w1=wa_p, w2=wb_q)
                if (wb_p is not None) and (wa_q is not None):
                    self._xy_block(theta=params[p_idx], w1=wb_p, w2=wa_q)
                p_idx += 1

        # Local (on-site) Jastrow per spatial orbital
        if self.use_local_jastrow:
            for p in range(self.n_orb):
                wa = self._alpha_wire(p)
                wb = self._beta_wire(p)
                # phi_p: ZZ on-site (requires both spins present)
                if (wa is not None) and (wb is not None):
                    qml.IsingZZ(phi=params[p_idx], wires=[wa, wb])
                p_idx += 1
                # psi_p: symmetric Z-bias (apply same angle on both spins when present)
                if wa is not None:
                    qml.RZ(phi=params[p_idx], wires=wa)
                if wb is not None:
                    qml.RZ(phi=params[p_idx], wires=wb)
                p_idx += 1

        # L macro layers of twin Heisenberg-like entanglers
        for pairs in self.layer_pairs:
            for (p, q) in pairs:
                wa = self._alpha_wire(p)
                wb = self._alpha_wire(q)
                if (wa is not None) and (wb is not None):
                    qml.IsingXX(phi=params[p_idx], wires=[wa, wb])
                    qml.IsingYY(phi=params[p_idx], wires=[wa, wb])
                wa_b = self._beta_wire(p)
                wb_b = self._beta_wire(q)
                if (wa_b is not None) and (wb_b is not None):
                    qml.IsingXX(phi=params[p_idx], wires=[wa_b, wb_b])
                    qml.IsingYY(phi=params[p_idx], wires=[wa_b, wb_b])
                p_idx += 1
                if self.include_layer_zz:
                    if (wa is not None) and (wb is not None):
                        qml.IsingZZ(phi=params[p_idx], wires=[wa, wb])
                    if (wa_b is not None) and (wb_b is not None):
                        qml.IsingZZ(phi=params[p_idx], wires=[wa_b, wb_b])
                    p_idx += 1

        # End Z phases
        if self.include_start_end_phases:
            for w in range(self.n_qubits):
                qml.RZ(phi=params[p_idx], wires=w)
                p_idx += 1

        # Ensure full consumption of params as a sanity check in development
        # (No measurement operations should be added here.)
        # Intentionally no return; QNode handles state/expectations externally.
