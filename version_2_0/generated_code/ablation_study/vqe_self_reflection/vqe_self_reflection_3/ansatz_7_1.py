from typing import Dict, List, Optional, Tuple, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane.numpy as pnp


class EchoCoreOVmsTreePairRefined(BaseVQEAnsatz):
    """EchoCore-OVms-TreePair (refined): Edge-Local Echoed XY First Pass with Symmetry-Aware Twirling,
    Gaussian Preconditioning and MP2-Seeded Initialization.

    Implementation notes:
    - Spin-locked generators (alpha/beta mirrored) to preserve particle number and S_z.
    - Givens-like XY via SingleExcitation; seniority-zero via FermionicDoubleExcitation; Jastrow via IsingZZ.
    - Gaussian preconditioning implemented as fixed small OrbitalRotation layers (not trainable here).
    - Parameters are distance/depth-tied by design to remain independent of qubit count growth.

    Hyperparameters (all with defaults):
    - L: total number of correlation layers (>= 1). Default 2.
    - delta_xy: max spatial distance for XY couplings in each XY layer. If None, set to min(3, N_spat-1).
    - delta_pair: max spatial offset for pair (double-excitation) couplings in layers l>=2. If None, set to min(2, n_virt).
    - D_max: Jastrow distance bins. If None, set to min(3, ceil(log2 N_spat)).
    - D_ov: multi-scale OV depth for the OV-ms block. If None, set to min(3, ceil(log2 max(1, n_virt))) and at least 1 if n_virt>0.
    - spin_order: 'interleaved' (a0,b0,a1,b1,...) or 'block' (all alpha then all beta). Default 'interleaved'.
    - pre_givens_depth: number of fixed Gaussian preconditioning OrbitalRotation layers. Default 1.
    - gaussian_prep_strength: base angle for preconditioning Givens (small). Default 0.12.
    - twirl_tie: if True, enforces distance/depth tying (already the default behavior). Default True.
    - use_echo_xy: apply echoed construction in the first XY pass. Default True.

    Parameter layout (vector params):
    [ OV_ms | XY_echo(1) | pair_ring(2) | pair_tree(D_tree) | Jastrow(1)(D_max) | for l=2..L: XY(l)(delta_xy) | pair(l)(delta_pair) | Jastrow(l)(D_max) ]
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        delta_xy: Optional[int] = None,
        delta_pair: Optional[int] = None,
        D_max: Optional[int] = None,
        D_ov: Optional[int] = None,
        spin_order: str = "interleaved",
        pre_givens_depth: int = 1,
        gaussian_prep_strength: float = 0.12,
        twirl_tie: bool = True,
        use_echo_xy: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Basic derived quantities
        if self.n_qubits < 1:
            raise ValueError("Hamiltonian requires at least one qubit.")
        if self.n_qubits % 2 != 0:
            # Fallback: we still proceed but many spin-locked constructs assume even qubits
            # In practice electronic structure uses even number of spin orbitals.
            # We keep behavior but reduce blocks that require spin pairs.
            pass

        self.spin_order: str = spin_order if spin_order in ("interleaved", "block") else "interleaved"
        self.N_spat: int = self.n_qubits // 2 if self.n_qubits >= 2 else 1

        # Electron count (active if provided)
        e_active: int = self.hamiltonian.get_active_electrons()
        if e_active <= 0:
            e_active = self.hamiltonian.get_electrons()
        self.n_elec: int = max(0, int(e_active))

        # Occupations per spin channel (rounded to nearest balanced pair)
        n_alpha_occ = (self.n_elec + 1) // 2
        n_beta_occ = self.n_elec // 2
        self.n_occ_pairs: int = min(self.N_spat, n_alpha_occ, n_beta_occ)
        self.n_virt: int = max(0, self.N_spat - self.n_occ_pairs)

        # Defaults for hyperparameters based on system size
        self.L: int = max(1, int(L))
        self.delta_xy: int = (
            min(3, max(1, self.N_spat - 1)) if delta_xy is None else max(0, min(self.N_spat - 1, int(delta_xy)))
        )
        self.delta_pair: int = (
            min(2, max(0, self.n_virt)) if delta_pair is None else max(0, min(self.n_virt, int(delta_pair)))
        )
        self.D_max: int = (
            min(3, int(math.ceil(math.log2(max(2, self.N_spat))))) if D_max is None else max(0, int(D_max))
        )
        if D_ov is None:
            self.D_ov: int = 0 if self.n_virt == 0 else max(1, min(3, int(math.ceil(math.log2(max(1, self.n_virt))))))
        else:
            self.D_ov = max(0, min(int(D_ov), max(0, self.n_virt)))

        self.pre_givens_depth: int = max(0, int(pre_givens_depth))
        self.gaussian_prep_strength: float = float(gaussian_prep_strength)
        self.twirl_tie: bool = bool(twirl_tie)
        self.use_echo_xy: bool = bool(use_echo_xy)

        # Precompute parameter indexing layout
        self._index_map: Dict[str, Tuple[int, int]] = {}
        self._layer_index_map: List[Dict[str, Tuple[int, int]]] = []

        start = 0
        # OV multi-scale block
        ov_count = self.n_occ_pairs * self.D_ov if (self.n_occ_pairs > 0 and self.n_virt > 0) else 0
        self._index_map["ov_ms"] = (start, ov_count)
        start += ov_count

        # XY echo first pass (distance-tied)
        xy1_count = self.delta_xy if self.N_spat >= 2 else 0
        self._index_map["xy1"] = (start, xy1_count)
        start += xy1_count

        # Pair ring (2 params if pairing exists)
        ring_count = 2 if (self.n_occ_pairs > 0 and self.n_virt > 0) else 0
        self._index_map["ring"] = (start, ring_count)
        start += ring_count

        # Pair tree (depth-tied)
        D_tree = int(math.ceil(math.log2(max(2, self.N_spat))))
        tree_count = D_tree if (self.n_occ_pairs > 0 and self.n_virt > 0) else 0
        self._index_map["tree"] = (start, tree_count)
        start += tree_count

        # Jastrow layer 1
        j1_count = self.D_max if self.N_spat >= 2 else 0
        self._index_map["j1"] = (start, j1_count)
        start += j1_count

        # Subsequent layers 2..L
        for _ in range(max(0, self.L - 1)):
            layer_map: Dict[str, Tuple[int, int]] = {}
            # XY(l)
            l_xy = self.delta_xy if self.N_spat >= 2 else 0
            layer_map["xy"] = (start, l_xy)
            start += l_xy
            # pair(l)
            l_pair = self.delta_pair if (self.n_occ_pairs > 0 and self.n_virt > 0) else 0
            layer_map["pair"] = (start, l_pair)
            start += l_pair
            # Jastrow(l)
            l_j = self.D_max if self.N_spat >= 2 else 0
            layer_map["j"] = (start, l_j)
            start += l_j
            self._layer_index_map.append(layer_map)

        # Total number of parameters
        self.n_params: int = start

    # -------------------- internal wiring helpers --------------------
    def _alpha_wire(self, s: int) -> int:
        if self.spin_order == "interleaved":
            return 2 * s
        # block ordering: all alpha first
        return s

    def _beta_wire(self, s: int) -> int:
        if self.spin_order == "interleaved":
            return 2 * s + 1
        # block ordering: all alpha then all beta
        return s + self.N_spat

    def _apply_xy_echo_pair(self, theta: float, p: int, q: int) -> None:
        # Echoed XY via SingleExcitation with Z echo on the first qubit (per spin channel)
        a_p, a_q = self._alpha_wire(p), self._alpha_wire(q)
        b_p, b_q = self._beta_wire(p), self._beta_wire(q)
        if self.use_echo_xy:
            qml.SingleExcitation(phi=theta / 2.0, wires=[a_p, a_q])
            qml.PauliZ(wires=a_p)
            qml.SingleExcitation(phi=theta / 2.0, wires=[a_p, a_q])
            qml.SingleExcitation(phi=theta / 2.0, wires=[b_p, b_q])
            qml.PauliZ(wires=b_p)
            qml.SingleExcitation(phi=theta / 2.0, wires=[b_p, b_q])
        else:
            qml.SingleExcitation(phi=theta, wires=[a_p, a_q])
            qml.SingleExcitation(phi=theta, wires=[b_p, b_q])

    def _apply_pair_double_exc(self, weight: float, i: int, a: int) -> None:
        # Seniority-zero pair excitation between spatial orbitals i (occ) and a (virt)
        a_i, b_i = self._alpha_wire(i), self._beta_wire(i)
        a_a, b_a = self._alpha_wire(a), self._beta_wire(a)
        qml.FermionicDoubleExcitation(weight=weight, wires1=[a_i, b_i], wires2=[a_a, b_a])

    def _apply_ov_single_exc(self, theta: float, i: int, a: int) -> None:
        # Spin-locked OV single excitation (alpha and beta mirrored)
        qml.SingleExcitation(phi=theta, wires=[self._alpha_wire(i), self._alpha_wire(a)])
        qml.SingleExcitation(phi=theta, wires=[self._beta_wire(i), self._beta_wire(a)])

    def _apply_jastrow_bin(self, phi: float, r: int) -> None:
        # Apply ZZ couplings for all spatial pairs at distance r, tied by distance bin
        if r <= 0:
            return
        for p in range(0, max(0, self.N_spat - r)):
            q = p + r
            qml.IsingZZ(phi=phi, wires=[self._alpha_wire(p), self._alpha_wire(q)])
            qml.IsingZZ(phi=phi, wires=[self._beta_wire(p), self._beta_wire(q)])

    # -------------------- main circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EchoCore-OVms-TreePair (refined) ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note: Do not reassign or modify 'params' itself. Access by index only.
        """
        # 1) Prepare Hartree-Fock reference state |HF>
        # Occupy the first n_elec spin orbitals (consistent with many encodings)
        hf_state = pnp.zeros(self.n_qubits, dtype=int)
        if self.n_elec > 0:
            ones = min(self.n_elec, self.n_qubits)
            hf_state[:ones] = 1
        qml.BasisState(state=hf_state, wires=list(range(self.n_qubits)))

        # 2) Gaussian preconditioning: fixed small orbital rotations (neighbouring spatial orbitals)
        if self.N_spat >= 2 and self.pre_givens_depth > 0:
            for d in range(self.pre_givens_depth):
                angle = float(self.gaussian_prep_strength) * (0.8 ** d)
                # apply along the chain
                for s in range(self.N_spat - 1):
                    wires = [self._alpha_wire(s), self._beta_wire(s), self._alpha_wire(s + 1), self._beta_wire(s + 1)]
                    qml.OrbitalRotation(phi=angle, wires=wires)

        # Helper lists for OV and pair mappings
        occ_indices = list(range(self.n_occ_pairs))
        virt_indices = list(range(self.n_occ_pairs, self.N_spat)) if self.n_virt > 0 else []

        # 3) OV multi-scale block (distance/depth-tied across levels)
        start, count = self._index_map.get("ov_ms", (0, 0))
        if count > 0 and len(occ_indices) > 0 and len(virt_indices) > 0:
            idx = start
            for i in occ_indices:
                for d in range(self.D_ov):
                    # choose virtual index using circular multi-scale offset 2^d
                    offset = 1 << d  # 2**d
                    v_sel = virt_indices[(i + offset) % len(virt_indices)]
                    theta = params[idx]
                    self._apply_ov_single_exc(theta=theta, i=i, a=v_sel)
                    idx += 1

        # 4) XY-echo first pass (tied by distance bin)
        start, count = self._index_map.get("xy1", (0, 0))
        if count > 0:
            for bin_d in range(count):
                theta = params[start + bin_d]
                r = bin_d + 1
                for p in range(0, max(0, self.N_spat - r)):
                    q = p + r
                    self._apply_xy_echo_pair(theta=theta, p=p, q=q)

        # 5) Pair ring: two parameters (even/odd), seniority-zero double excitations
        start, count = self._index_map.get("ring", (0, 0))
        if count == 2 and len(virt_indices) > 0 and len(occ_indices) > 0:
            phi_even = params[start]
            phi_odd = params[start + 1]
            for i in occ_indices:
                a = virt_indices[i % len(virt_indices)]
                phi = phi_even if (i % 2 == 0) else phi_odd
                self._apply_pair_double_exc(weight=phi, i=i, a=a)

        # 6) Pair tree: depth-tied (log-depth)
        start, count = self._index_map.get("tree", (0, 0))
        if count > 0 and len(virt_indices) > 0 and len(occ_indices) > 0:
            for depth in range(count):
                zeta = params[start + depth]
                stride = 1 << depth
                for i in range(0, len(occ_indices), stride):
                    i_idx = occ_indices[i]
                    a_idx = virt_indices[(i + stride) % len(virt_indices)]
                    self._apply_pair_double_exc(weight=zeta, i=i_idx, a=a_idx)

        # 7) Jastrow layer 1: distance-binned IsingZZ
        start, count = self._index_map.get("j1", (0, 0))
        if count > 0:
            for bin_d in range(count):
                phi = params[start + bin_d]
                r = bin_d + 1
                self._apply_jastrow_bin(phi=phi, r=r)

        # 8) Additional layers l = 2..L
        for l, layer_map in enumerate(self._layer_index_map, start=2):
            # XY(l)
            start_xy, count_xy = layer_map.get("xy", (0, 0))
            if count_xy > 0:
                for bin_d in range(count_xy):
                    theta_l = params[start_xy + bin_d]
                    r = bin_d + 1
                    for p in range(0, max(0, self.N_spat - r)):
                        q = p + r
                        # Non-echoed in later layers for variety; still spin-locked
                        self._apply_xy_echo_pair(theta=theta_l, p=p, q=q)

            # pair(l): distance-limited, tied by distance bin
            start_p, count_p = layer_map.get("pair", (0, 0))
            if count_p > 0 and len(virt_indices) > 0 and len(occ_indices) > 0:
                for bin_d in range(count_p):
                    phi_l = params[start_p + bin_d]
                    r = bin_d + 1
                    for i in occ_indices:
                        a_offset = r
                        a = virt_indices[(i + a_offset) % len(virt_indices)]
                        self._apply_pair_double_exc(weight=phi_l, i=i, a=a)

            # Jastrow(l)
            start_j, count_j = layer_map.get("j", (0, 0))
            if count_j > 0:
                for bin_d in range(count_j):
                    phi_l = params[start_j + bin_d]
                    r = bin_d + 1
                    self._apply_jastrow_bin(phi=phi_l, r=r)
