from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ASMS_OOVV_SU2_FM(BaseVQEAnsatz):
    """ASMS-OO/VV-SU2-FM (refined v2) ansatz implementation.

    Measurement-free implementation (projected mode omitted by design to comply with no-measurement rule).
    Supports exact SU(2) neighbor blocks via commuting IsingXX/YY/ZZ product, OO/VV mixers, geminals,
    and OV exchange mixers. The circuit adapts to the system size.

    Parameter layout per block b (0-indexed):
      - For each distance d in distances (in order): XY_pre angles for pairs (i, i+d) within spatial range
      - For each distance d in distances: Jastrow ZZ angles for the same pairs
      - For each distance d in distances: XY_post angles for the same pairs
      - OO/VV mixer: for each group, for each within-domain pair (p, q), an OrbitalRotation angle omega
      - SU(2) neighbor layer: a single beta1
      - Geminals: alpha1 (r=1), alpha2 (r=2)
      - OV mixer: for each group, for each (o, v) pair, two parameters (theta_ov, phi_ov)

    Hyperparameters default to symmetry-preserving and accurate yet lightweight settings.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        *,
        depth: int = 2,
        distances: Tuple[int, ...] = (1, 2),
        # OO/VV mixer grouping (brickwork within OO and within VV)
        mixer_groups: int = 2,
        # OV mixer grouping (near-Fermi pairing, brickwork across groups)
        ov_groups: int = 2,
        # SU(2) layer mode: 'auto', 'coherent', 'full' (measurement-free only)
        su2_mode: str = "auto",
        # Gradient mode hint (affects auto choice): 'parameter_shift' or 'derivative_free'
        gradient_mode: str = "parameter_shift",
        # Device profile hints (used for auto choices; safe defaults)
        device_profile: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Ensure internal mapping is consistent with the actual qubit count to avoid out-of-range wires
        n_spin_orb: int = self.n_qubits
        self.n_spatial: int = max(1, n_spin_orb // 2)
        self.n_elec: int = self.hamiltonian.get_electrons()
        self.n_occ_sp: int = max(0, min(self.n_spatial, self.n_elec // 2))
        self.n_virt_sp: int = max(0, self.n_spatial - self.n_occ_sp)

        # Hyperparameters
        self.depth: int = max(1, int(depth))
        self.distances: Tuple[int, ...] = tuple(sorted(set(d for d in distances if d >= 1))) or (1,)
        self.mixer_groups: int = max(1, int(mixer_groups))
        self.ov_groups_n: int = max(1, int(ov_groups))
        self.su2_mode: str = su2_mode if su2_mode in ("auto", "coherent", "full") else "auto"
        self.gradient_mode: str = gradient_mode if gradient_mode in ("parameter_shift", "derivative_free") else "parameter_shift"
        self.device_profile: Dict[str, float] = device_profile or {
            "mid_circ_meas_available": 0.0,  # not used (no measurement in this implementation)
            "ancilla_budget": 0.0,          # not used (no ancilla in this implementation)
        }

        # Build groups
        self.oo_vv_groups: List[List[Tuple[int, int]]] = self._build_oo_vv_groups(
            n_spatial=self.n_spatial, n_occ=self.n_occ_sp, groups=self.mixer_groups
        )
        self.ov_groups: List[List[Tuple[int, int]]] = self._build_ov_groups(
            n_occ=self.n_occ_sp, n_virt=self.n_virt_sp, groups=self.ov_groups_n
        )

        # Decide SU(2) mode (measurement-free options only)
        self._choose_su2_mode()

        # Count parameters per block
        per_d_counts = [max(0, self.n_spatial - d) for d in self.distances]
        xy_pre = sum(per_d_counts)
        jastrow = sum(per_d_counts)
        xy_post = sum(per_d_counts)
        mixer_oo_vv = sum(len(g) for g in self.oo_vv_groups)  # one angle per within-domain pair
        su2 = 1  # single beta1 per block
        geminals = 2  # alpha1, alpha2
        ov_mix = 2 * sum(len(g) for g in self.ov_groups)  # (theta_ov, phi_ov) per OV pair

        per_block = xy_pre + jastrow + xy_post + mixer_oo_vv + su2 + geminals + ov_mix
        self.n_params = self.depth * per_block

    def _build_oo_vv_groups(self, n_spatial: int, n_occ: int, groups: int) -> List[List[Tuple[int, int]]]:
        # Brickwork within OO and within VV; concatenate per group
        def brick_pairs(start: int, end_exclusive: int, offset: int) -> List[Tuple[int, int]]:
            return [(i, i + 1) for i in range(start + offset, end_exclusive - 1, 2)]

        res: List[List[Tuple[int, int]]] = []
        for g in range(groups):
            group_pairs: List[Tuple[int, int]] = []
            off = g % 2
            # OO domain [0, n_occ)
            if n_occ >= 2:
                group_pairs += brick_pairs(0, n_occ, off)
            # VV domain [n_occ, n_spatial)
            vv_len = n_spatial - n_occ
            if vv_len >= 2:
                start = n_occ
                group_pairs += brick_pairs(start, n_spatial, off)
            res.append(group_pairs)
        return res

    def _build_ov_groups(self, n_occ: int, n_virt: int, groups: int) -> List[List[Tuple[int, int]]]:
        # Near-Fermi matching: (HO - k) with (LU + k)
        max_pairs = min(n_occ, n_virt)
        pairs_all: List[Tuple[int, int]] = []
        for k in range(max_pairs):
            o = n_occ - 1 - k
            v = n_occ + k
            pairs_all.append((o, v))
        res: List[List[Tuple[int, int]]] = [[] for _ in range(groups)]
        if max_pairs == 0:
            return res
        for idx, pr in enumerate(pairs_all):
            res[idx % groups].append(pr)
        return res

    def _choose_su2_mode(self) -> None:
        # Measurement is disallowed; choose between 'coherent' and 'full'.
        # Default: prefer 'coherent' under parameter-shift, else 'full'.
        if self.su2_mode == "auto":
            if self.gradient_mode == "parameter_shift":
                self._su2_mode_final = "coherent"
            else:
                self._su2_mode_final = "full"
        else:
            self._su2_mode_final = self.su2_mode if self.su2_mode in ("coherent", "full") else "full"

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Prepare the ASMS-OO/VV-SU2-FM state without measurements.

        Args:
            params (qml.numpy.ndarray): flat array of shape (n_params,).
        """
        n_qubits = self.n_qubits
        n_spatial = self.n_spatial
        n_occ = self.n_occ_sp

        # Hartree-Fock reference |HF>
        occ = qml.numpy.zeros(n_qubits, dtype=int)
        fill = int(min(self.n_elec, n_qubits))
        if fill > 0:
            occ[:fill] = 1
        qml.BasisState(state=occ, wires=range(n_qubits))

        # Wire mapping helpers (spin-interleaved JW: [a0,b0,a1,b1,...])
        def a_wire(s: int) -> int:
            return 2 * s

        def b_wire(s: int) -> int:
            return 2 * s + 1

        # Primitive gates
        def xy_pair(theta: float, w0: int, w1: int) -> None:
            # exp(-i theta/2 (XX+YY)) using IsingXY(phi=-2 theta)
            qml.IsingXY(phi=-2.0 * theta, wires=[w0, w1])

        def jastrow_spatial(gamma: float, s0: int, s1: int) -> None:
            # Approximate e^{-i gamma n_i n_j} per spin channel (dominant ZZ component)
            qml.IsingZZ(phi=gamma, wires=[a_wire(s0), a_wire(s1)])
            qml.IsingZZ(phi=gamma, wires=[b_wire(s0), b_wire(s1)])

        def su2_block_full(beta: float, w0: int, w1: int) -> None:
            # Exact two-qubit Heisenberg exp(-i beta (XX+YY+ZZ)) via commuting product
            qml.IsingXX(phi=2.0 * beta, wires=[w0, w1])
            qml.IsingYY(phi=2.0 * beta, wires=[w0, w1])
            qml.IsingZZ(phi=2.0 * beta, wires=[w0, w1])

        def su2_layer(beta: float) -> None:
            if n_spatial < 2:
                return
            # Even-odd then odd-even on alpha and beta channels (parallel-friendly)
            for offset in (0, 1):
                for s in range(offset, n_spatial - 1, 2):
                    su2_block_full(beta=beta, w0=a_wire(s), w1=a_wire(s + 1))
                    su2_block_full(beta=beta, w0=b_wire(s), w1=b_wire(s + 1))

        p = 0
        per_d_counts = [max(0, n_spatial - d) for d in self.distances]

        for _b in range(self.depth):
            # 1) Pre XY per distance
            for d_idx, d in enumerate(self.distances):
                count = per_d_counts[d_idx]
                for i in range(count):
                    theta_pre = params[p]
                    p += 1
                    j = i + d
                    xy_pair(theta=theta_pre, w0=a_wire(i), w1=a_wire(j))
                    xy_pair(theta=theta_pre, w0=b_wire(i), w1=b_wire(j))

            # 2) Jastrow ZZ per distance
            for d_idx, d in enumerate(self.distances):
                count = per_d_counts[d_idx]
                for i in range(count):
                    gamma_ij = params[p]
                    p += 1
                    j = i + d
                    jastrow_spatial(gamma=gamma_ij, s0=i, s1=j)

            # 3) Post XY per distance
            for d_idx, d in enumerate(self.distances):
                count = per_d_counts[d_idx]
                for i in range(count):
                    theta_post = params[p]
                    p += 1
                    j = i + d
                    xy_pair(theta=theta_post, w0=a_wire(i), w1=a_wire(j))
                    xy_pair(theta=theta_post, w0=b_wire(i), w1=b_wire(j))

            # 4) OO/VV brickwork orbital rotations
            for group in self.oo_vv_groups:
                for (p_sp, q_sp) in group:
                    omega = params[p]
                    p += 1
                    qml.OrbitalRotation(phi=omega, wires=[a_wire(p_sp), b_wire(p_sp), a_wire(q_sp), b_wire(q_sp)])

            # 5) SU(2) neighbor layer (measurement-free)
            beta1 = params[p]
            p += 1
            su2_layer(beta=beta1)

            # 6) Geminal passes: r=1,2 via pair transport (spin-adapted double excitation)
            alpha1 = params[p]
            alpha2 = params[p + 1]
            p += 2
            # r=1
            for i in range(0, n_spatial - 1):
                j = i + 1
                qml.FermionicDoubleExcitation(
                    alpha1,
                    wires1=[a_wire(i), a_wire(j)],
                    wires2=[b_wire(i), b_wire(j)],
                )
            # r=2
            for i in range(0, n_spatial - 2):
                j = i + 2
                qml.FermionicDoubleExcitation(
                    alpha2,
                    wires1=[a_wire(i), a_wire(j)],
                    wires2=[b_wire(i), b_wire(j)],
                )

            # 7) OV mixer: per group apply number-phase then spin-adapted orbital rotation
            for group in self.ov_groups:
                for (o_sp, v_sp) in group:
                    theta_ov = params[p]
                    phi_ov = params[p + 1]
                    p += 2
                    # number-phase on each spin channel
                    qml.IsingZZ(phi=theta_ov, wires=[a_wire(o_sp), a_wire(v_sp)])
                    qml.IsingZZ(phi=theta_ov, wires=[b_wire(o_sp), b_wire(v_sp)])
                    # spin-adapted exchange between o and v
                    qml.OrbitalRotation(phi=phi_ov, wires=[a_wire(o_sp), b_wire(o_sp), a_wire(v_sp), b_wire(v_sp)])

        _ = p  # ensure no measurement and silence linters
