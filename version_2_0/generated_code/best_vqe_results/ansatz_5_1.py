from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGALRPBK2Pal(BaseVQEAnsatz):
    """SAGA-LRPB-K2-Pal (v1.2): Compilation-aware palindromic, pair-conserving ansatz.

    This implementation is qubit-count independent and adapts to the provided
    MolecularHamiltonian via get_* methods only.

    Layer structure (per layer, palindromic):
        - Per-spatial-orbital RZ phases
        - U_occ(g_occ/2) and U_vir(g_vir/2) (number-phase blocks on occupied/virtual sectors)
        - Backbone (fermionic SWAP chain) + Mixer (RY on all wires)
        - Pair block (default: spin-preserving Givens on (p,q) for both spins; Gadget B/A options)
        - Bond-local ZZ on spin-up/down within each spatial orbital
        - Mirror of Backbone+Mixer
        - U_vir(g_vir/2) and U_occ(g_occ/2) again

    Default hyperparameters are selected to be robust across small-to-medium active spaces.

    Args:
        device: quantum device wrapper
        hamiltonian: molecular Hamiltonian wrapper
        layers (int, optional): number of palindromic layers. Default: 4
        gadget_mode (str, optional): 'default' (spin-preserving singles on both spins),
            'gadget_b' (paired spin-preserving singles with shared angles), or
            'gadget_a' (pair-double excitation using FermionicDoubleExcitation). Default: 'gadget_b'
        s_mixer (int, optional): number of virtual partners per occupied spatial orbital in the
            mixer/pair set G (nearest in index). Default: 3
        include_distance2_pairs (bool, optional): include (i, i+2) spatial pairs in G. Default: True
        backbone_topology (str, optional): 'linear' for nearest-neighbor along spatial index. Default: 'linear'
        init_state (str, optional): 'HF' to prepare Hartree-Fock by occupation count; 'zero' to skip. Default: 'HF'
        mirror (bool, optional): whether to apply palindromic mirror for Backbone+Mixer. Default: True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 4,
        gadget_mode: str = "gadget_b",
        s_mixer: int = 3,
        include_distance2_pairs: bool = True,
        backbone_topology: str = "linear",
        init_state: str = "HF",
        mirror: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Determine available device wires to avoid addressing non-existent wires
        dev_wires_count = None
        try:
            dev_candidate = getattr(self.device, "device", None) or getattr(self.device, "dev", None) or self.device
            if hasattr(dev_candidate, "num_wires") and isinstance(getattr(dev_candidate, "num_wires"), int):
                dev_wires_count = int(getattr(dev_candidate, "num_wires"))
            elif hasattr(dev_candidate, "wires"):
                try:
                    dev_wires_count = len(getattr(dev_candidate, "wires"))
                except Exception:
                    dev_wires_count = None
        except Exception:
            dev_wires_count = None

        # Problem sizes
        ham_n_qubits = int(self.hamiltonian.get_n_qubits())
        self.n_qubits: int = min(ham_n_qubits, dev_wires_count) if dev_wires_count is not None else ham_n_qubits
        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        # Derive spatial orbitals from spin orbitals; additionally cap by device qubits
        sp_from_spin = max(1, n_spin_orb // 2) if n_spin_orb is not None else max(1, self.n_qubits // 2)
        self.n_spatial: int = min(sp_from_spin, max(1, (self.n_qubits + 1) // 2))

        # Electrons for HF reference and to split occupied/virtual spatial orbitals
        n_elec: int = int(self.hamiltonian.get_electrons())
        self.n_elec: int = max(0, min(n_elec, self.n_qubits))
        self.n_occ_spatial: int = max(0, min(self.n_spatial, self.n_elec // 2))

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.gadget_mode: str = gadget_mode if gadget_mode in {"default", "gadget_b", "gadget_a"} else "gadget_b"
        self.s_mixer: int = max(0, int(s_mixer))
        self.include_distance2_pairs: bool = bool(include_distance2_pairs)
        self.backbone_topology: str = backbone_topology if backbone_topology in {"linear"} else "linear"
        self.init_state: str = init_state if init_state in {"HF", "zero"} else "HF"
        self.mirror: bool = bool(mirror)

        # Precompute pair set G on spatial indices
        self.pairs_spatial: List[Tuple[int, int]] = self._build_pair_set()

        # Parameter count per layer
        # Layout per layer: [phi_r for r in spatial (n_spatial)] + [gamma_occ, gamma_vir, beta_backbone, beta_mixer]
        # + [theta_{pq} for (p,q) in G (|G|)] + [beta_bond]
        self.npl: int = self.n_spatial + 5 + len(self.pairs_spatial)
        self.n_params: int = self.layers * self.npl

    def _build_pair_set(self) -> List[Tuple[int, int]]:
        """Construct spatial-orbital pair set G using simple, reproducible heuristics.

        - Backbone: (i, i+1)
        - Optional distance-2: (i, i+2)
        - Mixer: for each occupied spatial orbital o, add up to s_mixer nearest virtual partners
        """
        n_sp = self.n_spatial
        occ = self.n_occ_spatial
        virt_start = occ

        pairs: List[Tuple[int, int]] = []

        # Backbone nearest neighbors
        for i in range(max(0, n_sp - 1)):
            pairs.append((i, i + 1))

        # Optional distance-2 neighbors
        if self.include_distance2_pairs and n_sp >= 3:
            for i in range(n_sp - 2):
                pairs.append((i, i + 2))

        # Mixer pairs: occupied to nearest virtuals by index
        if virt_start < n_sp and occ > 0 and self.s_mixer > 0:
            for o in range(occ):
                count = 0
                for v in range(virt_start, n_sp):
                    pairs.append((o, v))
                    count += 1
                    if count >= self.s_mixer:
                        break

        # Deduplicate and ensure ordered tuples (p<q)
        dedup = set()
        out: List[Tuple[int, int]] = []
        for p, q in pairs:
            if p == q:
                continue
            a, b = (p, q) if p < q else (q, p)
            key = (a, b)
            if key not in dedup:
                dedup.add(key)
                out.append(key)
        return out

    def _prepare_reference_state(self) -> None:
        """Prepare reference state. Default: HF occupation by filling first n_elec spin-orbitals."""
        if self.init_state != "HF":
            return
        if self.n_qubits <= 0:
            return
        # BasisState requires a length-n_qubits bitstring
        occ = [1 if i < self.n_elec else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=occ, wires=list(range(self.n_qubits)))

    def circuit(self, params) -> None:
        """Define the SAGA-LRPB-K2-Pal (v1.2) ansatz.

        Args:
            params (qml.numpy.ndarray): flat vector of trainable parameters of length self.n_params.
        """
        # Reference state
        self._prepare_reference_state()

        n_sp = self.n_spatial
        occ_sp = self.n_occ_spatial
        n_qubits = self.n_qubits

        # Helpers: map spatial index -> spin-up and spin-down wires (interleaved ordering)
        def up_wire(sp: int) -> int:
            return 2 * sp

        def dn_wire(sp: int) -> int:
            return 2 * sp + 1

        # Ensure spin-down wire exists (in case of odd n_qubits)
        def has_dn(sp: int) -> bool:
            return (2 * sp + 1) < n_qubits

        # Backbone + Mixer block to enable palindromic adjoint reuse
        def backbone_and_mixer(beta_backbone: float, beta_mixer: float) -> None:
            if self.backbone_topology == "linear" and n_sp >= 2:
                # Apply along spin-up chain
                for i in range(n_sp - 1):
                    qml.FermionicSWAP(phi=beta_backbone, wires=[up_wire(i), up_wire(i + 1)])
                # Apply along spin-down chain when available
                for i in range(n_sp - 1):
                    if has_dn(i) and has_dn(i + 1):
                        qml.FermionicSWAP(phi=beta_backbone, wires=[dn_wire(i), dn_wire(i + 1)])
            # Mixer: single-qubit Y rotations on all available wires
            for w in range(n_qubits):
                qml.RY(phi=beta_mixer, wires=w)

        # U_occ and U_vir number-phase blocks (RZ on relevant orbitals)
        def apply_u_occ_half(gamma_occ_half: float) -> None:
            for r in range(occ_sp):
                qml.RZ(phi=gamma_occ_half, wires=up_wire(r))
                if has_dn(r):
                    qml.RZ(phi=gamma_occ_half, wires=dn_wire(r))

        def apply_u_vir_half(gamma_vir_half: float) -> None:
            for r in range(occ_sp, n_sp):
                qml.RZ(phi=gamma_vir_half, wires=up_wire(r))
                if has_dn(r):
                    qml.RZ(phi=gamma_vir_half, wires=dn_wire(r))

        # Pair block per gadget mode
        def apply_pair_block(theta_list_start_index: int) -> int:
            idx = theta_list_start_index
            for (p, q) in self.pairs_spatial:
                theta = params[idx]
                idx += 1
                if self.gadget_mode == "gadget_a":
                    # Paired double excitation between (p,q) for both spins
                    uw1, uw2 = sorted([up_wire(p), up_wire(q)])
                    dw1, dw2 = sorted([dn_wire(p), dn_wire(q)]) if (has_dn(p) and has_dn(q)) else (None, None)
                    if dw1 is not None and dw2 is not None:
                        qml.FermionicDoubleExcitation(
                            weight=theta,
                            wires1=[uw1, uw2],
                            wires2=[dw1, dw2],
                        )
                    else:
                        # Fallback to spin-up only if single-spin chain exists
                        qml.FermionicSingleExcitation(
                            weight=theta,
                            wires=list(range(uw1, uw2 + 1)),
                        )
                else:
                    # default/gadget_b: spin-preserving single-excitation on both spins with shared angle
                    uw1, uw2 = sorted([up_wire(p), up_wire(q)])
                    qml.FermionicSingleExcitation(
                        weight=theta,
                        wires=list(range(uw1, uw2 + 1)),
                    )
                    if has_dn(p) and has_dn(q):
                        dw1, dw2 = sorted([dn_wire(p), dn_wire(q)])
                        qml.FermionicSingleExcitation(
                            weight=theta,
                            wires=list(range(dw1, dw2 + 1)),
                        )
            return idx

        # Bond-local ZZ entanglers per spatial orbital
        def apply_bond_local(beta_bond: float) -> None:
            for r in range(n_sp):
                if has_dn(r):
                    qml.IsingZZ(phi=beta_bond, wires=[up_wire(r), dn_wire(r)])

        # Iterate layers
        base = 0
        for _layer in range(self.layers):
            # 1) Per-spatial RZ phases
            for r in range(n_sp):
                phi_r = params[base + r]
                qml.RZ(phi=phi_r, wires=up_wire(r))
                if has_dn(r):
                    qml.RZ(phi=phi_r, wires=dn_wire(r))
            base += n_sp

            # 2) U_occ(g_occ/2) and U_vir(g_vir/2)
            gamma_occ = params[base]
            gamma_vir = params[base + 1]
            base += 2
            apply_u_occ_half(gamma_occ * 0.5)
            apply_u_vir_half(gamma_vir * 0.5)

            # 3) Backbone + Mixer
            beta_backbone = params[base]
            beta_mixer = params[base + 1]
            base += 2
            backbone_and_mixer(beta_backbone, beta_mixer)

            # 4) Pair block
            base = apply_pair_block(base)

            # 5) Bond-local
            beta_bond = params[base]
            base += 1
            apply_bond_local(beta_bond)

            # 6) Mirror Backbone + Mixer
            if self.mirror:
                qml.adjoint(backbone_and_mixer)(beta_backbone, beta_mixer)

            # 7) U_vir(g_vir/2) and U_occ(g_occ/2) to close palindrome
            apply_u_vir_half(gamma_vir * 0.5)
            apply_u_occ_half(gamma_occ * 0.5)

        # End of circuit
