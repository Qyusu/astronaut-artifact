from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGALRP2K2Pal(BaseVQEAnsatz):
    """SAGA-LRP2-K2-Pal v1.2 — Rank-2 Low-Rank Pair-Hopping, palindromic layers.

    - Qubit-count independent.
    - Uses only MolecularHamiltonian.get_* methods.
    - Rank-2 low-rank pair-hopping with merge/interleave policy.

    Args:
        device: backend device wrapper
        hamiltonian: molecular Hamiltonian wrapper
        layers (int, optional): number of palindromic layers. Default 4.
        s_mixer (int, optional): number of virtual partners per occupied spatial orbital. Default 3.
        include_distance2_pairs (bool, optional): include (i, i+2) spatial pairs. Default True.
        backbone_topology (str, optional): 'linear' chain. Default 'linear'.
        init_state (str, optional): 'HF' or 'zero'. Default 'HF'.
        mirror (bool, optional): apply palindromic mirror for backbone+mixer. Default True.
        merge_policy (str, optional): 'merge', 'interleave', or 'auto'. Default 'auto'.
        roi_threshold (float, optional): ROI threshold (Ha/shot) for auto policy. Default 1e-9.
        delta_e_proxy (float, optional): expected gain (Ha) from interleave vs merge used by auto policy. Default 2e-4.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 4,
        s_mixer: int = 3,
        include_distance2_pairs: bool = True,
        backbone_topology: str = "linear",
        init_state: str = "HF",
        mirror: bool = True,
        merge_policy: str = "auto",
        roi_threshold: float = 1e-9,
        delta_e_proxy: float = 2e-4,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes (via allowed API only)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        spin_orb: int = int(self.hamiltonian.get_spin_orbitals())
        self.n_spatial: int = max(1, spin_orb // 2)
        nelec: int = int(self.hamiltonian.get_electrons())
        self.n_elec: int = max(0, min(nelec, self.n_qubits))
        self.n_occ_spatial: int = max(0, min(self.n_spatial, self.n_elec // 2))

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.s_mixer: int = max(0, int(s_mixer))
        self.include_distance2_pairs: bool = bool(include_distance2_pairs)
        self.backbone_topology: str = backbone_topology if backbone_topology in {"linear"} else "linear"
        self.init_state: str = init_state if init_state in {"HF", "zero"} else "HF"
        self.mirror: bool = bool(mirror)
        self.merge_policy: str = merge_policy if merge_policy in {"merge", "interleave", "auto"} else "auto"
        self.roi_threshold: float = float(roi_threshold)
        self.delta_e_proxy: float = float(delta_e_proxy)

        # Pair set on spatial indices
        self.pairs_spatial: List[Tuple[int, int]] = self._build_pair_set()

        # Decide merge vs interleave (resource-aware but conservative without integrals)
        self.use_merge: bool = self._decide_merge()

        # Parameterization per layer:
        # [ phi_r (n_sp) ] + [gamma_occ, gamma_vir] + [beta_backbone, beta_mixer]
        # + [ r1 (n_sp), r2 (n_sp) ] + [gamma_pair1, gamma_pair2] + [beta_bond]
        self.npl: int = 3 * self.n_spatial + 7
        self.n_params: int = self.layers * self.npl

    def _build_pair_set(self) -> List[Tuple[int, int]]:
        # Restrict to spatial orbitals that have their up wire available on the device
        n_sp_total = self.n_spatial
        n_sp_qubit = min(n_sp_total, (self.n_qubits + 1) // 2)
        n_sp = n_sp_qubit
        occ = min(self.n_occ_spatial, n_sp)
        virt_start = occ
        pairs: List[Tuple[int, int]] = []

        # Backbone nearest-neighbour pairs
        for i in range(max(0, n_sp - 1)):
            pairs.append((i, i + 1))
        # Optional distance-2
        if self.include_distance2_pairs and n_sp >= 3:
            for i in range(n_sp - 2):
                pairs.append((i, i + 2))
        # Mixer pairs: top s_mixer virtuals per occupied
        if virt_start < n_sp and occ > 0 and self.s_mixer > 0:
            for o in range(occ):
                cnt = 0
                for v in range(virt_start, n_sp):
                    pairs.append((o, v))
                    cnt += 1
                    if cnt >= self.s_mixer:
                        break
        # Deduplicate and sort within tuple
        seen = set()
        out: List[Tuple[int, int]] = []
        for p, q in pairs:
            if p == q:
                continue
            a, b = (p, q) if p < q else (q, p)
            if (a, b) not in seen:
                seen.add((a, b))
                out.append((a, b))
        return out

    def _estimate_shot_delta(self, interleave: bool) -> float:
        # Very conservative proxy: proportional to number of pair rotations per layer
        # merged: |G|; interleave: 2*|G|
        g = max(1, len(self.pairs_spatial))
        rotations = 2 * g if interleave else g
        # Scale by layers to reflect full circuit
        return float(self.layers * rotations)

    def _decide_merge(self) -> bool:
        if self.merge_policy == "merge":
            return True
        if self.merge_policy == "interleave":
            return False
        # Auto: ROI = DeltaE / DeltaShots; prefer merge unless ROI exceeds threshold
        shots_interleave = self._estimate_shot_delta(interleave=True)
        shots_merge = self._estimate_shot_delta(interleave=False)
        delta_shots = max(1.0, shots_interleave - shots_merge)
        roi = self.delta_e_proxy / delta_shots
        # Favor interleave for very small active spaces as well
        small_space_bonus = 10.0 if self.n_spatial <= 6 else 1.0
        return not (roi * small_space_bonus > self.roi_threshold)

    def _prepare_reference_state(self) -> None:
        if self.init_state != "HF":
            return
        if self.n_qubits <= 0:
            return
        occ = [1 if i < self.n_elec else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=occ, wires=range(self.n_qubits))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        # Reference HF state
        self._prepare_reference_state()

        n_sp = self.n_spatial
        n_qubits = self.n_qubits
        occ_sp = self.n_occ_spatial
        eps_norm = 1e-8

        def up_wire(sp: int) -> int:
            return 2 * sp

        def dn_wire(sp: int) -> int:
            return 2 * sp + 1

        def has_up(sp: int) -> bool:
            return (2 * sp) < n_qubits

        def has_dn(sp: int) -> bool:
            return (2 * sp + 1) < n_qubits

        def backbone_and_mixer(beta_backbone: float, beta_mixer: float) -> None:
            if self.backbone_topology == "linear" and n_sp >= 2:
                for i in range(n_sp - 1):
                    if has_up(i) and has_up(i + 1):
                        qml.FermionicSWAP(phi=beta_backbone, wires=[up_wire(i), up_wire(i + 1)])
                for i in range(n_sp - 1):
                    if has_dn(i) and has_dn(i + 1):
                        qml.FermionicSWAP(phi=beta_backbone, wires=[dn_wire(i), dn_wire(i + 1)])
            for w in range(n_qubits):
                qml.RY(phi=beta_mixer, wires=w)

        def apply_u_occ_half(gamma: float) -> None:
            for r in range(occ_sp):
                if has_up(r):
                    qml.RZ(phi=gamma, wires=up_wire(r))
                if has_dn(r):
                    qml.RZ(phi=gamma, wires=dn_wire(r))

        def apply_u_vir_half(gamma: float) -> None:
            for r in range(occ_sp, n_sp):
                if has_up(r):
                    qml.RZ(phi=gamma, wires=up_wire(r))
                if has_dn(r):
                    qml.RZ(phi=gamma, wires=dn_wire(r))

        def apply_bond_local(beta_bond: float) -> None:
            for r in range(n_sp):
                if has_dn(r):
                    qml.IsingZZ(phi=beta_bond, wires=[up_wire(r), dn_wire(r)])

        def single_ex_pair(angle, p: int, q: int) -> None:
            if not (has_up(p) and has_up(q)):
                return
            u1, u2 = sorted([up_wire(p), up_wire(q)])
            qml.FermionicSingleExcitation(weight=angle, wires=list(range(u1, u2 + 1)))
            if has_dn(p) and has_dn(q):
                d1, d2 = sorted([dn_wire(p), dn_wire(q)])
                qml.FermionicSingleExcitation(weight=angle, wires=list(range(d1, d2 + 1)))

        base = 0
        for layer_idx in range(self.layers):
            # Per-spatial phases
            for r in range(n_sp):
                phi_r = params[base + r]
                if has_up(r):
                    qml.RZ(phi=phi_r, wires=up_wire(r))
                if has_dn(r):
                    qml.RZ(phi=phi_r, wires=dn_wire(r))
            base += n_sp

            # U_occ/vir halves
            gamma_occ = params[base]
            gamma_vir = params[base + 1]
            base += 2
            apply_u_occ_half(0.5 * gamma_occ)
            apply_u_vir_half(0.5 * gamma_vir)

            # Backbone + Mixer
            beta_backbone = params[base]
            beta_mixer = params[base + 1]
            base += 2
            backbone_and_mixer(beta_backbone, beta_mixer)

            # Rank-2 low-rank factors
            r1 = params[base : base + n_sp]
            base += n_sp
            r2 = params[base : base + n_sp]
            base += n_sp
            # Normalize to s1, s2 with Gram-Schmidt and safeguards
            n1 = qml.numpy.sqrt(qml.numpy.maximum(eps_norm, qml.numpy.sum(r1 * r1)))
            s1 = r1 / n1
            proj = qml.numpy.sum(s1 * r2)
            u2 = r2 - proj * s1
            n2 = qml.numpy.sqrt(qml.numpy.maximum(eps_norm, qml.numpy.sum(u2 * u2)))
            s2 = u2 / n2
            # Pair amplitudes
            gamma1 = params[base]
            gamma2 = params[base + 1]
            base += 2
            # Conservative magnitude clipping tied to |G|
            gmax = 0.2 / max(1, len(self.pairs_spatial))
            gamma1 = qml.numpy.clip(gamma1, -gmax, gmax)
            gamma2 = qml.numpy.clip(gamma2, -gmax, gmax)

            # Pair set order alternates with layer parity to encourage compilation-friendly merges
            pairs = self.pairs_spatial if (layer_idx % 2 == 0) else list(reversed(self.pairs_spatial))

            # Apply pair-hopping block
            if self.use_merge:
                for (p, q) in pairs:
                    ang = gamma1 * s1[p] * s1[q] + gamma2 * s2[p] * s2[q]
                    single_ex_pair(ang, p, q)
            else:
                # interleave factors r=1 then r=2
                for (p, q) in pairs:
                    ang1 = gamma1 * s1[p] * s1[q]
                    single_ex_pair(ang1, p, q)
                for (p, q) in pairs:
                    ang2 = gamma2 * s2[p] * s2[q]
                    single_ex_pair(ang2, p, q)

            # Bond-local block
            beta_bond = params[base]
            base += 1
            apply_bond_local(beta_bond)

            # Mirror backbone + mixer
            if self.mirror:
                qml.adjoint(backbone_and_mixer)(beta_backbone, beta_mixer)

            # Close palindrome
            apply_u_vir_half(0.5 * gamma_vir)
            apply_u_occ_half(0.5 * gamma_occ)

        # End of circuit
