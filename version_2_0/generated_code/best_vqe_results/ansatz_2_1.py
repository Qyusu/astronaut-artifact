from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple


class SAGA_PB_v1_2(BaseVQEAnsatz):
    """SAGA-PB v1.2 ansatz: Deterministic scheduler-inspired, symmetry-preserving spin-adapted blocks,
    and hardened adaptive sparsity (parameter-shared, qubit-count independent).

    This implementation uses spin-adapted Givens-type couplers (XX+YY on alpha and beta legs with shared
    angles), an always-on backbone via intra-space relaxation rings (occ-occ and vir-vir), a sparse occ→vir
    mixer, and sparse seniority-zero pair-hopping. All trainable angles are shared per layer so that the
    total number of parameters is independent of the number of qubits.

    Defaults reflect the ablation-backed configuration in the idea: L=3, s=3 (mixer degree), s_pair=2.

    Note:
        - Interleaved JW wire convention is used: wires = [0:1α, 1:1β, 2:2α, 3:2β, ...].
        - HF state is prepared deterministically (closed-shell assumption) using active electrons if provided,
          otherwise total electrons.
        - No measurements are performed here; this class only defines the state preparation and unitary.

    Args:
        device (BaseDevice): Quantum device wrapper
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian (only get_* methods are used)
        L (int, optional): Number of layers. Defaults to 3.
        s (int, optional): Sparse mixer degree per occupied orbital. Defaults to 3.
        s_pair (int, optional): Number of pair-hopping spatial pairs used. Defaults to 2.
        include_backbone (bool, optional): Include intra-space rings (occ/vir). Defaults to True.
        include_anchor_relax (bool, optional): Include occ→vir anchor relaxation block. Defaults to True.
        include_mixer (bool, optional): Include sparse occ→vir mixer. Defaults to True.
        include_pair (bool, optional): Include seniority-zero pair-hopping edges. Defaults to True.

    Parameterization (qubit-count independent): per layer we use 7 shared angles:
        [phi_occ, phi_vir, gamma_occ, gamma_vir, gamma_mix, theta_anchor, gamma_pair]
    So n_params = 7 * L.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        s: int = 3,
        s_pair: int = 2,
        include_backbone: bool = True,
        include_anchor_relax: bool = True,
        include_mixer: bool = True,
        include_pair: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # qubit and orbital bookkeeping via allowed methods only
        n_spin_orb_active = self.hamiltonian.get_active_spin_orbitals()
        if not isinstance(n_spin_orb_active, int) or n_spin_orb_active <= 0:
            n_spin_orb_active = self.hamiltonian.get_spin_orbitals()

        self.n_qubits = self.hamiltonian.get_n_qubits()
        # fall back to spin-orbital count if provided n_qubits differs (conservative alignment)
        if isinstance(n_spin_orb_active, int) and n_spin_orb_active > 0:
            self.n_qubits = min(self.n_qubits, n_spin_orb_active)

        self.n_spatial = self.n_qubits // 2

        n_e_active = self.hamiltonian.get_active_electrons()
        if not isinstance(n_e_active, int) or n_e_active <= 0:
            n_e_active = self.hamiltonian.get_electrons()
        self.n_electrons = n_e_active

        # closed-shell assumption for HF reference
        self.n_occ_spatial = max(0, min(self.n_spatial, self.n_electrons // 2))
        self.n_vir_spatial = max(0, self.n_spatial - self.n_occ_spatial)

        # hyperparameters
        self.L = max(1, int(L))
        self.s = max(0, int(s))
        self.s_pair = max(0, int(s_pair))
        self.include_backbone = bool(include_backbone)
        self.include_anchor_relax = bool(include_anchor_relax)
        self.include_mixer = bool(include_mixer)
        self.include_pair = bool(include_pair)

        # total number of trainable parameters (qubit-count independent)
        # per layer: [phi_occ, phi_vir, gamma_occ, gamma_vir, gamma_mix, theta_anchor, gamma_pair]
        self.n_params = 7 * self.L

    # -------------------- helpers --------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _spin_adapted_givens(self, p: int, q: int, angle: float) -> None:
        """Apply spin-adapted Givens coupler: exp(-i angle/2 (XX+YY)) on both α and β for spatial (p,q)."""
        wa = [self._alpha(p), self._alpha(q)]
        wb = [self._beta(p), self._beta(q)]
        # XX+YY = IsingXX(angle) then IsingYY(angle), which commute
        qml.IsingXX(phi=angle, wires=wa)
        qml.IsingYY(phi=angle, wires=wa)
        qml.IsingXX(phi=angle, wires=wb)
        qml.IsingYY(phi=angle, wires=wb)

    def _prepare_hf(self) -> None:
        """Prepare closed-shell HF state |HF> under interleaved JW (alpha,beta per spatial)."""
        occ = self.n_occ_spatial
        # bitstring with ones on occupied spin orbitals (both α and β for first occ spatial orbitals)
        bits = [0] * self.n_qubits
        for p in range(occ):
            a = self._alpha(p)
            b = self._beta(p)
            if a < self.n_qubits:
                bits[a] = 1
            if b < self.n_qubits:
                bits[b] = 1
        qml.BasisState(state=qml.numpy.array(bits, dtype=int), wires=list(range(self.n_qubits)))

    def _ring_edges(self, start: int, count: int) -> List[Tuple[int, int]]:
        """Edges for a simple ring over spatial orbitals [start, start+count)."""
        if count <= 1:
            return []
        idxs = list(range(start, start + count))
        edges = [(idxs[i], idxs[(i + 1) % count]) for i in range(count)]
        return edges

    def _anchor_partner(self, p: int) -> int:
        """Deterministic occ→vir anchor: map occ p to vir (occ + p mod n_vir)."""
        if self.n_vir_spatial <= 0:
            # fallback: next occ (for very small spaces); safe no-op if single occ
            return (p + 1) % max(1, self.n_occ_spatial)
        return self.n_occ_spatial + (p % self.n_vir_spatial)

    def _mixer_edges(self) -> List[Tuple[int, int]]:
        """Deterministic sparse occ→vir mixer edges with degree s per occupied spatial orbital."""
        edges: List[Tuple[int, int]] = []
        if self.n_occ_spatial <= 0 or self.n_vir_spatial <= 0 or self.s <= 0:
            return edges
        for p in range(self.n_occ_spatial):
            for k in range(min(self.s, self.n_vir_spatial)):
                q = self.n_occ_spatial + ((p + k) % self.n_vir_spatial)
                edges.append((p, q))
        return edges

    def _pair_edges(self) -> List[Tuple[int, int]]:
        """Sparse seniority-zero pair-hopping edges (p in occ) ↔ (q in vir), top s_pair diagonal pairs."""
        edges: List[Tuple[int, int]] = []
        if self.n_occ_spatial <= 0 or self.n_vir_spatial <= 0 or self.s_pair <= 0:
            return edges
        m = min(self.s_pair, self.n_occ_spatial, self.n_vir_spatial)
        for k in range(m):
            p = k  # smallest-index occupied
            q = self.n_occ_spatial + k  # matched virtual
            edges.append((p, q))
        return edges

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA-PB v1.2 ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,)
                Per layer layout: [phi_occ, phi_vir, gamma_occ, gamma_vir, gamma_mix, theta_anchor, gamma_pair]
        """
        # 1) Prepare HF reference (closed-shell)
        self._prepare_hf()

        # 2) Build deterministic edge sets (independent of parameters)
        occ_ring = self._ring_edges(0, self.n_occ_spatial) if self.include_backbone else []
        vir_ring = (
            self._ring_edges(self.n_occ_spatial, self.n_vir_spatial) if self.include_backbone else []
        )
        mixer_edges = self._mixer_edges() if self.include_mixer else []
        anchor_pairs = (
            [(p, self._anchor_partner(p)) for p in range(self.n_occ_spatial)]
            if self.include_anchor_relax
            else []
        )
        pair_edges = self._pair_edges() if self.include_pair else []

        # 3) Apply L layers with parameter sharing
        for ell in range(self.L):
            base = 7 * ell
            phi_occ = params[base + 0]
            phi_vir = params[base + 1]
            gamma_occ = params[base + 2]
            gamma_vir = params[base + 3]
            gamma_mix = params[base + 4]
            theta_anchor = params[base + 5]
            gamma_pair = params[base + 6]

            # On-site spin-symmetric Z rotations (two global angles for occ/vir)
            for p in range(self.n_occ_spatial):
                qml.RZ(phi=phi_occ, wires=self._alpha(p))
                qml.RZ(phi=phi_occ, wires=self._beta(p))
            for p in range(self.n_occ_spatial, self.n_spatial):
                qml.RZ(phi=phi_vir, wires=self._alpha(p))
                qml.RZ(phi=phi_vir, wires=self._beta(p))

            # Intra-space relaxation rings (always-on backbone)
            for (p, q) in occ_ring:
                self._spin_adapted_givens(p, q, gamma_occ)
            for (p, q) in vir_ring:
                self._spin_adapted_givens(p, q, gamma_vir)

            # Anchor relaxation: shared angle across deterministic occ→vir anchors
            for (p, q) in anchor_pairs:
                # If there are no virtuals, anchor maps within occ – still a relaxation step
                self._spin_adapted_givens(p, q, theta_anchor)

            # Sparse occ→vir mixer (weighted uniformly here; chemistry weights can be plugged as prefactors)
            for (p, q) in mixer_edges:
                self._spin_adapted_givens(p, q, gamma_mix)

            # Sparse seniority-zero pair-hopping (implemented as spin-adapted couplers on selected pairs)
            for (p, q) in pair_edges:
                self._spin_adapted_givens(p, q, gamma_pair)
