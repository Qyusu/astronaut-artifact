from typing import cast, List, Tuple, Optional, Dict
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class RSEJF(BaseVQEAnsatz):
    """RSE-JF: Rank-Structured Eigen-Jastrow Flow with Orbital-Rotation Sandwich.

    Block structure per layer b:
      U_mix(Φ^{(b)}) -> [∏_μ U_star^{(μ)}(α_μ^{(b)})] -> U_Z(β^{(b)}) -> U_mix(−Φ^{(b)})

    Defaults target stable/high-accuracy performance with modest depth.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        blocks: int = 2,
        mix_depth: int = 2,  # odd-even Givens passes
        eta: float = 0.95,  # kept for API; used to choose default rank when possible
        omega: float = 0.1,  # pruning threshold relative to channel max weight
        c_star_max: Optional[int] = None,  # cap of star edges per channel
        rank_channels: Optional[int] = None,  # retained rank channels R'
        phase_sharing: bool = True,  # True -> two angles (alpha/beta); False -> S spatial groups
        share_mix: bool = True,  # kept for API; mixer inverse enforced via adjoint
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        if n_spin_orb != self.n_qubits:
            n_spin_orb = self.n_qubits
        self.S: int = max(1, n_spin_orb // 2)  # number of spatial orbitals

        # Electron count (closed-shell default split)
        nelec: int = self.hamiltonian.get_electrons()
        n_alpha: int = min((nelec + 1) // 2, self.S)
        n_beta: int = min(nelec // 2, self.S)

        # Hyperparameters and defaults
        self.blocks: int = max(1, int(blocks))
        self.mix_depth: int = max(0, int(mix_depth))
        self.omega: float = float(omega)
        self.phase_sharing: bool = bool(phase_sharing)
        self.share_mix: bool = bool(share_mix)
        self.eta: float = float(eta)

        # Default c_star_max ~ min(12, ceil(0.2 N_qubits)) and at least 4
        if c_star_max is None:
            cap = max(4, math.ceil(0.2 * max(2, self.n_qubits)))
            self.c_star_max: int = min(12, cap)
        else:
            self.c_star_max = max(1, int(c_star_max))

        # Default number of rank channels R' ~ O(log S), at least 1 and at most 4 by default
        if rank_channels is None:
            rguess = max(1, int(math.log2(max(2, self.S))))
            self.Rp: int = min(4, rguess)
        else:
            self.Rp = max(1, int(rank_channels))

        # Build HF state |HF>
        self.hf_state = self._build_hf_state(n_alpha=n_alpha, n_beta=n_beta)

        # Precompute mixer schedule (odd/even nearest-neighbor Givens)
        self.mixer_layers: List[List[Tuple[int, int]]] = self._build_mixer_layers(S=self.S, depth=self.mix_depth)
        self.n_mix_angles_per_block: int = sum(len(layer) for layer in self.mixer_layers)

        # Build rank-structured star channels (hub + pruned star edges with signed weights)
        self.rank_channels_struct = self._build_rank_channels(S=self.S, Rp=self.Rp, omega=self.omega, c_star_max=self.c_star_max)
        self.n_rank_angles_per_block: int = len(self.rank_channels_struct)

        # Phase groups
        self.phase_groups: List[List[int]] = self._build_phase_groups(S=self.S, share_by_spin=self.phase_sharing)
        self.n_phase_angles_per_block: int = len(self.phase_groups)

        # Total parameters
        self.params_per_block: int = (
            self.n_mix_angles_per_block + self.n_rank_angles_per_block + self.n_phase_angles_per_block
        )
        self.n_params: int = self.blocks * self.params_per_block

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the RSE-JF ansatz circuit.

        Layout per block b:
          [ mixer angles φ ] + [ rank channel angles α ] + [ phase angles β ]
        """
        # Prepare Hartree-Fock reference
        qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        if self.params_per_block == 0:
            return

        S = self.S
        alpha_offset = S  # start index of beta block in wires

        def apply_mixer(angles):
            idx = 0
            for layer in self.mixer_layers:
                for (i, j) in layer:
                    phi = angles[idx]
                    idx += 1
                    # Spin-adapted orbital rotation on spatial pair (i, j)
                    qml.OrbitalRotation(phi=phi, wires=[i, j, i + alpha_offset, j + alpha_offset])

        def apply_rank(angles):
            # angles length = number of rank channels
            for mu, ch in enumerate(self.rank_channels_struct):
                a_mu = angles[mu]
                hub = ch["hub"]
                for (p, s_p) in ch["edges"]:
                    qml.IsingZZ(phi=a_mu * s_p, wires=[hub, p])

        def apply_phases(angles):
            # Apply shared RZ per group
            for g_idx, group in enumerate(self.phase_groups):
                beta_angle = angles[g_idx]
                for w in group:
                    qml.RZ(phi=beta_angle, wires=w)

        offset = 0
        for _ in range(self.blocks):
            # Mixer
            mix_slice = None
            if self.n_mix_angles_per_block > 0:
                mix_slice = params[offset : offset + self.n_mix_angles_per_block]
                apply_mixer(angles=mix_slice)
                offset += self.n_mix_angles_per_block
            # Rank-structured commuting Jastrow
            if self.n_rank_angles_per_block > 0:
                rank_slice = params[offset : offset + self.n_rank_angles_per_block]
                apply_rank(angles=rank_slice)
                offset += self.n_rank_angles_per_block
            # Per-qubit phases (grouped)
            if self.n_phase_angles_per_block > 0:
                phase_slice = params[offset : offset + self.n_phase_angles_per_block]
                apply_phases(angles=phase_slice)
                offset += self.n_phase_angles_per_block
            # Symmetric wrap with inverse mixer
            if mix_slice is not None:
                qml.adjoint(apply_mixer)(angles=mix_slice)

    # -------------------------
    # Helper methods
    # -------------------------

    def _build_hf_state(self, n_alpha: int, n_beta: int):
        S = self.S
        occ = [0] * (2 * S)
        for p in range(n_alpha):
            occ[p] = 1
        for p in range(n_beta):
            occ[S + p] = 1
        return qml.numpy.array(occ, dtype=int)

    def _build_mixer_layers(self, S: int, depth: int) -> List[List[Tuple[int, int]]]:
        # Odd-even nearest-neighbor schedule repeated to the given depth
        layers: List[List[Tuple[int, int]]] = []
        if S < 2 or depth <= 0:
            return layers
        for d in range(depth):
            start = 0 if (d % 2 == 0) else 1
            layer: List[Tuple[int, int]] = []
            i = start
            while i + 1 < S:
                layer.append((i, i + 1))
                i += 2
            if layer:
                layers.append(layer)
        return layers

    def _rank_weight_vector(self, S: int, mu: int) -> List[float]:
        # DCT-II like smooth eigenvectors: mu=0 is uniform
        if mu == 0:
            return [1.0 for _ in range(S)]
        scale = math.pi / S
        return [math.cos(scale * (p + 0.5) * mu) for p in range(S)]

    def _build_rank_channels(self, S: int, Rp: int, omega: float, c_star_max: int):
        channels = []
        if S <= 0 or Rp <= 0:
            return channels
        alpha_offset = S
        for mu in range(Rp):
            w = self._rank_weight_vector(S=S, mu=mu)
            # choose spatial hub
            abs_w = [abs(x) for x in w]
            hub_sp = int(max(range(S), key=lambda p: abs_w[p]))
            max_abs = abs_w[hub_sp]
            if max_abs < 1e-12:
                continue
            # build candidate spin-orbital list excluding hub alpha wire
            hub_wire = hub_sp  # choose alpha hub for determinism
            # signed coefficients normalized by hub magnitude and its sign
            sign_h = 1.0 if w[hub_sp] >= 0.0 else -1.0

            candidates: List[Tuple[int, float]] = []
            # alpha block
            for p in range(S):
                if p == hub_sp:
                    continue
                if abs(w[p]) >= omega * max_abs:
                    s_p = sign_h * (w[p] / max_abs)
                    candidates.append((p, s_p))
            # beta block
            for p in range(S):
                wire = p + alpha_offset
                if p == hub_sp and wire == hub_wire:
                    continue
                if abs(w[p]) >= omega * max_abs:
                    s_p = sign_h * (w[p] / max_abs)
                    candidates.append((wire, s_p))

            # If too many, keep top by |s_p| and ensure at least 4 if possible
            if len(candidates) > c_star_max:
                candidates.sort(key=lambda x: abs(x[1]), reverse=True)
                candidates = candidates[:c_star_max]
            if len(candidates) == 0:
                # ensure minimum edges: take nearest neighbors in both spins if exist
                if S > 1:
                    nn = 1 if hub_sp + 1 < S else -1
                    p = hub_sp + nn
                    candidates.append((p, sign_h * (w[p] / max_abs)))
                    candidates.append((p + alpha_offset, sign_h * (w[p] / max_abs)))
            channels.append({"hub": hub_wire, "edges": candidates})
        return channels

    def _build_phase_groups(self, S: int, share_by_spin: bool) -> List[List[int]]:
        if S <= 0:
            return []
        alpha_offset = S
        if share_by_spin:
            return [list(range(0, S)), list(range(alpha_offset, alpha_offset + S))]
        # Else: one parameter per spatial orbital shared across spins
        groups: List[List[int]] = []
        for p in range(S):
            groups.append([p, p + alpha_offset])
        return groups
