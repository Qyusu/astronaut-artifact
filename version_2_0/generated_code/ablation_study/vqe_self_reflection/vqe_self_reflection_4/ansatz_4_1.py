from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class GSeededGradientBackboneAnsatz(BaseVQEAnsatz):
    """G-Seeded Gradient Backbone with Geminal Ref-Seed + Stirred Jastrow/Pair-Density +
    Two-Scale Brickwork + Off-Centered Echo + Compact Pair-Hopping.

    Hardware-efficient, number- and spin-conserving core (where applicable), with fixed-strength
    stirred diagonal layers and off-centered echo using the same Givens parameters.

    Defaults are chosen for high-accuracy on typical small/medium molecules while keeping O(N)–O(N^2)
    gate counts depending on layers.

    Args:
        device: QXMT BaseDevice
        hamiltonian: MolecularHamiltonian (use only allowed getters)
        brick_layers (int, optional): number of two-scale brickwork repetitions for Givens backbone.
            Each repetition contains two layers: even-odd and odd-even. Default: 2.
        l1_singles_per_occ (int, optional): number of alpha/beta single excitations per occupied spatial
            orbital to the nearest virtual orbitals. Default: 1.
        k_ref_cap (Optional[int], optional): cap for geminal ref-seed pair count. If None, set to
            min(4, ceil(m_spatial/3)). Default: None.
        k_pair_cap (Optional[int], optional): cap for compact pair-hopping count. If None, set to
            min(4, ceil(m_spatial/3)). Default: None.
        d_max (int, optional): degree cap proxy (kept for completeness; used to limit connectivity
            where applicable). Default: 3.
        epsilon_stir (float, optional): stirred Jastrow strength (fixed, not trainable). Default: 0.02.
        epsilon_pd_stir (float, optional): stirred pair-density (RZ) strength per qubit (fixed).
            Default: 0.02.
        stir_automatic (bool, optional): enable automatic stir strengths (not used here due to limited
            access to commutators; falls back to fixed strengths). Default: False.
        echo_layers (int, optional): number of off-centered echo repetitions that reuse backbone
            parameters with asymmetric scales. Default: 1.
        echo_offset_s (float, optional): off-centered echo scale s in (0,1). Default: 0.8.
        use_bridges (bool, optional): include a small set of bridging orbital rotations. Default: True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        brick_layers: int = 2,
        l1_singles_per_occ: int = 1,
        k_ref_cap: Optional[int] = None,
        k_pair_cap: Optional[int] = None,
        d_max: int = 3,
        epsilon_stir: float = 0.02,
        epsilon_pd_stir: float = 0.02,
        stir_automatic: bool = False,
        echo_layers: int = 1,
        echo_offset_s: float = 0.8,
        use_bridges: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core system sizes (use ONLY allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        nso_active = self.hamiltonian.get_active_spin_orbitals()
        nso_total = self.hamiltonian.get_spin_orbitals()
        nso = nso_active if nso_active and nso_active > 0 else (nso_total if nso_total and nso_total > 0 else self.n_qubits)
        self.m_spatial: int = max(1, nso // 2)

        ne_active = self.hamiltonian.get_active_electrons()
        ne_total = self.hamiltonian.get_electrons()
        self.n_electrons: int = ne_active if ne_active and ne_active > 0 else (ne_total if ne_total and ne_total > 0 else min(self.n_qubits, 2 * self.m_spatial))

        # Hyperparameters
        self.brick_layers: int = max(0, int(brick_layers))
        self.l1_singles_per_occ: int = max(0, int(l1_singles_per_occ))
        self.d_max: int = max(1, int(d_max))
        self.epsilon_stir: float = float(epsilon_stir)
        self.epsilon_pd_stir: float = float(epsilon_pd_stir)
        self.stir_automatic: bool = bool(stir_automatic)
        self.echo_layers: int = max(0, int(echo_layers))
        self.echo_offset_s: float = float(echo_offset_s)
        self.use_bridges: bool = bool(use_bridges)

        cap_default = min(4, math.ceil(self.m_spatial / 3))
        self.k_ref_cap: int = int(cap_default if k_ref_cap is None else max(0, int(k_ref_cap)))
        self.k_pair_cap: int = int(cap_default if k_pair_cap is None else max(0, int(k_pair_cap)))

        # Occupation and orbital bookkeeping
        self.n_occ_spatial: int = max(0, min(self.m_spatial, self.n_electrons // 2))
        self.n_virt_spatial: int = max(0, self.m_spatial - self.n_occ_spatial)

        # Precompute HF state in interleaved spin-orbital order (alpha0,beta0,alpha1,beta1,...)
        self.hf_state = self._build_hf_state()

        # Build parameterized blocks and record param indices
        self.ref_pairs: List[Tuple[int, int]] = []  # (i, a) spatial indices
        self.g_layers_pairs: List[List[Tuple[int, int]]] = []  # per-layer list of (p,q) spatial pairs
        self.g_layers_param_idx: List[List[int]] = []  # same shape as g_layers_pairs
        self.singles_list: List[Tuple[int, int]] = []  # (src_wire, dst_wire) JW indices
        self.singles_param_idx: List[int] = []
        self.pair_hoppings: List[Tuple[int, int]] = []  # (i, a) spatial indices
        self.pair_param_idx: List[int] = []
        self.bridge_pairs: List[Tuple[int, int]] = []  # (p, q) spatial indices
        self.bridge_param_idx: List[int] = []

        # Fixed stirred diagonal layers (no trainable params)
        self.zz_pairs: List[Tuple[int, int]] = [(w, w + 1) for w in range(max(0, self.n_qubits - 1))]

        # Assign parameters
        self._assign_parameters()

    def _alpha(self, sidx: int) -> int:
        return 2 * sidx

    def _beta(self, sidx: int) -> int:
        return 2 * sidx + 1

    def _wire_interval(self, w_start: int, w_end: int) -> List[int]:
        if w_start <= w_end:
            return list(range(w_start, w_end + 1))
        return list(range(w_start, w_end - 1, -1))

    def _build_hf_state(self) -> qml.numpy.ndarray:
        # Interleaved filling: alpha0, beta0, alpha1, beta1, ... up to n_electrons
        state = qml.numpy.zeros(self.n_qubits, dtype=int)
        to_fill = min(self.n_qubits, self.n_electrons)
        for k in range(to_fill):
            state[k] = 1
        return state

    def _build_brickwork_layers(self) -> List[List[Tuple[int, int]]]:
        layers: List[List[Tuple[int, int]]] = []
        if self.m_spatial < 2:
            return layers

        def even_odd() -> List[Tuple[int, int]]:
            return [(p, p + 1) for p in range(0, self.m_spatial - 1, 2)]

        def odd_even() -> List[Tuple[int, int]]:
            return [(p, p + 1) for p in range(1, self.m_spatial - 1, 2)]

        for _ in range(self.brick_layers):
            eo = even_odd()
            oe = odd_even()
            if eo:
                layers.append(eo)
            if oe:
                layers.append(oe)
        return layers

    def _assign_parameters(self) -> None:
        idx = 0

        # Geminal Ref-Seed: compact, near-Fermi pairs
        k_ref = min(self.k_ref_cap, self.n_occ_spatial, self.n_virt_spatial)
        for r in range(k_ref):
            i = r
            a = self.n_occ_spatial + r
            if a < self.m_spatial:
                self.ref_pairs.append((i, a))
                idx += 1

        # Givens backbone (spin-adapted via OrbitalRotation)
        self.g_layers_pairs = self._build_brickwork_layers()
        self.g_layers_param_idx = []
        for layer in self.g_layers_pairs:
            idxs_layer: List[int] = []
            for _pair in layer:
                idxs_layer.append(idx)
                idx += 1
            self.g_layers_param_idx.append(idxs_layer)

        # L1 singles (alpha and beta for each selected excitation)
        if self.l1_singles_per_occ > 0 and self.n_virt_spatial > 0:
            max_targets = min(self.l1_singles_per_occ, self.n_virt_spatial)
            for i in range(self.n_occ_spatial):
                for t in range(max_targets):
                    a = self.n_occ_spatial + t
                    if a < self.m_spatial:
                        # alpha
                        self.singles_list.append((self._alpha(i), self._alpha(a)))
                        self.singles_param_idx.append(idx)
                        idx += 1
                        # beta
                        self.singles_list.append((self._beta(i), self._beta(a)))
                        self.singles_param_idx.append(idx)
                        idx += 1

        # Compact pair-hopping
        k_pair = min(self.k_pair_cap, self.n_occ_spatial, self.n_virt_spatial)
        for r in range(k_pair):
            i = r
            a = self.n_occ_spatial + r
            if a < self.m_spatial:
                self.pair_hoppings.append((i, a))
                self.pair_param_idx.append(idx)
                idx += 1

        # Bridges (optional)
        if self.use_bridges and self.m_spatial >= 2:
            # End-to-end bridge
            self.bridge_pairs.append((0, self.m_spatial - 1))
            self.bridge_param_idx.append(idx)
            idx += 1
            # Mid bridge
            if self.m_spatial >= 4:
                mid_l = self.m_spatial // 2 - 1
                mid_r = mid_l + 1
                self.bridge_pairs.append((mid_l, mid_r))
                self.bridge_param_idx.append(idx)
                idx += 1

        self.n_params = idx

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape is (n_params,).
        """
        # Prepare HF reference state
        qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        # U_ref: Geminal Ref-Seed (trainable, compact)
        for k, (i, a) in enumerate(self.ref_pairs):
            # params are assigned in order starting from 0
            theta = params[k]
            qml.FermionicDoubleExcitation(
                weight=theta,
                wires1=[self._alpha(i), self._beta(i)],
                wires2=[self._alpha(a), self._beta(a)],
            )

        # Helper to fetch running offset after ref block
        ref_param_count = len(self.ref_pairs)

        # U_G: Givens backbone (spin-adapted orbital rotations)
        for l, layer in enumerate(self.g_layers_pairs):
            for j, (p, q) in enumerate(layer):
                g_idx = self.g_layers_param_idx[l][j]
                phi = params[g_idx]
                qml.OrbitalRotation(
                    phi=phi,
                    wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)],
                )

        # U_L1: singles (alpha and beta)
        for s_idx, (src, dst) in enumerate(self.singles_list):
            theta = params[self.singles_param_idx[s_idx]]
            qml.FermionicSingleExcitation(
                weight=theta,
                wires=self._wire_interval(src, dst),
            )

        # U_pair: compact pair-hopping (double excitations)
        for k, (i, a) in enumerate(self.pair_hoppings):
            theta = params[self.pair_param_idx[k]]
            qml.FermionicDoubleExcitation(
                weight=theta,
                wires1=[self._alpha(i), self._beta(i)],
                wires2=[self._alpha(a), self._beta(a)],
            )

        # U_J^{stir}: stirred Jastrow (fixed small ZZ couplings)
        if self.epsilon_stir != 0.0:
            for (u, v) in self.zz_pairs:
                qml.IsingZZ(phi=self.epsilon_stir, wires=[u, v])

        # U_PD^{stir}: stirred pair-density (fixed small RZ per wire)
        if self.epsilon_pd_stir != 0.0:
            for w in range(self.n_qubits):
                qml.RZ(phi=self.epsilon_pd_stir, wires=w)

        # Off-centered echo layers that reuse Givens parameters
        s = self.echo_offset_s
        for _ in range(self.echo_layers):
            # Forward with scale s
            for l, layer in enumerate(self.g_layers_pairs):
                for j, (p, q) in enumerate(layer):
                    g_idx = self.g_layers_param_idx[l][j]
                    phi = s * params[g_idx]
                    if phi != 0.0:
                        qml.OrbitalRotation(
                            phi=phi,
                            wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)],
                        )
            # Reverse with scale -(1-s)
            for l in reversed(range(len(self.g_layers_pairs))):
                layer = self.g_layers_pairs[l]
                for j in reversed(range(len(layer))):
                    p, q = layer[j]
                    g_idx = self.g_layers_param_idx[l][j]
                    phi = -(1.0 - s) * params[g_idx]
                    if phi != 0.0:
                        qml.OrbitalRotation(
                            phi=phi,
                            wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)],
                        )

        # Bridges (trainable)
        for b, (p, q) in enumerate(self.bridge_pairs):
            theta = params[self.bridge_param_idx[b]]
            qml.OrbitalRotation(
                phi=theta,
                wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)],
            )
