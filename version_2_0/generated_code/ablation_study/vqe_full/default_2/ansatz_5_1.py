from typing import Optional, Sequence, Tuple, List, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ABSFMPHCore(BaseVQEAnsatz):
    """ABS-FM-PH Core (deployment-ready revision).

    This ansatz implements per-layer blocks consisting of:
      - Spin-conserving XY mixers across selected orbital distances using SingleExcitation.
      - Distance-dependent density-density (Jastrow) phases exp(-i gamma_d n_i n_{i+d}).
      - Optional pair-hopping via DoubleExcitation between selected orbital pairs.
      - Optional two-parameter exchange unitaries on chosen orbital pairs (per spin channel).

    The construction is independent of the number of qubits and derives the number of
    spatial orbitals from the Hamiltonian/device wires. The Hartree–Fock reference is
    prepared by default.

    Args:
        device: Backend device wrapper.
        hamiltonian: Molecular Hamiltonian (only get_* methods are accessed).
        n_layers: Number of repeated blocks B.
        d_mix: Distances used for the XY mixers and Jastrow factors. If None, defaults
            to [1] when N_sp<3 and [1, 2] otherwise.
        use_pair_hopping: Whether to include pair-hopping (DoubleExcitation) terms.
        pair_hopping_pairs: List of (p, q) spatial-orbital pairs for pair hopping. If None
            and use_pair_hopping is True, defaults to nearest-neighbor pairs (i, i+1).
        use_exchange: Whether to include exchange blocks U_exch on selected pairs.
        exchange_pairs: List of (o, v) spatial-orbital pairs for the exchange blocks. If None,
            defaults to empty.
        mapping: Spin-orbital wire layout. 'interleaved' -> wires [2*i]=iα, [2*i+1]=iβ;
            'alpha_beta' -> first N_sp α then N_sp β.
        prepare_hf: Prepare Hartree–Fock reference state by flipping the first N_e spin-orbitals.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 1,
        d_mix: Optional[Sequence[int]] = None,
        use_pair_hopping: bool = True,
        pair_hopping_pairs: Optional[Sequence[Tuple[int, int]]] = None,
        use_exchange: bool = False,
        exchange_pairs: Optional[Sequence[Tuple[int, int]]] = None,
        mapping: str = "interleaved",
        prepare_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Spatial orbitals count inferred from qubits; assume even number of spin orbitals.
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # Mapping from spatial-orbital index to (alpha, beta) wires
        self.mapping: str = mapping if mapping in ("interleaved", "alpha_beta") else "interleaved"

        # Distances for mixers/Jastrow
        if d_mix is None:
            # Conservative, accuracy-oriented default: include up to distance 2 when available
            max_d = 2
            if self.n_spatial >= 2:
                self.d_mix: List[int] = [d for d in range(1, min(max_d, self.n_spatial - 1) + 1)]
            else:
                self.d_mix = []
        else:
            # sanitize distances to be within [1, N_sp-1]
            self.d_mix = [int(d) for d in d_mix if 1 <= int(d) <= max(0, self.n_spatial - 1)]

        # Pair-hopping pairs (spatial indices)
        self.use_pair_hopping: bool = bool(use_pair_hopping)
        if pair_hopping_pairs is None and self.use_pair_hopping:
            self.pair_hopping_pairs: List[Tuple[int, int]] = [
                (i, i + 1) for i in range(max(0, self.n_spatial - 1))
            ]
        else:
            self.pair_hopping_pairs = list(pair_hopping_pairs) if pair_hopping_pairs is not None else []
        # sanitize pairs
        self.pair_hopping_pairs = [
            (int(p), int(q))
            for (p, q) in self.pair_hopping_pairs
            if 0 <= int(p) < int(q) < self.n_spatial
        ]

        # Exchange pairs (spatial indices)
        self.use_exchange: bool = bool(use_exchange)
        self.exchange_pairs: List[Tuple[int, int]] = []
        if exchange_pairs is not None:
            self.exchange_pairs = [
                (int(o), int(v)) for (o, v) in exchange_pairs if 0 <= int(o) < int(v) < self.n_spatial
            ]

        # Layers
        self.n_layers: int = int(max(1, n_layers))

        # HF preparation flag
        self.prepare_hf: bool = bool(prepare_hf)

        # Compute total parameter count per block:
        #   For each d in d_mix: 3 mixer Fourier params (theta_d, a_d, b_d) + 1 Jastrow gamma_d
        #   Pair hopping: 1 param per selected (p, q)
        #   Exchange: 2 params (theta, phi) per selected (o, v)
        num_dist = len(self.d_mix)
        num_p = len(self.pair_hopping_pairs) if self.use_pair_hopping else 0
        num_m = len(self.exchange_pairs) if self.use_exchange else 0
        params_per_block = 4 * num_dist + num_p + 2 * num_m
        self.n_params = self.n_layers * params_per_block

    # ------------------------ helper mapping utilities ------------------------
    def _alpha_wire(self, s: int) -> int:
        if self.mapping == "interleaved":
            return 2 * s
        # alpha_beta
        return s

    def _beta_wire(self, s: int) -> int:
        if self.mapping == "interleaved":
            return 2 * s + 1
        # alpha_beta
        return s + self.n_spatial

    def _prepare_hf(self) -> None:
        if not self.prepare_hf:
            return
        # Determine electron count using allowed methods
        n_elec = 0
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            pass
        if n_elec <= 0:
            try:
                n_elec = int(self.hamiltonian.get_electrons())
            except Exception:
                n_elec = 0
        n_elec = max(0, min(n_elec, self.n_qubits))
        # Prepare |HF> by flipping first n_elec spin orbitals to |1>
        for w in range(n_elec):
            qml.PauliX(wires=w)

    # ------------------------------ main circuit ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ABS-FM-PH Core ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of shape (n_params,).
                The order inside each layer is:
                  [theta_d for d in d_mix] + [a_d for d in d_mix] + [b_d for d in d_mix]
                  + [gamma_d for d in d_mix]
                  + [vartheta_(p,q) for (p,q) in pair_hopping_pairs (if enabled)]
                  + [theta_ex_(o,v), phi_ex_(o,v) for (o,v) in exchange_pairs (if enabled)]
        """
        qnp = qml.numpy

        # Reference state
        self._prepare_hf()

        N_sp = self.n_spatial
        two_pi_over_N = 2.0 * qnp.pi / max(1, N_sp)

        # Parameter traversal
        offset = 0
        num_dist = len(self.d_mix)
        num_p = len(self.pair_hopping_pairs) if self.use_pair_hopping else 0
        num_m = len(self.exchange_pairs) if self.use_exchange else 0

        for _ in range(self.n_layers):
            # Mixer Fourier parameters
            theta_base = [0.0] * num_dist
            a_coef = [0.0] * num_dist
            b_coef = [0.0] * num_dist
            for d_idx in range(num_dist):
                theta_base[d_idx] = params[offset]
                offset += 1
            for d_idx in range(num_dist):
                a_coef[d_idx] = params[offset]
                offset += 1
            for d_idx in range(num_dist):
                b_coef[d_idx] = params[offset]
                offset += 1

            # XY mixers (spin-conserving) across distances
            for d_idx, d in enumerate(self.d_mix):
                base = theta_base[d_idx]
                a_d = a_coef[d_idx]
                b_d = b_coef[d_idx]
                for i in range(max(0, N_sp - d)):
                    ang = base + a_d * qnp.cos(two_pi_over_N * i) + b_d * qnp.sin(two_pi_over_N * i)
                    ia, ib = self._alpha_wire(i), self._beta_wire(i)
                    ja, jb = self._alpha_wire(i + d), self._beta_wire(i + d)
                    # alpha channel
                    qml.SingleExcitation(phi=ang, wires=[ia, ja])
                    # beta channel
                    qml.SingleExcitation(phi=ang, wires=[ib, jb])

            # Jastrow phases: exp(-i gamma_d n_i n_{i+d})
            # Using commuting decomposition:
            #   e^{-i γ n_i n_j} = e^{-i γ} Π_{q∈{iα,iβ,jα,jβ}} e^{i (γ/2) Z_q} Π_{pairs} e^{-i (γ/4) Z_a Z_b}
            #   Single-qubit terms via RZ(-γ) since RZ(φ)=e^{-i φ Z/2}
            for d_idx, d in enumerate(self.d_mix):
                gamma_d = params[offset]
                offset += 1
                for i in range(max(0, N_sp - d)):
                    ia, ib = self._alpha_wire(i), self._beta_wire(i)
                    ja, jb = self._alpha_wire(i + d), self._beta_wire(i + d)

                    # Single-qubit Z phases (global phase ignored)
                    qml.RZ(phi=-gamma_d, wires=ia)
                    qml.RZ(phi=-gamma_d, wires=ib)
                    qml.RZ(phi=-gamma_d, wires=ja)
                    qml.RZ(phi=-gamma_d, wires=jb)

                    # ZZ couplings for all cross-spin pairs between sites i and i+d
                    for a in (ia, ib):
                        for b in (ja, jb):
                            qml.CNOT(wires=[a, b])
                            qml.RZ(phi=gamma_d / 2.0, wires=b)
                            qml.CNOT(wires=[a, b])

            # Pair-hopping via DoubleExcitation between spatial pairs
            if self.use_pair_hopping:
                for _idx in range(num_p):
                    angle = params[offset]
                    offset += 1
                    # wires determined by sanitized pairs
                for (p, q) in self.pair_hopping_pairs:
                    pa, pb = self._alpha_wire(p), self._beta_wire(p)
                    qa, qb = self._alpha_wire(q), self._beta_wire(q)
                    # retrieve corresponding angle in the same order as above
                    # We must recompute its position: easiest is to apply in a second pass using a running iterator
                    pass
            # To avoid recomputation of indices while keeping params read-once, do a dedicated pass:
            # Rewind local pointer for pair-hopping to fetch parameters in order
        
        # The above early structure ensures HF + mixers + Jastrow are applied.
        # For pair-hopping and exchange, we perform separate passes that read their parameters
        # from params again using deterministic offsets (no reassignment of params itself).

        # Pair-hopping pass
        offset = 0
        # skip mixers (3*num_dist) and jastrow (num_dist) per layer
        per_block_skip = 4 * num_dist
        for layer in range(self.n_layers):
            offset += per_block_skip
            if self.use_pair_hopping:
                for (p, q) in self.pair_hopping_pairs:
                    angle = params[offset]
                    offset += 1
                    pa, pb = self._alpha_wire(p), self._beta_wire(p)
                    qa, qb = self._alpha_wire(q), self._beta_wire(q)
                    qml.DoubleExcitation(phi=angle, wires=[pa, pb, qa, qb])
            else:
                # nothing to consume
                pass
            if self.use_exchange:
                for (o, v) in self.exchange_pairs:
                    theta_ex = params[offset]
                    phi_ex = params[offset + 1]
                    offset += 2
                    # alpha channel
                    oa, va = self._alpha_wire(o), self._alpha_wire(v)
                    qml.RZ(phi=phi_ex / 2.0, wires=oa)
                    qml.RZ(phi=-phi_ex / 2.0, wires=va)
                    qml.SingleExcitation(phi=theta_ex, wires=[oa, va])
                    # beta channel
                    ob, vb = self._beta_wire(o), self._beta_wire(v)
                    qml.RZ(phi=phi_ex / 2.0, wires=ob)
                    qml.RZ(phi=-phi_ex / 2.0, wires=vb)
                    qml.SingleExcitation(phi=theta_ex, wires=[ob, vb])
            else:
                # no exchange; continue to next layer
                pass

