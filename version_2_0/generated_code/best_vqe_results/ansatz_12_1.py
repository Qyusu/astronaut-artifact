from typing import List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGARAJIRK2PalUTv3(BaseVQEAnsatz):
    """SAGA‑RAJ‑IR‑K2‑Pal‑UT v3 ansatz (scalable, rank-adaptive-inspired with Jastrow variants).

    This implementation follows the high-level design: per-layer single-qubit phases, particle-conserving
    nearest-neighbor Givens/XY rotations with configurable depth and echo, and low-rank Jastrow (number-number)
    factors compiled as sparse ZZ networks.

    Hyperparameters are chosen to be resource-aware and provide good default accuracy on mid-sized problems.

    Args:
        device (BaseDevice): execution device wrapper (provided by framework)
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian descriptor (accessed via allowed get_* methods)
        n_layers (int, optional): number of ansatz layers L. Defaults to 4.
        xy_depth (int, optional): number of disjoint nearest-neighbor XY entangler rounds per (forward/echo) block.
            Each round uses an alternating even/odd pairing pattern. Defaults to 2.
        jastrow_factors (int, optional): number of Jastrow factors per layer. Defaults to 8.
        jastrow_mode (str, optional): {'sparse','window','naive'}. Controls pair selection for Jastrow ZZ terms.
            - 'sparse'/'window': limited-range pair list O(N * max_distance)
            - 'naive': all-to-all pairs O(N^2)
            Defaults to 'sparse'.
        jastrow_max_distance (int or None, optional): maximum |i-j| pair distance used for sparse/window modes.
            If None, set adaptively to min(6, max(2, n_qubits // 8)). Defaults to None.
        echo (bool, optional): enable echo mirror XY block with independent parameters. Defaults to True.
        hf_init (bool, optional): prepare Hartree–Fock reference (occupation of lowest spin-orbitals). Defaults to True.
        seed (int or None, optional): optional seed to stabilize pair ordering (does not affect physics). Defaults to None.

    Notes:
        - No measurement is performed here; the hosting VQE stack defines measurements.
        - All parameter tensors are flattened into a single 1D array `params` with shape (n_params,).
        - Initialization of `params` is external to this class; only the layout is defined here.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 4,
        xy_depth: int = 2,
        jastrow_factors: int = 8,
        jastrow_mode: str = "sparse",
        jastrow_max_distance: int | None = None,
        echo: bool = True,
        hf_init: bool = True,
        seed: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes from allowed API
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_electrons: int = int(self.hamiltonian.get_electrons())
        # Fallback safety: electrons cannot exceed qubits
        self.n_electrons = max(0, min(self.n_electrons, self.n_qubits))

        # Hyperparameters
        self.n_layers: int = int(max(1, n_layers))
        self.xy_depth: int = int(max(0, xy_depth))
        self.jastrow_factors: int = int(max(0, jastrow_factors))
        self.jastrow_mode: str = jastrow_mode if jastrow_mode in {"sparse", "window", "naive"} else "sparse"
        self.echo: bool = bool(echo)
        self.hf_init: bool = bool(hf_init)
        self.seed = seed

        # Adaptive default for Jastrow sparsity window
        if jastrow_max_distance is None:
            self.jastrow_max_distance = min(6, max(2, self.n_qubits // 8)) if self.n_qubits > 1 else 0
        else:
            self.jastrow_max_distance = int(max(0, jastrow_max_distance))

        # Precompute pairing patterns
        self._xy_pair_rounds: List[List[Tuple[int, int]]] = self._build_xy_rounds(self.n_qubits)
        self._pairs_per_round = len(self._xy_pair_rounds[0]) if self._xy_pair_rounds else 0
        self._jastrow_pairs_per_factor: List[List[Tuple[int, int]]] = self._build_jastrow_pairs(
            self.n_qubits, self.jastrow_factors, self.jastrow_mode, self.jastrow_max_distance, seed=self.seed
        )

        # Parameter counting
        # Per-layer counts
        phases_per_layer = self.n_qubits  # one RZ per qubit
        xy_blocks = 2 if self.echo else 1
        xy_params_per_layer = xy_blocks * self.xy_depth * self._pairs_per_round
        # Jastrow per layer: per factor -> alpha (1) + u-vector (n_qubits)
        jastrow_params_per_layer = self.jastrow_factors * (1 + self.n_qubits)

        self._per_layer_param_count = phases_per_layer + xy_params_per_layer + jastrow_params_per_layer
        self.n_params = self.n_layers * self._per_layer_param_count

        # Hartree–Fock bitstring for initialization when requested
        if self.hf_init:
            occ = [1] * self.n_electrons + [0] * (self.n_qubits - self.n_electrons)
        else:
            occ = [0] * self.n_qubits
        # store as tuple of ints (BasisState expects array-like of 0/1)
        self._hf_bitstring = tuple(int(x) for x in occ)

    # ---------------------- helper builders ----------------------
    @staticmethod
    def _build_xy_rounds(n_qubits: int) -> List[List[Tuple[int, int]]]:
        """Build alternating even/odd nearest-neighbor pairing rounds for Givens/XY layers."""
        rounds: List[List[Tuple[int, int]]] = []
        if n_qubits < 2:
            return rounds
        # round 0: (0,1), (2,3), ...
        r0 = [(i, i + 1) for i in range(0, n_qubits - 1, 2)]
        rounds.append(r0)
        # round 1: (1,2), (3,4), ...
        r1 = [(i, i + 1) for i in range(1, n_qubits - 1, 2)]
        rounds.append(r1)
        return rounds

    @staticmethod
    def _all_pairs(n_qubits: int) -> List[Tuple[int, int]]:
        return [(i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)]

    @classmethod
    def _sparse_pairs(cls, n_qubits: int, max_distance: int) -> List[Tuple[int, int]]:
        if n_qubits < 2 or max_distance <= 0:
            return []
        pairs: List[Tuple[int, int]] = []
        for d in range(1, max_distance + 1):
            for i in range(n_qubits - d):
                pairs.append((i, i + d))
        return pairs

    @classmethod
    def _build_jastrow_pairs(
        cls,
        n_qubits: int,
        n_factors: int,
        mode: str,
        max_distance: int,
        seed: int | None = None,
    ) -> List[List[Tuple[int, int]]]:
        """Construct per-factor Jastrow pair lists.

        - 'naive': all i<j pairs for each factor
        - 'sparse'/'window': limited-distance pairs; factors are staggered to diversify coverage
        """
        import random

        rng = random.Random(seed)
        per_factor: List[List[Tuple[int, int]]] = []
        base_pairs: List[Tuple[int, int]]
        if mode == "naive":
            base_pairs = cls._all_pairs(n_qubits)
        else:
            base_pairs = cls._sparse_pairs(n_qubits, max_distance)

        for f in range(n_factors):
            if not base_pairs:
                per_factor.append([])
                continue
            pairs = list(base_pairs)
            # Light shuffling for diversity (deterministic if seed set)
            rng.shuffle(pairs)
            # Optional stride-based thinning to vary supports across factors
            stride = max(1, (f % 3) + 1)
            pairs_f = pairs[::stride]
            per_factor.append(pairs_f)
        return per_factor

    # ---------------------- circuit definition ----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA‑RAJ‑IR‑K2‑Pal‑UT v3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
        """
        n = self.n_qubits
        idx = 0

        # Prepare reference state (Hartree–Fock or vacuum)
        if self.hf_init and n > 0:
            qml.BasisState(state=qml.numpy.array(self._hf_bitstring, dtype=int), wires=range(n))

        for _layer in range(self.n_layers):
            # 1) Single-qubit phases (phi_r)
            for w in range(n):
                angle = params[idx]
                idx += 1
                qml.RZ(phi=angle, wires=w)

            # 2) Particle-conserving XY blocks (forward)
            for d in range(self.xy_depth):
                round_pairs = self._xy_pair_rounds[d % len(self._xy_pair_rounds)] if self._xy_pair_rounds else []
                for (i, j) in round_pairs:
                    phi = params[idx]
                    idx += 1
                    # IsingXY(phi) implements exp(i * phi/4 * (XX+YY))
                    qml.IsingXY(phi=phi, wires=[i, j])

            # 3) Jastrow factors: for each factor f: alpha_f, u_f (length n), pairs list
            for f in range(self.jastrow_factors):
                alpha_f = params[idx]
                idx += 1
                # u-vector for this factor
                u_vec = params[idx : idx + n]
                idx += n
                pairs_f = self._jastrow_pairs_per_factor[f] if f < len(self._jastrow_pairs_per_factor) else []
                if not pairs_f:
                    continue
                # Apply ZZ with coefficient alpha * u_i * u_j
                # Map coefficient directly to the IsingZZ angle (phi)
                for (i, j) in pairs_f:
                    # Guard bounds (may be empty when n<2)
                    if i >= n or j >= n:
                        continue
                    phi_zz = alpha_f * u_vec[i] * u_vec[j]
                    qml.IsingZZ(phi=phi_zz, wires=[i, j])

            # 4) Echo mirror XY block with independent parameters (optional)
            if self.echo:
                for d in range(self.xy_depth):
                    round_pairs = self._xy_pair_rounds[d % len(self._xy_pair_rounds)] if self._xy_pair_rounds else []
                    for (i, j) in round_pairs:
                        phi = params[idx]
                        idx += 1
                        qml.IsingXY(phi=phi, wires=[i, j])

        # Finish without measurements
        return None
