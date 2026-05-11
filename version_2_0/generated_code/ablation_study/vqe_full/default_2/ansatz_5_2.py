from typing import Optional, Sequence, Tuple, List, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ABSFMPHdSharedV3(BaseVQEAnsatz):
    """ABS-FM-PH-dShared-v3

    Shot-aware, distance-shared pair-hopping ansatz with rank-R factorization of
    the pair-hopping coefficients and hardware-concrete 4-qubit decomposition.

    Circuit block per layer b consists of:
      - Spin-conserving XY mixers with site-wise Fourier modulation (distance set D_mix)
      - Jastrow density-density phases exp(-i gamma_d n_i n_{i+d}) (distance set D_jastrow)
      - Distance-shared singlet pair hopping exp(-i xi_{i,d} (P_i^†P_{i+d}+h.c.)) with
        xi_{i,d} = sum_{r=1}^R alpha_r u_{i,r} v_{d,r} + optional Fourier (a_d^xi,b_d^xi)
        and optional sparse per-orbital corrections delta_xi[i]
      - Optional exchange blocks U_exch on user-provided orbital pairs

    The class prepares the Hartree–Fock state by default and supports two common
    spin-orbital wire layouts.

    Args:
        device: Device wrapper.
        hamiltonian: MolecularHamiltonian (get_* methods only are used).
        n_layers: Number of repeated blocks B.
        d_mix: Distances for XY mixers with Fourier modulation. If None, set to
            [1] if N_sp==2; [1,2] if N_sp>=3; otherwise [].
        d_jastrow: Distances for Jastrow factors. If None, defaults to d_mix.
        d_pair: Distances for pair hopping. If None, defaults to [1] if N_sp>=2 and
            [1,2] if N_sp>=4.
        rank_R: Rank for distance-shared factorization of xi_{i,d}. Default 1.
        pair_fourier: Include Fourier modulation (a_d^xi, b_d^xi) per distance for xi.
        delta_xi_orbitals: Optional list of spatial orbital indices to include sparse
            per-orbital corrections delta_xi[i]. Default None (no extra corrections).
        use_exchange: Include two-parameter exchange blocks per pair in exchange_pairs.
        exchange_pairs: List of (o, v) spatial-orbital pairs for exchange blocks.
        mapping: 'interleaved' => wires[2*i]=iα, wires[2*i+1]=iβ;
                 'alpha_beta' => wires[0..N_sp-1]=α, wires[N_sp..]=β.
        prepare_hf: Prepare Hartree–Fock reference via PauliX on first N_e spin orbitals.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 1,
        d_mix: Optional[Sequence[int]] = None,
        d_jastrow: Optional[Sequence[int]] = None,
        d_pair: Optional[Sequence[int]] = None,
        rank_R: int = 1,
        pair_fourier: bool = True,
        delta_xi_orbitals: Optional[Sequence[int]] = None,
        use_exchange: bool = False,
        exchange_pairs: Optional[Sequence[Tuple[int, int]]] = None,
        mapping: str = "interleaved",
        prepare_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # spatial orbitals
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # mapping
        self.mapping: str = mapping if mapping in ("interleaved", "alpha_beta") else "interleaved"

        # distance sets with accuracy-oriented defaults
        if d_mix is None:
            if self.n_spatial <= 1:
                self.d_mix: List[int] = []
            elif self.n_spatial == 2:
                self.d_mix = [1]
            else:
                self.d_mix = [1, 2]
        else:
            self.d_mix = [int(d) for d in d_mix if 1 <= int(d) <= max(0, self.n_spatial - 1)]

        if d_jastrow is None:
            self.d_jastrow: List[int] = list(self.d_mix)
        else:
            self.d_jastrow = [int(d) for d in d_jastrow if 1 <= int(d) <= max(0, self.n_spatial - 1)]

        if d_pair is None:
            if self.n_spatial <= 1:
                self.d_pair: List[int] = []
            elif self.n_spatial < 4:
                self.d_pair = [1]
            else:
                self.d_pair = [1, 2]
        else:
            self.d_pair = [int(d) for d in d_pair if 1 <= int(d) <= max(0, self.n_spatial - 1)]

        # rank and extras for xi factorization
        self.rank_R: int = max(1, int(rank_R))
        self.pair_fourier: bool = bool(pair_fourier)
        self.delta_xi_orbitals: List[int] = []
        if delta_xi_orbitals is not None:
            # sanitize and unique-sort
            s = sorted(set(int(i) for i in delta_xi_orbitals if 0 <= int(i) < self.n_spatial))
            self.delta_xi_orbitals = s

        # exchange
        self.use_exchange: bool = bool(use_exchange)
        self.exchange_pairs: List[Tuple[int, int]] = []
        if exchange_pairs is not None:
            self.exchange_pairs = [
                (int(o), int(v)) for (o, v) in exchange_pairs if 0 <= int(o) < int(v) < self.n_spatial
            ]

        # layers and HF prep
        self.n_layers: int = max(1, int(n_layers))
        self.prepare_hf: bool = bool(prepare_hf)

        # --- parameter count ---
        Dm = len(self.d_mix)
        Dj = len(self.d_jastrow)
        Dp = len(self.d_pair)
        R = self.rank_R
        Nsp = self.n_spatial
        M = len(self.delta_xi_orbitals)

        # per-layer counts
        mixers_per_layer = 3 * Dm
        jastrow_per_layer = Dj
        pair_fourier_count = 2 * Dp if self.pair_fourier else 0
        pair_block_per_layer = R + R * Nsp + R * Dp + pair_fourier_count + M
        exchange_per_layer = 2 * len(self.exchange_pairs) if self.use_exchange else 0

        params_per_layer = mixers_per_layer + jastrow_per_layer + pair_block_per_layer + exchange_per_layer
        self.n_params = self.n_layers * params_per_layer

    # ------------------------ wire mapping helpers ------------------------
    def _alpha_wire(self, s: int) -> int:
        return 2 * s if self.mapping == "interleaved" else s

    def _beta_wire(self, s: int) -> int:
        return 2 * s + 1 if self.mapping == "interleaved" else s + self.n_spatial

    # ------------------------ HF preparation ------------------------
    def _prepare_hf(self) -> None:
        if not self.prepare_hf:
            return
        n_elec = 0
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            try:
                n_elec = int(self.hamiltonian.get_electrons())
            except Exception:
                n_elec = 0
        n_elec = max(0, min(n_elec, self.n_qubits))
        for w in range(n_elec):
            qml.PauliX(wires=w)

    # ------------------------ pair-hopping primitive ------------------------
    def _apply_pair_hopping(self, i: int, j: int, xi: float) -> None:
        """Hardware-concrete 4-qubit implementation for exp(-i xi (P_i^†P_j + h.c.)).

        Wires ordering per site: [i_up, i_dn, j_up, j_dn]. Schedule uses 6 CNOTs and
        a single RZ(2*xi) on j_up in the prepared basis.
        """
        iu, idn = self._alpha_wire(i), self._beta_wire(i)
        ju, jdn = self._alpha_wire(j), self._beta_wire(j)
        # prepare
        qml.CNOT(wires=[iu, idn])
        qml.CNOT(wires=[ju, jdn])
        qml.CNOT(wires=[idn, ju])
        # singlet-axis rotation
        qml.RZ(phi=2.0 * xi, wires=ju)
        # uncompute
        qml.CNOT(wires=[idn, ju])
        qml.CNOT(wires=[ju, jdn])
        qml.CNOT(wires=[iu, idn])

    # ------------------------------ main circuit ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ABS-FM-PH-dShared-v3 ansatz circuit.

        Parameter ordering per layer:
          - Mixers: [theta_d for d in d_mix], [a_d for d in d_mix], [b_d for d in d_mix]
          - Jastrow: [gamma_d for d in d_jastrow]
          - Pair block: [log_alpha_r for r=1..R]
                        + [u_{i,r} for r then i]
                        + [v_{d,r} for r then d in d_pair]
                        + (if pair_fourier) [a_d^xi for d in d_pair] + [b_d^xi for d in d_pair]
                        + [delta_xi[i] for i in delta_xi_orbitals]
          - Exchange (optional): for each (o,v) in exchange_pairs: [theta_ex, phi_ex]
        """
        qnp = qml.numpy

        # reference state
        self._prepare_hf()

        Nsp = self.n_spatial
        two_pi_over_N = 2.0 * qnp.pi / max(1, Nsp)

        Dm = len(self.d_mix)
        Dj = len(self.d_jastrow)
        Dp = len(self.d_pair)
        R = self.rank_R
        M = len(self.delta_xi_orbitals)

        offset = 0
        for _ in range(self.n_layers):
            # ----------------- mixers -----------------
            theta_base = [0.0] * Dm
            a_mix = [0.0] * Dm
            b_mix = [0.0] * Dm
            for k in range(Dm):
                theta_base[k] = params[offset]
                offset += 1
            for k in range(Dm):
                a_mix[k] = params[offset]
                offset += 1
            for k in range(Dm):
                b_mix[k] = params[offset]
                offset += 1

            for d_idx, d in enumerate(self.d_mix):
                base = theta_base[d_idx]
                a_d = a_mix[d_idx]
                b_d = b_mix[d_idx]
                for i in range(max(0, Nsp - d)):
                    ang = base + a_d * qnp.cos(two_pi_over_N * i) + b_d * qnp.sin(two_pi_over_N * i)
                    ia, ib = self._alpha_wire(i), self._beta_wire(i)
                    ja, jb = self._alpha_wire(i + d), self._beta_wire(i + d)
                    qml.SingleExcitation(phi=ang, wires=[ia, ja])
                    qml.SingleExcitation(phi=ang, wires=[ib, jb])

            # ----------------- jastrow -----------------
            gamma = [0.0] * Dj
            for k in range(Dj):
                gamma[k] = params[offset]
                offset += 1

            for d_idx, d in enumerate(self.d_jastrow):
                g = gamma[d_idx]
                for i in range(max(0, Nsp - d)):
                    ia, ib = self._alpha_wire(i), self._beta_wire(i)
                    ja, jb = self._alpha_wire(i + d), self._beta_wire(i + d)
                    # single-qubit Z phases for each of the four qubits
                    qml.RZ(phi=-g, wires=ia)
                    qml.RZ(phi=-g, wires=ib)
                    qml.RZ(phi=-g, wires=ja)
                    qml.RZ(phi=-g, wires=jb)
                    # four ZZ couplings across sites (ia/ib) x (ja/jb)
                    for a in (ia, ib):
                        for b in (ja, jb):
                            qml.CNOT(wires=[a, b])
                            qml.RZ(phi=g / 2.0, wires=b)
                            qml.CNOT(wires=[a, b])

            # ----------------- pair hopping (rank-R d-shared) -----------------
            # log_alpha (R)
            log_alpha = [0.0] * R
            for r in range(R):
                log_alpha[r] = params[offset]
                offset += 1
            # u_{i,r} (R x Nsp)
            u: List[List[float]] = [[0.0 for _ in range(Nsp)] for _ in range(R)]
            for r in range(R):
                for i in range(Nsp):
                    u[r][i] = params[offset]
                    offset += 1
            # v_{d,r} (R x Dp) with d index ordered by self.d_pair
            v: List[List[float]] = [[0.0 for _ in range(Dp)] for _ in range(R)]
            for r in range(R):
                for d_idx in range(Dp):
                    v[r][d_idx] = params[offset]
                    offset += 1
            # optional Fourier for xi
            a_xi = [0.0] * Dp
            b_xi = [0.0] * Dp
            if self.pair_fourier:
                for d_idx in range(Dp):
                    a_xi[d_idx] = params[offset]
                    offset += 1
                for d_idx in range(Dp):
                    b_xi[d_idx] = params[offset]
                    offset += 1
            # optional sparse per-orbital corrections
            delta_map: Dict[int, float] = {}
            for idx in range(M):
                orb = self.delta_xi_orbitals[idx]
                delta_map[orb] = params[offset]
                offset += 1

            # apply pair-hopping gates
            for d_idx, d in enumerate(self.d_pair):
                for i in range(max(0, Nsp - d)):
                    # xi_{i,d} = sum_r exp(log_alpha_r) * u_{i,r} * v_{d,r} + Fourier + delta_i
                    xi = 0.0
                    for r in range(R):
                        xi = xi + qml.numpy.exp(log_alpha[r]) * u[r][i] * v[r][d_idx]
                    if self.pair_fourier:
                        xi = (
                            xi
                            + a_xi[d_idx] * qnp.cos(two_pi_over_N * i)
                            + b_xi[d_idx] * qnp.sin(two_pi_over_N * i)
                        )
                    if i in delta_map:
                        xi = xi + delta_map[i]
                    self._apply_pair_hopping(i=i, j=i + d, xi=xi)

            # ----------------- optional exchange blocks -----------------
            if self.use_exchange:
                for (o, vpair) in self.exchange_pairs:
                    theta_ex = params[offset]
                    phi_ex = params[offset + 1]
                    offset += 2
                    oa, va = self._alpha_wire(o), self._alpha_wire(vpair)
                    ob, vb = self._beta_wire(o), self._beta_wire(vpair)
                    # phase-sandwiched SingleExcitation on both spin channels
                    qml.RZ(phi=phi_ex / 2.0, wires=oa)
                    qml.RZ(phi=-phi_ex / 2.0, wires=va)
                    qml.SingleExcitation(phi=theta_ex, wires=[oa, va])
                    qml.RZ(phi=phi_ex / 2.0, wires=ob)
                    qml.RZ(phi=-phi_ex / 2.0, wires=vb)
                    qml.SingleExcitation(phi=theta_ex, wires=[ob, vb])

