from typing import List, Tuple, Optional, Sequence, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np
import pennylane.numpy as pnp


class ABSFMPHAnsatz(BaseVQEAnsatz):
    """ABS-FM-PH: Asymmetric Backflow Sandwich with Compile‑Aware Paired‑Qubit Policy.

    This ansatz is hardware- and qubit-count agnostic. It prepares an HF reference
    and applies B blocks consisting of:
      - spin-preserving XY mixers with Fourier-modulated angles across distances D_mix
      - density-phase (Jastrow-like) ZZ exponentials across distances D_density
      - selected spatial-orbital pair XY couplings (P pairs)
      - K sets of occupied-virtual single-excitation layers (Givens-style)

    Policy: By default, a low-depth synchronized spin implementation is used.
    A light-weight pair-embedding compile/uncompile can be toggled when likely beneficial.

    Args:
        device (BaseDevice): execution device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        B (int, optional): number of backflow blocks. Defaults to 2.
        D_mix (Optional[Sequence[int]], optional): distances for XY mixers. If None, auto -> [1,2] (clipped by N_sp-1). Defaults to None.
        D_density (Optional[Sequence[int]], optional): distances for density phases. If None, auto -> [1]. Defaults to None.
        P_max (Optional[int], optional): max number of spatial pairs for pair-XY. If None, auto policy. Defaults to None.
        K (int, optional): number of occupied-virtual exchange sets per block. Defaults to 1.
        k_edge (Optional[int], optional): number of (o,v) edges per exchange set. If None, auto. Defaults to None.
        connectivity (str, optional): 'auto'|'all_to_all'|'linear'. Affects compile policy. Defaults to 'auto'.
        pair_mode (str, optional): 'auto'|'lowdepth'|'embed'. If 'auto', policy decides. Defaults to 'auto'.
        mapping (str, optional): spin-orbital wire layout: 'interleaved' ([a_i,b_i]) or 'block' ([a...][b...]). Defaults to 'interleaved'.
        asym_alpha_scale (float, optional): scale mixer angles on alpha channel. Defaults to 1.0.
        asym_beta_scale (float, optional): scale mixer angles on beta channel. Defaults to 1.0.
        seed_pairs (Optional[Sequence[Tuple[int,int]]], optional): fixed spatial pairs for pair-XY if provided. Defaults to None.
        seed_ex_edges (Optional[Sequence[Tuple[int,int]]], optional): fixed (o,v) edges for exchange if provided. Defaults to None.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        B: int = 2,
        D_mix: Optional[Sequence[int]] = None,
        D_density: Optional[Sequence[int]] = None,
        P_max: Optional[int] = None,
        K: int = 1,
        k_edge: Optional[int] = None,
        connectivity: str = "auto",
        pair_mode: str = "auto",
        mapping: str = "interleaved",
        asym_alpha_scale: float = 1.0,
        asym_beta_scale: float = 1.0,
        seed_pairs: Optional[Sequence[Tuple[int, int]]] = None,
        seed_ex_edges: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # System sizes (ensure we never address wires not present on the device, e.g., after tapering)
        spin_orb = int(self.hamiltonian.get_spin_orbitals())
        self.n_spin_orb: int = min(spin_orb, self.n_qubits)
        self.n_spatial: int = max(1, self.n_spin_orb // 2)
        self.n_elec: int = self.hamiltonian.get_electrons()

        # Hyperparameters
        self.B: int = max(1, int(B))
        self.mapping: str = mapping if mapping in ("interleaved", "block") else "interleaved"
        self.asym_alpha_scale: float = float(asym_alpha_scale)
        self.asym_beta_scale: float = float(asym_beta_scale)

        # Distances
        if D_mix is None:
            base = [1, 2]
            self.D_mix: List[int] = [d for d in base if d <= self.n_spatial - 1]
            if not self.D_mix:
                self.D_mix = [1] if self.n_spatial > 1 else []
        else:
            self.D_mix = [int(d) for d in D_mix if 1 <= int(d) <= max(1, self.n_spatial - 1)]
        if D_density is None:
            self.D_density: List[int] = [1] if self.n_spatial > 1 else []
        else:
            self.D_density = [int(d) for d in D_density if 1 <= int(d) <= max(1, self.n_spatial - 1)]

        # Pairs for pair-XY
        if P_max is None:
            # Policy: conservative defaults per idea
            if connectivity in ("all_to_all",) or self.n_spatial <= 6:
                p_cap = 3
            else:
                p_cap = 2
            self.P_max = min(p_cap, max(0, self.n_spatial - 1))
        else:
            self.P_max = max(0, int(P_max))

        # Exchange sets
        self.K: int = max(0, int(K))
        if k_edge is None:
            # Conservative default edges per set
            self.k_edge = min(6, max(1, self.n_spatial - 1))
        else:
            self.k_edge = max(0, int(k_edge))

        # Compile-aware pair policy
        if connectivity not in ("auto", "all_to_all", "linear"):
            connectivity = "auto"
        self.connectivity = connectivity
        if pair_mode not in ("auto", "lowdepth", "embed"):
            pair_mode = "auto"
        self.pair_mode_cfg = pair_mode

        # Build default structures
        self.pairs_P: List[Tuple[int, int]] = (
            list(seed_pairs) if seed_pairs is not None else self._default_pairs(self.P_max)
        )
        self.ex_edges: List[Tuple[int, int]] = (
            list(seed_ex_edges)
            if seed_ex_edges is not None
            else self._default_ex_edges(self.k_edge)
        )

        # Decide actual pair mode
        self.use_pair_embed: bool = self._decide_pair_mode()

        # Parameter count
        # Per block params:
        #  - Mixers: 3 params per distance d (theta_base, a_d, b_d)
        #  - Density: 3 params per distance d (gamma_base, c_d, d_d)
        #  - Pair XY angles: 1 per selected pair
        #  - Exchange sets: for K sets, each edge gets (theta, phi) = 2 params
        per_block = 3 * len(self.D_mix) + 3 * len(self.D_density) + len(self.pairs_P) + self.K * (
            2 * len(self.ex_edges)
        )
        self.n_params: int = self.B * per_block

    # -------------------------
    # Utility wiring and setup
    # -------------------------
    def _wire_alpha(self, i: int) -> int:
        if self.mapping == "interleaved":
            return 2 * i
        return i

    def _wire_beta(self, i: int) -> int:
        if self.mapping == "interleaved":
            return 2 * i + 1
        return i + self.n_spatial

    def _default_pairs(self, P: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_spatial <= 1 or P <= 0:
            return pairs
        # nearest-neighbor then next-neighbor until cap
        for d in range(1, self.n_spatial):
            for i in range(0, self.n_spatial - d):
                pairs.append((i, i + d))
                if len(pairs) >= P:
                    return pairs
        return pairs

    def _default_ex_edges(self, k: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        n_occ = max(0, min(self.n_spatial, self.n_elec // 2))
        n_virt_start = n_occ
        if n_occ == 0 or n_virt_start >= self.n_spatial or k <= 0:
            return edges
        for o in range(0, n_occ):
            for v in range(n_virt_start, self.n_spatial):
                edges.append((o, v))
                if len(edges) >= k:
                    return edges
        return edges

    def _decide_pair_mode(self) -> bool:
        # Deterministic conservative policy (no hardware introspection available):
        # allow embedding only for small N_sp and small number of pairs.
        if self.pair_mode_cfg == "embed":
            return True
        if self.pair_mode_cfg == "lowdepth":
            return False

        # auto policy
        small_problem = self.n_spatial <= 6
        few_pairs = len(self.pairs_P) <= 2
        if self.connectivity == "all_to_all" or self.connectivity == "auto":
            return bool(small_problem and few_pairs)
        # linear connectivity default to lowdepth
        return False

    def _prepare_hf(self) -> None:
        # Closed-shell HF occupation by default
        n_alpha = int(np.ceil(self.n_elec / 2))
        n_beta = int(np.floor(self.n_elec / 2))
        bits = np.zeros(self.n_qubits, dtype=int)
        for i in range(min(n_alpha, self.n_spatial)):
            bits[self._wire_alpha(i)] = 1
        for i in range(min(n_beta, self.n_spatial)):
            bits[self._wire_beta(i)] = 1
        qml.BasisState(state=bits, wires=range(self.n_qubits))

    # -------------------------
    # Gate primitives
    # -------------------------
    def _xy_same_spin(self, theta: float, i: int, j: int) -> None:
        # alpha
        ia = self._wire_alpha(i)
        ja = self._wire_alpha(j)
        ib = self._wire_beta(i)
        jb = self._wire_beta(j)
        if abs(self.asym_alpha_scale) > 0:
            t_a = self.asym_alpha_scale * theta
            qml.IsingXX(phi=t_a, wires=[ia, ja])
            qml.IsingYY(phi=t_a, wires=[ia, ja])
        if abs(self.asym_beta_scale) > 0:
            t_b = self.asym_beta_scale * theta
            qml.IsingXX(phi=t_b, wires=[ib, jb])
            qml.IsingYY(phi=t_b, wires=[ib, jb])

    def _density_phase_spatial(self, gamma: float, i: int, j: int) -> None:
        # implement e^{-i gamma n_i n_j} with spin-resolved decomposition
        ia = self._wire_alpha(i)
        ib = self._wire_beta(i)
        ja = self._wire_alpha(j)
        jb = self._wire_beta(j)
        for p in (ia, ib):
            for q in (ja, jb):
                # per pair: RZ on p and q, and ZZ between p,q
                qml.RZ(phi=-0.5 * gamma, wires=p)
                qml.RZ(phi=-0.5 * gamma, wires=q)
                qml.IsingZZ(phi=0.5 * gamma, wires=[p, q])

    def _pair_xy(self, angle: float, p: int, q: int) -> None:
        # optionally compile into a light-weight pair-encoding on each spatial orbital
        pa = self._wire_alpha(p)
        pb = self._wire_beta(p)
        qa = self._wire_alpha(q)
        qb = self._wire_beta(q)
        if self.use_pair_embed:
            # compile each spatial pair locally (simple CNOT-based parity encode)
            qml.CNOT(wires=[pb, pa])
            qml.CNOT(wires=[qb, qa])
            # operate only on the encoded alpha wires (holding pair info)
            qml.IsingXX(phi=angle, wires=[pa, qa])
            qml.IsingYY(phi=angle, wires=[pa, qa])
            # uncompile
            qml.CNOT(wires=[qb, qa])
            qml.CNOT(wires=[pb, pa])
        else:
            # synchronized spin-channel XY on (alpha, beta)
            qml.IsingXX(phi=angle, wires=[pa, qa])
            qml.IsingYY(phi=angle, wires=[pa, qa])
            qml.IsingXX(phi=angle, wires=[pb, qb])
            qml.IsingYY(phi=angle, wires=[pb, qb])

    def _single_excitation_pair(self, theta: float, phi: float, o: int, v: int) -> None:
        # phase-skewed Givens rotation on (o,v) for both spins
        oa = self._wire_alpha(o)
        va = self._wire_alpha(v)
        ob = self._wire_beta(o)
        vb = self._wire_beta(v)
        # alpha channel
        qml.RZ(phi=+phi, wires=oa)
        qml.RZ(phi=-phi, wires=va)
        qml.SingleExcitation(phi=theta, wires=[oa, va])
        # beta channel
        qml.RZ(phi=+phi, wires=ob)
        qml.RZ(phi=-phi, wires=vb)
        qml.SingleExcitation(phi=theta, wires=[ob, vb])

    # -------------------------
    # Circuit
    # -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ABS-FM-PH ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Do not reassign or modify 'params'. Access by indices.
        """
        # Prepare reference state (HF)
        self._prepare_hf()

        # Early exit if no variational layers
        if self.B == 0:
            return

        Nsp = self.n_spatial
        idx = 0
        two_pi_over_N = (2.0 * pnp.pi) / max(1, Nsp)

        for b in range(self.B):
            # 1) XY mixers with Fourier modulated angles per distance
            for d in self.D_mix:
                theta_base = params[idx]; idx += 1
                a_d = params[idx]; idx += 1
                b_d = params[idx]; idx += 1
                for i in range(0, max(0, Nsp - d)):
                    angle = theta_base + a_d * pnp.cos(two_pi_over_N * i) + b_d * pnp.sin(two_pi_over_N * i)
                    if d > 0:
                        self._xy_same_spin(theta=angle, i=i, j=i + d)

            # 2) Density phases (Jastrow-like) per distance
            for d in self.D_density:
                gamma_base = params[idx]; idx += 1
                c_d = params[idx]; idx += 1
                d_d = params[idx]; idx += 1
                for i in range(0, max(0, Nsp - d)):
                    gamma = gamma_base + c_d * pnp.cos(two_pi_over_N * i) + d_d * pnp.sin(two_pi_over_N * i)
                    if d > 0:
                        self._density_phase_spatial(gamma=gamma, i=i, j=i + d)

            # 3) Selected pair XY couplings
            for (p, q) in self.pairs_P:
                ang = params[idx]; idx += 1
                self._pair_xy(angle=ang, p=p, q=q)

            # 4) K sets of occupied-virtual single-excitation layers
            for _m in range(self.K):
                for (o, v) in self.ex_edges:
                    th = params[idx]; ph = params[idx + 1]; idx += 2
                    self._single_excitation_pair(theta=th, phi=ph, o=o, v=v)

        # No measurements here (as required).
