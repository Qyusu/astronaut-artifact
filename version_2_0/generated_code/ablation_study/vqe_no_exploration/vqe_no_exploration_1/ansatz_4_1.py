from typing import cast, Dict, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class NPGATE_FF_SAJ_CE_V12(BaseVQEAnsatz):
    """NPGATE-FF-SAJ-CE v1.2 ansatz: Spin-Aware Channel-Echoed EXJX with Fourier frames, FLR2, geminals, and local pairs.

    This design adapts to any number of qubits provided by the MolecularHamiltonian and
    offers an SU(2)-aware mode via Heisenberg couplings. Parameter count is computed from
    topology choices and layer counts.

    Args:
        device (BaseDevice): backend device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        su2_mode (bool, optional): enable SU(2)-preserving Heisenberg Jastrow replacements. Defaults to False.
        fourier_layers (int, optional): number of brickwork SingleExcitation layers per spin partition for the input Fourier frame. Defaults to 2.
        share_fourier (bool, optional): share input/output Fourier frame parameters (out is adjoint of in). Defaults to True.
        echo_layers (int, optional): number of EXJX echo layers before the output Fourier frame. Defaults to 2.
        post_echo_layers (int, optional): number of EXJX echo layers after the output Fourier frame (U_XJX). Defaults to 1.
        flr2_rank (int | None, optional): rank for SA-FLR2 double-excitation links. If None, set adaptively to min(2, m_alpha-1). Defaults to None.
        pair_topology (str, optional): 'linear' or 'ring' for inter-spin pairing topology. Defaults to 'linear'.
        spin_map (str, optional): 'interleaved' or 'block' partitioning assumption for spins. Defaults to 'interleaved'.
        init_hf (bool, optional): prepare Hartree-Fock occupation on the first N_active_electrons spin-orbitals. Defaults to True.

    Example:
        Ansatz is independent of number of qubits and builds all layers from topology.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        su2_mode: bool = False,
        fourier_layers: int = 2,
        share_fourier: bool = True,
        echo_layers: int = 2,
        post_echo_layers: int = 1,
        flr2_rank: int | None = None,
        pair_topology: str = "linear",
        spin_map: str = "interleaved",
        init_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.su2_mode = bool(su2_mode)
        self.fourier_layers = int(max(0, fourier_layers))
        self.share_fourier = bool(share_fourier)
        self.echo_layers = int(max(0, echo_layers))
        self.post_echo_layers = int(max(0, post_echo_layers))
        self.pair_topology = pair_topology if pair_topology in {"linear", "ring"} else "linear"
        self.spin_map = spin_map if spin_map in {"interleaved", "block"} else "interleaved"
        self.init_hf = bool(init_hf)

        # Spin partitioning (heuristic without direct spin labels):
        self.alpha_indices, self.beta_indices = self._build_spin_partitions(self.n_qubits, self.spin_map)
        self.m_alpha = len(self.alpha_indices)
        self.m_beta = len(self.beta_indices)
        self.m = min(self.m_alpha, self.m_beta)  # number of paired spatial orbitals we can form

        # Adaptive FLR2 rank default
        if flr2_rank is None:
            self.flr2_rank = max(0, min(2, self.m - 1))
        else:
            self.flr2_rank = max(0, min(int(flr2_rank), max(0, self.m - 1)))

        # Precompute parameter layout (slices) for deterministic indexing
        self.param_slices: Dict[str, slice] = {}
        offset = 0

        # U_orb(Φ): per qubit two angles (RY, RZ)
        orb_params = 2 * self.n_qubits
        self.param_slices["orbital"] = slice(offset, offset + orb_params)
        offset += orb_params

        # U_F,in(Θ_F,in): brickwork SingleExcitation within spin partitions
        fin_params = self._count_fourier_params()
        self.param_slices["fourier_in"] = slice(offset, offset + fin_params)
        offset += fin_params

        # U_SA-FLR2(ϑ): rank-limited inter-pair DoubleExcitation
        flr2_params = self.flr2_rank
        self.param_slices["flr2"] = slice(offset, offset + flr2_params)
        offset += flr2_params

        # U_EXJX^{echo}(θ, γ): per inter-spin pair per echo layer: 2 params
        exjx_params = 2 * self.m * self.echo_layers
        self.param_slices["exjx_echo"] = slice(offset, offset + exjx_params)
        offset += exjx_params

        # U_F,out^†(Θ_F,out): if not shared, allocate same as in
        if self.share_fourier:
            fout_params = 0
            self.param_slices["fourier_out"] = slice(offset, offset)
        else:
            fout_params = fin_params
            self.param_slices["fourier_out"] = slice(offset, offset + fout_params)
            offset += fout_params

        # U_pair_loc(Θ_loc): local ZZ on inter-spin pairs
        pair_loc_params = self.m
        self.param_slices["pair_loc"] = slice(offset, offset + pair_loc_params)
        offset += pair_loc_params

        # U_gem(Ξ): neighbor geminals across spatial neighbor pairs
        gem_params = max(0, self.m - 1)
        self.param_slices["geminal"] = slice(offset, offset + gem_params)
        offset += gem_params

        # U_CS(η): single global phase-like scaling applied as local RZs
        cs_params = 1
        self.param_slices["cs"] = slice(offset, offset + cs_params)
        offset += cs_params

        # U_XJX (post echo): 2 params per inter-spin pair per layer
        post_exjx_params = 2 * self.m * self.post_echo_layers
        self.param_slices["exjx_post"] = slice(offset, offset + post_exjx_params)
        offset += post_exjx_params

        self.n_params = offset  # total number of trainable parameters

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the NPGATE-FF-SAJ-CE v1.2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
                Note: Do not reassign or modify params.
        """
        n = self.n_qubits
        if n == 0:
            return

        # Optional HF reference state preparation
        if self.init_hf:
            n_e = self._safe_active_electrons()
            n_e = max(0, min(n_e, n))
            # Occupy the first n_e spin orbitals
            occ = qml.numpy.array([1] * n_e + [0] * (n - n_e), dtype=int)
            qml.BasisState(state=occ, wires=range(n))

        # Unpack parameter slices
        s = self.param_slices

        # U_orb(Φ): local single-qubit Euler-like rotations (RY, RZ)
        phi = params[s["orbital"]]
        for w in range(n):
            qml.RY(phi[2 * w + 0], wires=w)
            qml.RZ(phi[2 * w + 1], wires=w)

        # U_F,in(Θ_F,in): brickwork fermionic-like mixing within spin partitions
        if self.fourier_layers > 0:
            th_in = params[s["fourier_in"]]
            self._apply_fourier(th_in, adjoint=False)

        # U_SA-FLR2(ϑ): rank-limited double excitations across spatial neighbor pairs
        if self.flr2_rank > 0 and self.m >= 2:
            theta_flr2 = params[s["flr2"]]
            self._apply_flr2(theta_flr2)

        # U_EXJX^{echo}(θ, γ): echo exchange-jastrow blocks on inter-spin pairs
        if self.echo_layers > 0 and self.m > 0:
            th_exjx = params[s["exjx_echo"]]
            self._apply_exjx_echo(th_exjx, layers=self.echo_layers)

        # U_F,out^†(Θ_F,out): either adjoint of in or independent params
        if self.fourier_layers > 0:
            if self.share_fourier:
                th_in = params[s["fourier_in"]]
                self._apply_fourier(th_in, adjoint=True)
            else:
                th_out = params[s["fourier_out"]]
                self._apply_fourier(th_out, adjoint=True)

        # U_pair_loc(Θ_loc): local ZZ on inter-spin pairs (one per spatial orbital)
        if self.m > 0:
            th_pair = params[s["pair_loc"]]
            self._apply_pair_loc(th_pair)

        # U_gem(Ξ): neighbor geminal double excitations across spatial neighbors
        if self.m >= 2:
            xi = params[s["geminal"]]
            self._apply_geminal(xi)

        # U_CS(η): global charge-like scaling via identical RZ on all wires
        eta = params[s["cs"]][0]
        for w in range(n):
            qml.RZ(2.0 * eta, wires=w)

        # U_XJX (post): additional echo layers to refine correlations
        if self.post_echo_layers > 0 and self.m > 0:
            th_post = params[s["exjx_post"]]
            self._apply_exjx_echo(th_post, layers=self.post_echo_layers)

    # -------------------- Helper builders --------------------

    def _safe_active_electrons(self) -> int:
        """Prefer active electrons if available, else total electrons, clamped to [0, n_qubits]."""
        try:
            ne = int(self.hamiltonian.get_active_electrons())
        except Exception:
            ne = int(self.hamiltonian.get_electrons())
        return max(0, min(ne, self.n_qubits))

    @staticmethod
    def _build_spin_partitions(n_qubits: int, spin_map: str) -> Tuple[List[int], List[int]]:
        if n_qubits <= 1:
            return list(range(n_qubits)), []
        if spin_map == "block":
            m_alpha = n_qubits // 2
            alpha = list(range(0, m_alpha))
            beta = list(range(m_alpha, n_qubits))
            return alpha, beta
        # default: interleaved mapping
        alpha = list(range(0, n_qubits, 2))
        beta = list(range(1, n_qubits, 2))
        return alpha, beta

    def _brick_pairs(self, L: int, layer: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        start = layer % 2
        i = start
        while i + 1 < L:
            pairs.append((i, i + 1))
            i += 2
        return pairs

    def _count_fourier_params(self) -> int:
        cnt = 0
        for L in (self.m_alpha, self.m_beta):
            for l in range(self.fourier_layers):
                cnt += len(self._brick_pairs(L, l))
        return cnt

    def _apply_fourier(self, theta: qml.numpy.ndarray, adjoint: bool) -> None:
        # Apply within each spin partition using brickwork of SingleExcitation
        # If adjoint: apply inverse (negative angles) in reverse order
        idx = 0
        # Prepare layer schedule and lengths per partition
        partitions = [self.alpha_indices, self.beta_indices]
        lengths = [self.m_alpha, self.m_beta]
        # order of layers
        layer_range = range(self.fourier_layers - 1, -1, -1) if adjoint else range(self.fourier_layers)
        # iterate partitions separately but consistent indexing across params
        for part, L in zip(partitions, lengths):
            # collect per-layer pairs for this partition
            layer_pairs: List[List[Tuple[int, int]]] = [self._brick_pairs(L, l) for l in range(self.fourier_layers)]
            for l in layer_range:
                pairs = layer_pairs[l]
                if adjoint:
                    pairs = list(reversed(pairs))
                for (i_local, j_local) in pairs:
                    w0 = part[i_local]
                    w1 = part[j_local]
                    angle = -theta[idx] if adjoint else theta[idx]
                    qml.SingleExcitation(phi=angle, wires=[w0, w1])
                    idx += 1

    def _apply_flr2(self, theta: qml.numpy.ndarray) -> None:
        # Choose evenly spaced neighbor links i -> i+1 over spatial orbitals, count = flr2_rank
        if self.flr2_rank <= 0 or self.m < 2:
            return
        # indices from 0..m-2, evenly spaced
        import math

        if self.flr2_rank == 1:
            idxs = [0]
        else:
            # linspace over [0, m-2]
            step = (self.m - 2) / float(self.flr2_rank - 1) if self.flr2_rank > 1 else 0.0
            idxs = [int(math.floor(k * step + 1e-9)) for k in range(self.flr2_rank)]
            # clamp
            idxs = [max(0, min(self.m - 2, x)) for x in idxs]
        # apply DoubleExcitation over (alpha[i], beta[i]) <-> (alpha[i+1], beta[i+1])
        for k, i in enumerate(idxs):
            a0, b0 = self.alpha_indices[i], self.beta_indices[i] if i < len(self.beta_indices) else None
            a1, b1 = self.alpha_indices[i + 1], self.beta_indices[i + 1] if (i + 1) < len(self.beta_indices) else None
            if b0 is None or b1 is None:
                continue
            qml.DoubleExcitation(phi=theta[k], wires=[a0, b0, a1, b1])

    def _interspin_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        m = self.m
        for i in range(m):
            pairs.append((self.alpha_indices[i], self.beta_indices[i]))
        # topology could be used for cross-coupling but we keep 1:1 spatial pairs here
        return pairs

    def _heisenberg_or_zz(self, gamma: float, wires: Tuple[int, int]) -> None:
        p, q = wires
        if self.su2_mode:
            # exp(-i gamma (XX+YY+ZZ)) using Ising gates where IsingXX(phi)=exp(-i phi/2 XX)
            qml.IsingXX(phi=2.0 * gamma, wires=[p, q])
            qml.IsingYY(phi=2.0 * gamma, wires=[p, q])
            qml.IsingZZ(phi=2.0 * gamma, wires=[p, q])
        else:
            qml.IsingZZ(phi=2.0 * gamma, wires=[p, q])

    def _apply_exjx_echo(self, theta_gamma: qml.numpy.ndarray, layers: int) -> None:
        # theta_gamma is flat: for each layer, for each pair: [theta, gamma]
        pairs = self._interspin_pairs()
        idx = 0
        for _ in range(layers):
            for (p, q) in pairs:
                theta = theta_gamma[idx]
                gamma = theta_gamma[idx + 1]
                # echo: Exchange(theta) -> J(gamma) -> Exchange(-theta)
                qml.SingleExcitation(phi=theta, wires=[p, q])
                self._heisenberg_or_zz(gamma, (p, q))
                qml.SingleExcitation(phi=-theta, wires=[p, q])
                idx += 2

    def _apply_pair_loc(self, theta: qml.numpy.ndarray) -> None:
        # local ZZ per spatial pair
        for i in range(self.m):
            p = self.alpha_indices[i]
            q = self.beta_indices[i]
            qml.IsingZZ(phi=2.0 * theta[i], wires=[p, q])

    def _apply_geminal(self, xi: qml.numpy.ndarray) -> None:
        # neighbor geminals across spatial neighbors
        for i in range(self.m - 1):
            a0, b0 = self.alpha_indices[i], self.beta_indices[i]
            a1, b1 = self.alpha_indices[i + 1], self.beta_indices[i + 1]
            qml.DoubleExcitation(phi=xi[i], wires=[a0, b0, a1, b1])
