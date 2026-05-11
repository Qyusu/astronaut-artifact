from typing import cast, List, Tuple, Optional

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ESHVASWAP(BaseVQEAnsatz):
    """Electronic HVA with All-to-All SWAP Network and σ/π Sectoring (ES-HVA-SWAP).

    This ansatz implements grouped Hamiltonian-inspired layers with an all-to-all
    fermionic SWAP network for linear-depth reach. Per layer, exchange (XX+YY), ZZ,
    and on-site Z-phase terms are applied with shared angles scaled by normalized weights.

    The circuit automatically prepares a closed-shell HF reference and adapts to any
    number of qubits. Sectoring (σ/π) is optionally enabled via a simple spatial-parity
    heuristic and can be disabled.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        layers (int, optional): number of HVA layers. Defaults to 3.
        enable_sectoring (bool, optional): enable σ/π sectoring. Defaults to True.
        alternate_order (bool, optional): alternate the order of (XY then ZZ) vs (ZZ then XY)
            across layers to increase non-commutativity. Defaults to True.
        exchange_same_spin_only (bool, optional): restrict XY exchange to same-spin pairs
            to preserve Sz symmetry. Defaults to True.
        swap_angle (float, optional): fermionic SWAP angle in radians. Defaults to math.pi (full swap).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        enable_sectoring: bool = True,
        alternate_order: bool = True,
        exchange_same_spin_only: bool = True,
        swap_angle: float = math.pi,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (use active counts when available)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_so_active = self.hamiltonian.get_active_spin_orbitals()
        if n_so_active and n_so_active > 0:
            n_spin_orbitals = n_so_active
        else:
            n_spin_orbitals = self.hamiltonian.get_spin_orbitals()
            if not n_spin_orbitals or n_spin_orbitals <= 0:
                n_spin_orbitals = self.n_qubits
        n_spatial = max(1, n_spin_orbitals // 2)

        n_elec_active = self.hamiltonian.get_active_electrons()
        if n_elec_active and n_elec_active > 0:
            n_elec = int(n_elec_active)
        else:
            n_elec = int(self.hamiltonian.get_electrons())
        n_elec = max(0, n_elec)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.enable_sectoring: bool = bool(enable_sectoring)
        self.alternate_order: bool = bool(alternate_order)
        self.exchange_same_spin_only: bool = bool(exchange_same_spin_only)
        self.swap_angle: float = float(swap_angle)

        # HF reference (closed-shell greedy)
        self.hf_state: np.ndarray = np.zeros(self.n_qubits, dtype=int)
        remaining = n_elec
        for s in range(n_spatial):
            if remaining >= 2:
                up, dn = 2 * s, 2 * s + 1
                if up < self.n_qubits:
                    self.hf_state[up] = 1
                if dn < self.n_qubits:
                    self.hf_state[dn] = 1
                remaining -= 2
            elif remaining == 1:
                up = 2 * s
                if up < self.n_qubits:
                    self.hf_state[up] = 1
                remaining -= 1
            if remaining <= 0:
                break

        # Heuristic weights for exchange, ZZ, and on-site terms
        def spatial_of(w: int) -> int:
            return w // 2

        # Exchange weights: favor near-spatial pairs; normalized to [0, 1]
        ex_w = np.zeros((self.n_qubits, self.n_qubits), dtype=float)
        for p in range(self.n_qubits):
            for q in range(p + 1, self.n_qubits):
                sp, sq = spatial_of(p), spatial_of(q)
                base = 1.0 / (1.0 + abs(sp - sq))
                ex_w[p, q] = base
                ex_w[q, p] = base
        ex_max = float(np.max(ex_w)) if self.n_qubits > 1 else 1.0
        if ex_max <= 0.0:
            ex_max = 1.0
        self.ex_w = ex_w / ex_max

        # ZZ weights: include strong on-site opposite-spin interaction
        zz_w = np.zeros((self.n_qubits, self.n_qubits), dtype=float)
        for p in range(self.n_qubits):
            for q in range(p + 1, self.n_qubits):
                sp, sq = spatial_of(p), spatial_of(q)
                if sp == sq and (p % 2) != (q % 2):
                    base = 1.0
                else:
                    base = 1.0 / (1.0 + abs(sp - sq))
                zz_w[p, q] = base
                zz_w[q, p] = base
        zz_max = float(np.max(zz_w)) if self.n_qubits > 1 else 1.0
        if zz_max <= 0.0:
            zz_max = 1.0
        self.zz_w = zz_w / zz_max

        # On-site Z weights: emphasize near the Fermi boundary
        n_occ_spatial = (int(self.hamiltonian.get_active_electrons()) if (self.hamiltonian.get_active_electrons() and self.hamiltonian.get_active_electrons() > 0) else int(self.hamiltonian.get_electrons())) // 2
        u_w = np.zeros(self.n_qubits, dtype=float)
        for p in range(self.n_qubits):
            sp = spatial_of(p)
            base = 1.0 / (1.0 + abs(sp - n_occ_spatial))
            u_w[p] = base
        umax = float(np.max(u_w)) if self.n_qubits > 0 else 1.0
        if umax <= 0.0:
            umax = 1.0
        self.u_w = u_w / umax

        # Sectoring heuristic: σ if spatial index even, π if odd; pair sector by parity agreement
        # Auto-disable if too few spatial orbitals
        if n_spatial < 4:
            self.enable_sectoring = False

        # Parameter count: per layer 5 with sectoring, else 3
        per_layer_params = 5 if self.enable_sectoring else 3
        self.n_params = self.layers * per_layer_params
        if self.n_params == 0:
            self.n_params = 1

    def _pair_sector(self, token_p: int, token_q: int) -> int:
        sp_p = token_p // 2
        sp_q = token_q // 2
        grp_p = sp_p % 2  # 0 -> σ-like, 1 -> π-like (heuristic)
        grp_q = sp_q % 2
        return 0 if grp_p == grp_q else 1  # 0: sigma, 1: pi

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the ES-HVA-SWAP ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector with shape (n_params,).
        """
        # Prepare HF reference
        qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        # Token labeling tracks logical orbitals as they move through SWAPs
        tokens: List[int] = list(range(self.n_qubits))

        offset = 0
        for layer in range(self.layers):
            if self.enable_sectoring:
                # alpha/beta for sigma and pi; gamma shared
                alpha_sigma = params[offset]
                alpha_pi = params[offset + 1]
                beta_sigma = params[offset + 2]
                beta_pi = params[offset + 3]
                gamma = params[offset + 4]
                offset += 5
            else:
                alpha = params[offset]
                beta = params[offset + 1]
                gamma = params[offset + 2]
                offset += 3

            # Determine order for this layer
            xy_first = True
            if self.alternate_order and (layer % 2 == 1):
                xy_first = False

            # Swap network: N-1 timesteps with odd-even pairing pattern
            T = max(0, self.n_qubits - 1)
            for t in range(T):
                start = 0 if (t % 2 == 0) else 1
                # Build disjoint adjacent pairs at this timestep
                pairs: List[Tuple[int, int]] = []
                i = start
                while i + 1 < self.n_qubits:
                    pairs.append((i, i + 1))
                    i += 2

                # Apply grouped gates on each encountered pair (based on current tokens)
                for (i, j) in pairs:
                    tok_i, tok_j = tokens[i], tokens[j]
                    # sector and weights from logical orbitals (tokens)
                    if self.enable_sectoring:
                        sector = self._pair_sector(tok_i, tok_j)
                        alpha_ij = alpha_sigma if sector == 0 else alpha_pi
                        beta_ij = beta_sigma if sector == 0 else beta_pi
                    else:
                        alpha_ij = alpha
                        beta_ij = beta
                    ex_scale = float(self.ex_w[tok_i, tok_j])
                    zz_scale = float(self.zz_w[tok_i, tok_j])

                    # Non-commuting order control
                    if xy_first:
                        # Exchange (XX+YY), optionally only same-spin pairs
                        if (not self.exchange_same_spin_only) or ((tok_i % 2) == (tok_j % 2)):
                            qml.IsingXY(phi=-2.0 * (alpha_ij * ex_scale), wires=(i, j))
                        # ZZ density-density
                        qml.IsingZZ(phi=(beta_ij * zz_scale), wires=(i, j))
                    else:
                        qml.IsingZZ(phi=(beta_ij * zz_scale), wires=(i, j))
                        if (not self.exchange_same_spin_only) or ((tok_i % 2) == (tok_j % 2)):
                            qml.IsingXY(phi=-2.0 * (alpha_ij * ex_scale), wires=(i, j))

                # Perform fermionic SWAPs to move tokens and expose new neighbors
                for (i, j) in pairs:
                    qml.FermionicSWAP(phi=self.swap_angle, wires=(i, j))
                # Update token mapping classically to mirror SWAP action
                for (i, j) in pairs:
                    tokens[i], tokens[j] = tokens[j], tokens[i]

            # On-site Z phases with weighted coefficients applied to current tokens
            for w in range(self.n_qubits):
                tok = tokens[w]
                qml.RZ(phi=(gamma * float(self.u_w[tok])), wires=w)
