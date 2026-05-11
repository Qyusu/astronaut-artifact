from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math
from typing import List, Tuple, Optional


class DS_ABS_G4_FM(BaseVQEAnsatz):
    """DS-ABS-G4-FM (Distance-Sliced Asymmetric Backflow with Sliding Geminal Kernel and Fourier-Modulated Jastrow). 

    A compact, number-preserving, spin-adapted ansatz block that applies, per block:
      - XY exchange sandwiches per distance slice d in D: pre-XY(θ_{i,d}) • Jastrow_ZZ(γ_{i,d}) • post-XY(\tilde{θ}_{i,d})
      - Sliding geminal (pair hopping) between adjacent spatial orbitals
      - Occupied-virtual (OV) exchange across a sparsified set of edges grouped into matchings
    with soft-gated local residuals θ_{i,d} = θ_d + s_i * Δθ_{i,d} and \tilde{θ}_{i,d} similarly.

    Defaults target high accuracy while remaining hardware-conscious:
      - Blocks B=2, distance slices D={1,2,4}, Fourier modes F=3, OV sparsification k_edge=3, span cap S_max=ceil(0.15*N_sp)
      - Initial state: Hartree-Fock in spin-block ordering (all α first, then β)

    Args:
        device: Quantum device wrapper
        hamiltonian: MolecularHamiltonian instance (only get_* methods are used)
        n_blocks (int, optional): Number of repeating U-blocks B. Default: 2
        distances (Optional[List[int]], optional): Distance slices D in spatial-orbital index. Default: [1, 2, 4]
        fourier_modes (int, optional): Number of Fourier modes F for Jastrow coefficient field per distance (cos/sin up to F-1 plus DC). Default: 3
        k_edge (int, optional): Number of OV edges to keep per occupied spatial orbital. Default: 3
        span_cap_factor (float, optional): OV span cap as fraction of N_sp. Effective S_max = max(1, ceil(span_cap_factor*N_sp)). Default: 0.15
        learnable_gates (bool, optional): If True, include gating scalars s_i in the trainable params (squashed to [0,1]). Default: False
        gating_init (Optional[List[float]], optional): Initial gating scalars s_i in [0,1] (length N_sp). If None, all zeros. Ignored if learnable_gates=True. Default: None

    Notes:
        - Trainable parameters are provided via the `params` argument to circuit(). Do not modify params inside.
        - This class performs no measurements in the circuit.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_blocks: int = 2,
        distances: Optional[List[int]] = None,
        fourier_modes: int = 3,
        k_edge: int = 3,
        span_cap_factor: float = 0.15,
        learnable_gates: bool = False,
        gating_init: Optional[List[float]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic system sizes via allowed accessors only
        n_qubits = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        if n_spin_orb is None or n_spin_orb == 0:
            n_spin_orb = n_qubits
        # Ensure consistency with the device qubit count to avoid BasisState length mismatches
        if n_spin_orb != n_qubits:
            n_spin_orb = n_qubits
        self.n_qubits = n_qubits
        self.n_sp = max(1, n_spin_orb // 2)  # number of spatial orbitals

        # Distances and modes
        if distances is None:
            distances = [1, 2, 4]
        # keep only valid distances (< N_sp)
        self.distances: List[int] = [d for d in distances if d > 0 and d < self.n_sp]
        if len(self.distances) == 0 and self.n_sp > 1:
            self.distances = [1]
        self.n_blocks = max(1, int(n_blocks))
        self.fourier_modes = max(1, int(fourier_modes))

        # OV sparsification parameters
        self.k_edge = max(0, int(k_edge))
        self.S_max = max(1, int(math.ceil(span_cap_factor * self.n_sp)))

        # Gating configuration
        self.learnable_gates = bool(learnable_gates)
        if gating_init is None:
            self.s_vector = qml.numpy.zeros((self.n_sp,), dtype=float)
        else:
            gi = qml.numpy.array(gating_init, dtype=float)
            if gi.shape[0] != self.n_sp:
                # pad or trim to N_sp without using numpy.pad to avoid deprecation warnings
                if gi.shape[0] > self.n_sp:
                    gi = gi[: self.n_sp]
                else:
                    pad_len = self.n_sp - gi.shape[0]
                    gi = qml.numpy.concatenate(
                        [gi, qml.numpy.zeros((pad_len,), dtype=float)], axis=0
                    )
            # clip to [0,1]
            self.s_vector = qml.numpy.clip(gi, 0.0, 1.0)

        # Prepare HF reference occupation in spin-block ordering [α...α, β...β]
        ne_act = self.hamiltonian.get_active_electrons()
        if ne_act is None or ne_act == 0:
            ne_act = self.hamiltonian.get_electrons()
        ne = int(ne_act)
        self.n_alpha = max(0, min(self.n_sp, ne // 2))
        self.n_beta = max(0, min(self.n_sp, ne - self.n_alpha))
        self.hf_bits = self._build_hf_bitstring(self.n_sp, self.n_alpha, self.n_beta)
        # Final guard to ensure HF bitstring length matches device wires
        if self.hf_bits.shape[0] != self.n_qubits:
            if self.hf_bits.shape[0] > self.n_qubits:
                self.hf_bits = self.hf_bits[: self.n_qubits]
            else:
                pad_len = self.n_qubits - self.hf_bits.shape[0]
                self.hf_bits = qml.numpy.concatenate(
                    [self.hf_bits, qml.numpy.zeros((pad_len,), dtype=int)], axis=0
                )

        # Precompute OV edges and matchings based on simple locality heuristic
        self.ov_edges: List[Tuple[int, int]] = self._build_ov_edges(
            n_sp=self.n_sp, n_occ=self.n_alpha, k_edge=self.k_edge, S_max=self.S_max
        )
        self.ov_matchings: List[List[Tuple[int, int]]]= self._build_matchings(self.ov_edges)

        # Parameter counting (sequential allocation order)
        nd = len(self.distances)
        sum_pairs = sum(self.n_sp - d for d in self.distances)
        n_edges = len(self.ov_edges)
        per_block = (
            nd  # XY-pre globals
            + sum_pairs  # XY-pre locals Δθ
            + nd * (2 * self.fourier_modes - 1)  # Jastrow Fourier coeffs per distance
            + nd  # XY-post globals
            + sum_pairs  # XY-post locals Δ\tilde{θ}
            + 1  # geminal global α0
            + max(0, self.n_sp - 1)  # geminal local residuals Δα_i
            + 2 * n_edges  # OV exchange (θ_ov, φ_ov)
        )
        self.n_params = self.n_blocks * per_block + (self.n_sp if self.learnable_gates else 0)
        if self.n_params == 0:
            # keep a dummy parameter slot for compatibility with some optimizers
            self.n_params = 1

        # Provide conservative compiled resource estimates (amortized per block and full)
        self.compiled_resources = self._compiled_resource_estimates()

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the DS-ABS-G4-FM ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,)
                Ordering:
                  - If learnable_gates=True: first N_sp entries are raw gating scalars (squashed to [0,1])
                  - For each block b in [0..B-1]:
                      [ XY-pre globals (nd), XY-pre locals (sum_pairs), Jastrow coeffs per d (nd*(2F-1)),
                        XY-post globals (nd), XY-post locals (sum_pairs), geminal global (1),
                        geminal locals (N_sp-1), OV exchanges (2*n_edges) ]
        """
        n_sp = self.n_sp
        if n_sp == 1:
            # Prepare HF only
            qml.BasisState(state=self.hf_bits, wires=range(self.n_qubits))
            return

        nd = len(self.distances)
        sum_pairs = sum(n_sp - d for d in self.distances)
        n_edges = len(self.ov_edges)

        # Initial HF state
        qml.BasisState(state=self.hf_bits, wires=range(self.n_qubits))

        # Resolve gating vector (either learned or fixed)
        idx = 0
        if self.learnable_gates:
            raw_s = params[idx : idx + n_sp]
            idx += n_sp
            s_vec = 0.5 * (qml.numpy.tanh(raw_s / 2.0) + 1.0)  # smooth squash to [0,1]
        else:
            s_vec = self.s_vector

        # Helper to get ZZ Jastrow coefficient field for distance d
        def jastrow_gamma_for_i(coeffs, i):
            # coeffs layout per distance: [c0, c1..c_{F-1}, s1..s_{F-1}]
            F = self.fourier_modes
            c0 = coeffs[0]
            total = c0
            if F > 1:
                for k in range(1, F):
                    angle = 2.0 * qml.numpy.pi * k * (i / n_sp)
                    total = total + coeffs[k] * qml.numpy.cos(angle) + coeffs[F - 1 + k] * qml.numpy.sin(angle)
            return total

        # Wire helpers (spin-block ordering)
        def w_alpha(i):
            return i
        def w_beta(i):
            return i + n_sp

        # Iterate over blocks
        for _b in range(self.n_blocks):
            # --- XY-pre globals per distance ---
            xy_pre_globals = params[idx : idx + nd]
            idx += nd
            # --- XY-pre locals Δθ per (d,i) --- (order distances outer, i ascending)
            xy_pre_locals = params[idx : idx + sum_pairs]
            idx += sum_pairs
            # --- Jastrow Fourier coeffs per d ---
            n_j_coeffs_per_d = (2 * self.fourier_modes - 1)
            j_coeffs = params[idx : idx + nd * n_j_coeffs_per_d]
            idx += nd * n_j_coeffs_per_d
            # --- XY-post globals per distance ---
            xy_post_globals = params[idx : idx + nd]
            idx += nd
            # --- XY-post locals Δ\tilde{θ} per (d,i) ---
            xy_post_locals = params[idx : idx + sum_pairs]
            idx += sum_pairs
            # --- Geminal global α0 ---
            gem_alpha0 = params[idx]
            idx += 1
            # --- Geminal local residuals Δα_i for i=0..N_sp-2 ---
            gem_locals = params[idx : idx + (n_sp - 1)] if n_sp > 1 else qml.numpy.array([])
            idx += max(0, n_sp - 1)
            # --- OV exchanges (θ_ov, φ_ov) per edge ---
            ov_thetas = params[idx : idx + n_edges]
            idx += n_edges
            ov_phis = params[idx : idx + n_edges]
            idx += n_edges

            # Apply per-distance sandwiches
            pre_local_ptr = 0
            post_local_ptr = 0
            j_ptr = 0
            for d_idx, d in enumerate(self.distances):
                theta_global = xy_pre_globals[d_idx]
                tilde_global = xy_post_globals[d_idx]
                coeffs_d = j_coeffs[j_ptr : j_ptr + n_j_coeffs_per_d]
                j_ptr += n_j_coeffs_per_d

                for i in range(0, n_sp - d):
                    j = i + d
                    theta_local = theta_global + s_vec[i] * xy_pre_locals[pre_local_ptr]
                    pre_local_ptr += 1

                    # Pre XY exchange on same-spin pairs
                    qml.IsingXX(phi=theta_local, wires=[w_alpha(i), w_alpha(j)])
                    qml.IsingYY(phi=theta_local, wires=[w_alpha(i), w_alpha(j)])
                    qml.IsingXX(phi=theta_local, wires=[w_beta(i), w_beta(j)])
                    qml.IsingYY(phi=theta_local, wires=[w_beta(i), w_beta(j)])

                    # Jastrow ZZ with Fourier-modulated coefficient γ_{i,d}
                    gamma_id = jastrow_gamma_for_i(coeffs_d, i)
                    qml.IsingZZ(phi=gamma_id, wires=[w_alpha(i), w_alpha(j)])
                    qml.IsingZZ(phi=gamma_id, wires=[w_beta(i), w_beta(j)])

                    # Post XY exchange with asymmetric parameter \tilde{θ}
                    tilde_local = tilde_global + s_vec[i] * xy_post_locals[post_local_ptr]
                    post_local_ptr += 1
                    qml.IsingXX(phi=tilde_local, wires=[w_alpha(i), w_alpha(j)])
                    qml.IsingYY(phi=tilde_local, wires=[w_alpha(i), w_alpha(j)])
                    qml.IsingXX(phi=tilde_local, wires=[w_beta(i), w_beta(j)])
                    qml.IsingYY(phi=tilde_local, wires=[w_beta(i), w_beta(j)])

            # Sliding geminal kernel between adjacent spatial orbitals
            for i in range(0, n_sp - 1):
                # Soft-gated local residuals: α_i = α0 + 0.5*(s_i + s_{i+1})*Δα_i
                alpha_i = gem_alpha0 + 0.5 * (s_vec[i] + s_vec[i + 1]) * gem_locals[i]
                qml.DoubleExcitation(
                    phi=alpha_i,
                    wires=[w_alpha(i), w_beta(i), w_alpha(i + 1), w_beta(i + 1)],
                )

            # OV exchange layers grouped into matchings (no wire conflicts inside a matching)
            if n_edges > 0:
                e_ptr = 0
                for matching in self.ov_matchings:
                    for (o, v) in matching:
                        theta_ov = ov_thetas[e_ptr]
                        phi_ov = ov_phis[e_ptr]
                        e_ptr += 1
                        # Apply per spin (α and β)
                        self._apply_fsim(theta_ov, phi_ov, wires=[w_alpha(o), w_alpha(v)])
                        self._apply_fsim(theta_ov, phi_ov, wires=[w_beta(o), w_beta(v)])

    # -----------------------------
    # Helper methods (no measurements)
    # -----------------------------

    @staticmethod
    def _build_hf_bitstring(n_sp: int, n_alpha: int, n_beta: int) -> qml.numpy.ndarray:
        """Construct HF occupation bitstring in spin-block ordering: [α-block, β-block]."""
        n_qubits = 2 * n_sp
        bits = qml.numpy.zeros((n_qubits,), dtype=int)
        # fill α block
        if n_alpha > 0:
            bits[: min(n_alpha, n_sp)] = 1
        # fill β block
        if n_beta > 0:
            start = n_sp
            bits[start : start + min(n_beta, n_sp)] = 1
        return bits

    @staticmethod
    def _build_matchings(edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        """Greedy edge-coloring into matchings with no shared spatial indices."""
        rem = list(edges)
        matchings: List[List[Tuple[int, int]]] = []
        while rem:
            used = set()
            layer: List[Tuple[int, int]] = []
            new_rem: List[Tuple[int, int]] = []
            for (o, v) in rem:
                if (o not in used) and (v not in used):
                    layer.append((o, v))
                    used.add(o)
                    used.add(v)
                else:
                    new_rem.append((o, v))
            matchings.append(layer)
            rem = new_rem
        return matchings

    @staticmethod
    def _build_ov_edges(n_sp: int, n_occ: int, k_edge: int, S_max: int) -> List[Tuple[int, int]]:
        """Heuristic OV edge set: for each occupied i in [0..n_occ-1], connect up to k_edge nearest virtuals j>i within span cap."""
        if k_edge <= 0 or n_occ <= 0 or n_occ >= n_sp:
            return []
        virtuals = set(range(n_occ, n_sp))
        edges: List[Tuple[int, int]] = []
        for o in range(n_occ):
            count = 0
            # prefer right-side neighbors within span cap
            for j in range(o + 1, min(n_sp, o + 1 + S_max)):
                if j in virtuals:
                    edges.append((o, j))
                    count += 1
                    if count >= k_edge:
                        break
        return edges

    def _compiled_resource_estimates(self):
        """Conservative amortized resource estimates following the design notes.
        Returns a dict with per-block and full-ansatz (B blocks) CNOT-equivalent two-qubit counts and depths.
        """
        N_sp = self.n_sp
        nd = len(self.distances)
        N_occ = self.n_alpha
        E_OV = self.k_edge * N_occ
        # Distance part ~ 9 * N_sp * |D| CNOT-equivalents per block (conservative)
        G_dist = 9 * N_sp * nd
        # Geminal ~ 4 * N_sp per block
        G_gem = 4 * N_sp
        # OV edges ~ 4 CNOT per edge (adjacent)
        G_ov = 4 * E_OV
        G_block_adj = G_dist + G_gem + G_ov
        G_block_amort = int(math.ceil(1.3 * G_block_adj))  # +30% swap amortization
        # Depth estimate per block
        depth_dist = 3 * nd
        depth_gem = 4
        depth_ov = 2 * max(1, self.k_edge)  # two layers per matching approx
        depth_swap_overhead = max(0, int(math.ceil(0.25 * (depth_dist + depth_gem + depth_ov))))
        depth_block_amort = depth_dist + depth_gem + depth_ov + depth_swap_overhead
        return {
            "per_block": {
                "two_qubit_gates_amort": G_block_amort,
                "two_qubit_depth_amort": depth_block_amort,
            },
            "full": {
                "two_qubit_gates_amort": G_block_amort * self.n_blocks,
                "two_qubit_depth_amort": depth_block_amort * self.n_blocks,
            },
        }

    @staticmethod
    def _apply_fsim(theta, phi, wires):
        """Decompose FSim(theta, phi) using PennyLane 0.39.0 primitives.
        FSim(θ, φ) = exp(-i θ/2 (XX + YY)) · diag(1,1,1,e^{-i φ}).
        """
        qml.IsingXX(phi=theta, wires=wires)
        qml.IsingYY(phi=theta, wires=wires)
        qml.ControlledPhaseShift(phi=-phi, wires=wires)
