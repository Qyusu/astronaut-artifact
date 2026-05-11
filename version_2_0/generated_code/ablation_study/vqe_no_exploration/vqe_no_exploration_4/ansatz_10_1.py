from typing import cast, Optional, Dict, Union

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HExOVBRVBMFDeployable(BaseVQEAnsatz):
    """HEx-OVB-RVB-MF (deployable) ansatz with deterministic hardware caps and robust defaults.

    This ansatz targets molecular problems under Jordan-Wigner/BK-like mappings and enforces
    conservative hardware caps via a deterministic fallback policy. It prepares the HF state,
    applies an occupancy-virtual (OV) seed, OVB butterfly mixing, fermionic-FFT-like diagonalization,
    local mean-field pairing, pair-excitation layers, plaquette ZZ rotations, and L macro-layers of
    Heisenberg entanglers. A Beneš-style SWAP macro can be inserted at a controlled frequency.

    Args:
        device (BaseDevice): Backend device wrapper
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian handle (strict API)
        L (Optional[int]): Number of Heisenberg macro-layers. If None, set via deterministic rule.
        k_heis (Optional[int]): Neighborhood distance budget per macro-layer (effective 1 in this
            deployable variant; kept for interface stability). If None, set via deterministic rule.
        gamma_loc (float): Fraction controlling global OVB-butterfly stages (0.25..1.0). Default 0.5.
        benes_freq (int): Insert a Beneš SWAP macro after every `benes_freq` Heisenberg layers. Default 2.
        ffft (bool): Apply a single fFFT-like block (QFT - diagonal ZZ/Z - QFT†). Default True.
        micro_freq (int): Frequency of lightweight micro single-qubit jitter layers (0 disables). Default 0.
        C_total_cap (int): Max two-qubit gate budget per forward eval (predicted). Default 2000.
        D2Q_cap (int): Max two-qubit critical-path depth (predicted). Default 500.
        heis_share_max (float): Max fraction of budget that Heisenberg macro-layers may consume. Default 0.5.
        seed (Optional[int]): Seed for deterministic structural choices (not used for randomness here).
        plaquette_stride (int): Window size to form disjoint 4-qubit plaquettes. Default 4.

    Notes:
        - Only allowed MolecularHamiltonian methods are used (get_* accessors).
        - No measurements are included; this is an ansatz-only circuit.
        - Trainable parameter vector `params` has shape (n_params,). Do not reassign `params`.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        k_heis: Optional[int] = None,
        gamma_loc: float = 0.5,
        benes_freq: int = 2,
        ffft: bool = True,
        micro_freq: int = 0,
        C_total_cap: int = 2000,
        D2Q_cap: int = 500,
        heis_share_max: float = 0.5,
        seed: Optional[int] = 123,
        plaquette_stride: int = 4,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Basic molecule metadata via allowed API
        self._active_elec = self.hamiltonian.get_active_electrons()
        if self._active_elec is None or self._active_elec == 0:
            self._active_elec = self.hamiltonian.get_electrons()
        self._active_spin_orb = self.hamiltonian.get_active_spin_orbitals()
        if self._active_spin_orb is None or self._active_spin_orb == 0:
            self._active_spin_orb = self.hamiltonian.get_spin_orbitals()
        self._active_spin_orb = int(self._active_spin_orb) if self._active_spin_orb is not None else self.n_qubits
        self._n_spatial = max(1, self._active_spin_orb // 2)

        # Hyperparameters
        self.user_L = L
        self.user_k_heis = k_heis
        self.gamma_loc = float(max(0.25, min(1.0, gamma_loc)))
        self.benes_freq = max(1, int(benes_freq))
        self.ffft = bool(ffft)
        self.micro_freq = max(0, int(micro_freq))
        self.C_total_cap = int(max(1, C_total_cap))
        self.D2Q_cap = int(max(1, D2Q_cap))
        self.heis_share_max = float(max(0.05, min(1.0, heis_share_max)))
        self.seed = seed
        self.plaquette_stride = max(4, int(plaquette_stride))

        # Derived structural parameters (filled by _determine_structure)
        self.L_eff: int = 0
        self.k_heis_eff: int = 1
        self.T_OVB: int = 0
        self.inserted_benes_max: int = 0
        self.inserted_benes_freq_eff: int = self.benes_freq
        self.apply_ffft_eff: bool = self.ffft
        self.fallback_actions_history = []  # type: list[str]

        # Determine structure under hardware caps deterministically
        self._determine_structure()

        # Parameter layout: build slices/index map
        idx = 0
        self.param_index: Dict[str, Union[int, slice]] = {}
        # Pre-Heis single scalar
        self.param_index["theta_pre"] = idx; idx += 1
        # OV seed
        self.param_index["alpha_ov"] = idx; idx += 1
        # Spin-exchange
        self.param_index["eta_sx"] = idx; idx += 1
        # OVB per stage
        if self.T_OVB > 0:
            self.param_index["alpha_ovb"] = slice(idx, idx + self.T_OVB)
            idx += self.T_OVB
        else:
            self.param_index["alpha_ovb"] = slice(idx, idx)
        # fFFT diagonal params (phi, psi)
        self.param_index["phi_ffft"] = idx; idx += 1
        self.param_index["psi_ffft"] = idx; idx += 1
        # Local MF diag (phi, psi)
        self.param_index["phi_loc"] = idx; idx += 1
        self.param_index["psi_loc"] = idx; idx += 1
        # Pair-excitation layers
        self.param_index["gamma_pe1"] = idx; idx += 1
        self.param_index["gamma_pe2"] = idx; idx += 1
        # Plaquette parameters
        n_plaq = self._num_plaquettes()
        if n_plaq > 0:
            self.param_index["kappa_plaq"] = slice(idx, idx + n_plaq)
            idx += n_plaq
        else:
            self.param_index["kappa_plaq"] = slice(idx, idx)
        # Heisenberg macro-layer parameters (one per layer)
        if self.L_eff > 0:
            self.param_index["alpha_heis_layers"] = slice(idx, idx + self.L_eff)
            idx += self.L_eff
        else:
            self.param_index["alpha_heis_layers"] = slice(idx, idx)
        # End RZ scalar
        self.param_index["alpha_end"] = idx; idx += 1

        self.n_params = idx

    # ---------------------------- Helper: structure and caps ----------------------------
    def _num_plaquettes(self) -> int:
        return max(0, self.n_qubits // self.plaquette_stride)

    def _predict_2q_cost_and_depth(self, L: int, T_OVB: int, benes_freq: int, apply_ffft: bool) -> tuple[int, int, int]:
        nq = self.n_qubits
        if nq <= 1:
            return 0, 0, 0
        n_pairs = nq // 2
        n_ov_pairs = max(0, min(self._active_elec, nq - self._active_elec))
        n_spin_pairs = min(n_pairs, self._n_spatial)
        n_plaq = self._num_plaquettes()
        # Counts
        pre_heis = 3 * n_pairs
        ov_seed = 3 * n_ov_pairs
        spin_ex = 2 * n_spin_pairs
        ovb = T_OVB * 3 * n_pairs
        ffft_cost = (nq * (nq - 1) if apply_ffft else 0) + (n_pairs if apply_ffft else 0)
        u_loc = n_pairs  # ZZ only
        pe = 2 * (2 * n_pairs)  # two layers, XX+YY per edge
        plaq = n_plaq * 4
        heis = L * 3 * n_pairs
        benes_insertions = min(L // max(1, benes_freq), L // 2)
        benes = benes_insertions * 2 * n_pairs * 3
        total = pre_heis + ov_seed + spin_ex + ovb + ffft_cost + u_loc + pe + plaq + heis + benes
        # Depth approximations
        depth = 0
        depth += 3  # pre
        depth += 3  # ov
        depth += 2  # spin-ex
        depth += 3 * T_OVB
        depth += (nq if apply_ffft else 0)
        depth += 1  # u_loc diag
        depth += 4  # PE two layers
        depth += 4  # plaquettes
        depth += 3 * L
        depth += benes_insertions * 6
        heis_only = heis
        return int(total), int(depth), int(heis_only)

    def _determine_structure(self) -> None:
        nq = self.n_qubits
        if nq <= 1:
            self.L_eff = 0
            self.k_heis_eff = 1
            self.T_OVB = 0
            self.inserted_benes_max = 0
            self.inserted_benes_freq_eff = max(1, self.benes_freq)
            self.apply_ffft_eff = False
            return

        # Initial deterministic defaults
        L0 = self.user_L if self.user_L is not None else max(3, min(8, math.ceil(math.log2(max(2, nq)))))
        k0 = self.user_k_heis if self.user_k_heis is not None else min(2, max(1, (2 if nq >= 6 else 1)))
        T0 = max(1, int(math.floor(self.gamma_loc * max(1, math.floor(math.log2(max(2, nq)))))))
        benes_freq = max(1, self.benes_freq)
        apply_ffft = bool(self.ffft)

        # Enforce Beneš insert cap
        self.inserted_benes_max = max(0, min(L0 // 2, L0 // max(1, benes_freq)))

        # Fallback loop
        L_eff, k_eff, T_eff = L0, k0, T0
        actions = []
        while True:
            total2q, depth2q, heis2q = self._predict_2q_cost_and_depth(L_eff, T_eff, benes_freq, apply_ffft)
            heis_share = heis2q / max(1, total2q)
            if (
                total2q <= self.C_total_cap
                and depth2q <= self.D2Q_cap
                and heis_share <= self.heis_share_max
                and (L_eff // max(1, benes_freq)) <= (L_eff // 2)
            ):
                break
            # a) reduce Beneš insertions by increasing frequency
            new_benes = int(math.ceil(benes_freq * 1.5))
            if (L_eff // max(1, new_benes)) < (L_eff // max(1, benes_freq)):
                benes_freq = new_benes
                actions.append(f"increase_benes_freq_to_{benes_freq}")
                continue
            # b) reduce global OV fraction
            if T_eff > max(1, int(math.floor(0.25 * max(1, math.floor(math.log2(max(2, nq))))))):
                T_eff = max(T_eff - 1, 0)
                actions.append("reduce_OVB_stage_by_1")
                continue
            # c) enforce minimal fFFT application (already 1); no-op unless disabling helps
            if apply_ffft and nq > 12:
                # If still too heavy at larger sizes, disable fFFT as last resort for caps
                apply_ffft = False
                actions.append("disable_fFFT_for_caps")
                continue
            # d) if any remaining OVB stages, convert to local (i.e., drop one more stage)
            if T_eff > 0:
                T_eff -= 1
                actions.append("convert_one_OVB_to_local")
                continue
            # e) reduce Heisenberg neighborhood (effective via reducing layers here)
            if k_eff > 1:
                k_eff -= 1
                actions.append("reduce_k_heis_by_1")
                continue
            # f) finally reduce L
            if L_eff > 1:
                L_eff -= 1
                actions.append("reduce_L_by_1")
                continue
            # minimal configuration reached
            actions.append("minimal_configuration_reached")
            break

        self.L_eff = max(0, int(L_eff))
        self.k_heis_eff = max(1, int(k_eff))
        self.T_OVB = max(0, int(T_eff))
        self.inserted_benes_freq_eff = max(1, int(benes_freq))
        self.apply_ffft_eff = bool(apply_ffft)
        self.fallback_actions_history = actions

    # ---------------------------- Helper: pairing utilities ----------------------------
    def _pairs_disjoint_distance(self, distance: int) -> list[tuple[int, int]]:
        n = self.n_qubits
        seen = [False] * n
        pairs = []
        for i in range(n):
            if seen[i]:
                continue
            j = (i + distance) % n
            if i == j or seen[j]:
                continue
            pairs.append((i, j))
            seen[i] = True
            seen[j] = True
        return pairs

    def _pairs_even_odd(self, start: int = 0) -> list[tuple[int, int]]:
        pairs = []
        for i in range(start, self.n_qubits - 1, 2):
            pairs.append((i, i + 1))
        return pairs

    def _ov_pairs(self) -> list[tuple[int, int]]:
        occ = max(0, min(self._active_elec, self.n_qubits))
        vir = max(0, self.n_qubits - occ)
        if occ == 0 or vir == 0:
            return []
        m = min(occ, vir)
        pairs = []
        for i in range(m):
            pairs.append((i, occ + (i % vir)))
        return pairs

    def _spin_exchange_pairs(self) -> list[tuple[int, int]]:
        # assume (alpha,beta) consecutive per spatial orbital: (2i, 2i+1)
        count = min(self.n_qubits // 2, self._n_spatial)
        return [(2 * i, 2 * i + 1) for i in range(count) if 2 * i + 1 < self.n_qubits]

    def _ovb_pairs_stage(self, t: int) -> list[tuple[int, int]]:
        # butterfly using XOR if within range
        pairs = []
        mask = 1 << t
        n = self.n_qubits
        seen = set()
        for i in range(n):
            j = i ^ mask
            if j < n:
                a, b = (i, j) if i < j else (j, i)
                if a != b and (a, b) not in seen:
                    pairs.append((a, b))
                    seen.add((a, b))
        return pairs

    def _plaquettes(self) -> list[list[tuple[int, int]]]:
        # Disjoint windows of length plaquette_stride; apply 4-cycle ZZ edges inside first 4 wires
        plaqs = []
        stride = self.plaquette_stride
        n = self.n_qubits
        for base in range(0, n - (stride - 1), stride):
            if base + 3 < n:
                i0 = base
                i1 = base + 1
                i2 = base + 2
                i3 = base + 3
                edges = [(i0, i1), (i1, i2), (i2, i3), (i3, i0)]
                plaqs.append(edges)
        return plaqs

    # ---------------------------- Helper: primitive blocks ----------------------------
    def _apply_heisenberg(self, angle: qml.numpy.ndarray, p: int, q: int) -> None:
        qml.IsingXX(phi=angle, wires=[p, q])
        qml.IsingYY(phi=angle, wires=[p, q])
        qml.IsingZZ(phi=angle, wires=[p, q])

    def _apply_xy_pair(self, angle: qml.numpy.ndarray, p: int, q: int) -> None:
        qml.IsingXX(phi=angle, wires=[p, q])
        qml.IsingYY(phi=angle, wires=[p, q])

    def _apply_benes(self) -> None:
        # two layers of disjoint SWAPs
        for (i, j) in self._pairs_even_odd(start=0):
            qml.SWAP(wires=[i, j])
        for (i, j) in self._pairs_even_odd(start=1):
            qml.SWAP(wires=[i, j])

    # ---------------------------- Circuit ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HEx-OVB-RVB-MF (deployable) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Trainable parameters (shape: (n_params,)).
        """
        n = self.n_qubits
        if n == 0:
            return

        # Prepare Hartree-Fock reference |HF> by flipping first N_e active electrons
        occ = max(0, min(self._active_elec, n))
        if occ > 0:
            # More robust than BasisState when interface changes: use X on first occ qubits
            for i in range(occ):
                qml.PauliX(wires=i)

        # 1) Pre-entangler (single scalar parameter over a disjoint nearest-neighbor matching)
        theta_pre = params[self.param_index["theta_pre"]]
        for (i, j) in self._pairs_even_odd(start=0):
            self._apply_heisenberg(angle=theta_pre, p=i, q=j)

        # 2) OV seed (single scalar over OV matching)
        alpha_ov = params[self.param_index["alpha_ov"]]
        for (i, j) in self._ov_pairs():
            self._apply_heisenberg(angle=alpha_ov, p=i, q=j)

        # 3) Spin-exchange within spatial orbitals (single scalar)
        eta_sx = params[self.param_index["eta_sx"]]
        for (i, j) in self._spin_exchange_pairs():
            self._apply_xy_pair(angle=eta_sx, p=i, q=j)

        # 4) OVB butterfly stages (per-stage parameter)
        alpha_ovb = params[self.param_index["alpha_ovb"]]  # may be empty slice
        for t in range(self.T_OVB):
            angle_t = alpha_ovb[t]
            for (i, j) in self._ovb_pairs_stage(t=t):
                self._apply_heisenberg(angle=angle_t, p=i, q=j)

        # 5) fFFT-like diagonalization
        if self.apply_ffft_eff and n >= 2:
            qml.QFT(wires=list(range(n)))
            phi_ffft = params[self.param_index["phi_ffft"]]
            psi_ffft = params[self.param_index["psi_ffft"]]
            for (i, j) in self._spin_exchange_pairs():  # use spatial pairs for diagonal ZZ and Z terms
                qml.IsingZZ(phi=phi_ffft, wires=[i, j])
                qml.RZ(phi=psi_ffft, wires=i)
                qml.RZ(phi=psi_ffft, wires=j)
            qml.adjoint(qml.QFT)(wires=list(range(n)))

        # 6) Local mean-field pairing U_loc diag and its inverse change of basis via H and S
        phi_loc = params[self.param_index["phi_loc"]]
        psi_loc = params[self.param_index["psi_loc"]]
        for w in range(n):
            qml.Hadamard(wires=w)
            qml.S(wires=w)
        for (i, j) in self._spin_exchange_pairs():
            qml.IsingZZ(phi=phi_loc, wires=[i, j])
            qml.RZ(phi=psi_loc, wires=i)
            qml.RZ(phi=psi_loc, wires=j)
        for w in range(n):
            qml.adjoint(qml.S)(wires=w)
            qml.Hadamard(wires=w)

        # 7) Pair-excitation blocks M1 and M2 (even and odd matchings)
        gamma_pe1 = params[self.param_index["gamma_pe1"]]
        for (i, j) in self._pairs_even_odd(start=0):
            self._apply_xy_pair(angle=gamma_pe1, p=i, q=j)
        gamma_pe2 = params[self.param_index["gamma_pe2"]]
        for (i, j) in self._pairs_even_odd(start=1):
            if j < n:
                self._apply_xy_pair(angle=gamma_pe2, p=i, q=j)

        # 8) Plaquette ZZ rotations
        kappa_slice = self.param_index["kappa_plaq"]
        if isinstance(kappa_slice, slice) and (kappa_slice.stop - kappa_slice.start) > 0:
            kappa_vals = params[kappa_slice]
            plaqs = self._plaquettes()
            for idx_plaq, edges in enumerate(plaqs):
                kappa = kappa_vals[idx_plaq]
                for (i, j) in edges:
                    qml.IsingZZ(phi=kappa, wires=[i, j])

        # 9) L macro Heisenberg layers with Beneš routing and micro jitter
        alpha_layers_slice = self.param_index["alpha_heis_layers"]
        inserted_benes = 0
        benes_period = max(1, self.inserted_benes_freq_eff)
        if isinstance(alpha_layers_slice, slice) and (alpha_layers_slice.stop - alpha_layers_slice.start) > 0:
            alpha_layers = params[alpha_layers_slice]
            for ell in range(self.L_eff):
                angle_l = alpha_layers[ell]
                # use distance cycling up to k_heis_eff; here effectively single distance per layer
                dist = (ell % self.k_heis_eff) + 1
                for (i, j) in self._pairs_disjoint_distance(distance=dist):
                    self._apply_heisenberg(angle=angle_l, p=i, q=j)
                # Optional routing
                if ((ell + 1) % benes_period == 0) and (inserted_benes < (self.L_eff // 2)):
                    self._apply_benes()
                    inserted_benes += 1
                # Micro jitter
                if self.micro_freq > 0 and ((ell + 1) % self.micro_freq == 0):
                    for w in range(n):
                        qml.RX(phi=0.05, wires=w)

        # 10) End RZ scalar on all wires
        alpha_end = params[self.param_index["alpha_end"]]
        for w in range(n):
            qml.RZ(phi=alpha_end, wires=w)
