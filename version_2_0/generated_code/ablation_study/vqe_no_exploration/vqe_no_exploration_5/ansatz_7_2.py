from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane.numpy as np


class S2BE2JFSN_LadderPlus(BaseVQEAnsatz):
    """S2-BE-2J-FSN-Ladder+ ansatz with FSN mitigation, ancilla ladder Jastrow, and κ echo.

    Structure per layer ℓ:
      FSN/mixers → micro-twist → kicker → PT(κ_ℓ) → [r ranks] Jastrow ladder → PT(-λ κ_ℓ)
      → FSN' → twist2(s_ℓ) → [r ranks] Jastrow ladder → twist2(s_ℓ)^†.

    FSN mitigation:
      - fsn_fraction f: increases number of brickwork rounds beyond nearest-neighbour.
      - fsn_period P: apply full FSN every P-th layer; other layers use a light local round
        and optional long-range Givens (m_givens pairs).

    Jastrow ladder uses single-ancilla compute–RZ–uncompute with Φ–c safety; if ancilla not
    provided or unsafe, falls back to ZZ compilation.

    Args:
        device (BaseDevice): device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* methods used)
        L (int): number of layers (default 2)
        r_ranks (int): number of Jastrow ranks per placement (default 1, so 2J total/layer)
        fsn_fraction (float): fraction controlling added FSN brickwork rounds (default 0.3)
        fsn_period (int): FSN reuse period P; full FSN on layers multiple of P (default 2)
        m_givens (int): number of long-range Givens pairs on light layers (default 6)
        echo_lambda (float): echo scaling λ for PT(-λ κ) (default 0.8)
        kicker_scale (float): micro kicker amplitude scale (default 0.05)
        ancilla_wire (int | None): ancilla for ladder; if None, ZZ fallback (default None)
        eps_local (float): arcsin linearization target for ladder (default 0.02)
        phi_max (float): cap for amplified phase Φ = 2θ/c^2 (default 20.0)
        x_max_cap (float): hard cap for |c|·||u||_∞ (default 0.99)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        r_ranks: int = 1,
        fsn_fraction: float = 0.3,
        fsn_period: int = 2,
        m_givens: int = 6,
        echo_lambda: float = 0.8,
        kicker_scale: float = 0.05,
        ancilla_wire: int | None = None,
        eps_local: float = 0.02,
        phi_max: float = 20.0,
        x_max_cap: float = 0.99,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.L = int(max(1, L))
        self.r_ranks = int(max(1, r_ranks))
        self.fsn_fraction = float(np.clip(fsn_fraction, 0.0, 1.0))
        self.fsn_period = int(max(1, fsn_period))
        self.m_givens = int(max(0, m_givens))
        self.echo_lambda = float(echo_lambda)
        self.kicker_scale = float(kicker_scale)
        self.ancilla_wire = ancilla_wire
        self.eps_local = float(eps_local)
        self.phi_max = float(phi_max)
        self.x_max_cap = float(min(max(x_max_cap, 0.5), 0.999999))

        # Geometry
        self.N = int(self.hamiltonian.get_n_qubits())
        self.n_spatial = self.N // 2
        self.num_pairs = max(self.n_spatial - 1, 0)

        # Precompute HF occupation
        self._hf_occ = self._build_hf_occupation()

        # Per-layer FSN rounds (full vs light)
        self._fsn_rounds_full = self._compute_fsn_rounds_full()
        self._fsn_rounds_light = 1 if self.num_pairs > 0 else 0

        # Build parameter layout and total count
        self._layout = {
            "fsn_pre": [],
            "micro": [],
            "kicker": [],
            "pt_kappa": [],
            "jastrow_A": [],  # list of (theta_idx, u_slice) per rank
            "fsn_post": [],
            "twist2": [],
            "jastrow_B": [],
            "givens_lr": [],
        }

        idx = 0
        for ell in range(self.L):
            is_full = (ell % self.fsn_period) == 0
            rounds = self._fsn_rounds_full if is_full else self._fsn_rounds_light

            # FSN pre
            fsn_pre_cnt = rounds * self.num_pairs
            self._layout["fsn_pre"].append(slice(idx, idx + fsn_pre_cnt))
            idx += fsn_pre_cnt

            # micro-twist scalar
            self._layout["micro"].append(idx)
            idx += 1
            # kicker scalar
            self._layout["kicker"].append(idx)
            idx += 1

            # PT kappa (adjacent pairs)
            pt_cnt = self.num_pairs
            self._layout["pt_kappa"].append(slice(idx, idx + pt_cnt))
            idx += pt_cnt

            # Jastrow A ranks
            jrA = []
            for _ in range(self.r_ranks):
                th = idx
                us = slice(idx + 1, idx + 1 + self.N)
                jrA.append((th, us))
                idx += 1 + self.N
            self._layout["jastrow_A"].append(jrA)

            # FSN post
            fsn_post_cnt = rounds * self.num_pairs
            self._layout["fsn_post"].append(slice(idx, idx + fsn_post_cnt))
            idx += fsn_post_cnt

            # twist2 angles over adjacent pairs
            self._layout["twist2"].append(slice(idx, idx + self.num_pairs))
            idx += self.num_pairs

            # Jastrow B ranks
            jrB = []
            for _ in range(self.r_ranks):
                th = idx
                us = slice(idx + 1, idx + 1 + self.N)
                jrB.append((th, us))
                idx += 1 + self.N
            self._layout["jastrow_B"].append(jrB)

            # long-range givens (only used on light layers)
            glr_cnt = self.m_givens if not is_full else 0
            self._layout["givens_lr"].append(slice(idx, idx + glr_cnt))
            idx += glr_cnt

        self.n_params = idx

    def _build_hf_occupation(self) -> np.ndarray:
        N = self.N
        occ = np.zeros((N,), dtype=int)
        Ne = int(self.hamiltonian.get_electrons())
        pairs = min(self.n_spatial, Ne // 2)
        for s in range(pairs):
            a, b = 2 * s, 2 * s + 1
            if a < N:
                occ[a] = 1
            if b < N:
                occ[b] = 1
        if Ne % 2 == 1:
            extra = 2 * pairs
            if extra < N:
                occ[extra] = 1
        return occ

    def _compute_fsn_rounds_full(self) -> int:
        if self.num_pairs <= 0:
            return 0
        base = 2  # even/odd brickwork
        extra = int(np.ceil(self.fsn_fraction * max(0, self.n_spatial - 2)))
        return base + max(0, extra)

    def _adjacent_pairs(self) -> list[tuple[int, int, int, int]]:
        pairs = []
        for i in range(self.n_spatial - 1):
            a_i, b_i = 2 * i, 2 * i + 1
            a_j, b_j = 2 * (i + 1), 2 * (i + 1) + 1
            if b_j < self.N:
                pairs.append((a_i, b_i, a_j, b_j))
        return pairs

    def _brick_pairs_for_round(self, r: int) -> list[int]:
        # indices of adjacent spatial pairs to use on round r; alternate even/odd starts
        start = r % 2
        return list(range(start, max(self.num_pairs, 0), 2))

    def _apply_fsn_mixers(self, angles: np.ndarray, rounds: int) -> None:
        if self.num_pairs == 0 or rounds == 0:
            return
        pairs = self._adjacent_pairs()
        angles = np.reshape(angles, (rounds, self.num_pairs))
        for r in range(rounds):
            idxs = self._brick_pairs_for_round(r)
            for p in idxs:
                qml.OrbitalRotation(phi=angles[r, p], wires=list(pairs[p]))

    def _apply_pt(self, kappa_vec: np.ndarray, scale: float = 1.0) -> None:
        if self.num_pairs == 0:
            return
        pairs = self._adjacent_pairs()
        for p, wires4 in enumerate(pairs):
            a_i, b_i, a_j, b_j = wires4
            phi = scale * kappa_vec[p]
            qml.DoubleExcitation(phi=phi, wires=[a_i, b_i, a_j, b_j])

    def _apply_twist2(self, angles: np.ndarray) -> None:
        if self.num_pairs == 0:
            return
        pairs = self._adjacent_pairs()
        for p, wires4 in enumerate(pairs):
            qml.OrbitalRotation(phi=angles[p], wires=list(wires4))

    def _apply_long_range_givens(self, angles: np.ndarray) -> None:
        if self.n_spatial <= 2 or angles.size == 0:
            return
        # choose m_givens spatial pairs with approximately even spacing
        m = int(angles.size)
        used = 0
        step = max(2, self.n_spatial // max(1, m))
        i = 0
        while used < m and (i + step) < self.n_spatial:
            j = i + step
            a_i, b_i = 2 * i, 2 * i + 1
            a_j, b_j = 2 * j, 2 * j + 1
            if b_j < self.N:
                qml.OrbitalRotation(phi=angles[used], wires=[a_i, b_i, a_j, b_j])
                used += 1
            i += 1

    def _ladder_or_zz_jastrow(self, theta: float, u_vec: np.ndarray) -> None:
        u_abs = np.abs(u_vec)
        u_inf = np.max(u_abs) + 1e-12
        u_l2_sq = np.sum(u_vec * u_vec)
        Ne = float(self.hamiltonian.get_electrons())
        A = Ne * u_l2_sq
        c_lin = self.eps_local / np.maximum(u_inf, 1.0)
        c_phi = np.sqrt(np.maximum(0.0, (2.0 * np.abs(theta) * A) / (self.phi_max + 1e-12)))
        c = np.maximum(c_lin, c_phi)
        x_max = c * u_inf
        has_ancilla = self.ancilla_wire is not None
        # Use ancilla ladder when provided; clipping ensures safety
        ladder_ok = bool(has_ancilla)
        if ladder_ok:
            anc = int(self.ancilla_wire)  # type: ignore[arg-type]
            cap = float(self.x_max_cap)
            v = np.clip(c * u_vec, -cap, cap)
            phis = 2.0 * np.arcsin(v)
            for j in range(self.N):
                op = qml.ctrl(qml.RY, control=int(j))
                op(phi=phis[j], wires=anc)
            Phi = (2.0 * theta) / (c * c)
            qml.RZ(phi=Phi, wires=anc)
            for j in range(self.N - 1, -1, -1):
                op = qml.ctrl(qml.RY, control=int(j))
                op(phi=-phis[j], wires=anc)
        else:
            U_sum = np.sum(u_vec)
            for j in range(self.N):
                L_j = -0.5 * u_vec[j] * U_sum
                lam = theta * L_j
                qml.RZ(phi=2.0 * lam, wires=int(j))
            for j in range(self.N - 1):
                uj = u_vec[j]
                for k in range(j + 1, self.N):
                    cpl = 0.5 * uj * u_vec[k]
                    qml.IsingZZ(phi=2.0 * theta * cpl, wires=[int(j), int(k)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the variational circuit.

        Args:
            params (qml.numpy.ndarray): flat trainable vector of length n_params.
        """
        qml.BasisState(state=self._hf_occ, wires=list(range(self.N)))

        for ell in range(self.L):
            # Slices for this layer
            s_fsn_pre = self._layout["fsn_pre"][ell]
            s_micro = self._layout["micro"][ell]
            s_kicker = self._layout["kicker"][ell]
            s_kappa = self._layout["pt_kappa"][ell]
            jrA = self._layout["jastrow_A"][ell]
            s_fsn_post = self._layout["fsn_post"][ell]
            s_twist = self._layout["twist2"][ell]
            jrB = self._layout["jastrow_B"][ell]
            s_glr = self._layout["givens_lr"][ell]

            # Determine rounds for pre/post
            is_full = (ell % self.fsn_period) == 0
            rounds = self._fsn_rounds_full if is_full else self._fsn_rounds_light

            # FSN pre mixers
            if s_fsn_pre.stop - s_fsn_pre.start > 0:
                ang = params[s_fsn_pre]
                self._apply_fsn_mixers(angles=ang, rounds=rounds)

            # Optional long-range Givens on light layers
            if not is_full and (s_glr.stop - s_glr.start) > 0:
                glr = params[s_glr]
                self._apply_long_range_givens(angles=glr)

            # micro-twist (RZ on all qubits)
            t_micro = params[s_micro]
            for w in range(self.N):
                qml.RZ(phi=t_micro, wires=w)

            # kicker (RX on all qubits)
            t_kick = self.kicker_scale * params[s_kicker]
            for w in range(self.N):
                qml.RX(phi=t_kick, wires=w)

            # Pair-transfer PT(κ)
            if s_kappa.stop - s_kappa.start > 0:
                self._apply_pt(kappa_vec=params[s_kappa], scale=1.0)

            # Jastrow block A
            for (th_idx, u_sl) in jrA:
                theta = params[th_idx]
                u_vec = params[u_sl]
                self._ladder_or_zz_jastrow(theta=theta, u_vec=u_vec)

            # Echo PT(-λ κ)
            if s_kappa.stop - s_kappa.start > 0 and self.echo_lambda != 0.0:
                self._apply_pt(kappa_vec=params[s_kappa], scale=-float(self.echo_lambda))

            # FSN post
            if s_fsn_post.stop - s_fsn_post.start > 0:
                ang2 = params[s_fsn_post]
                self._apply_fsn_mixers(angles=ang2, rounds=rounds)

            # twist2, J2, and adjoint twist2
            def _twist_apply(angles_local: np.ndarray) -> None:
                self._apply_twist2(angles=angles_local)

            tw = params[s_twist] if (s_twist.stop - s_twist.start) > 0 else np.array([])
            if tw.size > 0:
                _twist_apply(angles_local=tw)

            for (th_idx, u_sl) in jrB:
                theta2 = params[th_idx]
                u_vec2 = params[u_sl]
                self._ladder_or_zz_jastrow(theta=theta2, u_vec=u_vec2)

            if tw.size > 0:
                qml.adjoint(_twist_apply)(angles_local=tw)
