from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OVSGHEXJMGJRingRefinedV2(BaseVQEAnsatz):
    """OVS-GH-EXJ-MGJ-Ring (refined v2)

    Palindromic echoed block ansatz with:
    - Seed OV XY mixers (shared across spins)
    - Pre-geminal half-sweep
    - L echoed layers with global nonlocal mixer, EX–J echo, MGJ micro-echo,
      global Pair-Z, and SPB ring doubles (all compiled to XY/ZZ primitives)

    All two-qubit entanglers are IsingXY (number- and Sz-conserving on each spin string),
    with real, shared alpha/beta angles.

    Args:
        device (BaseDevice): execution device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        L (int, optional): number of echoed layers. Default 2.
        deg_ex (Optional[int], optional): exchange degree cap for shared EX edges (ring distances).
            If None, computed from active spatial size N as:
            deg_ex = 2 if N <= 12 else min(4, max(1, int(0.1*N))).
        k_gem (int, optional): geminal graph distance cap for pair edges. Default 1.
        beta_spb (float, optional): fraction of occupied pairs used in SPB ring. Default 0.5.
        mixer (str, optional): nonlocal mixer type: 'auto'|'expander'|'bf'. Default 'auto'.
        share_mixer_angles (bool, optional): share mixer angles globally across layers. Default True.
        share_global (bool, optional): share EXJ, MGJ, Pair-Z parameters globally across layers. Default True.
        alpha_OV (float, optional): OV pool budget scale; target K_OV_total ≈ round(alpha_OV*N_spatial). Default 1.0.
        K_OV_total (Optional[int], optional): explicit cap of seed OV pairs. If None, computed from alpha_OV.
        ov_pairs (Optional[List[Tuple[int,int]]], optional): preselected (occ, virt) spatial OV seed pairs. If None, a deterministic pool is built.
        spb_pairs (Optional[List[Tuple[int,int]]], optional): preselected occupied pair indices for SPB ring. If None, a deterministic ring subset is built.
        geminal_edges (Optional[List[Tuple[int,int]]], optional): preselected geminal (p,q) spatial pairs. If None, a ring up to k_gem is built.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        deg_ex: Optional[int] = None,
        k_gem: int = 1,
        beta_spb: float = 0.5,
        mixer: str = "auto",
        share_mixer_angles: bool = True,
        share_global: bool = True,
        alpha_OV: float = 1.0,
        K_OV_total: Optional[int] = None,
        ov_pairs: Optional[List[Tuple[int, int]]] = None,
        spb_pairs: Optional[List[Tuple[int, int]]] = None,
        geminal_edges: Optional[List[Tuple[int, int]]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spatial: int = max(0, self.n_qubits // 2)
        nelec_total: int = self.hamiltonian.get_electrons()
        self.n_occ_spatial: int = min(self.n_spatial, max(0, nelec_total // 2))
        self.n_virt_spatial: int = max(0, self.n_spatial - self.n_occ_spatial)

        # hyperparameters
        self.L: int = max(1, int(L))
        if deg_ex is None:
            if self.n_spatial <= 12:
                self.deg_ex = 2 if self.n_spatial >= 2 else 0
            else:
                self.deg_ex = min(4, max(1, int(0.1 * self.n_spatial)))
        else:
            self.deg_ex = max(0, int(deg_ex))
        self.k_gem: int = max(0, int(k_gem))
        self.beta_spb: float = max(0.0, min(1.0, float(beta_spb)))
        self.mixer_type: str = mixer
        if self.mixer_type not in {"auto", "expander", "bf"}:
            self.mixer_type = "auto"
        self.share_mixer_angles: bool = bool(share_mixer_angles)
        self.share_global: bool = bool(share_global)
        self.alpha_OV: float = max(0.0, float(alpha_OV))

        # derived default for mixer
        if self.mixer_type == "auto":
            self.mixer_type = "expander" if self.n_spatial <= 6 else "bf"

        # build operator pools/topology (deterministic fallbacks)
        self.ov_pairs: List[Tuple[int, int]] = (
            ov_pairs if ov_pairs is not None else self._build_default_ov_pairs(K_OV_total)
        )
        self.geminal_edges: List[Tuple[int, int]] = (
            geminal_edges if geminal_edges is not None else self._build_default_geminal_edges()
        )
        self.ex_edges: List[Tuple[int, int]] = self._build_ex_edges()
        self.nn_pairs: List[Tuple[int, int]] = self._build_nn_pairs()
        self.spb_pairs: List[Tuple[int, int]] = (
            spb_pairs if spb_pairs is not None else self._build_default_spb_pairs()
        )
        self.mixer_edges: List[Tuple[int, int]] = self._build_mixer_edges()

        # parameter bookkeeping (flat vector)
        # order: [seed_OV] [g_pre] [mixer] [EXJ] [MGJ] [pairZ] [SPB]
        self._idx_seed: Optional[Tuple[int, int]] = None
        self._idx_gpre: Optional[int] = None
        self._idx_mixer: Optional[Tuple[int, int]] = None
        self._idx_exj: Optional[Tuple[int, int]] = None  # packs theta_ex, chi_ex (global or per-layer)
        self._idx_mgj: Optional[Tuple[int, int]] = None  # packs g_mgj, chi_mgj (global or per-layer)
        self._idx_pairz: Optional[Tuple[int, int]] = None  # xi (global or per-layer)
        self._idx_spb: Optional[Tuple[int, int]] = None

        p = 0
        # seed OV
        if len(self.ov_pairs) > 0:
            self._idx_seed = (p, p + len(self.ov_pairs))
            p += len(self.ov_pairs)

        # pre-geminal shared angle (only if edges exist)
        if len(self.geminal_edges) > 0:
            self._idx_gpre = p
            p += 1

        # mixer angles
        mixer_count = 0
        if len(self.mixer_edges) > 0 and self.mixer_type == "expander":
            mixer_count = 1 if self.share_mixer_angles else self.L
        elif len(self.mixer_edges) > 0 and self.mixer_type == "bf":
            mixer_count = 2 if self.share_mixer_angles else 2 * self.L
        if mixer_count > 0:
            self._idx_mixer = (p, p + mixer_count)
            p += mixer_count

        # EXJ parameters (theta_ex, chi_ex); include if EX or J exists
        have_ex_or_j = (len(self.ex_edges) > 0) or (len(self.nn_pairs) > 0)
        if have_ex_or_j:
            exj_count = 2 if self.share_global else 2 * self.L
            self._idx_exj = (p, p + exj_count)
            p += exj_count

        # MGJ parameters (g_mgj, chi_mgj); include if geminal or J exists
        have_gem_or_j = (len(self.geminal_edges) > 0) or (len(self.nn_pairs) > 0)
        if have_gem_or_j:
            mgj_count = 2 if self.share_global else 2 * self.L
            self._idx_mgj = (p, p + mgj_count)
            p += mgj_count

        # Pair-Z xi
        if self.n_spatial > 0:
            pairz_count = 1 if self.share_global else self.L
            self._idx_pairz = (p, p + pairz_count)
            p += pairz_count

        # SPB ring lambdas (per selected occupied pair)
        if len(self.spb_pairs) > 0:
            self._idx_spb = (p, p + len(self.spb_pairs))
            p += len(self.spb_pairs)

        # at least 1 parameter to avoid zero-length if topology tiny
        self.n_params = max(1, p)

    # ----------------------- topology builders -----------------------
    def _build_default_ov_pairs(self, K_OV_total: Optional[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_occ_spatial == 0 or self.n_virt_spatial == 0:
            return pairs
        cap = (
            int(min(self.n_spatial, round(self.alpha_OV * self.n_spatial)))
            if K_OV_total is None
            else int(max(0, min(self.n_spatial, K_OV_total)))
        )
        # primary: one virtual per occupied (wrap through virtual band)
        for o in range(self.n_occ_spatial):
            if len(pairs) >= cap:
                break
            v = self.n_occ_spatial + (o % self.n_virt_spatial)
            pairs.append((o, v))
        # optional second choices if budget remains
        remaining = max(0, cap - len(pairs))
        if remaining > 0 and self.n_virt_spatial > 1:
            for o in range(min(self.n_occ_spatial, remaining)):
                v2 = self.n_occ_spatial + ((o + 1) % self.n_virt_spatial)
                if (o, v2) not in pairs:
                    pairs.append((o, v2))
                if len(pairs) >= cap:
                    break
        return pairs

    def _build_default_geminal_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        N = self.n_spatial
        if N < 2 or self.k_gem <= 0:
            return edges
        seen = set()
        for d in range(1, self.k_gem + 1):
            for s in range(N):
                t = (s + d) % N
                a, b = (s, t) if s < t else (t, s)
                if a == b:
                    continue
                if (a, b) not in seen:
                    edges.append((a, b))
                    seen.add((a, b))
        return edges

    def _build_ex_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        N = self.n_spatial
        if N < 2 or self.deg_ex <= 0:
            return edges
        seen = set()
        for d in range(1, self.deg_ex + 1):
            for s in range(N):
                t = (s + d) % N
                a, b = (s, t) if s < t else (t, s)
                if a == b:
                    continue
                if (a, b) not in seen:
                    edges.append((a, b))
                    seen.add((a, b))
        return edges

    def _build_nn_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        N = self.n_spatial
        for s in range(N - 1):
            pairs.append((s, s + 1))
        return pairs

    def _build_default_spb_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        M = self.n_occ_spatial
        if M < 2:
            return pairs
        target = max(1, int(self.beta_spb * M))
        # take consecutive occupied pairs (i, i+1)
        for i in range(min(target, M - 1)):
            pairs.append((i, i + 1))
        return pairs

    def _build_mixer_edges(self) -> List[Tuple[int, int]]:
        N = self.n_spatial
        if N < 2:
            return []
        if self.mixer_type == "expander":
            return [(s, s + 1) for s in range(N - 1)]
        # butterfly pairings are layer-internal; store the union for presence
        first = [(s, s + 1) for s in range(0, N - 1, 2)]
        second = [(s, s + 1) for s in range(1, N - 1, 2)]
        return list({tuple(sorted(e)) for e in (first + second)})

    # ----------------------- wire helpers -----------------------
    def _a(self, s: int) -> Optional[int]:
        w = 2 * s
        return w if w < self.n_qubits else None

    def _b(self, s: int) -> Optional[int]:
        w = 2 * s + 1
        return w if w < self.n_qubits else None

    # ----------------------- primitives -----------------------
    def _xy_same_spin(self, s: int, t: int, angle: float) -> None:
        wa, wb = self._a(s), self._a(t)
        if wa is not None and wb is not None:
            qml.IsingXY(phi=angle, wires=[wa, wb])
        wa, wb = self._b(s), self._b(t)
        if wa is not None and wb is not None:
            qml.IsingXY(phi=angle, wires=[wa, wb])

    def _zz_alpha_alpha(self, s: int, t: int, angle: float) -> None:
        wa, wb = self._a(s), self._a(t)
        if wa is not None and wb is not None:
            qml.IsingZZ(phi=angle, wires=[wa, wb])

    def _zz_beta_beta(self, s: int, t: int, angle: float) -> None:
        wa, wb = self._b(s), self._b(t)
        if wa is not None and wb is not None:
            qml.IsingZZ(phi=angle, wires=[wa, wb])

    def _pairZ(self, angle: float) -> None:
        for p in range(self.n_spatial):
            wa, wb = self._a(p), self._b(p)
            if wa is not None and wb is not None:
                qml.IsingZZ(phi=angle, wires=[wa, wb])

    # ----------------------- composite blocks -----------------------
    def _Jastrow(self, chi: float) -> None:
        # nearest-neighbor same-spin ZZ (diagonal)
        for (s, t) in self.nn_pairs:
            self._zz_alpha_alpha(s, t, chi)
            self._zz_beta_beta(s, t, chi)

    def _EX_shared(self, theta: float) -> None:
        for (s, t) in self.ex_edges:
            self._xy_same_spin(s, t, theta)

    def _Geminal(self, g: float) -> None:
        for (p, q) in self.geminal_edges:
            self._xy_same_spin(p, q, g)

    def _EXJ_echo(self, theta: float, chi: float) -> None:
        # U_EX(theta/2) U_J(chi/2) U_EX(-theta) U_J(chi/2) U_EX(theta/2)
        self._EX_shared(theta * 0.5)
        self._Jastrow(chi * 0.5)
        self._EX_shared(-theta)
        self._Jastrow(chi * 0.5)
        self._EX_shared(theta * 0.5)

    def _MGJ_echo(self, g: float, chi: float) -> None:
        # U_gem(g/2) U_J(chi/2) U_gem(-g) U_J(chi/2) U_gem(g/2)
        self._Geminal(g * 0.5)
        self._Jastrow(chi * 0.5)
        self._Geminal(-g)
        self._Jastrow(chi * 0.5)
        self._Geminal(g * 0.5)

    def _Mixer(self, angles: Tuple[float, ...]) -> None:
        if len(self.mixer_edges) == 0:
            return
        if self.mixer_type == "expander":
            phi = angles[0]
            for (s, t) in self.mixer_edges:
                self._xy_same_spin(s, t, phi)
        else:  # butterfly: two matchings per application
            psi1, psi2 = angles
            first = [(s, s + 1) for s in range(0, self.n_spatial - 1, 2)]
            second = [(s, s + 1) for s in range(1, self.n_spatial - 1, 2)]
            for (s, t) in first:
                self._xy_same_spin(s, t, psi1)
            for (s, t) in second:
                self._xy_same_spin(s, t, psi2)

    def _SPB_ring(self, lambdas: List[float]) -> None:
        # apply on occupied-pair subset
        for idx, (i, j) in enumerate(self.spb_pairs):
            lam = lambdas[idx] if idx < len(lambdas) else 0.0
            self._xy_same_spin(i, j, lam)

    # ----------------------- HF preparation -----------------------
    def _prepare_hf(self) -> None:
        # Fill lowest n_occ_spatial spatial orbitals with paired electrons
        for o in range(self.n_occ_spatial):
            wa, wb = self._a(o), self._b(o)
            if wa is not None:
                qml.X(wires=wa)
            if wb is not None:
                qml.X(wires=wb)
        # If odd electron exists (rare under this spin-paired design), fill next alpha
        filled = 2 * self.n_occ_spatial
        nelec_total = self.hamiltonian.get_electrons()
        if nelec_total > filled and 2 * self.n_occ_spatial < self.n_qubits:
            qml.X(wires=2 * self.n_occ_spatial)

    # ----------------------- parameter accessors -----------------------
    def _get_mixer_angles(self, params: qml.numpy.ndarray, ell: int) -> Tuple[float, ...]:
        if self._idx_mixer is None:
            return tuple()
        s, e = self._idx_mixer
        if self.mixer_type == "expander":
            if self.share_mixer_angles:
                return (params[s],)
            else:
                return (params[s + ell],)
        else:
            if self.share_mixer_angles:
                return (params[s], params[s + 1])
            else:
                base = s + 2 * ell
                return (params[base], params[base + 1])

    def _get_exj_params(self, params: qml.numpy.ndarray, ell: int) -> Tuple[float, float]:
        if self._idx_exj is None:
            return (0.0, 0.0)
        s, _ = self._idx_exj
        if self.share_global:
            return (params[s], params[s + 1])
        else:
            base = s + 2 * ell
            return (params[base], params[base + 1])

    def _get_mgj_params(self, params: qml.numpy.ndarray, ell: int) -> Tuple[float, float]:
        if self._idx_mgj is None:
            return (0.0, 0.0)
        s, _ = self._idx_mgj
        if self.share_global:
            return (params[s], params[s + 1])
        else:
            base = s + 2 * ell
            return (params[base], params[base + 1])

    def _get_pairz_param(self, params: qml.numpy.ndarray, ell: int) -> float:
        if self._idx_pairz is None:
            return 0.0
        s, _ = self._idx_pairz
        if self.share_global:
            return params[s]
        else:
            return params[s + ell]

    # ----------------------- main circuit -----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OVS-GH-EXJ-MGJ-Ring (refined v2) ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters, flat vector of length n_params.
                Do not reassign or modify 'params' itself; index into it to use values.
        """
        # 0) Hartree-Fock / paired reference state
        self._prepare_hf()

        # 1) Seed OV shared XY mixers (alpha/beta tied)
        if self._idx_seed is not None:
            s, e = self._idx_seed
            for k, (o, v) in enumerate(self.ov_pairs):
                theta = params[s + k]
                self._xy_same_spin(o, v, theta)

        # 2) Pre-geminal half-sweep
        if self._idx_gpre is not None and len(self.geminal_edges) > 0:
            gpre = params[self._idx_gpre] * 0.5
            self._Geminal(gpre)

        # 3) L echoed layers
        for ell in range(self.L):
            # nonlocal mixer (global angles shared or per-layer)
            mix_angles = self._get_mixer_angles(params, ell)
            if len(mix_angles) > 0:
                self._Mixer(mix_angles)

            # H_ell(+Theta/2): EXJ echo with half exchange angle
            theta_ex, chi_ex = self._get_exj_params(params, ell)
            if (len(self.ex_edges) > 0) or (len(self.nn_pairs) > 0):
                self._EXJ_echo(theta_ex * 0.5, chi_ex)

            # F_ell(+Theta): full EXJ, then MGJ echo, then Pair-Z, then SPB ring
            if (len(self.ex_edges) > 0) or (len(self.nn_pairs) > 0):
                self._EXJ_echo(theta_ex, chi_ex)

            g_mgj, chi_mgj = self._get_mgj_params(params, ell)
            if (len(self.geminal_edges) > 0) or (len(self.nn_pairs) > 0):
                self._MGJ_echo(g_mgj, chi_mgj)

            # global Pair-Z
            xi = self._get_pairz_param(params, ell)
            if self.n_spatial > 0:
                self._pairZ(xi)

            # SPB ring doubles (angles shared across layers)
            if self._idx_spb is not None and len(self.spb_pairs) > 0:
                s_spb, e_spb = self._idx_spb
                lambdas = [params[s_spb + i] for i in range(len(self.spb_pairs))]
                self._SPB_ring(lambdas)

            # H_ell(-Theta/2): EXJ echo with negative half angle
            if (len(self.ex_edges) > 0) or (len(self.nn_pairs) > 0):
                self._EXJ_echo(-theta_ex * 0.5, chi_ex)
