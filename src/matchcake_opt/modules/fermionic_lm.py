"""
Minimal fermionic language-model backbone built with MatchCake (reference example, optional).

The pipeline (:class:`~matchcake_opt.modules.LanguageModel`) does not depend on this module: it is one backbone
among others, plugged in through the standard contract (``forward(ids)`` -> sampled next tokens,
``forward_train(ids, targets)`` -> log-probabilities of the targets) and the optional ``generate_step`` /
``measure_last`` hooks.
"""

import math
from typing import Optional, Tuple

import numpy as np
import pennylane as qml
import torch
from matchcake import NonInteractingFermionicDevice, utils
from matchcake.operations import (
    SingleParticleTransitionMatrixOperation,
    SptmAngleEmbedding,
)
from matchcake.utils.math import fermionic_operator_matmul


def paired_state_probabilities(
    device: NonInteractingFermionicDevice, target_bits: np.ndarray, wires: np.ndarray
) -> torch.Tensor:
    """
    Probability of ONE bit string per circuit: ``p[i] = P(bits target_bits[i] on wires | circuit i)``, for the
    ``N`` circuits currently applied (batched) on ``device``, starting from the vacuum ``|0...0>``.

    ``device.get_states_probability`` scores every target against every circuit (``N x N`` Pfaffians); this builds
    the same observables from the device's lookup table but only for the pairs (circuit ``i``, target ``i``), so the
    cost is ``N`` Pfaffians of size ``2 * len(wires)``. The result is differentiable (torch).

    It uses internals of MatchCake's ``NonInteractingFermionicLookupTable`` (written against MatchCake 0.2.2); the
    tests compare it with ``get_states_probability``.

    :param device: A MatchCake device on which the batched circuits were just applied.
    :param target_bits: ``(N, len(wires))`` array of 0 / 1, the bit string to score for each circuit.
    :param wires: The measured wires (the other wires are not measured: marginal probability).
    :return: ``(N,)`` real probabilities.
    """
    lookup_table = device.lookup_table
    system_state, targets, target_wires, _ = lookup_table._setup_inputs(
        device.binary_state, target_bits, np.broadcast_to(wires, target_bits.shape)
    )
    bra, ket = lookup_table._get_bra_ket_indexes(system_state, targets)
    lt_indexes = lookup_table._get_lt_indexes(targets, ket)
    majorana = lookup_table._get_majorana_indexes(target_wires, bra, ket)
    size = majorana.shape[-1]
    upper = np.stack(np.triu_indices(size, k=1))
    rows, cols = majorana[..., upper[0]], majorana[..., upper[1]]
    pairs = np.stack((lt_indexes[..., upper[0]], lt_indexes[..., upper[1]]), axis=-1)
    pairs_1d = utils.math.convert_2d_to_1d_indexes(pairs.reshape(-1, 2), n_rows=3)
    unique_1d = np.fromiter(set(pairs_1d), dtype=int)
    items = lookup_table._compute_stack_and_pad_items(
        utils.math.convert_1d_to_2d_indexes(unique_1d, n_rows=3), close_p_bar=False
    )
    lookup_table.close_p_bar()
    items = items.reshape(items.shape[0], -1, *items.shape[-2:])  # (n_unique, n_circuits, ., .)
    item_index = lookup_table._extend_unique_indexes_to_all_indexes(pairs_1d.reshape(*pairs.shape[:-1]), unique_1d)
    n = targets.shape[0]
    circuit = np.arange(n)[:, None]
    values = items[item_index, circuit, rows, cols]  # (N, n_pairs)
    obs = torch.zeros((n, size, size), dtype=values.dtype, device=values.device)
    obs[:, upper[0], upper[1]] = values
    obs = obs - obs.transpose(-1, -2)
    return torch.real(utils.pfaffian(obs, method=device.pfaffian_method))


class FermionicLM(torch.nn.Module):
    r"""
    Fermionic recurrent circuit: a non-interacting fermion (matchgate) circuit read token by token from left to
    right, whose measurement IS the next token.

    **Tokens are bit strings.** ``vocab_size`` must be a power of two, ``2 ** k``: token id ``v`` is its ``k``-bit
    binary writing (most significant bit first), measured on the first ``k`` modes. ``n_extra_modes`` (at least 1)
    more modes are part of the circuit but not measured: a matchgate circuit started from ``|0...0>`` conserves
    parity, so on its own it could only reach half of the bit strings; with an extra mode the marginal on the ``k``
    token modes can reach all ``2 ** k`` of them. The probabilities of the ``2 ** k`` tokens are Born probabilities
    and therefore sum to 1 exactly: no output layer, no normalization.

    Each token ``x`` is one *step* of the circuit, made of ``n_layers`` blocks::

        S(x) = E_1(x) W_1  E_2(x) W_2  ...  E_L(x) W_L        (in application order)

    - ``E_l(x)``: token-dependent angle embedding (MatchCake ``SptmAngleEmbedding``) whose angles come from a learned
      table ``vocab_size -> n_layers * angles`` (the only classical part).
    - ``W_l = exp(h_l - h_l^T)``: trainable single-particle transition matrix (SPTM) mixing all the modes.

    Position ``t`` is the circuit ``S(x_1) ... S(x_t)`` applied to the vacuum: all the context processing happens
    in the fermionic circuit and position ``t`` only sees the tokens ``x_1 .. x_t`` (causal by construction).

    - ``forward(ids)``: measures the circuit of the last position to draw a token, bit after bit (chain rule of the
      marginal probabilities), with torch's random generator.
    - ``forward_train(ids, targets)``: ``log P(targets[b, t] | ids[b, :t+1])`` for every position, one Pfaffian
      each (:func:`paired_state_probabilities`).
    - ``measure_last(targets)``: the same log-probabilities for other targets, on the circuits of the last
      ``forward_train`` call, without rebuilding them (used to score several candidate answers of one prompt).
    - ``generate_step(idx, cache)``: incremental generation, the cache is the prefix SPTM.

    :param vocab_size: Size of the vocabulary (filled from the tokenizer by the run config); a power of two.
    :param n_extra_modes: Unmeasured modes added to the ``log2(vocab_size)`` token modes (at least 1).
    :param n_layers: Number of embedding + mixing blocks per token.
    :param init_std: Standard deviation of the initial mixing generators ``h_l``.
    """

    def __init__(self, vocab_size: int, n_extra_modes: int = 1, n_layers: int = 2, init_std: float = 0.1):
        super().__init__()
        if vocab_size < 2 or vocab_size & (vocab_size - 1):
            raise ValueError(
                f"vocab_size must be a power of two (each token is a bit string of the token modes), got {vocab_size}."
            )
        if n_extra_modes < 1:
            raise ValueError(
                f"n_extra_modes must be >= 1 (parity conservation hides half of the bit strings), got {n_extra_modes}."
            )
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}.")
        self.vocab_size = vocab_size
        self.n_token_modes = int(math.log2(vocab_size))
        self.n_extra_modes = n_extra_modes
        self.n_modes = self.n_token_modes + n_extra_modes
        self.n_layers = n_layers

        self.q_device = NonInteractingFermionicDevice(
            wires=self.n_modes, r_dtype=torch.float32, c_dtype=torch.cfloat, show_progress=False
        )
        self._triu = np.triu_indices(2 * self.n_modes, k=1)
        self._token_wires = np.arange(self.n_token_modes)
        powers = 2 ** np.arange(self.n_token_modes - 1, -1, -1)
        self._token_bits = (np.arange(vocab_size)[:, None] // powers) % 2  # (vocab_size, k), MSB first
        self._powers = powers

        # One angle per mode of the pairs (0, 1), (2, 3), ...: the last mode of an odd n_modes has no pair.
        self.n_angles = 2 * (self.n_modes // 2)
        self.token_angles = torch.nn.Embedding(vocab_size, n_layers * self.n_angles)
        self.mixing_generators = torch.nn.Parameter(init_std * torch.randn(n_layers, self._triu[0].size))

        self._last_shape: Optional[Tuple[int, int]] = None
        """(B, T) of the circuits currently applied on the device (set by apply_circuits, read by measure_last)."""

    @property
    def wires(self):
        return self.q_device.wires

    # ------------------------------------------------------------------ circuit

    def mixing_sptms(self) -> torch.Tensor:
        """Trainable mixing SPTMs ``W_l = exp(h_l - h_l^T)``, shape ``(n_layers, 2 n_modes, 2 n_modes)``."""
        size = 2 * self.n_modes
        h = self.mixing_generators.new_zeros(self.n_layers, size, size)
        h[:, self._triu[0], self._triu[1]] = self.mixing_generators
        return torch.matrix_exp(h - h.mT)

    def step_sptms(self, idx: torch.Tensor) -> torch.Tensor:
        """SPTM of one circuit step ``S(x)`` per token: ids ``(...)`` -> ``(..., 2 n_modes, 2 n_modes)``."""
        angles = self.token_angles(idx.reshape(-1)).view(-1, self.n_layers, self.n_angles)
        mixing = self.mixing_sptms()
        sptm: Optional[torch.Tensor] = None
        for layer in range(self.n_layers):
            ops = SptmAngleEmbedding(angles[:, layer], wires=self.wires).decomposition()
            for op in ops:
                sptm = self._compose(sptm, op.pad(self.wires).matrix())
            sptm = self._compose(sptm, mixing[layer])
        assert sptm is not None
        sptm = sptm.expand(angles.shape[0], -1, -1)
        return sptm.reshape(*idx.shape, *sptm.shape[-2:])

    @staticmethod
    def _compose(previous: Optional[torch.Tensor], new: torch.Tensor) -> torch.Tensor:
        """SPTM of ``previous`` followed by ``new``, with MatchCake's composition convention."""
        # Matchgate SPTMs are real orthogonal matrices; MatchCake may hand them over as complex tensors.
        new = new.real if torch.is_complex(new) else new
        if previous is None:
            return new
        return fermionic_operator_matmul(previous, new.to(previous.dtype), operator="einsum")

    def prefix_sptms(self, idx: torch.Tensor, cache: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        SPTMs of the circuits ``S(x_1) ... S(x_t)`` for every position: ids ``(B, T)`` -> ``(B, T, 2N, 2N)``.

        :param cache: SPTM ``(B, 2N, 2N)`` of the tokens before ``idx`` (the circuit continues from it).
        """
        steps = self.step_sptms(idx)
        prefixes = []
        current = cache
        for t in range(idx.shape[1]):
            current = self._compose(current, steps[:, t])
            prefixes.append(current)
        return torch.stack(prefixes, dim=1)

    def apply_circuits(self, sptms: torch.Tensor) -> None:
        """Apply the circuits ``sptms`` ``(B, T, 2N, 2N)`` to the vacuum on the device (one batched execution)."""
        flat = sptms.reshape(-1, *sptms.shape[-2:])

        def circuit():
            yield qml.BasisState(np.zeros(self.n_modes, dtype=int), wires=self.wires)
            yield SingleParticleTransitionMatrixOperation(flat, wires=self.wires)

        self.q_device.execute_generator(circuit(), reset=True)
        self._last_shape = (int(sptms.shape[0]), int(sptms.shape[1]))

    # ------------------------------------------------------------------ measurements of the applied circuits

    def token_probabilities(self, targets: torch.Tensor) -> torch.Tensor:
        """``P(targets)`` for the applied circuits: ``targets`` has the shape (B, T) of the applied circuits."""
        bits = self._token_bits[targets.reshape(-1).cpu().numpy()]
        return paired_state_probabilities(self.q_device, bits, self._token_wires).reshape(targets.shape)

    def sample_tokens(self) -> torch.Tensor:
        """
        One token per applied circuit ``(B, T)``, drawn bit after bit from the Born distribution of the token modes:
        ``P(bit j = 1 | bits < j) = P(bits <= j) / P(bits < j)``, marginal probabilities on the first ``j + 1``
        token modes. Uses torch's random generator.
        """
        assert self._last_shape is not None
        n = self._last_shape[0] * self._last_shape[1]
        bits = np.zeros((n, 0), dtype=int)
        prefix_prob = torch.ones(n, dtype=torch.float64)
        with torch.no_grad():
            for j in range(self.n_token_modes):
                with_one = np.concatenate([bits, np.ones((n, 1), dtype=int)], axis=1)
                p_one = paired_state_probabilities(self.q_device, with_one, self._token_wires[: j + 1])
                p_one = p_one.detach().cpu().to(torch.float64).clamp(min=0.0)
                conditional = (p_one / prefix_prob.clamp(min=1e-300)).clamp(0.0, 1.0)
                bit = (torch.rand(n, dtype=torch.float64) < conditional).numpy().astype(int)
                prefix_prob = torch.where(torch.as_tensor(bit, dtype=torch.bool), p_one, prefix_prob - p_one)
                bits = np.concatenate([bits, bit[:, None]], axis=1)
        tokens = torch.as_tensor(bits @ self._powers, dtype=torch.long)
        return tokens.reshape(self._last_shape)

    # ------------------------------------------------------------------ contract

    @staticmethod
    def _check_ids(idx: torch.Tensor) -> None:
        if idx.ndim != 2:
            raise ValueError(f"idx must have shape (B, T), got {tuple(idx.shape)}.")

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Generation: one token sampled after the last position of every row, ``(B,)``."""
        self._check_ids(idx)
        self.apply_circuits(self.prefix_sptms(idx)[:, -1:])
        return self.sample_tokens()[:, -1].to(idx.device)

    def forward_train(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Training / evaluation: ``log P(targets | prefix)`` for every position, ``(B, T)``."""
        self._check_ids(idx)
        if targets.shape != idx.shape:
            raise ValueError(f"targets must have the shape of idx {tuple(idx.shape)}, got {tuple(targets.shape)}.")
        self.apply_circuits(self.prefix_sptms(idx))
        return self._log_probabilities(targets)

    def _log_probabilities(self, targets: torch.Tensor) -> torch.Tensor:
        return torch.log(self.token_probabilities(targets).clamp(min=1e-30)).float()

    def measure_last(self, targets: torch.Tensor) -> torch.Tensor:
        """
        Optional ``LanguageModel`` hook: the log-probabilities of other ``targets`` (the shape of that call's
        ``ids``) on the circuits of the last ``forward_train`` call, measured again without rebuilding them.
        """
        if self._last_shape is None:
            raise RuntimeError("measure_last needs a forward_train call first (it re-measures that call's circuits).")
        if tuple(targets.shape) != self._last_shape:
            raise ValueError(
                f"targets must have the shape {self._last_shape} of the last forward_train call, "
                f"got {tuple(targets.shape)}."
            )
        return self._log_probabilities(targets)

    def generate_step(self, idx: torch.Tensor, cache: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Incremental decoding (optional ``LanguageModel`` hook): the cache is the prefix SPTM ``(B, 2N, 2N)``.

        :return: The sampled next tokens ``(B,)`` and the new cache.
        """
        last = self.prefix_sptms(idx, cache)[:, -1]
        self.apply_circuits(last[:, None])
        return self.sample_tokens()[:, -1].to(idx.device), last
