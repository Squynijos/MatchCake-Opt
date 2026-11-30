# Feature: fermionic reference backbone (PR 5, `feat/fermionic-lm`)

Part of the nanochat pipeline plan (`plans/nanochat_pipeline.md`, sections 1 "Model", 3.1, 3.7, 3.9, row 5 of
section 4 and review decision Q2). It adds `FermionicLM`, a minimal language-model backbone built with MatchCake
matchgate (non-interacting fermion) circuits. It depends on `feat/language-model` (PR 3).

**This is an optional reference backbone.** The pipeline does not depend on it: `LanguageModel` and the rest of
the pipeline are model-agnostic and unchanged by this PR. `FermionicLM` plugs in through the standard backbone
contract (`ids (B, T) -> logits (B, T, V)`) and the optional `generate_step` hook, like any user model. It is a
readable example of a fermionic LM, not a tuned or state-of-the-art model. The pipeline tests keep using the
test-only `tests/tiny_lm.py` backbones.

## Files

| File | Role |
|---|---|
| `src/matchcake_opt/modules/fermionic_lm.py` | `FermionicLM(torch.nn.Module)`: the fermionic recurrent circuit backbone. |
| `src/matchcake_opt/modules/__init__.py` | Also exports `FermionicLM`. |
| `pyproject.toml` | mypy: `matchcake`, `matchcake.operations`, `matchcake.utils.math`, `pennylane` added to the `ignore_missing_imports` overrides (no type stubs). |
| `tests/test_modules/test_fermionic_lm.py` | CPU tests: shapes, causality, agreement with a gate-by-gate MatchCake circuit, gradients, `generate_step`, a short `Trainer.fit` through `LanguageModel`. |

## Public API

```python
from matchcake_opt.modules import FermionicLM, LanguageModel

backbone = FermionicLM(
    vocab_size=tok.vocab_size,   # filled from the tokenizer by config linking (PR 4)
    n_modes=8,                   # fermionic modes (qubits / wires), >= 2
    n_layers=2,                  # embedding + mixing blocks per token
    readout="pairs",             # "pairs" (modes + mode pairs) or "modes"
    init_std=0.1,                # std of the initial mixing generators
)
logits = backbone(idx)                              # (B, T) -> (B, T, vocab_size)
logits, cache = backbone.generate_step(idx, None)   # cache: prefix SPTM (B, 2N, 2N); logits (B, vocab_size)
model = LanguageModel(backbone, optimizer=functools.partial(torch.optim.AdamW, lr=1e-2))
```

In a run config:

```yaml
model:
  class_path: matchcake_opt.modules.LanguageModel
  init_args:
    backbone:
      class_path: matchcake_opt.modules.FermionicLM
      init_args: {n_modes: 8, n_layers: 2, readout: pairs}   # vocab_size linked from the tokenizer
```

Building blocks (public methods, useful for inspection or subclassing): `mixing_sptms()`, `step_sptms(idx)`,
`prefix_sptms(idx, cache=None)`, `measure(sptms)`, `n_features`.

## Architecture

All the sequence processing happens in the fermionic circuit. The only classical parts are the token -> angles
lookup table at the input and the features -> logits linear head at the output.

```
 tokens   x_1            x_2            x_3      ...      x_t
           |              |              |                 |
     [angles table]  [angles table]  [angles table]    [angles table]      classical lookup (vocab -> L*N angles)
           |              |              |                 |
 |0..0> -- S(x_1) ------- S(x_2) ------- S(x_3) -- ... --- S(x_t) --+      matchgate circuit on N modes
                 |              |              |                    |
              measure        measure        measure              measure    NonInteractingFermionicDevice
                 |              |              |                    |       (mode / mode-pair probabilities)
              [head]         [head]         [head]               [head]     classical Linear(F -> vocab)
                 |              |              |                    |
             logits_1       logits_2       logits_3             logits_t    (predict x_2, x_3, ..., x_{t+1})

 one step:  S(x) = E_1(x) W_1  E_2(x) W_2  ...  E_L(x) W_L      (application order)
   E_l(x) = SptmAngleEmbedding(angles_l(x))   CompRxRx rotations on mode pairs (0,1), (2,3), ...   token-dependent
   W_l    = SPTM exp(h_l - h_l^T)              trainable, mixes all 2N Majorana modes, shared by all positions
```

- **Causality**: the logits at position `t` come from the circuit `S(x_1) ... S(x_t)` applied to the vacuum, so
  they cannot depend on later tokens (tested exactly, and by construction).
- **Execution**: each step is an SPTM (the `2N x 2N` real orthogonal single-particle transition matrix of the
  step's matchgate circuit). The prefix SPTMs are composed with MatchCake's `fermionic_operator_matmul`, the same
  contraction the device does for consecutive gates, in a loop over `T`. All `B * T` prefix circuits are then
  measured in one batched `NonInteractingFermionicDevice` execution (`BasisState(0...0)` followed by a batched
  `SingleParticleTransitionMatrixOperation`). A test checks that this matches applying every gate one by one on a
  MatchCake device.
- **Readout**: `"modes"` gives the occupation probability of each mode (`N` features). `"pairs"` adds the joint
  probabilities of the 4 outcomes of every pair of modes (`N + 4 N (N - 1) / 2` features, 120 at `N = 8`), as the
  `NIFCNN` tutorial model does for its couplings.
- **Generation**: `generate_step` keeps the prefix SPTM as cache, so each new token costs one step plus one
  measurement, and `LanguageModel.generate` uses it automatically (`use_cache=False` gives the same tokens).

## Design choices

- **Fermionic recurrent circuit** (option A of the design review): the user asked that no classical sequence
  modelling be used. The other options reviewed were a fixed-window circuit (a quantum n-gram, context limited
  and wires growing with the window) and a classical causal mixer feeding a position-wise circuit (sequence
  modelling done classically, rejected).
- **Data re-uploading**: the token angles are applied in each of the `n_layers` blocks, interleaved with trainable
  mixing SPTMs. A single embedding followed by one orthogonal mixing would be much less expressive.
- **Mixing as a full SPTM** `exp(h - h^T)` with a learned upper triangle (`N (2N - 1)` parameters per layer), the
  same construction as the `NIFCNN` tutorial model. It is always a valid matchgate circuit (special orthogonal).
- **Angles**: `2 * (n_modes // 2)` per block. `SptmAngleEmbedding` acts on the pairs `(0, 1), (2, 3), ...`, so for
  odd `n_modes` the last mode is only reached through the mixing layers.
- **Real float32 SPTMs**: matchgate SPTMs are real orthogonal, so the composed prefixes are kept as real tensors
  (MatchCake can return complex ones, whose imaginary part is zero here). Probabilities come back from the device
  in float64 and are cast to the head's dtype.
- **Pair readout by default**: with only `N` occupation features the logits would have rank at most `N`, which
  is a strong bottleneck. The pair probabilities stay cheap and use the same MatchCake call.
- **Device is not a module**: the `NonInteractingFermionicDevice` is a plain attribute, so it is not in the
  `state_dict`. It is re-run with `reset=True` on every call and gets its tensors (and their device) from the
  inputs.
- **No pipeline changes**: nothing in `LanguageModel`, data or optimizer code knows about this backbone.

## Running the checks

```bash
uv run pytest tests/test_modules/test_fermionic_lm.py   # about 20 s, mostly imports; the tests themselves < 1 s
uv run pytest                                           # full suite
uv run black --check src tests
uv run isort --check-only src tests
uv run mypy src
```

The tests use tiny settings (`vocab_size=8`, `n_modes` 2 to 4, `T = 6`). The training test fits a repeated
8-token cycle for 30 AdamW steps and checks that the loss is at least halved.

## Limitations

- **Expressivity**: the state is a fermionic Gaussian state and every step is an orthogonal rotation, so the
  dynamics are linear and norm-preserving: no forgetting or gating, and the only nonlinearities are the
  token -> angles lookup and the (quadratic) measurement. Context capacity is bounded by the `O(N^2)` correlations
  of an `N`-mode Gaussian state.
- **Cost**: the prefix composition is a sequential loop over `T` (`B * T` matrix products of size `2N`), and the
  measurement is about `B * T * (N + N^2 / 2)` small Pfaffian-type evaluations for `"pairs"`. A parallel (log-depth)
  prefix scan would remove the loop; not done to keep the code minimal. Fine for small `seq_len` / `n_modes`, not
  tuned for speed on GPU.
- **No hyperparameter study**: the defaults (`n_modes=8`, `n_layers=2`) are small reference values, not tuned.
- The `"pairs"` readout grows as `O(N^2)` features; very large `n_modes` would need a different readout (e.g. a
  subset of pairs or Majorana correlators).
- No `num_flops_per_token` or `param_groups` hook (both optional in the contract).
- Not exercised on GPU / DDP in the tests (CPU only, like the rest of the suite).
