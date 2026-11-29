# Second-cycle training component

Prospective implementation only. The 25 November scientific plan adopts the
authenticated `larger_r0` tensors as initializer and teacher. EF8A is the fixed
historical assessment anchor. No fit, actual-model qualification, or new
assessment has been run by implementing this package.

The component is called by the separately reviewed native owner:

```python
run_mode(mode, plan, inputs, folder, boundary, runtime_sources)
```

`execution_v2.worker` verifies the corrected runtime sources exactly once before
calling this interface. The component requires that actual receipt. Its CLI
delegates to the same owner entry point; it does not provide an unsupervised
training route. Every return is `{"result": <inner file descriptor>}`. The native
observed exit continues to bind the outer owned result, whose payload binds the
inner result. No ownership receipt is rewritten to change that relationship.

## Frozen scientific choices

Both fits use all eligible roots from the same 4,096 new complete corrected-rule
games, without row selection. Each begins from exact adopted r0 model tensors,
a fresh AdamW state, and its fixed seed (202611071 or 202611072). The optimizer,
joint policy/value loss, mixed value target, float32 CPU execution, batch size
32, and single full pass match the scientific plan. The actual root count
determines `ceil(N/32)` updates and the true final batch size; 7,101 updates is
not hardcoded. The complete initial, penultimate, and final model/optimizer/RNG
states are retained. An exact repetition of the final update must reproduce
outputs, losses, clipped gradients, and every endpoint state bit.

The new collector's authenticated manifest/game loader supplies the only new
training data. Its corrected decoder and policy collator are imported directly.
Official complete-game outcomes and actor-oriented search Q are checked through
the original move records before entering the new raw-array cache. An independent
cache audit decodes every game again and compares every feature and target byte.
No historical data is relabelled; old model tensors are an explicit warm start.

## Mode inputs

| Mode | Exact required inputs |
| --- | --- |
| `qualification` | `collection_qualification_exit`, `engineering_games` (four ordered `{spec, document}` entries) |
| `cache_train` | `collection_acceptance`, `collection_acceptance_exit` |
| `audit_train` | `cache_manifest` |
| `fit_r0`, `fit_r1` | exactly `cache_acceptance` |
| `fit_audit_r0`, `fit_audit_r1` | exactly `cache_acceptance`, `fit_result` |
| `commit` | `records`: ordered two entries with `fit_id`, `fit_result`, `fit_audit`, `fit_exit`, `audit_exit` |
| `cache_assessment` | `collection_acceptance`, `collection_acceptance_exit`, `commitment` |
| `audit_assessment` | `cache_manifest`, `commitment` |
| `offline` | `training_cache`, `assessment_cache`, `commitment` |
| `offline_audit` | `training_cache`, `assessment_cache`, `commitment`, `offline_result` |

All input file values are authenticated `{path, bytes, sha256}` descriptors.
`training_cache` and `assessment_cache` mean independent cache-acceptance
descriptors, not raw cache manifests. The qualification exit must be the
production `execution_v2` collector `qualification` exit, whose inner result
contains the actual loader counterexamples and captured structural rows.

Qualification sends those structural rows through the production feature writer,
mapped reader, index reconstruction, and batch collator. It does not invent
terminal labels for artificial positions. The four excluded complete games
supply genuine optimizer targets. Both fixed seeds exercise batches of 32, 31,
3, and 1 and exact state replay: 16 disposable optimizer calls, zero scientific
updates. Every failed qualification output remains preserved.

## Assessment seal

The assessment manifest is not opened until both fixed endpoints, their exact
last-update replays, independent fit audits, and actual successful native-owned
exits have been committed. The commitment validates the original outer result,
inner descriptor, mode, seed, and exact input bindings. It cannot substitute a
generic successful process, choose one fit, reopen fitting after assessment, or
claim an execution succeeded from a completion file alone.
The commitment also binds the exact original collector acceptance and its actual
owned exit, training manifest, and still-unopened assessment-manifest descriptor.
A different collection or assessment population cannot borrow this release.

After release, r0, both new fits, and EF8A are evaluated on the same 256 held-out
games and the outcome-independent four-root-per-training-game panel. Reports use
equal game means, the fixed 20,000 paired whole-game bootstrap draws and seed,
and pooled 256-game assessment as the primary descriptive partition. Validation
and offline halves remain separately reported. Policy cross-entropy, teacher
entropy/KL, gap closure, mixed/terminal value errors, parameter displacement, and
value-output displacement from both anchors are retained. A saved-only audit
recomputes the reported mathematics. These results neither select a seed nor
gate the fixed live candidates.

## Qualification and integration status

Synthetic tests exercise source/shape/target/seed/parent and seal counterexamples
without constructing a model. They are preparation evidence, not actual-model
qualification. Production use still requires a reviewed complete source closure,
frozen stage allowances and corrected-source receipt, the actual collector and
trainer qualification above, and native exit validation. New checkpoint export,
live adapter qualification, and the sequential comparison are separate stages;
this package makes no live-strength or automatic-promotion claim.

Outputs are confined to `outputs/splendorust_cycle2_training_20261125_01` or the
training subdirectory of the new preparation folder. Publication is exclusive;
frozen/historical source and evidence are never edited.
