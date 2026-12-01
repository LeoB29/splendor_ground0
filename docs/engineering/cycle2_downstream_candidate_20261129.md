# Cycle 2 downstream candidate, 29 November 2026

The candidate starts at `tools/splendorust_cycle2_downstream_20261129`. Its training, live and binding-review packages carry the suffix `downstream_20261129`. The running c157 collector and its waiting coordinator still use their frozen sources.

## Changes for review

- Compare `database.py` with `splendorust_future_pause_20261122/coordinator.py`. Both database creation and reopening install the 300-second SQLite busy handler at connection time. Transactions, WAL durability, response timestamps, move clocks and terminal transitions retain their existing code. The timeout applies to database contention. A blocked OS write can take longer.
- Compare `cleanup.py` and the live package's `ownership.py` and `control.py`. Both direct Job observations and supervisors use the November 28 bounded retry. Forced cleanup spends a single budget across lane proofs and joins. The original process accounting and exit-code predicates still apply. Collection's standalone service abort implementation remains in the frozen collector.
- The training executor still invokes the corrected-source startup guard. Training receipts point to the candidate executor, while receipts from the c157 collection and the earlier live qualification recovery are authenticated with their original validators. The live driver retains the endpoint qualification and audit before play.
- The candidate binding checker follows the same reconstruction as the frozen checker, with the candidate training validator, live executor descriptor and reviewed source inventory. It must receive independent qualification and approval before production. Engineering test results cannot approve a stage.

## Sequence for the advisor and operator

1. Review the candidate sources, test receipts and the two unsigned training contracts in `outputs/splendorust_cycle2_preparation_20261125_01/downstream_20261129_01/training`. Verify hashes against the working files. Qualify the actual candidate trainer on the excluded engineering inputs under the original release. The engineering test suite exercises the captured corrected-rule cases through the real training loader.
2. After external approval of the training stage, `prepare.binding_contract(training_stage)` builds the immutable live-binding template, extended inventory and unsigned checker contract. Review the checker, including its positive and rejection cases. Descriptor arguments use the existing path, byte count and SHA-256 format.
3. `prepare.queue_contract(training_stage, training_exit, binding_stage)` builds the unsigned queue contract from these reviewed stages and the actual candidate qualification exit. The candidate is tied to the exact 29 November predecessor request. Review this contract before the operational handover.
4. Recheck the waiting predecessor on the host. If it has crossed collection acceptance, written an intent or created a downstream destination, stop the handover. For planned retirement, the old observer must remain alive to witness its specific coordinator exit, record complete Job cleanup and then exit itself. Retain these receipts. Both identity and creation time matter. The collector has separate ownership.
5. Only the operator launches the reviewed successor, from a terminal qualified for detached launches. Its admission rereads the predecessor evidence, checks absence of the exact old processes and checks all old destinations. Its new fixed destination prevents a second queue request. The c157 collection must pass final acceptance before training. Future model-specific binding review is still part of the normal workflow.

The preparation functions publish unsigned contracts exclusively to new paths. The tests use disposable data and are distinguishable from scientific runs. No test output is a scientific result, retirement instruction or launch authorization.
