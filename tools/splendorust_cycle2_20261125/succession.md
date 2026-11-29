# Prospective normal-pass succession

This separate source queues exactly the already authorized cycle. It does not
retry a move, phase, game, fit or launch, select a seed, promote a model, or start
another cycle. Existing collection, training and live owners remain unchanged.

`succession_launch.prepare_driver(root, stage_item, release, configuration)`
prepares the new coordinator request. `succession_launch.launch(request_item)`
uses the existing suspended native launch and before-work release handshake.
Neither call is made by preparing or importing these files.

The configuration schema is `cycle2_succession_configuration_v1`, with these
exact fields:

- `global_plan`: the original frozen scientific plan descriptor.
- `collection_request`: the exact scientific collection driver request.
- `training_stage`: the reviewed, frozen scientific trainer-v3 stage.
- `training_qualification_exit`: the completed actual trainer qualification.
- `clone_request`: the exact excluded live clone-qualification driver request.
- `binding_template` and `binding_stage`: separately reviewed future-binding
  template and frozen independent checker stage.
- `folders`: exactly `training_driver`, `live_prepared`, `live_review`, and
  `live_driver`, each a distinct canonical workspace-relative destination.
- `poll_seconds`: exactly 15.
- `schema`: the schema above.

The coordinator stage is an independently reviewed `cycle2_stage_freeze_v1`
with purpose `scientific`, no component modes, driver operation `succession`,
the complete source/runtime closure, and `succession_configuration` equal to
that exact configuration descriptor. Its duration and both origins are the
original full-cycle duration and original clock origins, not a new allowance.
The original boot binding remains mandatory. Training/live retain their own
unchanged reviewed 48-hour/168-hour phase caps, clipped by the original global
and model deadlines.

Progression requires actual collection owner closure and exact acceptance;
the actually qualified trainer implementation; both fixed committed endpoints
and final offline audit; actual accepted clone qualification; deterministic
real-endpoint exports; and an actual independently owned binding-checker exit.
Only the checker’s exact contract approval plus its native exit envelope can
release the future live stage. The coordinator creates the candidate; the
separately authored checker reconstructs and verifies it. It cannot substitute
a clone approval or approve itself. A paused stage returns `paused` with
`explicit_resume_required=true`. A failed or ambiguous launch preserves its
intent and ends progression. There is no automatic continuation entrypoint.

The coordinator-only Job has queried flags `KILL_ON_JOB_CLOSE | BREAKAWAY_OK`
(`0x2800`), never silent breakaway. This permits the existing training/live
native launchers to create their independent owners. Its native proof covers
only the coordinator and synchronous owned checker workers. Every delegated
driver has a separate immutable intent, launch receipt, actual native closure,
and exact absence check. Success requires an exhaustive delegation inventory.
If the coordinator fails, separately owned work is explicitly disclosed as
pending or completed; its cleanup is never claimed by the coordinator Job.
No directly observed final observer exit code is invented.

The excluded `succession_fixture` operation admits only a reviewed
`cycle2_succession_fixture_v1` configuration and a nested live launcher fixture
stage with fixture-only modes. It exercises the same native breakaway,
independent ownership and result-projection path, with no models or games.
Its local cap is at most 120 seconds. Actual success and intentional failure
checks are required before production queuing; synthetic tests alone do not
qualify native delegation.

Development attempts and full source snapshots are retained beneath
`outputs/splendorust_cycle2_preparation_20261125_01/succession/`. No existing
scientific source, freeze, evidence, model or process is changed by this work.
