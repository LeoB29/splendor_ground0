"""Optional same-training check (design C.2 step 5, F4): TR3's numerics under cycle-2 constants on cycle 2's saved fit.

Engineering evidence only: not part of any stage, never a scientific input. Run only after the collection acceptance
and render (TR3 must exist at its forced path), on CPU 0, with about 2.5 GB of RAM (the cycle-2 training index is
loaded whole). It checks the corrected-rules sources first (AGENTS.md: including fit-only jobs) and writes only under
P3/training/same_training01 (TR3's PREPARATION root).
(a) TR3 fit.prepare_order rebuilds cycle 2's fit_r0 order.u32le byte for byte (cycle-2 STUDY, fit id and seed bound
    in this harness only), and TR3 fit.load_order accepts cycle 2's order record;
(b) TR3 fit.restore_checkpoint restores cycle 2's penultimate checkpoint (step 7110), replays the final update 7111 on
    the same 5 roots, and requires numeric.compare_update against updates/007111.json and the final tree_sha256.
The cycle-2 constants are set on TR3's common module only inside the harness context and restored afterwards.

CLI (after the acceptance; from the user's Terminal tab):
  python -B -m tools.splendorust_cycle3_training_stage_20261206.same_training run [--folder training/same_training01]
"""
from contextlib import contextmanager
import importlib
import sys

from . import bridge

FOLDER = 'training/same_training01'                   # under P3 (TR3 PREPARATION)
CYCLE2_FIT = (bridge.PREP2 + 'training/downstream_c201_01/scientific_driver/phases/fit_r0/worker/fit_result.json')
SCHEMA = 'cycle3_same_training_check_v1'
CYCLE2 = dict(
    STUDY='splendorust_cycle2_20261125_v1',
    FIT_IDS=('cycle2_r0', 'cycle2_r1'),
    SEEDS=(202611071, 202611072),
    PARENT_WEIGHTS=bridge.OLD_WEIGHTS,
    PARENT_CHECKPOINT=dict(path='outputs/splendorust_training4096_20261120_01/jobs/larger_r0/worker/checkpoints/7101/checkpoint.pt',
                           bytes=57480232, sha256='8cbd1eafa6742a52474eb777dd0365e7092ec4cc7b36ea41e949808a20f598a0'),
    PARENT_EXPORT=dict(path='outputs/splendorust_live4096_preparation_20261120_02/checkpoints/larger_r0/'
                            + bridge.OLD_WEIGHTS + '/checkpoint_manifest.json',
                       bytes=4589, sha256='98c0cb03809798401d0536fc55bae1e56b0816e67065e8635ad05ee070691c76'),
    INITIALIZATION='adopted_larger_r0_model_only_fresh_AdamW_and_seeded_RNG',
)
STEP_KEYS = ('checkpoint_step', 'record_presentations', 'weights_sha256', 'group_sha256')


def modules():
    from tools.splendorust_cycle3_20261206 import common as r3
    r3.require((r3.ROOT / bridge.PACKAGE / '__init__.py').is_file(), 'TR3 is rendered (cli render) first')
    return {name: importlib.import_module(bridge.MODULE + '.' + name) for name in ('common', 'corpus', 'fit')}


@contextmanager
def cycle2_constants(common):
    saved = {key: getattr(common, key) for key in CYCLE2}
    try:
        for key, value in CYCLE2.items():
            setattr(common, key, value)
        yield
    finally:
        for key, value in saved.items():
            setattr(common, key, value)


def run(*, folder=None, fit_result=CYCLE2_FIT, cpu=0):
    from tools import future_training_rules_20261021 as guard
    import psutil
    runtime_sources = guard.verify_runtime_sources()
    psutil.Process().cpu_affinity([cpu])
    m = modules()
    c, corpus, fit = m['common'], m['corpus'], m['fit']
    from tools.splendorust_cycle3_20261206 import common as r3
    out = r3.PREP / (folder or FOLDER)
    c.require(not out.exists(), 'Fresh same-training folder')
    runtime = fit.configure_runtime()
    with cycle2_constants(c):
        item = c.artifact(c.ROOT / fit_result)
        result = c.read_bound(item)
        c.require(result['schema'] == 'cycle2_fit_result_v1' and result['fit_id'] == 'cycle2_r0', 'Cycle-2 fit_r0 result')
        dataset = corpus.Dataset(result['corpus_acceptance'])
        dims = c.dimensions(len(dataset))
        # (a) the order
        order, order_item = fit.prepare_order(dataset.index, 'cycle2_r0', out / 'order')
        original = c.read_bound(result['order'])
        rebuilt = c.read_bound(order_item)
        c.require(c.resolve(original['order']).read_bytes() == c.resolve(rebuilt['order']).read_bytes(),
                  "TR3 rebuilds cycle 2's order.u32le byte for byte")
        loaded, _ = fit.load_order(result['order'], dataset.index, 'cycle2_r0')
        c.require(loaded == order, "TR3 load_order accepts cycle 2's order record")
        # (b) restore the penultimate checkpoint and replay the final update
        before = result['checkpoints'][str(dims['steps'] - 1)]
        model, opt, _ = fit.restore_checkpoint(before)
        indices = order[(dims['steps'] - 1) * 32:]
        actual = fit.recorded_step(model, opt, dataset.collate(indices), 'joint')
        expected = c.read_bound(result['updates'][-1])
        fit.numeric.compare_update(actual, {k: v for k, v in expected.items() if k not in ('step', 'indices', 'source_digest')})
        endpoint = c.read_bound(result['endpoint'])
        meta = {k: v for k, v in endpoint['metadata'].items() if k not in STEP_KEYS}
        replayed = fit.save_checkpoint(model, opt, dims['steps'], meta, out / 'replay')
        tree = c.read_bound(replayed)['tree_sha256']
        c.require(tree == endpoint['tree_sha256'], 'Exact final model/AdamW/RNG bits')
        record = dict(schema=SCHEMA, status='passed', evidence='engineering_only_not_scientific',
                      runtime_sources=runtime_sources, runtime=runtime, cycle2_fit_result=item,
                      constants={k: v for k, v in CYCLE2.items()}, rows=dims['rows'], steps=dims['steps'],
                      order=order_item, order_byte_equal=True, replay_from=before, replayed_checkpoint=replayed,
                      update_equal=True, tree_sha256=tree, tr3=bridge.summary(bridge.verify(r3.ROOT, frozen=False))['rendered_sha256'])
    return c.save(out / 'same_training.json', record)


def main(argv):
    from tools import future_training_rules_20261021 as guard
    guard.verify_runtime_sources()
    if argv[:1] == ['run'] and len(argv) in (1, 3) and (len(argv) == 1 or argv[1] == '--folder'):
        import json
        print(json.dumps(run(folder=None if len(argv) == 1 else argv[2]), indent=1))
        return 0
    print('usage: python -B -m tools.splendorust_cycle3_training_stage_20261206.same_training run [--folder F]',
          file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
