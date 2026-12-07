"""Same-play mode teacher (design 7.3): cycle 2's exact larger_r0 export through the frozen RES3 loader.

QUALIFICATION ONLY. binding.install_same_play puts this module in place of the cycle-3 collector's
``teacher`` module, in a same-play qualification process only. It has the same entry point as
teacher.load_candidate and returns the same shape, ``(model, manifest)``.

Steps, in order (a refusal names its step):
  1. the collector constants are the same-play values (binding installed);
  2. the item is exactly cycle 2's collector teacher export manifest descriptor;
  3. the frozen RES3 loader (tools/splendorust_live4096_resume3_20261123/checkpoint.py) loads it, exactly as
     cycle 2's adapters.py:101/183 did;
  4. the loaded manifest names larger_r0 and the restored weights digest is larger_r0's; eval mode.
"""
from tools.splendorust_cycle3_collection_20261206 import common as cc

QUALIFICATION_ONLY = True
MODEL_ID = 'larger_r0'
WEIGHTS = '1965afb0043dfb5a49d2e18aa3f4417c3d147331336af739b3c4051c69125aeb'
# Cycle 2's collector teacher (saved engineering game headers, teacher.export_manifest).
EXPORT_MANIFEST = dict(
    bytes=4589,
    path='outputs/splendorust_live4096_preparation_20261120_02/checkpoints/larger_r0/'
         '1965afb0043dfb5a49d2e18aa3f4417c3d147331336af739b3c4051c69125aeb/checkpoint_manifest.json',
    sha256='98c0cb03809798401d0536fc55bae1e56b0816e67065e8635ad05ee070691c76')


class SamePlayRefusal(ValueError):
    def __init__(self, step, message):
        super().__init__(f'SAME_PLAY_TEACHER step {step}: {message}')
        self.step = step


def _require(step, value, message):
    if not value:
        raise SamePlayRefusal(step, message)


def load_candidate(item, *, boundary=lambda: None):
    _require(1, cc.TEACHER == MODEL_ID and cc.WEIGHTS == WEIGHTS, 'Same-play collector constants installed')
    _require(2, type(item) is dict and item == EXPORT_MANIFEST, "Exact cycle 2 collector teacher export descriptor")
    from tools.splendorust_live4096_resume3_20261123 import checkpoint
    model, manifest = checkpoint.load_candidate(item, boundary=boundary)
    from tools.splendorust_selfplay_pilot_resume2_20261103 import training as architecture
    _require(4, manifest['model_id'] == MODEL_ID and checkpoint.WEIGHTS[MODEL_ID] == WEIGHTS and
             architecture.state_digest(model) == WEIGHTS and model.training is False, 'Exact loaded larger_r0')
    return model, manifest
