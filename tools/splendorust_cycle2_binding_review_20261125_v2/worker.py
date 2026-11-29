"""Fixed owned-worker entrypoint; independent approval still needs actual exit."""
from pathlib import Path
from tools.splendorust_cycle2_20261125 import common as c
from . import checker


def run_mode(mode, plan, inputs, folder, boundary, runtime_sources, release):
    from tools import future_training_rules_20261021 as guard
    c.require(mode in ('review', 'qualification') and runtime_sources == guard.SOURCE_HASHES,
              'Saved-only review with actual corrected startup exactly once')
    folder = Path(folder)
    request_path = folder.parent/'request.json'
    request = c.read(request_path)
    c.require(request['component'] == 'binding_review' and request['mode'] == mode and request['model'] is False
              and request['inputs'] == inputs and request['release'] == release, 'Exact owning independent-review request')
    c.require(plan['live'] == c.read(c.PLAN)['live'], 'No scientific plan substitution in review worker')
    if mode == 'qualification':
        stage = c.read(c.resolve(request['stage']))
        c.require(stage['purpose'] == 'qualification' and request['cpus'] == [8] and
                  request['local']['seconds'] <= 120, 'Excluded connector qualification has a120-second CPU8 cap')
        from . import qualification
        value = qualification.run(plan, release, inputs, boundary=boundary)
    else:
        value = checker.review(inputs, request['stage'], release, boundary=boundary)
    boundary()
    return {'result': c.publish(folder/'component_result.json', value)}
