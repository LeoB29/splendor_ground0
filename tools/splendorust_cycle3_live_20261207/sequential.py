"""Explicit model-name rebinding of the unchanged qualified sequential rule.

The original source and calibration remain intact. Their candidate labels are
historical names for the two fixed optimizer-seed strata, not model loaders.
No new arithmetic, extra look or post-score choice is introduced here.
"""
from tools.splendorust_live4096_20261120 import sequential as qualified
from tools.splendorust_cycle3_20261206 import common as c  # cycle 3: the frozen cycle-3 root (R3)

LABEL_MAP = {'larger_r0': 'cycle3_r0', 'larger_r1': 'cycle3_r1'}  # cycle 3 (R3 plan.LABEL_MAP)
CALIBRATION = c.ROOT / 'outputs/splendorust_live4096_preparation_20261120_01/statistics/stats01.json'
CALIBRATION_SHA = 'b1f5c91570d60e3bdb6684a84d76a4515326f1b3fdc4c1022066723c0684aed6'


def specification():
    return dict(schema='cycle2_sequential_rebinding_v1',
                original_configuration=qualified.configuration(),
                label_map=LABEL_MAP, reference='cycle2_r0',
                designated_candidate='cycle3_r0', automatic_promotion=False,
                matched_search=dict(simulations=512, worlds=3, complete_seconds=120.),
                statistical_arithmetic_unchanged=True,
                fresh_disjoint_setups_per_candidate=True)


def calibration():
    c.require(c.sha(CALIBRATION) == CALIBRATION_SHA, 'Original independent statistical qualification')
    result = c.read(CALIBRATION)
    qualified.validate_calibration(result)
    return result


def analyze(pair_scores):
    original = qualified.analyze_pairs(pair_scores, calibration())
    qualified.verify_analysis(pair_scores, calibration(), original)
    return dict(schema='cycle2_sequential_result_v1', specification=specification(),
                original_numeric_proof=original, look=original['look'],
                stop=original['stop'], stop_reason=original['stop_reason'],
                classification=original['classification'], automatic_promotion=False)
