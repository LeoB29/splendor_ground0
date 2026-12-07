"""Qualification-only runtime bindings for the cycle-3 collector copies. Nothing here edits a file.

The cycle-3 collector (tools/splendorust_cycle3_collection_20261206) publishes only under its own
PREP (.../collection) and OUT (the game-data root). A qualification run must write elsewhere, under
QUAL. ``bind_output_root`` rebinds the two module globals ``common.PREP`` and ``common.OUT`` to QUAL in
the calling process only. ``common.safe_path`` reads them at call time, so every collector write of the
process (and of its spawned decision services, which re-run the entry module as ``__mp_main__``) is
confined to QUAL.

``install_same_play`` (design 7.3, same-play mode) additionally binds the collector to cycle 2's exact
teacher in the calling process only:
  * ``common.TEACHER``/``common.WEIGHTS`` = larger_r0 and its weights (cycle 2's collector values);
  * ``schedule.DOMAIN`` = cycle 2's seed domain;
  * the collector's ``teacher`` module (imported by adapters as ``checkpoint``) is replaced by
    ``same_play_teacher``, which accepts only cycle 2's exact larger_r0 export and loads it through the
    frozen RES3 loader, as cycle 2's adapters did.
The scientific cycle-3 validation is not touched: in any process without this binding,
``common.validate_plan`` and the real ``teacher.load_candidate`` refuse larger_r0 (tests/test_binding.py).

Both functions refuse unless called from one of this package's entry modules, running as ``__main__``
or ``__mp_main__``, and unless the collector still holds its scientific values (no double binding).
"""
import sys

from tools.splendorust_cycle3_collection_20261206 import common as cc

PACKAGE = 'tools.splendorust_cycle3_qualification_20261206'
COLLECTOR = 'tools.splendorust_cycle3_collection_20261206'
QUAL = cc.ROOT / 'outputs/splendorust_cycle3_preparation_20261206_01/qualification'

SCIENTIFIC = dict(PREP=cc.ROOT / 'outputs/splendorust_cycle3_preparation_20261206_01/collection',
                  OUT=cc.ROOT / 'outputs/splendorust_cycle3_collection_20261206_01',
                  TEACHER='cycle2_r0', WEIGHTS='b1cfd8a0b8aa839dd365524d93878b467145d00b4c87adaeae79d1362ff1a323',
                  DOMAIN='splendorust_cycle3_collection_20261206_v1')

OUTPUT_ENTRIES = frozenset({PACKAGE + '.teacher_identity', PACKAGE + '.collector_cases', PACKAGE + '.same_play'})
SAME_PLAY_ENTRIES = frozenset({PACKAGE + '.same_play'})

CYCLE2_DOMAIN = 'splendorust_cycle2_collection_20261125_v1'
CYCLE2_TEACHER = 'larger_r0'
CYCLE2_WEIGHTS = '1965afb0043dfb5a49d2e18aa3f4417c3d147331336af739b3c4051c69125aeb'


def require(value, message):
    if not value:
        raise ValueError('CYCLE3_QUALIFICATION: ' + message)


def _entry(spec_name, run_name, allowed):
    require(run_name in ('__main__', '__mp_main__') and spec_name in allowed,
            'Qualification binding only from an explicit qualification entry module')


def bind_output_root(spec_name, run_name):
    _entry(spec_name, run_name, OUTPUT_ENTRIES)
    require(cc.PREP == SCIENTIFIC['PREP'] and cc.OUT == SCIENTIFIC['OUT'], 'Collector output roots still scientific (bind once)')
    cc.PREP = cc.OUT = QUAL
    return dict(binding='qualification_output_root', collector_prep=QUAL.relative_to(cc.ROOT).as_posix(),
                collector_out=QUAL.relative_to(cc.ROOT).as_posix(),
                scientific_prep=SCIENTIFIC['PREP'].relative_to(cc.ROOT).as_posix(),
                scientific_out=SCIENTIFIC['OUT'].relative_to(cc.ROOT).as_posix())


def install_same_play(spec_name, run_name):
    _entry(spec_name, run_name, SAME_PLAY_ENTRIES)
    from tools.splendorust_cycle3_collection_20261206 import schedule
    from . import same_play_teacher
    require(cc.PREP == cc.OUT == QUAL, 'Same-play binding needs the qualification output root first')
    require(cc.TEACHER == SCIENTIFIC['TEACHER'] and cc.WEIGHTS == SCIENTIFIC['WEIGHTS'] and
            schedule.DOMAIN == SCIENTIFIC['DOMAIN'], 'Collector teacher and domain still scientific (bind once)')
    package = sys.modules[COLLECTOR]
    cc.TEACHER, cc.WEIGHTS = CYCLE2_TEACHER, CYCLE2_WEIGHTS
    schedule.DOMAIN = CYCLE2_DOMAIN
    sys.modules[COLLECTOR + '.teacher'] = same_play_teacher
    package.teacher = same_play_teacher
    return dict(binding='same_play_cycle2_teacher_qualification_only', teacher_id=CYCLE2_TEACHER,
                weights_sha256=CYCLE2_WEIGHTS, domain=CYCLE2_DOMAIN,
                teacher_module=same_play_teacher.__name__, loader='tools.splendorust_live4096_resume3_20261123.checkpoint')


def state():
    """What the calling process currently binds (saved in every run record)."""
    from tools.splendorust_cycle3_collection_20261206 import schedule
    module = sys.modules.get(COLLECTOR + '.teacher')
    return dict(prep=cc.PREP.relative_to(cc.ROOT).as_posix(), out=cc.OUT.relative_to(cc.ROOT).as_posix(),
                teacher=cc.TEACHER, weights_sha256=cc.WEIGHTS, domain=schedule.DOMAIN,
                teacher_module=None if module is None else module.__name__)
