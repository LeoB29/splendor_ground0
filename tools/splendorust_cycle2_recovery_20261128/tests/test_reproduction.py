from copy import deepcopy
from unittest.mock import patch

import pytest

from tools.splendorust_cycle2_20261125 import execution_v4 as ex, reproduction_20261128 as r
from tools.splendorust_cycle2_collection_20261125_v3.common import read_artifact


@pytest.fixture(scope='module')
def origin():
    record=r.contract()
    return record,r.validate_origin(record)


@pytest.fixture(scope='module')
def saved_game():
    diagnostic=ex.read_bound(r.c.read(r.PREP/'recovery_disposition.json')['diagnostic'])
    return ex.read_bound(diagnostic['games'][0])


@pytest.mark.parametrize('field',r.FIELDS)
def test_saved_compressed_ply_and_mismatch(saved_game,field):
    row=read_artifact(saved_game['rows'][0])
    r.compare_rows(row,deepcopy(row))
    with pytest.raises(ValueError,match='mismatch'):
        r.compare_rows(row,{**row,field:[{'changed':field}]})


def test_accepted_prefix_is_ordered(origin):
    record,prior=origin
    assert len(r.accepted_prefix(record,prior))==137
    with pytest.raises(ValueError):
        r.accepted_prefix(dict(record,prefix=list(reversed(record['prefix']))),prior)


def test_scope_cannot_be_extended(origin):
    record,_=origin
    with pytest.raises(ValueError):
        r.validate_origin(dict(record,scientific_attempts=2))


def test_no_comparison_against_original_directory():
    with pytest.raises(ValueError):
        r.compare_batch(r.ORIGINAL,lambda:None)


def test_shifted_clock_rejected(origin):
    from tools.splendorust_cycle2_20261125 import launch_recovery_20261128 as launch
    record,prior=origin
    contract={'contract':'test'}
    stage=dict(purpose='scientific',driver_operations=['collection'],allowed_modes=[],
               stage_seconds=prior['seconds'],controller_cpus=prior['controller_cpus'],
               recovery_contract=contract,original_scientific_stage=prior['stage'])
    clock=dict(ex.read_bound(prior['stage_clock']),stage={'stage':'test'},inherited_clock=prior['stage_clock'])
    req=dict(prior,root=record['root'],stage=clock['stage'],recovery_contract=contract,stage_clock={'clock':'test'})
    item={'path':req['root']+'/driver_request.json'}
    original_reader=ex.read_bound
    def read(desc):
        if desc==item:return req
        if desc==contract:return record
        if desc==req['stage_clock']:return clock
        return original_reader(desc)
    with patch.object(ex,'read_bound',side_effect=read),patch.object(ex,'validate_stage',return_value=stage):
        assert launch.request(item)==req
        clock['monotonic_start']+=1
        with pytest.raises(ValueError,match='original collection start'):
            launch.request(item)
