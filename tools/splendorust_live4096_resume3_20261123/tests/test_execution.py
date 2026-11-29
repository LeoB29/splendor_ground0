import pytest
from tools.splendorust_live4096_resume3_20261123 import common as c,schedule,execution

def games(tmp_path,monkeypatch):
 monkeypatch.setattr(c,'PREP',tmp_path);rows=[]
 for pair in range(4):
  for leg in (0,1):
   spec=schedule.expected_spec('main',pair,leg)
   # Each candidate wins in seat0 and draws in seat1, even when leg order reverses.
   winner=0 if spec['candidate_seat']==0 else None
   item=c.save(tmp_path/f"g{spec['game_index']}.json",dict(spec=spec,winner=winner))
   rows.append(dict(spec=spec,game=item))
 initials={'snapshots':{f'main:{i}':{'snapshot_sha256':f'{i:064x}'} for i in range(1800)}}
 return rows,schedule.pair_descriptors('main',initials)

def test_scores_are_candidate_seat_order_not_finish_or_leg_order(tmp_path,monkeypatch):
 rows,pairs=games(tmp_path,monkeypatch)
 result=execution.completed_pairs(list(reversed(rows)),pairs)
 assert [x['game_scores'] for x in result]==[[1.,.5]]*4
 assert [x['pair_index'] for x in result]==list(range(4))

def test_incomplete_pair_cannot_enter_look(tmp_path,monkeypatch):
 rows,pairs=games(tmp_path,monkeypatch)
 with pytest.raises(ValueError,match='Complete swapped pair'):execution.completed_pairs(rows[:-1],pairs)

def test_duplicate_completed_game_cannot_replace_missing_game(tmp_path,monkeypatch):
 rows,pairs=games(tmp_path,monkeypatch)
 with pytest.raises(ValueError,match='duplicate'):execution.completed_pairs(rows+[rows[0]],pairs)

def test_mandatory_replay_is_fixed_before_results():
 for block in range(9):
  rows=[dict(spec=x,game=x['game_id']) for x in schedule.stage_specs('main',block)]
  result=execution.mandatory_games(rows,block)
  assert result==[f'main_g{x:04d}' for x in range(block*400,block*400+4)]
