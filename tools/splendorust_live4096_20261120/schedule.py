"""Fresh deterministic candidate-specific pairs; metadata-only whole registry scan."""
import fnmatch,hashlib,os,re,sys,time
from pathlib import Path
from . import common as c
DOMAIN=c.STUDY+':setups:v1'
COUNTS={'operational':4,'main':1800}

def expected_seed(stage,pair_index):
 c.require(stage in COUNTS and type(pair_index) is int and 0<=pair_index<COUNTS[stage],'Fixed setup identity')
 return str(int.from_bytes(hashlib.sha256(c.canonical([DOMAIN,stage,pair_index]).encode()).digest(),'big'))

def expected_spec(stage,index,leg=None):
 # Explicit three-argument pair/leg or two-argument game-index form.
 pair_index=index if leg is not None else index//2
 leg=index%2 if leg is None else leg
 c.require(type(index) is int and type(leg) is int and leg in (0,1),'Exact game index and swapped leg')
 seed=expected_seed(stage,pair_index)
 return dict(stage=stage,pair_index=pair_index,game_index=pair_index*2+leg,
  pair_id=f'{stage}_p{pair_index:04d}',game_id=f'{stage}_g{pair_index*2+leg:04d}',
  block=pair_index//200 if stage=='main' else -1,candidate=c.CANDIDATES[pair_index%2],
  candidate_seat=(pair_index//2+leg)%2,seed_decimal=seed,candidate_pool=3,control_pool=3,total_simulations_each=512)

def validate_spec(spec):
 c.require(type(spec) is dict and type(spec.get('game_index')) is int,'Exact game specification')
 c.require(spec==expected_spec(spec.get('stage'),spec['game_index']),'Prospectively assigned candidate/setup/seat')
 return spec

def stage_specs(stage,block=None):
 c.require(stage in COUNTS,'Fixed stage')
 pairs=range(COUNTS[stage])
 if block is not None:
  c.require(stage=='main' and type(block) is int and 0<=block<9,'One scheduled400-game block')
  pairs=range(block*200,(block+1)*200)
 return [expected_spec(stage,pair,leg) for pair in pairs for leg in (0,1)]
stage_schedule=stage_specs

def validate_block(specs):
 c.require(type(specs) is list and specs,'Nonempty prospective block')
 for spec in specs:validate_spec(spec)
 stage=specs[0]['stage'];block=specs[0]['block'] if stage=='main' else None
 c.require(specs==stage_specs(stage,block),'Exact complete schedule-order barrier')
 return stage

def pair_descriptors(stage,initials=None):
 initials=c.read(c.OUT/'reserved/initials.json') if initials is None else initials
 out=[]
 for pair in range(COUNTS[stage]):
  a,b=expected_spec(stage,pair,0),expected_spec(stage,pair,1)
  out.append(dict(pair_index=pair,pair_id=a['pair_id'],candidate=a['candidate'],
   setup_sha256=initials['snapshots'][f'{stage}:{pair}']['snapshot_sha256'],
   game_ids=[s['game_id'] for s in sorted((a,b),key=lambda row:row['candidate_seat'])]))
 c.require(len({r['setup_sha256'] for r in out})==len(out),'Every candidate pair has independent initial setup')
 return out

def seeds_in(value):
 if type(value) is int or (isinstance(value,str) and value.isdecimal()):yield int(value)
 elif isinstance(value,dict):
  for item in value.values():yield from seeds_in(item)
 elif isinstance(value,list):
  for item in value:yield from seeds_in(item)

def scan_registered(path,targets,boundary=lambda:None,block_bytes=1024*1024):
 """Stream exact decimal literals and hashes; decode unusual JSON encodings.

 Whole JSON parsing of4GiB of ordinary ASCII receipts was needlessly costly.
 Decimal strings with leading zeros are included. Any Unicode escape or
 non-ASCII byte triggers the full existing semantic decoder as a fallback.
 False positives are safe refusals; no registered target can be skipped.
 """
 path=c.normalized(path);before=path.stat();digest=hashlib.sha256();carry=b'';found=False;fallback=False
 tokens=[str(x).encode('ascii') for x in sorted(targets)]
 # Extract the rare long decimal identifiers once, instead of trying fifty
 # alternative256-bit seeds at every byte of multi-gigabyte metadata.
 token_set=set(tokens)
 pattern=re.compile(rb'(?<![0-9])[0-9]{'+str(min(map(len,tokens))).encode()+rb',}')
 overlap=max(map(len,tokens))+4
 with path.open('rb') as stream:
  while True:
   boundary();chunk=stream.read(block_bytes)
   if not chunk:break
   digest.update(chunk);raw=carry+chunk
   fallback|=not raw.isascii() or b'\\u' in raw or b'\x00' in raw
   found|=any(match.group().lstrip(b'0') in token_set for match in pattern.finditer(raw))
   carry=raw[-overlap:]
 after=path.stat();c.require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Registered evidence changed while scanning')
 descriptor=dict(path=path.relative_to(c.ROOT).as_posix(),bytes=after.st_size,sha256=digest.hexdigest())
 if fallback:
  found|=bool(targets.intersection(seeds_in(c.read(path))))
  c.require(c.artifact(path)==descriptor,'Semantic fallback uses the same registered bytes')
 return found,descriptor,fallback

REGISTERED_GLOBS=('*manifest*.json','*schedule*.json','*seed_registry*.json','*reserved_panel*.json',
 '*freeze*.json','*selection*.json','*reservation*.json')

def registered_files(boundary=lambda:None):
 """Registered JSONs under outputs/ without depending on an external rg binary.

 Same scope as the 15 Nov `rg --files --no-ignore outputs -g ...` call:
 case-sensitive basename globs, dot-prefixed entries skipped, links and
 junctions not followed. Files rg might also skip for a Windows hidden
 attribute are included, so the scanned set can only grow, never shrink.
 Unreadable directories raise (fail closed), as rg's nonzero exit did.
 """
 found=[];pending=[c.ROOT/'outputs'];seen=0
 while pending:
  with os.scandir(pending.pop()) as entries:
   for entry in entries:
    seen+=1
    if seen%4096==0:boundary()
    if entry.name.startswith('.') or entry.is_symlink() or entry.is_junction():continue
    if entry.is_dir(follow_symlinks=False):pending.append(Path(entry.path))
    elif entry.is_file(follow_symlinks=False) and any(fnmatch.fnmatchcase(entry.name,g) for g in REGISTERED_GLOBS):
     found.append(c.normalized(entry.path).relative_to(c.ROOT).as_posix())
 return sorted(found)

def registry_inventory(targets,boundary=lambda:None):
 """All discovered registered JSONs; oversized evidence is not silently skipped."""
 checked=[];collisions=[];excluded=[];decoded=[]
 for name in registered_files(boundary):
  boundary();path=(c.ROOT/name).resolve()
  if path.is_relative_to(c.OUT) or path.is_relative_to(c.PREP):excluded.append(name);continue
  found,item,fallback=scan_registered(path,targets,boundary)
  if found:collisions.append(name)
  if fallback:decoded.append(name)
  checked.append(item)
 active=c.ACTIVE_OUT/'reserved/collection_schedule.json';engineering=c.ACTIVE_OUT/'reserved/qualification_schedule.json'
 for path,count in [(active,3328),(engineering,2)]:
  rows=c.read(path);c.require(len(rows)==count and len({x['seed_decimal'] for x in rows})==count,'Complete active collection reservation')
  c.require(not targets.intersection(int(x['seed_decimal']) for x in rows),'Collision with active collection')
  c.require(c.artifact(path) in checked,'Active collection covered by registry scan')
 c.require(not collisions,'Setup collision; never redraw')
 return dict(status='passed',checked=checked,collisions=collisions,own_outputs_excluded=excluded,
  skipped_oversized=[],unicode_semantic_fallbacks=decoded,scanner='Streaming decimal literal matching and SHA256; full semantic decode on Unicode escapes/non-ASCII',scope='Every discovered registered manifest/schedule/seed_registry/reserved_panel/freeze/selection/reservation JSON; not arbitrary unregistered raw logs',discovery='python_scandir_basename_globs_no_hidden_no_links_v1',
  target_count=len(targets),time=c.now())

def prepare():
 from tools.future_training_rules_20261021 import verify_runtime_sources,decode_training_snapshot
 from tools.external_strength_screen_20261018 import rules
 c.require(not (c.OUT/'reserved/reservation_receipt.json').exists(),'Single immutable reservation')
 sources=verify_runtime_sources();started=time.monotonic()
 def boundary():c.require(time.monotonic()-started<1800,'Thirty-minute complete registry reservation bound')
 schedules={stage:stage_specs(stage) for stage in COUNTS}
 targets={int(s['seed_decimal']) for rows in schedules.values() for s in rows}
 c.require(len(targets)==1804,'1800 main plus4 operational distinct setups')
 inventory=registry_inventory(targets,boundary)
 snapshots={}
 for stage in COUNTS:
  for pair in range(COUNTS[stage]):
   boundary();seed=expected_seed(stage,pair)
   snapshot=rules.serialize_snapshot(rules.CorrectedEnv(seed=int(seed)).initial_state());decode_training_snapshot(snapshot)
   item=c.save_gzip(c.OUT/'reserved/initials'/stage/f'p{pair:04d}.json.gz',snapshot)
   snapshots[f'{stage}:{pair}']=dict(artifact=item,snapshot_sha256=c.digest(snapshot),seed_decimal=seed)
 initials=dict(schema='live4096_initials_v1',domain=DOMAIN,snapshots=snapshots,independent_setups=1804,
  identical_setup_within_each_swapped_pair=True,one_candidate_per_setup=True)
 items=dict(schedules=c.save(c.OUT/'reserved/schedules.json',schedules),initials=c.save(c.OUT/'reserved/initials.json',initials),
  pairs=c.save(c.OUT/'reserved/pair_schedule.json',{s:pair_descriptors(s,initials) for s in COUNTS}),
  seed_inventory=c.save(c.OUT/'reserved/seed_inventory.json',inventory))
 c.require('torch' not in sys.modules,'No model during reservation')
 return c.save(c.OUT/'reserved/reservation_receipt.json',dict(status='reserved',domain=DOMAIN,artifacts=items,
  corrected_source_receipt=sources,model_calls=0,games_played=0,all_fresh_games_evaluation_only=True,
  elapsed_seconds=time.monotonic()-started,source=c.artifact(__file__)))

if __name__=='__main__':print(c.canonical(prepare()))
