"""Model-free byte-exact shared records and fail-closed destructive boundary tests."""
import contextlib
from copy import deepcopy
import gzip
import hashlib
import io
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

from tools.splendorust_live4096_resume2_20261122 import common as c
from tools.splendorust_live4096_resume2_20261122.live import adapters,compression,qualification,shared_records as shared


class SharedRecordsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.stack = contextlib.ExitStack()
        for key in ('OUT','PREP'):
            self.stack.enter_context(patch.object(c,key,self.root))
        self.stack.enter_context(patch.object(c,'exact_alive',return_value=False))
        self.life = self.root/'life_0000'; self.folder = self.life/'service'
        self.identity = dict(pid=987654,created=1234.)
        self.ready = dict(identity=self.identity,freeze_sha256='a'*64,role='operational')
        self.initial = c.save(self.life/'transport/initialization.json',dict(result=self.ready))
        self.links = []; self.forensic_rows = []
        wire = [(c.canonical(dict(type='ready',metadata=self.ready))+'\r\n').encode()]
        for ordinal in range(1,4):
            request_id = f'request-{ordinal:08d}'
            payload = dict(operation='graph_parity') if ordinal==1 else dict(model_id='parent',
                player='search',observer=dict(marker=ordinal,unicode='é'))
            result = dict(passed=True) if ordinal==1 else dict(model_id='parent',weights_sha256='b'*64,
                action=dict(action_type='TAKE',amount=ordinal),diagnostics=dict(floats=[0.1,-0.0]),
                research=dict(events=['original',ordinal]))
            packed = adapters.pack_result(result)
            raw = dict(request_id=request_id,status='ok',result=packed,elapsed_seconds=0.1)
            rawpath = self.life/'transport'/f'{request_id}.json'; c.save(rawpath,raw)
            source,archive = compression.archive(rawpath)
            inp = c.save_gzip(self.life/'inputs'/f'{request_id}.json.gz',dict(payload=payload,
                request_id=request_id,identity=self.identity,freeze_sha256=self.ready['freeze_sha256']))
            decoded = dict(raw,result=result)
            self.links.append(c.save(self.life/'links'/f'{request_id}.json',dict(source=source,input=inp,
                request_id=request_id,identity=self.identity,decoded_sha256=c.digest(decoded),
                result_sha256=c.digest(result),archive=archive)))
            wire.append((c.canonical(dict(type='response',request_id=request_id,result=packed))+'\r\n').encode())
            if ordinal>1:
                event = dict(model_id='parent',weights_sha256=result['weights_sha256'],
                    event='complete_result_before_worker_validation',arm='search',observer=payload['observer'],
                    action=result['action'],diagnostics=result['diagnostics'],research=result['research'])
                self.forensic_rows.append(dict(sequence=len(self.forensic_rows),
                    previous_sha256=c.digest(self.forensic_rows[-1]) if self.forensic_rows else None,
                    event=dict(transport_request_id=request_id,event=event)))
        self.wire_raw = b''.join(wire)
        wirepath = self.life/'transport/stdout.log'; wirepath.write_bytes(self.wire_raw)
        self.wire,self.archive = compression.archive(wirepath)
        self.wire_gzip = c.resolve(self.wire).read_bytes()
        self.forensic_raw = b''.join((c.canonical(row)+'\n').encode() for row in self.forensic_rows)
        self.folder.mkdir(exist_ok=True)
        forensicpath = self.folder/'ordinary_forensics.jsonl.gz'
        with forensicpath.open('xb') as physical:
            with gzip.GzipFile(fileobj=physical,mode='wb',filename='',mtime=0,compresslevel=1) as stream:
                for row in self.forensic_rows:
                    stream.write((c.canonical(row)+'\n').encode()); stream.flush()
        self.forensic = c.artifact(forensicpath); self.forensic_gzip = forensicpath.read_bytes()
        self.summary = c.save(self.folder/'forensic_summary.json',dict(events=len(self.forensic_rows),
            terminal_sha256=c.digest(self.forensic_rows[-1]),artifact=self.forensic,
            schema='live4096_compressed_forensic_chain_v1',lossless=True))
        self.exit = c.save(self.folder/'service_exit.json',dict(status='passed',error=None,
            identity=self.identity,requests=len(self.links),guarded_decisions=2))

    def tearDown(self):
        self.stack.close(); self.temp.cleanup()

    def compact(self):
        return shared.compact(self.folder,self.wire,self.archive,self.links,self.initial)

    def assert_originals(self):
        self.assertEqual(c.resolve(self.wire).read_bytes(),self.wire_gzip)
        self.assertEqual(c.resolve(self.forensic).read_bytes(),self.forensic_gzip)

    def rewrite(self,item,change):
        path = c.resolve(item); value = c.read(path); change(value)
        if path.suffix=='.gz':
            with path.open('wb') as physical:
                with gzip.GzipFile(fileobj=physical,mode='wb',filename='',mtime=0,compresslevel=3) as stream:
                    stream.write((c.canonical(value)+'\n').encode())
        else:
            path.write_bytes((c.canonical(value)+'\n').encode())
        return c.artifact(path)

    def test_exact_original_gzip_bytes_and_unchanged_summary(self):
        retained = [self.initial,self.exit,self.summary,*self.links]
        for link in self.links:
            value = c.read(c.resolve(link)); retained += [value['source'],value['input']]
        item = self.compact(); manifest = shared.verify(item)
        self.assertFalse(c.resolve(self.wire).exists()); self.assertFalse(c.resolve(self.forensic).exists())
        c.verify(retained)
        self.assertEqual(shared.logical_descriptor(manifest['logical_wire']),self.wire)
        self.assertEqual(shared.logical_descriptor(manifest['logical_forensic']),self.forensic)
        self.assertEqual(manifest['forensic_summary'],self.summary)
        self.assertTrue(manifest['proof']['both_original_gzip_byte_streams_exact'])
        self.assertEqual(list(c.nested_artifacts(manifest['logical_wire'])),[])
        self.assertEqual(list(c.nested_artifacts(manifest['logical_wire_archive'])),[])
        with shared.open_wire(item) as stream:
            self.assertEqual(stream.read(),self.wire_raw)
        with shared.open_forensics(item) as stream:
            self.assertEqual(stream.read(),self.forensic_raw)
        with shared.open_forensics(item,compressed=True) as stream:
            self.assertEqual(stream.read(),self.forensic_gzip)
        manifest_bytes = c.resolve(item).read_bytes()
        self.assertEqual(manifest['proof']['wire_gzip'],dict(bytes=len(self.wire_gzip),
            sha256=hashlib.sha256(self.wire_gzip).hexdigest()))
        self.assertEqual(c.resolve(item).read_bytes(),manifest_bytes)

    def test_small_stream_reads_and_readline_preserve_newlines(self):
        item = self.compact()
        with shared.open_wire(item) as stream:
            first = stream.readline(); remainder = bytearray()
            while block:=stream.read(7):
                remainder.extend(block)
        self.assertTrue(first.endswith(b'\r\n')); self.assertEqual(first+remainder,self.wire_raw)
        with shared.open_forensics(item,compressed=True) as stream:
            self.assertEqual(gzip.decompress(stream.read()),self.forensic_raw)

    def test_independent_forensic_checker_identical_before_and_after_compaction(self):
        expected = []
        for item in self.links:
            link = c.read(c.resolve(item)); raw = c.read(c.resolve(link['source']))
            inp = c.read(c.resolve(link['input']))
            expected.append(dict(request_id=raw['request_id'],payload=inp['payload'],
                                 result=adapters.unpack_result(raw['result'])))
        baseline = qualification.verify_service_forensics(self.folder,expected)
        item = self.compact()
        reconstructed = qualification.verify_service_forensics(self.folder,expected,shared_manifest=item)
        for key in ('status','events','accepted_events','terminal_sha256','lossless','gzip_complete',
                    'partial_row_bytes','failed_tail_events','failed_request_preserved',
                    'failed_tail_is_not_an_accepted_decision','summary_present'):
            self.assertEqual(baseline[key],reconstructed[key],key)
        self.assertIsNone(reconstructed['artifact'])
        self.assertEqual(shared.logical_descriptor(reconstructed['logical_artifact']),self.forensic)
        self.assertEqual(reconstructed['shared_records'],item)
        c.verify([self.summary])
        wrong = deepcopy(expected); wrong[-1]['result']['action']['amount'] = -1
        with self.assertRaisesRegex(ValueError,'prevalidation'):
            qualification.verify_service_forensics(self.folder,wrong,shared_manifest=item)

    def test_rehashed_manifest_compression_runtime_change_rejected(self):
        item = self.compact()
        changed = self.rewrite(item,lambda v:v['codec_parameters'].update(zlib_runtime_version='changed'))
        with self.assertRaisesRegex(ValueError,'compression runtime'):
            shared.verify(changed)

    def test_no_recompaction_or_existing_actual_exit(self):
        c.save(self.life/'actual_exit.json',dict(status='passed'))
        with self.assertRaisesRegex(ValueError,'unbound'):
            self.compact()
        self.assert_originals()

    def test_existing_manifest_preserves_originals(self):
        c.save(self.life/shared.MANIFEST_NAME,dict(incomplete=True))
        with self.assertRaises(ValueError):
            self.compact()
        self.assert_originals()

    def test_failed_service_preserved(self):
        self.rewrite(self.exit,lambda v:v.update(status='failed',error='failure'))
        with self.assertRaisesRegex(ValueError,'Successful closed'):
            self.compact()
        self.assert_originals(); self.assertFalse((self.life/shared.MANIFEST_NAME).exists())

    def test_live_service_preserved(self):
        with patch.object(c,'exact_alive',return_value=True):
            with self.assertRaisesRegex(ValueError,'Successful closed'):
                self.compact()
        self.assert_originals()

    def test_failed_lifetime_receipts_preserved(self):
        for name in ('failure.json','decision_timeout.json'):
            with self.subTest(name=name):
                receipt = self.folder/name; c.save(receipt,dict(error='preserve'))
                with self.assertRaisesRegex(ValueError,'failure or timeout'):
                    self.compact()
                self.assert_originals(); receipt.unlink()

    def test_old_output_not_owned(self):
        with patch.object(c,'OUT',self.root/'new'),patch.object(c,'PREP',self.root/'newprep'):
            with self.assertRaisesRegex(ValueError,'separately versioned'):
                self.compact()
        self.assert_originals()

    def test_noncanonical_duplicate_cannot_be_removed(self):
        other = self.life/'transport/unrelated.gz'; other.write_bytes(self.wire_gzip)
        with self.assertRaisesRegex(ValueError,'life-local'):
            shared.compact(self.folder,c.artifact(other),self.archive,self.links,self.initial)
        self.assert_originals(); self.assertEqual(other.read_bytes(),self.wire_gzip)

    def test_corrupt_original_gzip_preserved(self):
        c.resolve(self.forensic).write_bytes(self.forensic_gzip[:-1])
        with self.assertRaises(ValueError):
            self.compact()
        self.assertEqual(c.resolve(self.forensic).read_bytes(),self.forensic_gzip[:-1])
        self.assertTrue(c.resolve(self.wire).exists()); self.assertFalse((self.life/shared.MANIFEST_NAME).exists())

    def test_lf_wire_not_silently_reencoded(self):
        wrong = self.wire_raw.replace(b'\r\n',b'\n')
        path = self.life/'transport/wrong'; path.write_bytes(wrong)
        self.archive['original'] = dict(self.archive['original'],bytes=len(wrong),sha256=hashlib.sha256(wrong).hexdigest())
        with self.assertRaisesRegex(ValueError,'byte exactly'):
            self.compact()
        self.assert_originals()

    def test_prevalidation_failure_tail_not_synthesized_as_success(self):
        self.rewrite(self.summary,lambda v:v.update(events=3))
        with self.assertRaisesRegex(ValueError,'sequence and terminal'):
            self.compact()
        self.assert_originals()

    def test_missing_request_or_unaccounted_request_rejected(self):
        with self.assertRaisesRegex(ValueError,'Successful closed'):
            shared.compact(self.folder,self.wire,self.archive,self.links[:-1],self.initial)
        self.assert_originals()
        c.save(self.life/'links/unaccounted.json',dict(no='accepted request'))
        with self.assertRaisesRegex(ValueError,'unaccounted'):
            self.compact()
        self.assert_originals()

    def test_failed_clock_even_if_exit_claims_success_preserved(self):
        value = c.read(c.resolve(self.links[-1]))
        value['source'] = self.rewrite(value['source'],lambda v:v.update(status='timeout'))
        self.links[-1] = self.rewrite(self.links[-1],lambda v:v.update(value))
        with self.assertRaises(ValueError):
            self.compact()
        self.assert_originals()

    def test_torn_manifest_publication_preserves_both_originals(self):
        real_save = c.save
        def torn(path,value):
            if Path(path).name==shared.MANIFEST_NAME:
                Path(str(path)+'.pending').write_bytes(b'{')
                raise OSError('simulated torn publication')
            return real_save(path,value)
        with patch.object(c,'save',side_effect=torn):
            with self.assertRaisesRegex(OSError,'torn publication'):
                self.compact()
        self.assert_originals(); self.assertFalse((self.life/shared.MANIFEST_NAME).exists())

    def test_commit_reader_failure_preserves_both_originals(self):
        with patch.object(shared,'verify',side_effect=ValueError('independent verification failed')):
            with self.assertRaisesRegex(ValueError,'independent verification'):
                self.compact()
        self.assert_originals()
        shared.verify(c.artifact(self.life/shared.MANIFEST_NAME))

    def test_original_changed_after_commit_prevents_any_deletion(self):
        real_verify = shared.verify
        def changed(item,boundary=lambda:None):
            result = real_verify(item,boundary)
            c.resolve(self.wire).write_bytes(self.wire_gzip+b'changed')
            return result
        with patch.object(shared,'verify',side_effect=changed):
            with self.assertRaises(ValueError):
                self.compact()
        self.assertEqual(c.resolve(self.wire).read_bytes(),self.wire_gzip+b'changed')
        self.assertEqual(c.resolve(self.forensic).read_bytes(),self.forensic_gzip)

    def test_source_changed_after_commit_prevents_any_deletion(self):
        real_verify = shared.verify
        source = c.read(c.resolve(self.links[0]))['source']
        def changed(item,boundary=lambda:None):
            result = real_verify(item,boundary)
            c.resolve(source).write_bytes(b'corrupt')
            return result
        with patch.object(shared,'verify',side_effect=changed):
            with self.assertRaises(ValueError):
                self.compact()
        self.assert_originals()

    def test_crash_between_unlinks_leaves_verified_committed_representation(self):
        real_unlink = Path.unlink
        def interrupted(path,*args,**kwargs):
            if path==c.resolve(self.forensic):
                raise OSError('simulated deletion interruption')
            return real_unlink(path,*args,**kwargs)
        with patch.object(Path,'unlink',interrupted):
            with self.assertRaisesRegex(OSError,'deletion interruption'):
                self.compact()
        self.assertFalse(c.resolve(self.wire).exists())
        self.assertEqual(c.resolve(self.forensic).read_bytes(),self.forensic_gzip)
        item = c.artifact(self.life/shared.MANIFEST_NAME); shared.verify(item)
        with shared.open_wire(item) as stream:
            self.assertEqual(stream.read(),self.wire_raw)

    def test_every_open_rechecks_retained_source_hash(self):
        item = self.compact()
        source = c.read(c.resolve(self.links[0]))['source']
        c.resolve(source).write_bytes(b'corrupt')
        for opener in (shared.open_wire,shared.open_forensics):
            with self.subTest(opener=opener.__name__):
                with self.assertRaises(ValueError):
                    with opener(item) as stream:
                        stream.read()

    def test_changed_summary_link_input_or_manifest_fails_closed(self):
        item = self.compact()
        input_item = c.read(c.resolve(self.links[0]))['input']
        for target in (self.summary,self.links[0],input_item,item):
            with self.subTest(target=target['path']):
                path = c.resolve(target); original = path.read_bytes(); path.write_bytes(b'{')
                with self.assertRaises(ValueError):
                    shared.verify(item)
                path.write_bytes(original)

    def test_rehashed_manifest_cannot_reorder_or_hide_request(self):
        item = self.compact(); original = c.resolve(item).read_bytes()
        for edit in (lambda v:v['links'].reverse(), lambda v:v.update(links=v['links'][:-1]),
                     lambda v:v['proof']['forensic_uncompressed'].update(sha256='0'*64)):
            with self.subTest(edit=edit):
                changed = self.rewrite(item,edit)
                with self.assertRaises(ValueError):
                    shared.verify(changed)
                c.resolve(item).write_bytes(original)

    def test_boundary_failure_does_not_delete_originals(self):
        def boundary():
            raise TimeoutError('original resource boundary')
        with self.assertRaisesRegex(TimeoutError,'original resource'):
            shared.compact(self.folder,self.wire,self.archive,self.links,self.initial,boundary=boundary)
        self.assert_originals()

    def test_one_full_verification_for_one_context_wire_and_forensic_audit(self):
        item = self.compact(); expected = []
        for link_item in self.links:
            link = c.read(c.resolve(link_item)); raw = c.read(c.resolve(link['source']))
            inp = c.read(c.resolve(link['input']))
            expected.append(dict(request_id=raw['request_id'],payload=inp['payload'],
                                 result=adapters.unpack_result(raw['result'])))
        with patch.object(shared,'verify',wraps=shared.verify) as verify:
            context = shared.verified_context(item)
            manifest = shared.inspect_context(context,item)
            self.assertEqual(manifest['forensic_summary'],self.summary)
            with shared.open_wire(item,context=context) as stream:
                self.assertEqual(stream.read(),self.wire_raw)
            result = qualification.verify_service_forensics(self.folder,expected,
                shared_manifest=item,shared_context=context)
            self.assertEqual(result['accepted_events'],2)
            self.assertEqual(verify.call_count,1)

    def test_independent_audits_create_distinct_contexts_and_repeat_full_verification(self):
        item = self.compact()
        with patch.object(shared,'verify',wraps=shared.verify) as verify:
            first = shared.verified_context(item); second = shared.verified_context(item)
            self.assertIsNot(first,second); self.assertEqual(verify.call_count,2)

    def test_context_is_immutable_and_cannot_be_copied_or_serialized(self):
        item = self.compact(); context = shared.verified_context(item)
        with self.assertRaisesRegex(AttributeError,'immutable'):
            context._manifest_bytes = b'{}'
        with self.assertRaisesRegex(AttributeError,'immutable'):
            del context._seal
        for operation in (lambda:deepcopy(context),lambda:pickle.dumps(context)):
            with self.assertRaisesRegex(TypeError,'between audits'):
                operation()
        manifest = shared.inspect_context(context,item)
        manifest['links'].clear(); manifest['proof']['wire_gzip']['sha256'] = '0'*64
        self.assertEqual(len(shared.inspect_context(context,item)['links']),3)
        with shared.open_wire(item,context=context) as stream:
            self.assertEqual(stream.read(),self.wire_raw)

    def test_fake_uninitialized_and_tampered_contexts_rejected(self):
        item = self.compact(); context = shared.verified_context(item)
        for fake in ({},object(),object.__new__(type(context))):
            with self.subTest(fake=type(fake).__name__):
                with self.assertRaises(ValueError):
                    shared.inspect_context(fake,item)
        with self.assertRaisesRegex(ValueError,'only follow full verification'):
            type(context)(object(),b'{}',b'{}')
        for name in ('_manifest_bytes','_descriptor_bytes','_seal'):
            with self.subTest(field=name):
                original = getattr(context,name)
                object.__setattr__(context,name,b'tampered')
                with self.assertRaisesRegex(ValueError,'binding and seal'):
                    shared.inspect_context(context,item)
                object.__setattr__(context,name,original)

    def test_context_requires_exact_current_physical_manifest(self):
        item = self.compact(); context = shared.verified_context(item)
        wrong = dict(item,path=str(self.root/'other.json'))
        with self.assertRaisesRegex(ValueError,'exact physical manifest'):
            shared.inspect_context(context,wrong)
        path = c.resolve(item); original = path.read_bytes(); path.write_bytes(original+b' ')
        with self.assertRaises(ValueError):
            shared.inspect_context(context,item)
        with self.assertRaisesRegex(ValueError,'exact physical manifest'):
            shared.inspect_context(context,c.artifact(path))

    def test_context_readers_still_hash_every_current_physical_input(self):
        item = self.compact(); context = shared.verified_context(item)
        link = c.read(c.resolve(self.links[-1]))
        for target in (self.initial,self.exit,self.summary,self.links[-1],link['source'],link['input']):
            path = c.resolve(target); original = path.read_bytes(); path.write_bytes(b'corrupt')
            for opener in (shared.open_wire,shared.open_forensics):
                with self.subTest(target=target['path'],reader=opener.__name__):
                    with self.assertRaises(ValueError):
                        with opener(item,context=context) as stream:
                            stream.read()
            path.write_bytes(original)

    def test_context_prefix_reader_still_checks_complete_eof_hash(self):
        item = self.compact(); context = shared.verified_context(item)
        original_records = shared._records
        def corrupt_tail(manifest,boundary):
            for kind,data in original_records(manifest,boundary):
                if kind=='wire' and b'request-00000003' in data:
                    data = data[:-1]+b'!'
                yield kind,data
        with patch.object(shared,'_records',side_effect=corrupt_tail):
            with self.assertRaisesRegex(ValueError,'Read stream matches'):
                with shared.open_wire(item,context=context) as stream:
                    self.assertEqual(stream.read(1),self.wire_raw[:1])

    def test_context_prefix_reader_still_reaches_terminal_chain_check(self):
        item = self.compact(); context = shared.verified_context(item)
        original_records = shared._records
        def bad_terminal(manifest,boundary):
            yield from original_records(manifest,boundary)
            raise ValueError('simulated terminal chain failure')
        with patch.object(shared,'_records',side_effect=bad_terminal):
            with self.assertRaisesRegex(ValueError,'terminal chain failure'):
                with shared.open_forensics(item,context=context,compressed=True) as stream:
                    self.assertEqual(stream.read(1),self.forensic_gzip[:1])

    def test_context_issuance_failure_and_reader_boundary_fail_closed(self):
        item = self.compact()
        with patch.object(shared,'verify',side_effect=ValueError('verification failed')):
            with self.assertRaisesRegex(ValueError,'verification failed'):
                shared.verified_context(item)
        context = shared.verified_context(item)
        def expired():
            raise TimeoutError('original audit boundary')
        with self.assertRaisesRegex(TimeoutError,'original audit boundary'):
            with shared.open_wire(item,context=context,boundary=expired) as stream:
                stream.read()


if __name__=='__main__':
    unittest.main()
