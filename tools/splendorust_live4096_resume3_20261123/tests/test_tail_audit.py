"""Counterexamples for the narrowly disclosed saved transport gap."""
import gzip, hashlib, tempfile, unittest, zlib
from pathlib import Path
from tools.splendorust_live4096_resume3_20261123 import tail_audit as a


class TailAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):a.verify_runtime_sources()

    def test_only_exact_accepted_redundant_pair_may_be_missing(self):
        self.assertTrue(a.transport_gap(0,'request-00004703',b'',b'',packet_accepted=True))
        self.assertFalse(a.transport_gap(3,'request-00000009',b'wire\n',b'clock\n',packet_accepted=True))
        for lane,request,wire,event,accepted in [
            (1,'request-00004703',b'',b'',True),
            (0,'request-00004704',b'',b'',True),
            (0,'request-00004703',b'',b'',False),
            (0,'request-00004703',b'partial',b'',True),
            (0,'request-00004703',b'',b'partial',True),
        ]:
            with self.subTest(lane=lane,request=request,wire=wire,event=event,accepted=accepted):
                with self.assertRaises(ValueError):a.transport_gap(lane,request,wire,event,packet_accepted=accepted)

    def test_full_forensic_equality_is_mandatory(self):
        payload=dict(model_id='parent',player='search',observer={'turn':3})
        result=dict(weights_sha256='weights',action={'kind':'buy'},diagnostics={'a':1},research={'all_worlds':[1,2,3]})
        packet=dict(transport_request_id='request-00004703',event=a.expected_forensic(payload,result))
        a.check_forensic_packet(packet,'request-00004703',payload,result)
        with self.assertRaises(ValueError):a.check_forensic_packet(None,'request-00004703',payload,result)
        for changed in [dict(packet,transport_request_id='request-00004704'),
                        dict(packet,event=dict(packet['event'],research={'all_worlds':[1,2]})),
                        dict(packet,event=dict(packet['event'],observer={'turn':4}))]:
            with self.subTest(changed=changed):
                with self.assertRaises(ValueError):a.check_forensic_packet(changed,'request-00004703',payload,result)

    def test_archive_authenticates_original_complete_clock_bytes(self):
        a.PREP.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=a.PREP,prefix='tail_unit_') as folder:
            path=Path(folder)/'packet.json.gz';raw=b'{"clock":"original","status":"ok"}\n'
            path.write_bytes(gzip.compress(raw,mtime=0));item=a.c.artifact(path)
            archive=dict(compressed=item,lossless=True,original=dict(path=path.with_suffix('').relative_to(a.ROOT).as_posix(),
                bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
            inv=a.Inventory();self.assertEqual(inv.packet(item,archive),{'clock':'original','status':'ok'})
            self.assertEqual(inv.rows[item['path']],item)
            with self.assertRaises(ValueError):inv.packet(item,dict(archive,lossless=False))
            bad=dict(archive,original=dict(archive['original'],sha256='0'*64))
            with self.assertRaises(ValueError):inv.packet(item,bad)
            path.write_bytes(gzip.compress(raw+b' ',mtime=0))
            with self.assertRaises(ValueError):inv.packet(item,archive)

    def make_chain(self,folder,*,broken=False,partial=False):
        first=dict(sequence=0,previous_sha256=None,event=dict(transport_request_id='request-00000002',event={'kind':'first'}))
        second=dict(sequence=1,previous_sha256='wrong' if broken else a.c.digest(first),
            event=dict(transport_request_id='request-00000003',event={'kind':'second'}))
        raw=(a.c.canonical(first)+'\n'+a.c.canonical(second)+'\n').encode()+(b'{"partial":' if partial else b'')
        compressor=zlib.compressobj(wbits=16+zlib.MAX_WBITS)
        compressed=compressor.compress(raw)+compressor.flush(zlib.Z_SYNC_FLUSH)
        path=Path(folder)/'forensic.jsonl.gz';path.write_bytes(compressed)
        return path,second

    def test_interrupted_forensic_rows_are_hashed_once_with_explicit_no_footer(self):
        a.PREP.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=a.PREP,prefix='tail_unit_') as folder:
            path,last=self.make_chain(folder);chain=a.ForensicChain(path,lambda:None)
            self.assertEqual(chain.next()['transport_request_id'],'request-00000002')
            self.assertEqual(chain.next()['transport_request_id'],'request-00000003')
            proof=chain.finish()
            self.assertFalse(proof['gzip_complete']);self.assertEqual(proof['partial_row_bytes'],0)
            self.assertEqual(proof['events'],2);self.assertEqual(proof['terminal_sha256'],a.c.digest(last))
            self.assertEqual(proof['artifact'],a.c.artifact(path))

    def test_broken_forensic_chain_rejects(self):
        with tempfile.TemporaryDirectory(dir=a.PREP,prefix='tail_unit_') as folder:
            path,_=self.make_chain(folder,broken=True);chain=a.ForensicChain(path,lambda:None)
            try:
                chain.next()
                with self.assertRaises(ValueError):chain.next()
            finally:chain.stream.close()

    def test_forensic_partial_tail_is_preserved_as_partial_not_a_complete_result(self):
        with tempfile.TemporaryDirectory(dir=a.PREP,prefix='tail_unit_') as folder:
            path,_=self.make_chain(folder,partial=True);chain=a.ForensicChain(path,lambda:None)
            chain.next();chain.next();proof=chain.finish()
            self.assertEqual(proof['events'],2);self.assertGreater(proof['partial_row_bytes'],0)
            self.assertFalse(proof['gzip_complete'])

    def test_forensic_extra_event_cannot_be_ignored(self):
        with tempfile.TemporaryDirectory(dir=a.PREP,prefix='tail_unit_') as folder:
            path,_=self.make_chain(folder);chain=a.ForensicChain(path,lambda:None)
            try:
                chain.next()
                with self.assertRaises(ValueError):chain.finish()
            finally:chain.stream.close()

    def test_changed_single_pass_stream_rejects(self):
        with tempfile.TemporaryDirectory(dir=a.PREP,prefix='tail_unit_') as folder:
            path=Path(folder)/'wire.log';path.write_bytes(b'first\n')
            stream=a.HashedStream(path)
            try:
                self.assertEqual(stream.readline(),b'first\n');path.write_bytes(b'first\nsecond\n')
                with self.assertRaises(ValueError):stream.descriptor()
            finally:stream.close()

    def test_inventory_rejects_different_hash_for_same_path(self):
        inventory=a.Inventory();item=dict(path='same',bytes=1,sha256='a')
        inventory.bind(item)
        with self.assertRaises(ValueError):inventory.bind(dict(item,sha256='b'))

    def test_destination_rejects_old_or_outside_before_creation(self):
        for path in [a.OLD/'forbidden_new_folder',a.ROOT/'forbidden_new_folder',a.PREP/'..'/'forbidden_new_folder']:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):a.audit_destination(path)
                self.assertFalse(path.exists())
        self.assertEqual(a.audit_destination(a.PREP/'valid_new_folder'),(a.PREP/'valid_new_folder').resolve())

    def test_controller_binds_canonical_plan_not_physical_file_newline_hash(self):
        plan={'schema':'frozen','nested':{'exact':True}}
        canonical=a.c.digest(plan)
        physical=hashlib.sha256((a.c.canonical(plan)+'\n').encode()).hexdigest()
        self.assertNotEqual(canonical,physical)
        a.verify_controller_binding({'plan_sha256':canonical},plan)
        with self.assertRaises(ValueError):a.verify_controller_binding({'plan_sha256':physical},plan)


if __name__=='__main__':unittest.main()
