"""Explicit component API for the native-owned cycle2 worker.

The outer execution.worker calls verify_runtime_sources once and passes the
actual receipt. The CLI delegates to that same entry point; no second guard or
alternate unsupervised training route exists.
"""
import argparse
from pathlib import Path

from . import common as c
from tools import future_training_rules_20261021 as guard

MODES=('qualification','cache_train','audit_train','fit_r0','fit_r1','fit_audit_r0','fit_audit_r1',
       'commit','cache_assessment','audit_assessment','offline','offline_audit')
MODEL_MODES=('qualification','fit_r0','fit_r1','offline')


def run_mode(mode,plan,inputs,folder,boundary,runtime_sources):
    c.validate_plan(plan);c.require(mode in MODES,'Fixed cycle2 training entry point')
    c.require(runtime_sources==guard.SOURCE_HASHES,'Actual single corrected-source startup receipt supplied by owned worker')
    folder=Path(folder);c.destination(folder/'startup.json');boundary()
    runtime=None
    if mode in MODEL_MODES:
        import psutil
        c.require(psutil.Process().cpu_affinity()==[0],'Same qualified single CPU0 numerical route')
        from . import fit
        runtime=fit.configure_runtime()
    c.save(folder/'startup.json',dict(mode=mode,runtime_sources=runtime_sources,runtime=runtime,
        parent_weights_sha256=c.PARENT_WEIGHTS,**c.IDENTITY))
    from . import corpus,fit,seal
    if mode=='qualification':
        from . import qualification
        item=qualification.run(plan,inputs,folder,boundary)
    elif mode in ('cache_train','cache_assessment'):
        release=None if mode=='cache_train' else seal.acquire_release(inputs['commitment'],boundary)
        if release is not None:seal.mark_opened(release,boundary)
        item=corpus.build(inputs['collection_acceptance'],'train' if mode=='cache_train' else 'assessment',folder,boundary,
            acceptance_exit=inputs['collection_acceptance_exit'],release=release)
    elif mode in ('audit_train','audit_assessment'):
        release=None if mode=='audit_train' else seal.acquire_release(inputs['commitment'],boundary)
        item=corpus.audit(inputs['cache_manifest'],folder,boundary,release=release)
    elif mode in ('fit_r0','fit_r1'):
        dataset=corpus.Dataset(inputs['cache_acceptance'],boundary)
        item=fit.run_fit(plan,'cycle2_'+mode[-2:],dataset,folder,boundary)
    elif mode in ('fit_audit_r0','fit_audit_r1'):
        dataset=corpus.Dataset(inputs['cache_acceptance'],boundary)
        value=fit.audit_fit(inputs['fit_result'],dataset,boundary)
        c.require(value['fit_id']=='cycle2_'+mode[-2:],'Exact requested independent fit audit')
        item=c.save(folder/'fit_audit.json',value)
    elif mode=='commit':item=seal.commit(plan,inputs['records'],folder,boundary)
    else:
        from . import offline
        release=seal.acquire_release(inputs['commitment'],boundary)
        training=corpus.Dataset(inputs['training_cache'],boundary)
        assessment=corpus.Dataset(inputs['assessment_cache'],boundary,release=release)
        if mode=='offline':item=offline.run(plan,inputs['commitment'],training,assessment,folder,boundary)
        else:item=c.save(folder/'offline_audit.json',offline.audit(inputs['offline_result'],training,assessment,boundary))
    boundary();return dict(result=item)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--folder',required=True);parser.add_argument('--request-sha256',required=True)
    args=parser.parse_args()
    from tools.splendorust_cycle2_downstream_20261129.training_execution import worker
    raise SystemExit(worker(Path(args.folder).absolute(),args.request_sha256))


if __name__=='__main__':main()
