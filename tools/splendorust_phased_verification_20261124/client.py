"""Explicit service-phase callback for the unchanged acceptance predicates.

Callers supply trusted commit references from their frozen coordinator state.
This class never discovers or trusts a checkpoint merely because a file exists.
Final raw archive integrity and outer owner exit remain separate obligations.
"""
from pathlib import Path
import sys
from . import checkpoints,service,engine
from .content import FreshContentEpoch,canonical,require
from .qualification import unique,write
from tools.splendorust_live4096_resume3_20261123 import common as old
from tools.splendorust_live4096_resume3_20261123.live import shared_records

class ServicePhaseVerifier:
    def __init__(self,*,original_plan,checker_sources,limits,attempt_base,
                 trusted_references=(),sequence=0,previous=None):
        self.original_plan=original_plan;self.checker_sources=checker_sources;self.limits=limits
        self.attempt_base=attempt_base;self.sequence=sequence;self.previous=previous;self.counter=0
        self.trusted={};self.records=[]
        for reference in trusted_references:
            require(reference['phase_key'] not in self.trusted,'One authoritative reference per phase')
            self.trusted[reference['phase_key']]=reference

    def __call__(self,receipts,plan,boundary=lambda:None):
        old.verify([self.original_plan]);require(canonical(old.read(old.resolve(self.original_plan)))==canonical(plan),
            'Phase callback belongs to the same frozen scientific plan')
        closure=service.service_artifacts(receipts,plan)
        spec=checkpoints.make_phase_spec(original_plan=self.original_plan,checker_sources=self.checker_sources,
            phase='closed_service',parameters=dict(receipts=receipts,codec=shared_records.codec_parameters(),python=old.artifact(sys.executable)),
            inputs=closure['artifacts'],path_sets=closure['path_sets'],absences=closure['absences'])
        attempt=self.attempt_base+f'/phase{self.counter:04d}';self.counter+=1
        externals=[x for x in unique([spec['original_plan'],*spec['checker_sources'],*spec['inputs']]) if Path(x['path']).is_absolute()]
        epoch=FreshContentEpoch(old.ROOT,boundary=boundary,external_inputs=externals)
        reference=self.trusted.get(spec['phase_key'])
        if reference is not None:
            result=engine.reuse_phase(reference,spec,epoch=epoch,boundary=boundary)
            proof=result['proof'];content=epoch.finish()
            receipt=write(attempt+'/reuse.json',dict(status='passed',reference=reference,content=content,
                semantic_verifier_calls=0,scientific_acceptance_granted=False))
        else:
            result=engine.run_phase(spec,attempt,self.limits,operation='fast',boundary=boundary)
            require(result['execution']['status']=='passed','Closed-service verification must complete successfully')
            reference=checkpoints.publish_completion(old.ROOT,attempt,spec,result['candidate'],result['execution_artifact'],
                epoch=epoch,sequence=self.sequence,trusted_previous=self.previous)
            content=epoch.finish();proof=result['proof']
            receipt=write(attempt+'/authority.json',dict(reference=reference,content=content,
                scientific_acceptance_granted=False))
            self.previous=reference['commit'];self.sequence+=1;self.trusted[spec['phase_key']]=reference
        self.records.append(dict(receipt=receipt,reference=reference))
        return proof
