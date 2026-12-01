"""Read-only admission of the successor after the waiting c157-route queue stopped itself.

The 29 Nov waiting coordinator (request fc7764a2...) read the failed c157-route collection
result (collection stopped in c201 on 29 Nov 15:59) and failed closed while still waiting:
no intent, delegation or downstream folder. The c201 rerun collection (request 9d48aeda...)
then completed on 30 Nov. This successor waits on that c201 request instead.
"""
from tools.splendorust_collection4096_resume_20261118_v2.ownership import verify_observations
from tools.splendorust_cycle2_20261125 import common as c, execution_v4 as old_execution
from tools.splendorust_cycle2_20261125 import reproduction_c201 as rerun
from tools.splendorust_cycle2_20261125 import succession_launch_recovery_20261129 as predecessor
from tools.splendorust_cycle2_20261125 import succession_recovery_20261129 as history


PREVIOUS = c.PREP / "succession_recovery_20261129/scientific_driver01"
SUCCESSOR = c.PREP / "downstream_c201_01/scientific_driver"
REQUEST_SHA = "fc7764a2068cb04380b326c9ed00058eb46e92b7a59786aa1916b3e3410054e2"
COLLECTION = rerun.DRIVER / "driver_request.json"
COLLECTION_SHA = "9d48aeda88cdb64e4e807c30af1991ad012776353a8f2e361efb47e73889ba3e"
STOP = "ValueError: CYCLE2: Failed or alien driver result stops succession\n"
WAIT = "collection = self.wait_driver(self.config['collection_request'], 'collection')"
OBSERVED = "ValueError: CYCLE2: Observed driver exit zero\n"


def verify_self_stop(exit_record, observer, driver, result, request, observed_exit, result_item, alive):
    """The predecessor's own failed result, then an observed nonzero exit with an empty accounted Job."""
    identity, watcher = driver["identity"], driver["parent"]
    c.require(driver["request"] == request and exit_record["request"] == request and
              observer["request"] == request and observer["observed_exit"] == observed_exit and
              exit_record["identity"] == identity and exit_record["observer_identity"] == watcher and
              observer["identity"] == watcher and observer["status"] == exit_record["status"] == "failed",
              "Only the identified self-stopped waiting driver and its own observer")
    c.require(exit_record["command"] == exit_record["observed_command"] == driver["command"] ==
              predecessor.command(request, "driver") and driver["role"] == "driver" and
              driver["windows_job_assigned"] is True and type(exit_record["actual_exit_code"]) is int and
              exit_record["actual_exit_code"] != 0 and exit_record["result"] == result_item and
              exit_record["cleanup_errors"] == [] and type(exit_record["error"]) is str and
              exit_record["error"].endswith(OBSERVED), "Observed nonzero exit after the driver's own failed result")
    error = result["error"]
    c.require(result["request"] == request and result["identity"] == identity and result["status"] == "failed" and
              result["payload"] is None and result["delegations_pending_or_complete"] == [] and
              type(error) is str and error.endswith(STOP) and WAIT in error and "in completed_driver" in error,
              "The predecessor stopped itself on the failed collection result while still waiting")
    proof = exit_record["custody"]
    verify_observations(dict(proof, identity=identity))
    c.require(proof["status"] == "retired" and proof["forced_retirement"] is True and
              proof["actual_exit_confirmed"] is True and
              proof["clean_exit_claimed"] is False and proof["actual_job_empty"] is True and
              proof["all_job_members_accounted"] is True and proof["cleanup_errors"] == [] and
              proof["job_accounting"]["active"] == 0 and proof["job_accounting"]["total"] ==
              len(proof["identities"]) == len(proof["exit_codes"]) and identity in proof["identities"] and
              proof["identities"] == proof["observed_owned_identities"] and
              proof["exit_codes"][proof["identities"].index(identity)] == exit_record["actual_exit_code"] and
              all(not alive(ident) for ident in [watcher, *proof["identities"]]),
              "Retained identities, actual nonzero exit and empty predecessor job")


def verify_stopped_queue(config):
    request = c.artifact(PREVIOUS / "driver_request.json")
    c.require(request["sha256"] == REQUEST_SHA and config["predecessor_queue_request"] == request,
              "Exact November 29 waiting predecessor")
    original = predecessor.request(request)
    old = old_execution.read_bound(original["configuration"])
    history.preserved_queue(old)
    exit_item = c.artifact(PREVIOUS / "observed_driver_exit.json")
    result_item = c.artifact(PREVIOUS / "driver_result.json")
    verify_self_stop(old_execution.read_bound(exit_item), c.read(PREVIOUS / "observer_result.json"),
                     c.read(PREVIOUS / "driver_release.json"), old_execution.read_bound(result_item),
                     request, exit_item, result_item, old_execution.exact_alive)
    record = rerun.contract()
    stopped_collection = old_execution.read_bound(record["prior_result"])
    c.require(c.read(PREVIOUS / "collection_waiting.json")["request"] == old["collection_request"] ==
              record["prior_request"] and stopped_collection["request"] == record["prior_request"] and
              stopped_collection["status"] == "failed",
              "The predecessor waited on the failed c157-route collection that the c201 rerun replaced")
    collection = c.artifact(COLLECTION)
    c.require(collection["sha256"] == COLLECTION_SHA and config["collection_request"] == collection,
              "Successor waits on the exact c201 rerun collection request")
    stage = old_execution.read_bound(old_execution.read_bound(collection)["stage"])
    c.require(stage["recovery_contract"] == c.artifact(rerun.PREP / "recovery_contract.json") and
              old_execution.read_bound(stage["recovery_contract"]) == record and
              record["prior_request"]["sha256"] == rerun.PRIOR_REQUEST_SHA256,
              "The c201 request binds exactly this recovery contract and the stopped collection request")
    c.require(all(config[k] == old[k] for k in ("global_plan", "clone_recovery_exit", "poll_seconds")),
              "Same scientific plan, clone recovery and polling")
    for name in ("collection_closed.json", "intents", "delegated"):
        c.require(not (PREVIOUS / name).exists(), "Predecessor crossed the waiting boundary: " + name)
    c.require(all(not (c.ROOT / path).exists() for path in old["folders"].values()),
              "Old downstream destinations must remain unused")
    new = {c.ROOT / path for path in config["folders"].values()}
    c.require(new.isdisjoint(c.ROOT / path for path in old["folders"].values()) and SUCCESSOR not in new,
              "New downstream destinations are distinct from the old ones and from the successor")
    return exit_item
