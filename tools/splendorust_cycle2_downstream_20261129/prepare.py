"""Build unsigned contracts only. Never start a worker or publish an approval."""
from tools.splendorust_cycle2_20261125 import common as c
from tools.splendorust_cycle2_live_20261125_v2.provenance import merge
from . import binding_execution, training_execution
from .handover import COLLECTION, COLLECTION_SHA, PREVIOUS, REQUEST_SHA
from .inventory import c201_sources, candidate_sources


DEST = c.PREP / "downstream_c201_01"
FOLDERS = {key: (c.PREP / area / "downstream_c201_01" / name).relative_to(c.ROOT).as_posix()
           for key, area, name in (
               ("training_driver", "training", "scientific_driver"),
               ("live_prepared", "live", "prepared"), ("live_review", "live", "binding_review"),
               ("live_driver", "live", "scientific_driver"))}


def unsigned(original):
    contract = dict(original)
    contract.pop("independent_review")
    contract["sources"] = merge(contract["sources"], candidate_sources())
    return contract


def training_contracts(folder=DEST / "training"):
    old = c.PREP / "training"
    scientific = unsigned(c.read(old / "scientific_freeze03.json"))
    qualification = unsigned(c.read(old / "qualification_freeze03.json"))
    plan = training_execution.read_bound(scientific["implementation_plan"])
    plan["source_inputs"] = merge(plan["source_inputs"], candidate_sources())
    implementation = c.publish(folder / "implementation_plan.json", plan)
    for name, contract in (("qualification", qualification), ("scientific", scientific)):
        contract["implementation_plan"] = implementation
        c.publish(folder / (name + "_contract.json"), contract)


def reviewed(stage_item, unsigned_path, execution):
    stage = execution.validate_stage(stage_item, c.artifact(c.PLAN))
    contract = {k: v for k, v in stage.items() if k != "independent_review"}
    c.require(contract == c.read(unsigned_path), "External review belongs to these exact candidate bytes")


def binding_contract(training_stage, folder=DEST / "binding"):
    reviewed(training_stage, DEST / "training/scientific_contract.json", training_execution)
    old = c.read(c.PREP / "binding_review_v2/production_review_freeze01.json")
    template = training_execution.read_bound(old["binding_review_template"])
    inventory = training_execution.read_bound(template["static_inventory"])
    inventory["sources"] = merge(inventory["sources"], candidate_sources())
    inventory_item = c.publish(folder / "static_inventory.json", inventory)
    template.update(training_stage=training_stage, static_inventory=inventory_item,
                    training_driver_root=FOLDERS["training_driver"], prepared_folder=FOLDERS["live_prepared"] + "/effective")
    template_item = c.publish(folder / "template.json", template)
    contract = unsigned(old)
    contract.update(binding_review_static_inventory=inventory_item, binding_review_template=template_item)
    contract["sources"] = merge(contract["sources"], [template_item, inventory_item, training_stage])
    return c.publish(folder / "stage_contract.json", contract)


def queue_contract(training_stage, training_exit, binding_stage, folder=DEST / "queue"):
    reviewed(training_stage, DEST / "training/scientific_contract.json", training_execution)
    reviewed(binding_stage, DEST / "binding/stage_contract.json", binding_execution)
    qualified = training_execution.read_bound(training_exit)
    successful = training_execution.validate_exit(qualified)
    request = training_execution.read_bound(qualified["request"])
    reviewed(request["stage"], DEST / "training/qualification_contract.json", training_execution)
    original = c.read(PREVIOUS / "driver_request.json")
    c.require(request["component"] == "training" and request["mode"] == "qualification" and
              request["release"] == original["release"] and
              training_execution.read_bound(successful["payload"]["result"])["status"] == "passed",
              "Actual candidate training qualification on the original clocks")
    config = training_execution.read_bound(original["configuration"])
    del config["preserved_queue_exit"]
    config.update(schema="cycle2_downstream_configuration_c201_v1", folders=dict(FOLDERS),
                  training_stage=training_stage, training_qualification_exit=training_exit,
                  binding_stage=binding_stage, binding_template=c.artifact(DEST / "binding/template.json"),
                  predecessor_queue_request=c.artifact(PREVIOUS / "driver_request.json"),
                  collection_request=c.artifact(COLLECTION))
    c.require(config["predecessor_queue_request"]["sha256"] == REQUEST_SHA and
              config["collection_request"]["sha256"] == COLLECTION_SHA,
              "Exact self-stopped predecessor and c201 rerun collection request")
    c.require(all(not (c.ROOT / name).exists() for name in FOLDERS.values()), "Fresh downstream destinations")
    configuration = c.publish(folder / "configuration.json", config)
    contract = unsigned(training_execution.read_bound(original["stage"]))
    contract["succession_configuration"] = configuration
    contract["sources"] = merge(contract["sources"], c201_sources(), [configuration, *(
        config[key] for key in ("binding_stage", "binding_template", "training_stage",
                                "training_qualification_exit", "predecessor_queue_request", "collection_request"))])
    return c.publish(folder / "stage_contract.json", contract)
