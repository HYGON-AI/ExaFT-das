import copy
import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from exaft_megatron_patch.car import (
    BypassCost,
    CheckpointCost,
    MigrationCost,
    Throughput,
)
from exaft_megatron_patch.car_profile import CostModel, configuration_id


CHECKPOINT_TOPOLOGY = {
    "model": "llama8b",
    "layout": {"dp": 4, "pp": 1, "tp": 8},
    "workload": {"global_batch_size": 64, "sequence_length": 1024},
}
BYPASS_TOPOLOGY = {
    "model": "llama8b",
    "layout": {"dp": 3, "pp": 1, "tp": 8},
    "workload": {"global_batch_size": 64, "sequence_length": 1024},
}
MIGRATION_TOPOLOGY = {
    "model": "llama8b",
    "layout": {"dp": 4, "pp": 1, "tp": 8},
    "workload": {"global_batch_size": 64, "sequence_length": 1024},
    "placement": "replacement",
}


def complete_profile():
    checkpoint_id = configuration_id(CHECKPOINT_TOPOLOGY)
    bypass_id = configuration_id(BYPASS_TOPOLOGY)
    migration_id = configuration_id(MIGRATION_TOPOLOGY)
    return {
        "schema": "exaft.car.profile.v1",
        "configurations": {
            checkpoint_id: {
                "topology": copy.deepcopy(CHECKPOINT_TOPOLOGY),
                "throughput": 25,
                "checkpoint": {
                    "restart_seconds": 2,
                    "bandwidth_bytes_per_second": 10,
                    "init_seconds": 3,
                },
            },
            bypass_id: {
                "topology": copy.deepcopy(BYPASS_TOPOLOGY),
                "throughput": 20,
                "bypass": {
                    "reconfigure_seconds": 1.5,
                    "adapt_seconds": 2.5,
                },
            },
            migration_id: {
                "topology": copy.deepcopy(MIGRATION_TOPOLOGY),
                "throughput": 25,
                "migration": {
                    "allocate_seconds": 4,
                    "bandwidth_bytes_per_second": 30,
                    "join_seconds": 5,
                    "adapt_seconds": 6,
                },
            },
        },
    }


class ConfigurationIdTest(unittest.TestCase):
    def test_canonical_json_hash_covers_nested_topology_and_workload(self):
        topology = {"nested": {"z": 2, "a": 1}, "model": "llama8b", "dp": 4}
        reordered = {"dp": 4, "model": "llama8b", "nested": {"a": 1, "z": 2}}

        self.assertEqual(
            configuration_id(topology),
            "34696acc749c722242caa3b38efe24ba472d360a81965116aac6b2a1405f67bf",
        )
        self.assertEqual(configuration_id(reordered), configuration_id(topology))

    def test_nonfinite_topology_values_are_rejected(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                configuration_id({"layout": {"dp": value}})


class CostModelTest(unittest.TestCase):
    def test_costs_return_exact_car_types_and_actual_fault_state_bytes(self):
        model = CostModel(complete_profile())

        costs = model.costs(
            {
                "checkpoint": CHECKPOINT_TOPOLOGY,
                "bypass": BYPASS_TOPOLOGY,
                "migration": MIGRATION_TOPOLOGY,
            },
            {"checkpoint": 120, "migration": 300},
        )

        self.assertEqual(
            costs["checkpoint"],
            CheckpointCost(
                restart_seconds=2,
                state_bytes=120,
                bandwidth_bytes_per_second=10,
                init_seconds=3,
                throughput=Throughput(
                    25,
                    "samples",
                    configuration_id(CHECKPOINT_TOPOLOGY),
                ),
            ),
        )
        self.assertEqual(
            costs["bypass"],
            BypassCost(
                reconfigure_seconds=1.5,
                adapt_seconds=2.5,
                throughput=Throughput(
                    20,
                    "samples",
                    configuration_id(BYPASS_TOPOLOGY),
                ),
            ),
        )
        self.assertEqual(
            costs["migration"],
            MigrationCost(
                allocate_seconds=4,
                state_bytes=300,
                bandwidth_bytes_per_second=30,
                join_seconds=5,
                adapt_seconds=6,
                throughput=Throughput(
                    25,
                    "samples",
                    configuration_id(MIGRATION_TOPOLOGY),
                ),
            ),
        )

    def test_exact_configuration_lookup_does_not_reuse_nearby_measurements(self):
        model = CostModel(complete_profile())
        changed_workload = copy.deepcopy(BYPASS_TOPOLOGY)
        changed_workload["workload"]["sequence_length"] = 2048

        costs = model.costs(
            {
                "checkpoint": CHECKPOINT_TOPOLOGY,
                "bypass": changed_workload,
                "migration": MIGRATION_TOPOLOGY,
            },
            {"checkpoint": 120, "migration": 300},
        )

        self.assertIsNone(costs["bypass"])

    def test_missing_measurements_never_create_estimates(self):
        data = complete_profile()
        configurations = data["configurations"]
        configurations[configuration_id(CHECKPOINT_TOPOLOGY)].pop("throughput")
        configurations[configuration_id(BYPASS_TOPOLOGY)]["bypass"].pop("adapt_seconds")
        configurations[configuration_id(MIGRATION_TOPOLOGY)].pop("migration")

        costs = CostModel(data).costs(
            {
                "checkpoint": CHECKPOINT_TOPOLOGY,
                "bypass": BYPASS_TOPOLOGY,
                "migration": MIGRATION_TOPOLOGY,
            },
            {"checkpoint": 120, "migration": 300},
        )

        self.assertEqual(
            costs,
            {"checkpoint": None, "bypass": None, "migration": None},
        )

    def test_latest_training_and_recovery_observations_preserve_other_data(self):
        data = complete_profile()
        model = CostModel(data)
        model.observe_training(BYPASS_TOPOLOGY, samples=600, seconds=20)
        model.observe_training(BYPASS_TOPOLOGY, samples=450, seconds=10)
        model.observe_recovery(
            "bypass", BYPASS_TOPOLOGY, {"adapt_seconds": 7}
        )

        cost = model.costs(
            {"bypass": BYPASS_TOPOLOGY},
            {},
        )["bypass"]
        self.assertEqual(
            cost,
            BypassCost(
                reconfigure_seconds=1.5,
                adapt_seconds=7,
                throughput=Throughput(
                    45,
                    "samples",
                    configuration_id(BYPASS_TOPOLOGY),
                ),
            ),
        )

        persisted = model.to_dict()
        persisted["configurations"][configuration_id(BYPASS_TOPOLOGY)][
            "bypass"
        ]["adapt_seconds"] = 999
        self.assertEqual(
            model.to_dict()["configurations"][configuration_id(BYPASS_TOPOLOGY)][
                "bypass"
            ]["adapt_seconds"],
            7,
        )
        self.assertEqual(
            data["configurations"][configuration_id(BYPASS_TOPOLOGY)]["throughput"],
            20,
        )

    def test_legacy_profile_is_exported_with_current_schema(self):
        profile = complete_profile()
        profile["schema"] = "ftccl.car.profile.v1"
        migrated = CostModel(profile).to_dict()
        self.assertEqual(migrated["schema"], "exaft.car.profile.v1")
        self.assertEqual(migrated["configurations"], profile["configurations"])

    def test_observation_creates_only_the_exact_configuration_record(self):
        model = CostModel({"schema": "exaft.car.profile.v1", "configurations": {}})
        model.observe_training(CHECKPOINT_TOPOLOGY, samples=100, seconds=4)
        model.observe_recovery(
            "checkpoint",
            CHECKPOINT_TOPOLOGY,
            {"restart_seconds": 1, "bandwidth_bytes_per_second": 50},
        )

        record = model.to_dict()["configurations"][configuration_id(CHECKPOINT_TOPOLOGY)]
        self.assertEqual(record["topology"], CHECKPOINT_TOPOLOGY)
        self.assertEqual(record["throughput"], 25)
        self.assertEqual(
            record["checkpoint"],
            {"restart_seconds": 1, "bandwidth_bytes_per_second": 50},
        )
        self.assertIsNone(
            model.costs(
                {"checkpoint": CHECKPOINT_TOPOLOGY}, {"checkpoint": 100}
            )["checkpoint"]
        )

    def test_profile_rejects_malformed_schema_or_configuration_identity(self):
        malformed = [
            {},
            {"schema": "exaft.car.profile.v2", "configurations": {}},
            {"schema": "exaft.car.profile.v1", "configurations": []},
            {
                "schema": "exaft.car.profile.v1",
                "configurations": {
                    "wrong-id": {"topology": copy.deepcopy(CHECKPOINT_TOPOLOGY)}
                },
            },
        ]
        for data in malformed:
            with self.subTest(data=data), self.assertRaises(ValueError):
                CostModel(data)

    def test_invalid_supplied_measurements_and_state_bytes_are_rejected(self):
        invalid_profile_values = [
            ("throughput", 0),
            ("throughput", -1),
            ("throughput", float("nan")),
            ("throughput", float("inf")),
            ("checkpoint.restart_seconds", -1),
            ("checkpoint.restart_seconds", float("nan")),
            ("checkpoint.bandwidth_bytes_per_second", 0),
            ("checkpoint.bandwidth_bytes_per_second", float("inf")),
        ]
        for field, value in invalid_profile_values:
            with self.subTest(field=field, value=value):
                data = complete_profile()
                record = data["configurations"][configuration_id(CHECKPOINT_TOPOLOGY)]
                if "." in field:
                    section, name = field.split(".")
                    record[section][name] = value
                else:
                    record[field] = value
                with self.assertRaises(ValueError):
                    CostModel(data)

        model = CostModel(complete_profile())
        for value in (-1, 1.5, float("nan"), float("inf"), True):
            with self.subTest(state_bytes=value), self.assertRaises(ValueError):
                model.costs(
                    {"checkpoint": CHECKPOINT_TOPOLOGY},
                    {"checkpoint": value},
                )

    def test_invalid_observations_and_unknown_phase_names_are_rejected(self):
        model = CostModel(complete_profile())
        for samples, seconds in ((0, 1), (-1, 1), (1, 0), (1, float("nan"))):
            with self.subTest(samples=samples, seconds=seconds):
                with self.assertRaises(ValueError):
                    model.observe_training(CHECKPOINT_TOPOLOGY, samples, seconds)

        invalid_recovery = [
            ("checkpoint", {"state_bytes": 1}),
            ("checkpoint", {"throughput": 1}),
            ("checkpoint", {"configuration": "other"}),
            ("checkpoint", {"join_seconds": 1}),
            ("unknown", {"adapt_seconds": 1}),
            ("bypass", {"adapt_seconds": -1}),
            ("migration", {"join_seconds": float("nan")}),
            ("migration", {"bandwidth_bytes_per_second": 0}),
        ]
        for strategy, phases in invalid_recovery:
            with self.subTest(strategy=strategy, phases=phases):
                with self.assertRaises(ValueError):
                    model.observe_recovery(strategy, MIGRATION_TOPOLOGY, phases)


if __name__ == "__main__":
    unittest.main()
