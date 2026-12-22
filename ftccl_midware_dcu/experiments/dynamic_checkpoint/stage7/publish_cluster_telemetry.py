#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Publish a completed capture round with the Stage 7 Cluster Manager methods."""

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, List


DETECTOR_METHODS = (
    "_parse_hcu_output", "fix_json_format", "_parse_mem_info", "_parse_nodes_output", "parse_clush_output",
)
MONITOR_METHODS = (
    "_ensure_dir", "_generate_hw_summary", "_save_hw_detail_by_node", "_write_json_file",
    "_append_to_json", "_update_node_status",
)
SOURCE_SHA256 = {
    "fault_detection.py": "9bf88d7f193712cce5775254fa5f17e529643d78d133dfd5fcfec8206a8f9df3",
    "nhc_monitor.py": "bc0875736f19ee347eee2bc63a5ab8ce539bbb880ce6984ab85e5c001d1df640",
}
HCU_FIELDS = {
    "HCU memory use (%)", "Average Graphics Package Power (W)", "HCU use (%)", "Available memory size (MiB)",
}
NODE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
NHC_RESULT = re.compile(r"^[ \t]*\[CHECK RESULT\]:[ \t]*\S[^\r\n]*$", re.MULTILINE)
LOG = logging.getLogger("stage7.cluster_telemetry")


def native_methods(source, class_name, names):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256[source.name]:
        raise ValueError(f"Cluster Manager source differs from the audited copy: {source}")
    module = ast.parse(raw, filename=str(source))
    cls = next(item for item in module.body if isinstance(item, ast.ClassDef) and item.name == class_name)
    cls.body = [item for item in cls.body if isinstance(item, ast.FunctionDef) and item.name in names]
    cls.bases = cls.keywords = cls.decorator_list = []
    module.body = [cls]
    scope = dict(json=json, os=os, re=re, math=math, datetime=datetime, logger=LOG,
                 Any=Any, Dict=Dict, List=List,
                 # Our clush envelope always names one validated literal hostname.
                 node_expr_parser=lambda node: [node])
    exec(compile(module, str(source), "exec"), scope)
    return scope[class_name]()


def block(node, payload):
    return f"---------------\n{node}\n---------------\n{payload}"


def parse_hcu(detector, node, payload):
    try:
        cards = json.loads(detector.fix_json_format(" ".join(payload.splitlines())))
    except json.JSONDecodeError:
        return {}
    if not isinstance(cards, dict):
        return {}
    # The native parser defaults missing fields to zero. Admit only measured card rows.
    cards = {name: info for name, info in cards.items()
             if isinstance(info, dict) and HCU_FIELDS.issubset(info)}
    return detector._parse_hcu_output(f"{node}: {json.dumps(cards)}").get(node, {})


def read_capture(directory):
    capture, files = {}, {}
    for path in sorted(directory.iterdir()):
        if path.name == "captured_at.txt" or path.stem in ("hy-smi", "free", "scontrol", "nhc"):
            raw = path.read_bytes()
            capture[path.name] = raw.decode("utf-8", errors="replace")
            files[path.name] = {"sha256": hashlib.sha256(raw).hexdigest(), "mtime": path.stat().st_mtime}
    return capture, files


def successful_output(capture, name):
    return capture.get(f"{name}.txt", "") if capture.get(f"{name}.exit", "0").strip() == "0" else ""


def collect(detector, captures):
    hcu, health, inputs, epochs = {}, {}, {}, []
    mem, nodes = [], []
    for directory in sorted(captures.iterdir()):
        if not directory.is_dir():
            continue
        node = directory.name
        if not NODE_NAME.fullmatch(node):
            raise ValueError(f"Expected a literal Slurm hostname: {directory}")
        capture, files = read_capture(directory)
        if not files:
            continue
        epoch = max(file["mtime"] for file in files.values())
        if "captured_at.txt" in capture:
            captured = float(capture["captured_at.txt"].strip())
            if not math.isfinite(captured) or captured <= 0:
                raise ValueError(f"Invalid capture epoch: {directory / 'captured_at.txt'}")
            epoch = max(epoch, captured)
        epochs.append(epoch)

        card_rows = parse_hcu(detector, node, successful_output(capture, "hy-smi"))
        if card_rows:
            hcu[node] = card_rows
        mem_rows = detector._parse_mem_info(block(node, successful_output(capture, "free")))
        mem.extend(row for row in mem_rows if row["node"] == node)
        slurm = successful_output(capture, "scontrol")
        if slurm:
            nodes.extend(row for row in detector._parse_nodes_output(slurm) if row["node"] == node)

        nhc = successful_output(capture, "nhc")
        if "nhc.exit" in capture and len(NHC_RESULT.findall(nhc)) == 1:
            passed = detector.parse_clush_output(block(node, nhc))
            health[node] = "normal" if node in passed else "abnormal"
        inputs[node] = {"files": files, "hcu_cards": sorted(card_rows), "memory": bool(mem_rows),
                        "nhc_status": health.get(node)}
    # The native format has second resolution. Round up the latest input time.
    stamp = datetime.fromtimestamp(math.ceil(max(epochs))).strftime("%Y-%m-%d %H:%M:%S") if epochs else None
    return stamp, (mem, hcu, nodes), health, inputs


def publish(monitor, work_dir, stamp, hardware, health):
    workspace = work_dir / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    mem, hcu, nodes = hardware
    detail_nodes = sorted(set(hcu) | {row["node"] for row in mem + nodes})
    with tempfile.TemporaryDirectory(dir=work_dir) as staging:
        stage = Path(staging)
        monitor.hw_detail_dir = stage / "hw_detail"
        monitor.hw_summary_file = stage / "hw_summary.json"
        monitor.node_status_file = stage / "node_status.json"
        monitor._node_status = {}

        expected_files = []
        if detail_nodes:
            summary = monitor._generate_hw_summary(*hardware, stamp)
            basename = Path(summary["detail_file"]).stem
            monitor._save_hw_detail_by_node(*hardware, basename, stamp)
            monitor._append_to_json(monitor.hw_summary_file, {stamp: summary})
            expected_files += [monitor.hw_detail_dir / node / f"{basename}.json" for node in detail_nodes]
            expected_files.append(monitor.hw_summary_file)
        if health:
            for status in ("normal", "abnormal"):
                monitor._update_node_status([node for node in health if health[node] == status], status, stamp)
            expected_files.append(monitor.node_status_file)

        # Native writers log IO failures. Verify their staged output before publishing.
        for path in expected_files:
            if not path.is_file() or path.stat().st_size == 0:
                raise OSError(f"Native serializer did not produce {path.relative_to(stage)}")
        for path in expected_files:
            destination = workspace / path.relative_to(stage)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if path.parent == stage:
                with destination.open("ab") as stream:
                    stream.write(path.read_bytes())
            else:
                os.replace(path, destination)
    return detail_nodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cm-source", type=Path, required=True, help="Directory of audited Cluster Manager source copies")
    parser.add_argument("--captures", type=Path, required=True, help="Completed capture round with one directory per node")
    parser.add_argument("--work-dir", type=Path, required=True, help="Test-local Cluster Manager WORK_DIR")
    parser.add_argument("--controlled-fixture", action="store_true", help="Label the evidence as a controlled fixture")
    args = parser.parse_args()
    source, captures, work_dir = args.cm_source.resolve(), args.captures.resolve(), args.work_dir.resolve()
    try:
        detector = native_methods(source / "fault_detection.py", "FaultDetection", DETECTOR_METHODS)
        monitor = native_methods(source / "nhc_monitor.py", "NHCMonitor", MONITOR_METHODS)
        stamp, hardware, health, inputs = collect(detector, captures)
        detail_nodes = publish(monitor, work_dir, stamp, hardware, health)
        evidence = {"origin": "controlled_fixture" if args.controlled_fixture else "measured_capture",
                    "capture_dir": str(captures), "capture_timestamp_local": stamp,
                    "published_at_utc": datetime.now(timezone.utc).isoformat(),
                    "cm_sources": SOURCE_SHA256, "inputs": inputs,
                    "hardware_nodes": detail_nodes, "nhc": health}
        line = json.dumps(evidence, sort_keys=True)
        with (work_dir / "stage7-telemetry.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0 if detail_nodes or health else 1


if __name__ == "__main__":
    raise SystemExit(main())
