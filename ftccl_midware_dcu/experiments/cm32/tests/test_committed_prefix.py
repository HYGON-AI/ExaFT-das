# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
"""Exercise the controller against concurrent appends beyond its commit."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from cm_ftccl.launcher import check_rank

with TemporaryDirectory() as tmp:
    old, new = (Path(tmp) / n for n in ("old", "new"))
    old.mkdir()
    new.mkdir()
    state = dict(step=8, samples=512, model="m", optimizer="o", rng="r", scheduler="s")
    update = dict(event="update", step=9, samples=576, skipped=0, loss=1.0)
    (old/"audit.jsonl").write_text(json.dumps(dict(event="save", **state))+"\n"+json.dumps(update)+"\n")
    path = new/"audit.jsonl"
    prefix = json.dumps(dict(event="load", **state))+"\n"+json.dumps(update)+"\n"
    source = dict(step=8, samples=512)
    commit = dict(step=9, samples=576)
    path.write_text(prefix+"\x00\n")
    assert check_rank(old, new, source, 9, commit) is None
    path.write_text("\x00\n"+prefix)
    try:
        check_rank(old, new, source, 9, commit)
    except json.JSONDecodeError:
        pass
    else:
        raise AssertionError("invalid record inside the commit was ignored")
    path.write_text(prefix.replace('"loss": 1.0', '"loss": 2.0'))
    assert check_rank(old, new, source, 9, commit) == dict(step=9,before=1.0,replay=2.0)
    print("PASS: committed prefix, malformed input and replay mismatch")
