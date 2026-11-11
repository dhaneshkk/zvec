# Copyright 2025-present the zvec project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Regression tests for data-integrity fixes.

* delete_by_filter() released the row but not its primary-key mapping, so a
  later insert() of the same key failed with ALREADY_EXISTS.
* WAL records larger than the replay limit were acknowledged, then ended
  crash recovery early, silently dropping them and every later write.
* CollectionOption gained ``sync_wal`` (fsync before a write call returns).
"""

from __future__ import annotations

import pickle
import subprocess
import sys
import textwrap

import pytest
import zvec
from zvec import (
    CollectionOption,
    CollectionSchema,
    DataType,
    Doc,
    FieldSchema,
    HnswIndexParam,
    InvertIndexParam,
    StatusCode,
    VectorSchema,
)


def _schema() -> CollectionSchema:
    return CollectionSchema(
        name="integrity",
        fields=[
            FieldSchema(
                "tag", DataType.INT64, nullable=False, index_param=InvertIndexParam()
            ),
            FieldSchema("payload", DataType.STRING, nullable=True),
        ],
        vectors=[
            VectorSchema(
                "v", DataType.VECTOR_FP32, dimension=4, index_param=HnswIndexParam()
            )
        ],
    )


def _doc(key: str, tag: int = 1, payload: str = "x") -> Doc:
    return Doc(
        id=key,
        fields={"tag": tag, "payload": payload},
        vectors={"v": [0.1, 0.2, 0.3, 0.4]},
    )


def _codes(results) -> list:
    return [r.code() for r in results]


def test_reinsert_after_delete_by_filter(tmp_path):
    c = zvec.create_and_open(path=str(tmp_path / "c"), schema=_schema())
    assert _codes(c.insert([_doc("k1"), _doc("k2"), _doc("k3", tag=2)])) == [
        StatusCode.OK
    ] * 3

    c.delete_by_filter("tag = 1")
    assert c.stats.doc_count == 1
    assert c.fetch(["k1", "k2"]) == {}

    # Used to fail with ALREADY_EXISTS because the id map still held k1/k2.
    assert _codes(c.insert([_doc("k1"), _doc("k2")])) == [StatusCode.OK] * 2
    assert c.stats.doc_count == 3
    assert set(c.fetch(["k1", "k2", "k3"]).keys()) == {"k1", "k2", "k3"}

    # Deleting again through the filter path must not error on rows that
    # are already gone, and the keys must stay reusable after a reopen.
    c.delete_by_filter("tag = 1")
    c.delete_by_filter("tag = 1")
    path = str(tmp_path / "c")
    del c
    c = zvec.open(path=path)
    assert _codes(c.insert([_doc("k1")])) == [StatusCode.OK]
    assert c.stats.doc_count == 2


def test_update_after_delete_by_filter_is_not_found(tmp_path):
    c = zvec.create_and_open(path=str(tmp_path / "c"), schema=_schema())
    c.insert([_doc("k1")])
    c.delete_by_filter("tag = 1")
    assert _codes(c.update([_doc("k1", tag=5)])) == [StatusCode.NOT_FOUND]


_CRASH_WRITER = textwrap.dedent(
    """
    import os, sys, zvec
    from zvec import (CollectionSchema, DataType, Doc, FieldSchema,
                      HnswIndexParam, VectorSchema)
    schema = CollectionSchema(
        name="wal",
        fields=[FieldSchema("payload", DataType.STRING, nullable=True)],
        vectors=[VectorSchema("v", DataType.VECTOR_FP32, dimension=4,
                              index_param=HnswIndexParam())])
    c = zvec.create_and_open(path=sys.argv[1], schema=schema)
    def doc(k, n):
        return Doc(id=k, fields={"payload": "x" * n},
                   vectors={"v": [0.1, 0.2, 0.3, 0.4]})
    codes = []
    codes += [r.code() for r in c.insert([doc("k1", 10)])]
    codes += [r.code() for r in c.insert([doc("k2", 5 * 1024 * 1024)])]
    codes += [r.code() for r in c.insert([doc("k3", 10)])]
    print(",".join(str(int(x)) for x in codes), flush=True)
    os._exit(0)  # simulate a crash: no close(), no flush()
    """
)


def test_crash_recovery_keeps_writes_after_a_large_record(tmp_path):
    path = str(tmp_path / "c")
    out = subprocess.run(
        [sys.executable, "-c", _CRASH_WRITER, path],
        capture_output=True,
        text=True,
        check=True,
    )
    acked = [int(x) for x in out.stdout.strip().splitlines()[-1].split(",")]
    assert acked == [0, 0, 0]

    c = zvec.open(path=path)
    # Before the fix recovery stopped at the 5 MiB record: only k1 survived.
    assert sorted(c.fetch(["k1", "k2", "k3"]).keys()) == ["k1", "k2", "k3"]
    assert c.stats.doc_count == 3


def test_sync_wal_option_roundtrip():
    assert CollectionOption().sync_wal is True
    opt = CollectionOption(sync_wal=False)
    assert opt.sync_wal is False
    assert "sync_wal" in repr(opt)
    restored = pickle.loads(pickle.dumps(opt))
    assert restored.sync_wal is False


@pytest.mark.parametrize("sync_wal", [True, False])
def test_writes_work_with_either_sync_mode(tmp_path, sync_wal):
    c = zvec.create_and_open(
        path=str(tmp_path / "c"),
        schema=_schema(),
        option=CollectionOption(sync_wal=sync_wal),
    )
    assert _codes(c.insert([_doc(f"k{i}") for i in range(10)])) == [
        StatusCode.OK
    ] * 10
    assert _codes(c.upsert([_doc("k0", tag=7)])) == [StatusCode.OK]
    assert _codes(c.delete(["k1"])) == [StatusCode.OK]
    assert c.stats.doc_count == 9
