from pathlib import Path
import json, re, hashlib, os
import numpy as np
from threadpoolctl import threadpool_limits

os.chdir(Path(__file__).resolve().parent)
limits = threadpool_limits(1)


def rows(path):
    return [
        json.loads(l)
        for l in Path("data", path + ".jsonl").read_text("utf8").splitlines()
    ]


def save(name, obj):
    Path("out/" + name + ".json").write_text(
        json.dumps(obj, indent=2, ensure_ascii=False), "utf8"
    )


def load(name):
    return json.loads(Path("out/" + name + ".json").read_text("utf8"))


def sha(b):
    return hashlib.sha256(b).hexdigest()


docs = {d["document_id"]: d for d in rows("clean_corpus/documents")}
