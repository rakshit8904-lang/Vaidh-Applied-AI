"""Run with python test.py after training and evaluation."""

from app import *
from evaluate import score
from sklearn.metrics import f1_score
from meeting import examples, predict, features as meeting_features

app.testing = True
c = app.test_client()


def post(view="Review", **kwargs):
    response = c.post("/?view=" + view, data=kwargs, follow_redirects=True)
    assert response.status_code == 200
    return response.get_data(as_text=True)


assert (
    len(docs) == 244 and sum(len(d["text"].split()) for d in docs.values()) == 1000000
)
assert (
    set(ix.keys) == set(docs)
    and len(ix.dense) == len(ix.refs) == len(ix.text) == ix.bm.shape[0]
)
assert [list(x) for x in ix.refs] == load("offsets")
for key, d in docs.items():
    assert sha(d["text"].encode()) == d["text_sha256"]
assert len(pages) == 9
for p, r in pages.items():
    assert c.get("/source/" + p).status_code == (403 if "matter-b" in p else 200)
    for _, x, a, z in r["entities"]:
        assert r["text"][a:z] == x
for e in ix.graph["edges"]:
    assert docs[e["key"]]["text"][e["start"] :].startswith(e["quote"])
assert load("claims") == checks() and sum(x[-1] for x in checks()) == 9
assert "Identical SHA" in post(
    "Documents",
    file=(
        io.BytesIO(
            Path("data/raw_pdfs/statute_contract_source_hi_duplicate.pdf").read_bytes()
        ),
        "other.pdf",
    ),
)
assert "FileDataError" in post("Documents", fail="1")
assert "28 March 2026" in post().split("<h3>")[0]
a = post(reply="v2")
assert all(
    x in a
    for x in [
        "30 March 2026",
        "28 March 2026",
        "newer copy",
        "missing",
        "Meeting minutes",
        "not stated",
        "10 April",
        "11 April",
        "No authority",
    ]
)
assert (
    c.get("/source/data/matters/matter-a/response_v1.pdf").data
    == Path("data/matters/matter-a/response_v1.pdf").read_bytes()
)
assert payment(pages["data/matters/matter-a/petition.pdf"]["text"])[2] is None
assert "Potential support" in post(
    "Research", case="Q10"
) and "Potential limit" in post("Research", case="Q10")
assert "With section links" in post("Research", case="Q01")
assert "Insufficient" in post("Research", case="Typed", q="xyzqwrty")
assert c.get("/law/3241").status_code == 200
assert "160,000" in post(client="b")
for v in ["Review", "Documents", "Experiments", "Research"]:
    b = post(v, case="Q10")
    assert all(
        s not in b
        for s in [
            "A-CEDAR",
            "Meeting minutes",
            "Aster Components",
            "M05",
            "response_v1",
            "petition.pdf",
            "matter-a-meeting",
        ]
    )
assert c.get("/source/data/matters/matter-a/response_v1.pdf").status_code == 403
assert c.get("/source/data/meetings/client_a_meeting.txt").status_code == 403
print(
    "PDF identity, links, correction, private switching, nine claims, upload, failure and search UI passed"
)
ranking = load("ranking")
for key, r in ranking.items():
    q = r["q"]
    fresh = ix.retrieve(q)
    fresh.update(ix.rerank(q, fresh["Hybrid"]))
    if "Graph" in r["pools"]:
        fresh["Graph"] = ix.follow(q, fresh["Hybrid"])[0]
    for name, pool in r["pools"].items():
        assert [p[0] for p in pool] == [p[0] for p in fresh[name]]
        assert all(allowed(docs[ix.refs[i][0]], q) for i, _ in pool)
        assert score(ix.refs, key, pool) == r["scores"][name]
for name, metrics in load("scores").items():
    values = [
        r["scores"]["Hybrid" if name == "off" else name]
        for r in ranking.values()
        if name in r["scores"] or (name == "off" and "Graph" in r["scores"])
    ]
    assert np.allclose(np.mean(values, axis=0), metrics)
for name in ["terms", "phrases"]:
    assert (
        sha(Path("out/" + name + ".joblib").read_bytes())
        == load("training")["validation"][name]["sha"]
    )
print("Both models, saved pools, graph restrictions, all retrieval scores passed")
pred = load("predictions")
for name, file in [("initial", "initial"), ("tuned", "meeting")]:
    v, w = joblib.load("out/" + file + ".joblib")
    p = predict(meeting_features(v, examples("public_eval")), w)
    assert [roles[i] for i in p.argmax(1)] == [r[name] for r in pred]
    f = f1_score(
        [r["gold"] for r in pred],
        [r[name] for r in pred],
        labels=roles,
        average="macro",
        zero_division=0,
    )
    assert np.isclose(f, load("roles")[name]["macro avg"]["f1-score"])
assert minutes() == load("minutes")
print("337 paired predictions, macro F1 and Client A predictions passed")

# Additional release checks, including previously untested paths.
import collections
pairs = load("pairs")
assert len({(r["question"],r["passage"]) for r in pairs}) == len(pairs) >= 60
splits = {s["document_id"]:s for s in rows("clean_corpus/splits")}
families = {False:set(),True:set()}
labels = collections.defaultdict(set)
for number, row in enumerate(pairs,1):
    key=row["document_id"]
    assert splits[key]["split"]=="train"
    assert row["case_family_id"]==splits[key]["case_family_id"]
    families[row["holdout"]].add(row["case_family_id"])
    labels[row["question"]].add(row["label"])
    assert docs[key]["text"][row["offset_start"]:row["offset_end"]]==row["passage"]
    assert escape(row["passage"]) in c.get(f"/pair/{number}").get_data(as_text=True)
assert families[False].isdisjoint(families[True])
assert len(families[False])>=5 and len(families[True])>=2
assert len(labels)>=10 and all(x=={0,1} for x in labels.values())
assert len({p["question"] for p in pairs if p["holdout"]})>=3
assert load("roles")["encoder_change"]>0
print("All pair links, exact slices, label balance, family separation and encoder updates passed")
post(client="a")
assert "Read passage" not in post("Research",case="Typed",q="zxyxxqqv")
assert "Linked passage" in post("Research",case="Q09")
assert "lacks a strong sentence match" in post("Research",case="Q03")
assert payment("We have not received INR 200.")[1] is None
assert payment("They paid INR 400. They paid INR 800.")[1] is None

def sample(text):
    with fitz.open() as doc:
        doc.new_page().insert_text((36,80),text)
        return (io.BytesIO(doc.tobytes()),"sample.pdf")

new = post(first=sample("North Industries received INR 42,000 on 5 July 2025."),
           second=sample("They transferred INR 55,000 on 1 August 2025."))
assert all(x in new for x in ("INR 42,000","INR 55,000","5 July 2025","1 August 2025","data:image/png"))
assert "42,000" not in post()
post(client="b")
assert "Outside selected matter" in post(first=(io.BytesIO(Path("data/matters/matter-a/petition.pdf").read_bytes()),"unknown.pdf"),second=sample("They paid INR 5."))
print("Unknown query, graph explanations, upload comparison, scope and ambiguous payment checks passed")
