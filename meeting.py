"""Pretrain a latent semantic encoder, then update it jointly with a softmax head."""

from common import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import classification_report
from scipy.sparse import hstack
from scipy.special import softmax
import joblib

roles = [
    r["name"] for r in json.load(open("data/meetings/label_schema.json",encoding="utf8"))["labels"]
]


def examples(split, client=False):
    result = []
    for m in rows("meetings/" + split):
        if client and m["meeting_id"] != "matter-a-meeting":
            continue
        b = Path(m["source_file"]).read_bytes()
        assert sha(b) == m["source_sha256"]
        t = b.decode()
        for s in m["spans"]:
            a, z = s["offset_start"], s["offset_end"]
            assert t[a:z] == s["text"]
            result.append(
                dict(
                    s,
                    meeting=m["meeting_id"],
                    left=t[max(0, a - 90) : a],
                    right=t[z : z + 90],
                )
            )
    return result


def features(v, data):
    return hstack(
        [
            v.transform([r[key] for r in data]) * weight
            for key, weight in [("text", 1), ("left", 0.24), ("right", 0.24)]
        ],
        format="csr",
    )


def predict(x, w):
    return softmax(np.tanh(x @ w[0]) @ w[1] + w[2], axis=1)


def report(data, x, w):
    pred = [roles[i] for i in predict(x, w).argmax(1)]
    return pred, classification_report(
        [s["label"] for s in data],
        pred,
        labels=roles,
        output_dict=True,
        zero_division=0,
    )


def train():
    tr, dev = map(examples, ["train", "dev"])
    v = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=3600,
        token_pattern=r"(?u)\b\w+\b|[?]",
    ).fit([s["text"] for s in tr])
    x, xd = features(v, tr), features(v, dev)
    y = np.array([roles.index(s["label"]) for s in tr])
    rng = np.random.default_rng(27)
    threadpool_limits(1)
    encoder = TruncatedSVD(96, random_state=27).fit(x).components_.T.copy()
    w = [encoder, rng.normal(0, 0.05, (96, 12)), np.zeros(12)]
    initial = [a.copy() for a in w]
    joblib.dump((v, initial), "out/initial.joblib", compress=3)
    log = []
    best = -1
    for epoch in range(1, 17):
        for ids in np.array_split(rng.permutation(len(y)), 16):
            batch = x[ids]
            hidden = np.tanh(batch @ w[0])
            delta = softmax(hidden @ w[1] + w[2], axis=1) - np.eye(12)[y[ids]]
            grads = [
                batch.T @ ((delta @ w[1].T) * (1 - hidden**2)),
                hidden.T @ delta,
                delta.sum(0),
            ]
            for a, g in zip(w, grads):
                a -= 3 * g / len(ids)
        score = report(dev, xd, w)[1]["macro avg"]["f1-score"]
        log.append(
            dict(
                epoch=epoch,
                dev=score,
                loss=float(-np.log(predict(x, w)[np.arange(len(y)), y]).mean()),
            )
        )
        if score > best:
            best = score
            joblib.dump((v, w), "out/meeting.joblib", compress=3)
    test = examples("public_eval")
    xt = features(v, test)
    tuned = joblib.load("out/meeting.joblib")[1]
    a, ra = report(test, xt, initial)
    b, rb = report(test, xt, tuned)
    save(
        "roles",
        dict(
            log=log,
            initial=ra,
            tuned=rb,
            encoder_change=float(np.linalg.norm(tuned[0] - initial[0])),
        ),
    )
    save(
        "predictions",
        [
            dict(
                meeting=s["meeting"],
                span=s["span_id"],
                gold=s["label"],
                initial=i,
                tuned=j,
            )
            for s, i, j in zip(test, a, b)
        ],
    )
    print(len(tr), len(dev), len(test), best, ra["macro avg"], rb["macro avg"])


def minutes():
    v, w = joblib.load("out/meeting.joblib")
    data = examples("public_eval", True)
    result = []
    for s, i in zip(data, predict(features(v, data), w).argmax(1)):
        result.append(
            [
                s["turn_id"],
                s["speaker"],
                roles[i],
                s["text"],
                s["offset_start"],
                s["offset_end"],
            ]
        )
    return result


if __name__ == "__main__":
    train()
    save("minutes", minutes())
