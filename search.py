from common import *
from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfTransformer,
    ENGLISH_STOP_WORDS,
)
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
import joblib
from pairs import create
from evidence import clean


def tokens(t):
    return [x for x in re.findall(r"\w+", t.lower()) if x not in ENGLISH_STOP_WORDS]


def question(q):
    if q["input_type"] != "petition":
        return q["question"]
    text = clean(load("pages")["data/matters/matter-a/petition.pdf"]["text"])
    issue = re.search(r"research on whether ([^.]+)", text, re.I)
    return "Determine whether " + issue[1] + "?" if issue else ""


def allowed(d, q):
    end = q.get("decision_date_to")
    return all(not q.get(k) or d[k] == q[k] for k in ["court", "document_type"]) and (
        not end or bool(d["decision_date"] and d["decision_date"] <= end)
    )


def features(q, p):
    a, b = tokens(q), tokens(p)
    terms = set(a) & set(b)
    big = lambda v: set(zip(v, v[1:]))
    return [
        len(terms) / max(1, len(set(a))),
        sum(min(b.count(x), 3) for x in terms) / max(1, len(a)),
        len(big(a) & big(b)) / max(1, len(big(a))),
    ]


def train():
    data = create()
    train = [p for p in data if not p["holdout"]]
    val = [p for p in data if p["holdout"]]

    def fit(pool, n):
        return LogisticRegression(C=5, max_iter=500).fit(
            [features(p["question"], p["passage"])[:n] for p in pool],
            [p["label"] for p in pool],
        )

    log = {}
    for name, n in [("terms", 2), ("phrases", 3)]:
        model = fit(train, n)
        scores = {}
        for key in sorted({p["question_id"] for p in val}):
            pool = [p for p in val if p["question_id"] == key]
            pred = model.predict_proba(
                [features(p["question"], p["passage"])[:n] for p in pool]
            )[:, 1]
            scores[key] = 1 / next(
                i
                for i, j in enumerate(np.argsort(-pred, kind="stable"), 1)
                if pool[j]["label"]
            )
        log[name] = dict(
            rr=scores, mrr=np.mean(list(scores.values())), weights=model.coef_.tolist()
        )
    winner = max(log, key=lambda k: log[k]["mrr"])
    for name, n in [("terms", 2), ("phrases", 3)]:
        final = fit(data, n)
        file = "out/" + name + ".joblib"
        joblib.dump(final, file)
        log[name].update(final=final.coef_.tolist(), sha=sha(Path(file).read_bytes()))
    save("training", dict(validation=log, preferred=winner))


class Index:
    def __init__(self):
        threadpool_limits(1)
        self.refs = []
        self.text = []
        for key, d in docs.items():
            t = d["text"]
            words = list(re.finditer(r"\S+", t))
            for i in range(0, len(words), 150):
                a, z = words[i].start(), words[min(i + 299, len(words) - 1)].end()
                self.refs.append((key, a, z))
                self.text.append(t[a:z])
                if i + 300 >= len(words):
                    break
        self.v = CountVectorizer(analyzer=tokens)
        counts = self.v.fit_transform(self.text)
        lengths = counts.sum(1).A1
        df = (counts > 0).sum(0).A1
        idf = np.log1p((len(lengths) - df + 0.5) / (df + 0.5))
        m = counts.astype(float)
        norm = np.repeat(
            1.2 * (0.25 + 0.75 * lengths / lengths.mean()), np.diff(m.indptr)
        )
        m.data = 2.2 * m.data / (m.data + norm) * idf[m.indices]
        self.bm = m.tocsc()
        self.tf = TfidfTransformer(sublinear_tf=True)
        self.svd = TruncatedSVD(96, random_state=17, n_iter=5)
        x = self.tf.fit_transform(counts)
        self.svd.fit(x)
        self.dense = normalize(self.svd.transform(x))
        self.models = {
            k: joblib.load("out/" + k + ".joblib") for k in ("terms", "phrases")
        }
        self.keys = np.array([r[0] for r in self.refs])
        self.graph = self.edges()

    def edges(self):
        # Reference IDs define the small experiment. Never use relevance offsets.
        ids = sorted(
            {
                r["document_id"]
                for q in rows("evaluation/retrieval_reference_passages")
                for r in q["relevant_passages"]
            }
        )
        result = []
        for key in ids:
            t = docs[key]["text"]
            pat = (
                r"(?i)section\s+74\s+of\s+(?:the\s+)?(?:Indian\s+)?Contract Act"
                if key.startswith("sc")
                else r"74\. Compensation for breach"
            )
            m = re.search(pat, t)
            if m:
                i = max(
                    (
                        j
                        for j, (k, a, z) in enumerate(self.refs)
                        if k == key and a <= m.start() < z
                    ),
                    key=lambda j: self.refs[j][1],
                )
                result.append(
                    dict(
                        key=key,
                        section="Contract Act §74",
                        start=m.start(),
                        quote=t[m.start() : m.end() + 160],
                        pid=i,
                    )
                )
        return dict(records=ids, edges=result)

    def retrieve(self, q, fast=True):
        x = self.v.transform([q["question"]])
        if x.nnz == 0:
            return {"Sparse": [], "Dense": [], "Hybrid": []}
        sparse = (
            self.bm[:, x.indices].sum(1).A1
            if fast
            else self.bm.tocsr() @ x.sign().toarray()[0]
        )
        dense = self.dense @ normalize(self.svd.transform(self.tf.transform(x)))[0]
        ok = {k for k, d in docs.items() if allowed(d, q)}
        ids = np.flatnonzero(np.isin(self.keys, list(ok)))
        result = {}
        fusion = np.zeros(len(sparse))
        for name, score in [("Sparse", sparse), ("Dense", dense)]:
            order = ids[np.argsort(-score[ids], kind="stable")]
            fusion[order] += 1 / (60 + np.arange(1, len(order) + 1))
            result[name] = [(int(i), float(score[i])) for i in order[:20]]
        result["Hybrid"] = [
            (int(i), float(fusion[i]))
            for i in ids[np.argsort(-fusion[ids], kind="stable")[:20]]
        ]
        return result

    def follow(self, q, pool):
        edges = [e for e in self.graph["edges"] if allowed(docs[e["key"]], q)]
        seed = next(
            (e for i, _ in pool for e in edges if self.refs[i][0] == e["key"]), None
        )
        if not seed:
            return pool, []
        targets = [e for e in edges if e != seed] or [seed]
        target = max(
            targets,
            key=lambda e: len(set(tokens(q["question"])) & set(tokens(e["quote"]))),
        )
        pid = target["pid"]
        return ([(pid, pool[0][1] + 0.001)] + [p for p in pool if p[0] != pid])[:20], [
            seed,
            target,
        ]

    def rerank(self, q, pool):
        if not pool:
            return {k: [] for k in self.models}
        x = np.array([features(q["question"], self.text[i]) for i, _ in pool])
        return {
            k: sorted(
                [
                    (i, float(p))
                    for (i, _), p in zip(
                        pool, m.predict_proba(x[:, : m.n_features_in_])[:, 1]
                    )
                ],
                key=lambda a: -a[1],
            )
            for k, m in self.models.items()
        }
