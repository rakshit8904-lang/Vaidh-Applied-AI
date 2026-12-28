from search import *
import time, psutil, platform

references = {
    q["query_id"]: q["relevant_passages"]
    for q in rows("evaluation/retrieval_reference_passages")
}


def score(refs, key, pool):
    gold = references[key]
    hits = set()
    rr = 0
    for rank, (i, _) in enumerate(pool[:5], 1):
        k, a, z = refs[i]
        for j, g in enumerate(gold):
            lo, hi = g["offset_start"], g["offset_end"]
            if (
                k == g["document_id"]
                and docs[k]["text_sha256"] == g["text_sha256"]
                and min(hi, z) - max(lo, a) >= (hi - lo) * 0.5
            ):
                hits.add(j)
                rr = rr or 1 / rank
    return [len(hits) / len(gold), rr]


def run():
    start = time.perf_counter()
    ix = Index()
    print("Index seconds", time.perf_counter() - start)
    save("offsets", ix.refs)
    save("graph", ix.graph)
    qs = rows("evaluation/retrieval_queries")
    results = {}
    for q in qs:
        key = q["query_id"]
        q["question"] = question(q)
        pools = ix.retrieve(q)
        pools.update(ix.rerank(q, pools["Hybrid"]))
        path = []
        if key in ["Q01", "Q03", "Q09"]:
            pools["Graph"], path = ix.follow(q, pools["Hybrid"])
        results[key] = dict(
            q=q,
            pools=pools,
            path=path,
            scores={k: score(ix.refs, key, v) for k, v in pools.items()},
        )
    save("ranking", results)
    summary = {}
    for name in ["Sparse", "Dense", "Hybrid", "terms", "phrases", "Graph", "off"]:
        summary[name] = np.mean(
            [
                r["scores"]["Hybrid" if name == "off" else name]
                for r in results.values()
                if name in r["scores"] or (name == "off" and "Graph" in r["scores"])
            ],
            axis=0,
        ).tolist()
    save("scores", summary)
    print(summary)
    bench = {}
    for fast in [False, True]:
        timings = []
        memory = []
        metrics = []
        for repeat in range(3):
            for q in qs:
                start = time.perf_counter()
                pool = ix.retrieve(q, fast)["Hybrid"]
                timings.append(1000 * (time.perf_counter() - start))
                memory.append(psutil.Process().memory_info().rss / 2**20)
                assert [p[0] for p in pool] == [
                    p[0] for p in results[q["query_id"]]["pools"]["Hybrid"]
                ]
                metrics.append(score(ix.refs, q["query_id"], pool))
        bench["postings" if fast else "CSR conversion"] = dict(
            ms=timings,
            mean=np.mean(timings),
            max_sample_MiB=max(memory),
            quality=np.mean(metrics, 0).tolist(),
        )
    save("benchmark", bench)
    print(
        platform.platform(),
        platform.machine(),
        psutil.cpu_count(),
        psutil.virtual_memory().total / 2**30,
    )
    for k, v in bench.items():
        print(k, v["mean"], v["max_sample_MiB"])


if __name__ == "__main__":
    run()
