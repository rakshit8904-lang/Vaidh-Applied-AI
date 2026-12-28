"""Single-user, loopback-only evidence workbench."""

from flask import Flask, request, session, redirect, send_file, abort
from html import escape
from search import *
from evidence import *
from meeting import minutes, roles
import secrets, io

app = Flask(__name__)
app.secret_key = secrets.token_bytes(32)
app.config["MAX_CONTENT_LENGTH"] = 24 * 1024 * 1024
ix = Index()
pages = load("pages")
public = {d["original_pdf"] for d in docs.values() if d.get("original_pdf")} | {
    s["path"] for s in samples
}
for p in pages:
    assert (
        sha(Path(p).read_bytes()) == pages[p]["sha"]
    ), "Rerun evidence.py after source change"


def matter():
    return session.get("client", "matter-a")


def permitted():
    return public | {d["path"] for d in private if d["matter_id"] == matter()}


@app.after_request
def privacy(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    return response


@app.route("/source/<path:p>")
def source(p):
    if p not in permitted():
        abort(403)
    return send_file(Path(p).resolve(), conditional=False)


def pdf(p, page=1, label=None):
    return f'<a target="_blank" href="/source/{p}#page={page}">{escape(str(label or Path(p).name))} ↗</a>'


def dump(obj):
    return "<pre>" + escape(json.dumps(obj, ensure_ascii=False, indent=2)) + "</pre>"


def fold(title, html):
    return "<details><summary>" + escape(title) + "</summary>" + html + "</details>"


def table(head, body):
    return (
        "<table>"
        + "".join(
            "<tr>" + "".join("<td>" + str(x) + "</td>" for x in r) + "</tr>"
            for r in [head] + body
        )
        + "</table>"
    )


def cite(i):
    k, a, z = ix.refs[i]
    d = docs[k]
    links = " ".join(
        pdf(d["original_pdf"], m["page"], "PDF " + str(m["page"]))
        for m in d.get("page_map") or []
        if a < m["offset_end"] and z > m["offset_start"]
    )
    return f'<a href="/law/{i}" target="_blank">{k} · {a}–{z}</a> ' + links


@app.route("/law/<int:i>")
def law(i):
    if i >= len(ix.refs):
        abort(404)
    k, a, z = ix.refs[i]
    t = docs[k]["text"]
    return (
        "<meta charset=utf-8><style>body{max-width:850px;margin:auto;white-space:pre-wrap}</style>"
        + escape(docs[k]["title"])
        + "\n"
        + escape(t[:a])
        + '<mark id="hit">'
        + escape(t[a:z])
        + "</mark>"
        + escape(t[z:])
        + '<script>document.getElementById("hit").scrollIntoView()</script>'
    )


def answer(q, pool, graph=False):
    terms = set(tokens(q))
    if terms & {"dues", "settlement", "certificate"}:
        terms.update(
            ["coercion", "settlement", "discharge", "voluntary", "arbitration"]
        )
    candidates = []
    for rank, (i, _) in enumerate(pool):
        for s in re.split(r"(?<=[.!?])\s+", clean(ix.text[i])):
            hits = len(terms & set(tokens(s)))
            if (
                hits >= min(2, len(terms))
                and hits
                and 38 < len(s) < 660
                and s[-1] in ".?!"
            ):
                candidates.append((hits + 2 / (rank + 1), i, s))
    candidates.sort(reverse=True)
    chosen = {}

    def take(label, rule):
        for _, i, s in candidates:
            if s not in chosen and rule(s.lower(), i):
                chosen[s] = (i, label)
                return

    if graph and pool:
        take("Linked passage", lambda s, i: i == pool[0][0])
        if not chosen:
            notice = "<p>The linked passage lacks a strong sentence match. The excerpts below come from the remaining results.</p>"
        else:
            notice = ""
    else:
        notice = ""
    if terms & {"dues", "settlement", "certificate"}:
        take(
            "Potential support",
            lambda s, i: "mere execution" in s
            or "cannot be considered to be voluntary" in s,
        )
        take(
            "Potential limit",
            lambda s, i: "afterthought" in s or "without protest" in s and "claim" in s,
        )
    else:
        take("Relevant passage", lambda s, i: True)
        take(
            "Check qualification",
            lambda s, i: re.search(r"\b(unless|however|except|cannot|only if)\b", s),
        )
    while candidates and len(chosen) < 4:
        _, i, s = candidates.pop(0)
        chosen.setdefault(s, (i, "Source"))
    result = "".join(
        f"<p><b>{label}</b> “{escape(s)}” {cite(i)}</p>"
        for s, (i, label) in chosen.items()
    )
    return notice + result + (
        "Insufficient matching evidence for a reliable answer."
        if len(chosen) < 2
        else ""
    )


def research():
    qs = {
        q["query_id"]: q
        for q in rows("evaluation/retrieval_queries")
        if matter() == "matter-a" or q["input_type"] != "petition"
    }
    html = (
        "<h2>Shared law · 244 records · 1,000,000 words per index</h2><form method=post><select name=case><option>Typed</option>"
        + "".join(f"<option>{k}</option>" for k in qs)
        + '</select> <input name=q placeholder="Question for Typed" size=45><button>Search</button></form><p>Q01–09 apply supplied restrictions. '
        + ("Q10 reads the petition." if matter() == "matter-a" else "")
        + "</p>"
    )
    if "case" not in request.form:
        return html
    key = request.form["case"]
    q = qs.get(
        key, dict(question=request.form.get("q", "").strip(), input_type="question")
    ).copy()
    q["question"] = question(q)
    if not q["question"]:
        return html + "Enter a question."
    pools = ix.retrieve(q)
    if not pools["Hybrid"]:
        return html + dump(q) + "Insufficient evidence. No indexed terms matched this question."
    pools.update(ix.rerank(q, pools["Hybrid"]))
    html += (
        dump(q)
        + "<h3>Extractive answer · Hybrid</h3>Check the speaker and surrounding text. These excerpts may include arguments."
        + answer(q["question"], pools["Hybrid"])
    )
    if key in ["Q01", "Q03", "Q09"]:
        pools["Graph"], path = ix.follow(q, pools["Hybrid"])
        html += (
            "<h3>With section links</h3>"
            + dump(path)
            + "".join(cite(e["pid"]) + " " for e in path)
            + answer(q["question"], pools["Graph"], True)
        )
    for name, pool in pools.items():
        html += fold(
            name
            + (
                " · Hybrid + preferred reranker"
                if name == load("training")["preferred"]
                else ""
            ),
            "".join(
                f"<p>{n}. {score:.5f} · {cite(i)}</p>"
                + fold("Read passage", escape(ix.text[i]))
                for n, (i, score) in enumerate(pool, 1)
            ),
        )
    return html


def files():
    html = "<h2>Source register</h2><form method=post enctype=multipart/form-data><input type=file name=file required><select name=language><option>en</option><option>hi</option></select> Page <input type=number name=page min=1 value=1><label><input type=checkbox name=force>Force OCR</label><button>Inspect PDF</button></form><p>New uploads are temporary. Recognised samples use the specified page.</p><form method=post><button name=fail>Try broken PDF</button></form>"
    if "fail" in request.form:
        html += dump(inspect_pdf(b"broken"))
    if "file" in request.files:
        f = request.files["file"]
        b = f.read()
        h = sha(b)
        known = next((p for p in pages if pages[p]["sha"] == h), None)
        if known and known not in permitted():
            html += "Outside selected matter"
        elif known:
            session["alias"] = [f.filename, known]
            html += "Identical SHA-256 " + h + " " + pdf(known, pages[known]["page"])
        elif any(sha(Path(p).read_bytes()) == h for p in public):
            html += "Known statute. Use mapped search links."
        else:
            r = inspect_pdf(
                b,
                page=max(1, request.form.get("page", 1, type=int)),
                lang=request.form.get("language"),
                force="force" in request.form,
            )
            html += dump(r)
            if "text" in r:
                html += dump(payment(r["text"]))
            if "text" in r:
                import base64

                with fitz.open(stream=b, filetype="pdf") as doc:
                    img = (
                        doc[max(1, request.form.get("page", 1, type=int)) - 1]
                        .get_pixmap(dpi=100)
                        .tobytes("png")
                    )
                html += (
                    '<details><summary>Uploaded source page</summary><img width="100%" src="data:image/png;base64,'
                    + base64.b64encode(img).decode()
                    + '"></details>'
                )
    if "alias" in session:
        html += dump(session["alias"])
    html += "<p>Scan CER · normalized errors / characters</p>" + dump(load("ocr"))
    for p, r in pages.items():
        if p not in permitted():
            continue
        n = r["page"]
        html += fold(
            Path(p).name + " • p" + str(n) + " • " + r["method"],
            pdf(p, n)
            + " "
            + r["sha"]
            + "<p>"
            + " ".join(pdf(p, n, k + " " + value) for k, value, *_ in r["entities"])
            + "</p><pre>"
            + escape(r["text"])
            + "</pre>",
        )
    return html


def compare_uploads():
    """Compare new PDFs within a single request. Never cache a private upload."""
    html = """<h3>Compare two additional PDFs</h3>
    <p>First page only. Files stay in this request. This comparison leaves the selected reply unchanged.</p>
    <form method=post enctype=multipart/form-data>
    <label>Account 1 <input type=file name=first accept=".pdf" required></label>
    <label>Account 2 <input type=file name=second accept=".pdf" required></label>
    <button>Compare PDFs</button></form>"""
    if "first" not in request.files or "second" not in request.files:
        return html
    results=[]
    sources=""
    import base64
    for field in ("first","second"):
        b=request.files[field].read()
        digest=sha(b)
        known=next((p for p,r in pages.items() if r["sha"]==digest),None)
        if known and known not in permitted():
            return html+"Outside selected matter"
        if any(sha(Path(p).read_bytes())==digest for p in public):
            return html+"Use Documents for public samples."
        r=inspect_pdf(b)
        if "error" in r:
            return html+dump(r)
        values=payment(r["text"])
        results.append(values)
        with fitz.open(stream=b,filetype="pdf") as doc:
            page=doc[0]
            scale=min(1.5,1400/max(page.rect.width,page.rect.height,1))
            img=page.get_pixmap(matrix=fitz.Matrix(scale,scale)).tobytes("png")
        sources+=f'<section id="{field}"><b>{field.title()} account, page 1</b><p>{escape(values[-1])}</p>'+fold("View original page",'<img width="100%" src="data:image/png;base64,'+base64.b64encode(img).decode()+'">')+'</section>'
    body=[]
    for i,title in enumerate(("Status","Amount","Payment date")):
        x,y=results[0][i],results[1][i]
        body.append([title,f'<a href="#first">{escape(x or "missing")}</a>',f'<a href="#second">{escape(y or "missing")}</a>',"review" if not x or not y else "agree" if x==y else "different"])
    return html+table(["Field","First","Second","Check"],body)+sources


def comparison():
    a = matter() == "matter-a"
    folder = "data/matters/" + matter() + "/"
    names = (
        ["petition.pdf", "response_" + session.get("reply", "v1") + ".pdf"]
        if a
        else ["private_note.pdf", "response.pdf"]
    )
    html = "<h2>Invoice review · assertions only</h2>"
    if a:
        html += "<form method=post><button name=reply value=v1>Use original</button><button name=reply value=v2>Use correction</button></form>"
    vals = [payment(pages[folder + n]["text"]) for n in names]
    body = []
    quotes = ""
    for j, n in enumerate(names):
        quotes += (
            f'<p id="s{j}">' + pdf(folder + n) + " " + escape(vals[j][-1]) + "</p>"
        )
    for i, field in enumerate(["Status", "Amount", "Payment date"]):
        body.append(
            [field]
            + [
                f'<a href="#s{j}">{escape(x[i])}</a>' if x[i] else "missing"
                for j, x in enumerate(vals)
            ]
            + [
                (
                    "missing"
                    if not all(x[i] for x in vals)
                    else "agree" if vals[0][i] == vals[1][i] else "different"
                )
            ]
        )
    html += table(["Field", *names, "Check"], body) + quotes
    html += compare_uploads()
    if not a:
        return html
    old = folder + "response_v1.pdf"
    html += (
        "<p>Original • newer copy exists · "
        + pdf(old)
        + " "
        + escape(payment(pages[old]["text"])[-1])
        + "</p>"
    )
    html += "<h3>Citation checks</h3>"
    for c, r in zip(rows("references/claim_checks"), checks()):
        e = c["cited_evidence"]
        if not r[3]:
            html += fold(r[0] + " · " + r[1], escape(r[2]))
            continue
        link = (
            pdf(e["source_file"])
            if "source_file" in e
            else cite(
                next(
                    i
                    for i, (k, a, z) in enumerate(ix.refs)
                    if k == e["document_id"]
                    and a <= e["offset_start"]
                    and z >= e["offset_end"]
                )
            )
        )
        html += fold(r[0] + " · " + r[1] + " · " + c["claim"], link + dump(r[2:]))
    results = checks()
    return (
        html
        + f"<p>{sum(c[-1] for c in results)}/{len(results)} correct · "
        + " · ".join(
            f"{sum(c[1]==name for c in results)} {name}"
            for name in ["supported", "unsupported", "needs review"]
        )
        + " · Narrow payment rules.</p>"
        + meeting_view()
    )


def meeting_view():
    data = minutes()
    transcript = Path("data/meetings/client_a_meeting.txt").read_text("utf8")
    notes = []
    for j, (turn, speaker, role, s, a, z) in enumerate(data):
        link = f'<a href="#{turn}">{turn} · {a}</a>'
        following = (
            data[j + 1] if j + 1 < len(data) and data[j + 1][0] == turn else None
        )
        if role == "ACTION_ITEM" and re.match(
            "I will (collect|update)|\\w+, please", s
        ):
            owner = speaker if s.startswith("I will") else s.split(",")[0]
            due = (
                following[3]
                if following and following[2] == "DEADLINE"
                else "not stated"
            )
            notes.append(["Work", s, owner, due, link])
        elif (
            "readable copy" in s
            and following
            and "recording this as an action" in following[3]
        ):
            notes.append(["Required copy", s, "not stated", "not stated", link])
        elif "demand letter" in s and "not agreed" in s:
            notes.append(["No authority to send", s, "—", "—", link])
        elif "not checked" in s or role == "RISK":
            notes.append(["Risk / gap", s, "—", "—", link])
        elif (
            role in ["FACT", "DOCUMENT_STATUS", "DECISION"]
            or "puts the payment" in s
            or "puts it on" in s
        ):
            notes.append(
                ["Reported date" if role == "DEADLINE" else role, s, "—", "—", link]
            )
    return (
        "<h2>Meeting minutes</h2>Only explicit commitments are scheduled. See M11 before acting on M10."
        + table(["Item", "Evidence", "Owner", "Due", "Turn"], notes)
        + fold(
            "Raw role predictions",
            table(["Turn", "Speaker", "Prediction", "Text", "From", "To"], data),
        )
        + "<h3>Source transcript</h3>"
        + "".join(
            '<p id="' + line[1:4] + '">' + escape(line) + "</p>"
            for line in transcript.splitlines()
            if line
        )
    )


@app.route("/pair/<int:row>")
def pair_source(row):
    pairs=load("pairs")
    if not 1<=row<=len(pairs):
        abort(404)
    r=pairs[row-1]
    text=docs[r["document_id"]]["text"]
    a,b=r["offset_start"],r["offset_end"]
    return ('<meta charset=utf-8><main style="max-width:760px;margin:auto;font:17px/1.6 system-ui">'
            +f'<h2>Example {row} · {escape(r["question"])}</h2>'
            +escape(r["document_id"]+" · "+r["case_family_id"]+f" · {a}–{b}")
            +'<p>'+escape(text[max(0,a-900):a])+'<mark>'+escape(text[a:b])+'</mark>'+escape(text[b:b+900])+'</p>'
            +f'<b>Label {r["label"]}</b> · '+escape(r["reason"])+'</main>')


def metrics():
    html = (
        "<h2>Measured results</h2>"
        + table(
            ["Method", "Recall@5", "MRR@5"],
            [[k, *[round(x, 4) for x in v]] for k, v in load("scores").items()],
        )
        + "Graph and off use Q01, Q03 and Q09. Q03 lost first place. Q02 missed across methods."
    )
    html += fold("Review 63 labels in source context",table(["Row","Question","Label","Split"],[
        [f'<a target="_blank" href="/pair/{j}">{j} ↗</a>',escape(p["question"]),p["label"],"validation" if p["holdout"] else "train"]
        for j,p in enumerate(load("pairs"),1)]))
    bench=load("benchmark")
    html+=table(["Hybrid implementation","Mean ms","Max sampled RSS (MiB)","Recall@5","MRR@5"],[
        [k,round(v["mean"],3),round(v["max_sample_MiB"],2),*[round(x,3) for x in v["quality"]]] for k,v in bench.items()])
    html+="<p>Three runs of ten questions per method. Same warm index, no answer cache.</p>"
    for name in ["benchmark", "training", "graph", "pairs", "roles"]:
        html += fold(name, dump(load(name)))
    r = load("ranking")
    if matter() != "matter-a":
        r.pop("Q10")
    return html + fold("Per-question orders · passage IDs and scores", dump(r))


@app.route("/", methods=["GET", "POST"])
def home():
    if "client" in request.form:
        session.clear()
        session["client"] = "matter-b" if request.form["client"] == "b" else "matter-a"
        return redirect("/?view=Review")
    if matter() == "matter-a" and request.form.get("reply") in ("v1", "v2"):
        session["reply"] = request.form["reply"]
    views = {
        "Review": comparison,
        "Documents": files,
        "Research": research,
        "Experiments": metrics,
    }
    nav = " ".join(f'<a href="/?view={k}">{k}</a>' for k in views)
    return (
        """<!doctype html><meta charset=utf-8><title>Vaidh | Evidence desk</title><style>
    body{max-width:1080px;margin:32px auto;padding:0 4%;background:#f5f4ef;color:#173439;font:16px/1.55 system-ui}a{color:#00675d}nav a{margin-right:22px}h1,h2{font-family:Georgia}button,input,select{padding:10px;border:1px solid #aac1ba;border-radius:5px;margin:3px}button{background:#174c49;color:white;cursor:pointer}td{padding:9px;border-bottom:1px solid #ddd;vertical-align:top}tr:first-child{font-weight:bold;background:#e2ede8}table{background:white;width:100%}details{padding:12px;background:white;margin:8px 0}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:60vh;overflow:auto}:target{background:#ffedac}</style>
    <form method=post style="float:right"><button name=client value=a>Client A</button><button name=client value=b>Client B</button></form><h1>Vaidh / """
        + matter()
        + "</h1><nav>"
        + nav
        + "</nav>"
        + views.get(request.args.get("view"), comparison)()
    )


if __name__ == "__main__":
    app.run(port=5050, threaded=False)
