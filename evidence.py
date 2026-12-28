from common import *
import fitz, subprocess, unicodedata

manifest = json.load(open("data/document_manifest.json",encoding="utf8"))
samples = json.load(open("data/required_inputs.json",encoding="utf8"))["pdf_processing_samples"]
private = manifest["private_matter_documents"]


def clean(t):
    return " ".join(unicodedata.normalize("NFKC", t).split())


def extract(b, page=1, lang="en", force=False):
    with fitz.open(stream=b, filetype="pdf") as f:
        p = f[page - 1]
        native = p.get_text()
        if native.strip() and not force and lang != "hi" and "�" not in native:
            return native, "native"
        cmd = ["tesseract", "stdin", "stdout"] + (
            ["--tessdata-dir", "tess", "-l", "hin"] if lang == "hi" else ["-l", "eng"]
        )
        try:
            raw = subprocess.run(
                cmd,
                input=p.get_pixmap(dpi=300).tobytes("png"),
                capture_output=True,
                check=True,
                timeout=40,
            ).stdout.decode()
            if raw.strip():
                return raw, "OCR"
        except (OSError, subprocess.SubprocessError):
            pass
        if native.strip():
            return native, "OCR failed • check native text"
        raise ValueError("OCR unavailable or empty")


def inspect_pdf(b, **kw):
    try:
        text, method = extract(b, **kw)
        return dict(text=text, method=method, sha=sha(b), entities=entities(text))
    except Exception as e:
        return dict(
            error="Cannot read PDF. Check the file, page and OCR language.",
            step="PDF open / extract",
            detail=type(e).__name__,
        )


patterns = dict(
    amount=r"INR\s+[\d,]+|[\d,]+\s*रुपये",
    date=r"\d{1,2} [A-Z][a-z]+ \d{4}",
    law=r"(?:[Ss]ection |^)[0-9]+\b",
    organisation=r"(?:[A-Z][\w&.-]* ){1,4}(?:Components|Assemblies|Devices|Trading|Industries|Limited|LLP|Ltd|Enterprises|Services|Corporation)\b",
    invoice=r"(?:INV|OCR)-\d+-\d+",
    negation=r"\b(?:not|NOT|denies)\b|नहीं",
)


def entities(t):
    return [
        (k, m[0], m.start(), m.end())
        for k, p in patterns.items()
        for m in re.finditer(p, t, re.M)
    ]


def payment(t):
    """Only infer the date from a positive payment statement. Abstain on ambiguity."""
    sentences = re.split(r"(?<=\.) ", clean(t))
    matches = []
    for j, s in enumerate(sentences):
        if re.search(r"\b(not|never|denies|denied|would|will|may|could|if)\b",s,re.I):
            continue
        m = re.search(r"(?:received|paid|transferred|remitted) (?:only )?(INR\s+[\d,]+)|(INR\s+[\d,]+) (?:was |has been )?(?:paid|received|transferred|remitted)\b",s,re.I)
        if not m:
            continue
        amount=(m[1] or m[2]).rstrip(",")
        dates = re.findall(patterns["date"],s)
        date = dates[0] if len(dates)==1 and not re.search(r"\b(?:due|issued|invoice dated)\b",s,re.I) else None
        previous = sentences[j-1] if j else ""
        full = re.search(r"\b(?:completed|paid|settled) in full\b",previous,re.I) and not re.search(r"\bnot\b",previous,re.I)
        status = "payment asserted"
        if re.search(r"\b(?:only|partial|partially|remains unpaid)\b",s,re.I):
            status="partial"
        elif full or "in full" in s.lower():
            status="full"
            if full:
                s=previous+" "+s
        matches.append([status,amount,date,s])
    if len(matches)>1:
        return ["multiple payments - review",None,None," ".join(x[-1] for x in matches)]
    return matches[0] if matches else ["unknown",None,None,"No unambiguous payment sentence"]


def verify(matter, claim, e):
    if e.get("source_file"):
        match = [
            d
            for d in private
            if d["matter_id"] == matter
            and d["path"] == e["source_file"]
            and d["document_id"] == e["document_id"]
            and d["version_id"] == e["version_id"]
        ]
        if not match:
            return "unsupported", "Outside permitted matter or version", ""
        text = extract(Path(match[0]["path"]).read_bytes(), e["page"])[0]
    else:
        d = docs[e["document_id"]]
        if e["text_sha256"] != d["text_sha256"]:
            return "needs review", "Version mismatch", ""
        text = d["text"]
    s = text[e["offset_start"] : e["offset_end"]]
    if clean(s) != clean(e["exact_text"]):
        return "needs review", "Citation mismatch", ""
    if not e.get("source_file"):
        return "unsupported", "Public authority cannot prove this private transfer", s
    if re.search("court found|parties agree", claim, re.I):
        return "unsupported", "One party cannot establish agreement or a finding", s
    if re.search("does not state|disputes|denies|not paid", clean(s), re.I):
        return "unsupported", "Denial or omission", s
    for k in ("amount", "date"):
        if any(x not in clean(s) for x in re.findall(patterns[k], claim)):
            return "unsupported", k + " absent or different", s
    if " not " in claim.lower():
        return "needs review", "Check negation", s
    for word, source in [("received", "petition"), ("paid", "response")]:
        if (
            word in claim
            and word in s
            and source in e["document_id"]
            and re.search(patterns["amount"], claim)
        ):
            return "supported", "Party assertion matches cited payment terms", s
    return "needs review", "Outside payment rules", s


def checks():
    results = []
    for c in rows("references/claim_checks"):
        e = c["cited_evidence"]
        decision, reason, quote = verify(c["matter_id"], c["claim"], e)
        gold = (
            "supported"
            if c["reference_status"] == "supported_as_party_assertion"
            else "unsupported"
        )
        results.append([c["claim_id"], decision, reason, quote, gold, decision == gold])
    return results


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


if __name__ == "__main__":
    pages = {}
    for d in samples + private:
        b = Path(d["path"]).read_bytes()
        page = d.get("pages", [1])[0]
        pages[d["path"]] = dict(
            inspect_pdf(b, page=page, lang=d["language"]), page=page
        )
        assert "text" in pages[d["path"]]
    save("pages", pages)
    ocr = {}
    for r in rows("references/ocr_ground_truth"):
        t = clean(r["reference_text"])
        err = distance(t, clean(pages[r["path"]]["text"]))
        ocr[r["language"]] = [err, len(t), err / len(t)]
        print(r["language"], err, len(t), err / len(t))
    save("ocr", ocr)
    print(checks())
    save("claims", checks())
    print(inspect_pdf(b"broken"))
    for f in sorted(Path("data/raw_pdfs").glob("*hi*.pdf")):
        print(f, sha(f.read_bytes()))
    for d in private:
        print(d["path"], payment(pages[d["path"]]["text"]))
