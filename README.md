# Vaidh | A local evidence desk

**Candidate:** Aditya Raj · Applied AI Developer assignment · Exploration Lab, IIT Kanpur

Run this assessment prototype on one computer with fictional records. It separates statements by source and version. Read the source before relying on an excerpt. The court records are a historical snapshot.

## Start here

Use 64-bit Python 3.12 and a browser. Tested on Linux x86-64 with 9 logical CPUs and 9.73 GiB visible RAM. Allow 2 GiB free RAM as a practical starting estimate. Extract the entire ZIP to a writable folder. The **data** directory contains all 128 supplied assessment data files. No separate data copy is needed. Confirm that data/clean_corpus/documents.jsonl exists. Use only trusted joblib files.

From the project folder in a terminal run

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python test.py
    python app.py

On Windows use py -3.12 -m venv .venv followed by .venv\Scripts\activate.bat in Command Prompt. Windows was not tested. Open http://127.0.0.1:5050/ locally. Keep the terminal running. Dependencies download once. No hosted AI service or model download is needed. Index construction took 2.05 seconds in the evaluation process. Allow a few more seconds for imports. Saved page extractions and checkpoints support startup without OCR software.

To rerun scan extraction or inspect new scans install Tesseract with English data on PATH (tested 5.5.0, Debian packages tesseract-ocr and tesseract-ocr-eng). Hindi fast data from https://github.com/tesseract-ocr/tessdata_fast is included under tess with its Apache license. Verify with tesseract --list-langs and tesseract --tessdata-dir tess --list-langs.

## Rebuild and reset

Stop the app. Keep out/ present. Run in this order, allowing roughly a minute on the test CPU after setup. These commands replace measurements and weights. Keep the original archive for comparison.

    python evidence.py > out/evidence.log
    python -c "import search; search.train()"
    python evaluate.py > out/run.log
    python meeting.py > out/meeting.log
    python test.py
    python app.py

The search script trains both configurations, selects on held-out MRR and freezes both before evaluate.py loads them. Meeting training and evaluation are separate from legal ranking. Do not train on interview queries. Click Client A to clear the session and restore v1. Ctrl+C stops the app. Restart after changes. Logs, cached extractions and synthetic A material in out/ are reviewer artifacts. Keep this folder private. Only serve the Flask app on loopback.

## Walkthrough and architecture

- Documents reads the nine pages prepared by evidence.py. The English Act uses physical page 31, the Hindi Act page 2, both scans and five private PDFs page 1. PyMuPDF preserves native text. Force OCR for scans and Hindi because the Hindi font mapping rendered words incorrectly. Read original alongside extraction. Regex details carry their Unicode offsets and link to the page. Name coverage is limited to a few organisation forms. SHA-256 handles identical content, the manifest supplies matter and version identity. Try uploading the Hindi duplicate. Temporary upload inspection renders a page and extracts payment details. Review also compares the first pages of two additional PDFs with links to the exact statements and rendered pages. Only use files belonging to the selected client. Unknown uploads have no authoritative ownership metadata. The application rejects known files from another matter. Multiple detected payment statements are flagged for review. It does not persist new cases or infer version lineage.
- Review opens the selected pair automatically. payment() restricts the date to the receipt/payment sentence. Use correction, then open the historical link below the grid. verify() checks ownership before reading, validates the exact quote and tests attribution, polarity, amount and date. checks() scores afterward. C07 is redacted. Rules handle the supplied constructions and can miss unusual negation, multiple payments or paraphrases. The meeting table links to transcript turns. Raw predictions are separate.
- Research accepts typed text or a supplied test. Q10 extracts the issue after “research on whether” from the petition, so unfamiliar templates need manual questions. Public-law search never indexes private documents. Open the answer citations, expand ranked lists and follow the highlights. Queries with no indexed terms abstain before ranking. Graph mode identifies cases where a linked source is too weak to quote. A passage ID is the zero-based index in out/offsets.json. Offsets are Unicode, start inclusive and end exclusive. All overlapping statutory pages are linked. Judgment links display exact supplied text.
- Experiments contains the numerical tables, graph links, training rows and per-query orders. Each score pair is Recall@5 then reciprocal rank at 5. Open out/roles.json for per-class metrics and out/predictions.json for both versions by meeting and span. out/minutes.json stores predicted spans. app.meeting_view builds the displayed minutes at request time.

## Why these choices and what happened

### Reading and verifying evidence

Tesseract reads 300 dpi renders. Compare NFKC text with collapsed whitespace on both sides. Levenshtein distance was 0/318 English and 4/307 Hindi. Hindi misread the Latin OCR prefix as 000२. The amount and negative wording survived in these examples. See out/pages.json, out/ocr.json and the original reference texts. Two controlled pages give little information about handwriting. Client A's INR 80,000 assertion has no payment date. The reply asserts INR 480,000, first 28 then 30 March 2026. C03 changes from supported to unsupported in C04 with only the version changed. Nine correct decisions, three supported, six unsupported and zero undecided do not establish general accuracy.

### Finding and ranking law

Search.Index (search.py) records overlapping 300-word windows with stride 150. This keeps nearby context across boundaries but repeats text and can split sentences. Both indexes cover 6,545 passages from all 244 records and 1,000,000 whitespace words. BM25 (k1 1.2, b .75) matches exact terms. TF-IDF with truncated SVD (96 dimensions, seed 17) learns dense corpus co-occurrence cheaply, with weaker paraphrase coverage than a large language encoder. Hybrid sums reciprocal ranks with constant 60. Missing metadata fails an active restriction only. Q01 excludes judgments after 2005. Q09 admits statutes with null court and date. Extractive answers rank sentences by overlap and rank bonus. Settlement vocabulary and contrasting cues surface potentially opposing evidence. They cannot determine precedential weight. Inspect source context for incomplete sentences or quotations.

Graph links use the union of ten reference source IDs and match full Contract Act section mentions or the section heading. Six nodes remain isolated. No fuzzy name joins. A filtered top-20 source leads to section 74 then the other eligible mention with most query overlap. Promote that passage to first with a small ordering bonus. Q09 only allows the statute so it returns to its own heading. A mention does not establish endorsement. Graph membership is benchmark informed and unsuitable as an independent generalisation estimate.

For all methods score a reference once when the same ID and text hash cover at least half its character interval in one top-five passage. Average by query. No deduplication by document. Saved pools and scores are in out/ranking.json and out/scores.json. Known references are incomplete.

| Method | Recall@5 | MRR@5 |
|---|---:|---:|
| BM25 | .700 | .517 |
| Dense | .600 | .450 |
| Hybrid | .700 | .533 |
| Terms | .600 | .483 |
| Phrases | .600 | .467 |
| Hybrid off, Q01/Q03/Q09 | 1 | .833 |
| Graph on, same cases | 1 | .833 |

Q01 improved from rank 2 to 1, Q03 fell from 1 to 2 because the same promoted mention addressed a different issue. Q09 stayed first. Q10 retrieved related cases but failed the precise reference threshold. This is a reason to inspect offsets before claiming success.

pairs.py defines 21 case-specific questions each with three manually delimited candidate excerpts. AI reviewed the surrounding text, selected a direct answer and two same-case contrasts and recorded reasons. To inspect the annotation decisions, open Experiments → Review 63 labels in source context. Click each row number for the original passage and nearby text. The 63 unique combinations reuse 21 excerpts. Each excerpt answers one question and serves as a contrast for two other questions. Check case_family_id and offsets against documents.jsonl. Five train families supply 45 development-fit rows and two other train families supply 18 held out rows. Source indices 0,1,3,4,5 versus 6,7 refer to supplied split order. Explicit train membership and reference exclusions guard against leakage. Exact containment checks cannot rule out paraphrased quotations.

search.train fits binary logistic regression (C=5, log loss) on distinct query coverage and capped repetition. Phrases adds only ordered bigram coverage. Both got 1.0 MRR on six held-out questions with three candidates each. The fixed first-in-order tie break picked Terms. Refit both on all 63 train-split rows after selection. Scores are positive probabilities within the same 20 Hybrid candidates, graph off. Q07 fell out of the top five for both. Short factual training contrasts were easier than long legal arguments. Keep Hybrid as an explicit baseline. See out/training.json for coefficients, hashes and validation scores. Method reference [logistic regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression).

### Meeting model

meeting.py reads and checks transcript hashes and exact span slices. Features combine unigram/bigram TF-IDF of the span with separate left and right 90-character windows weighted .24. No labels, split IDs or origin metadata enter the features. Pretraining is local and unsupervised on the 80 training meetings. A rank-96 SVD projection initializes the encoder. This is a compact latent semantic model, without externally pretrained transformer weights. A random 12-class head (seed 27) supplies the initial predictor. Backpropagation through tanh updates the actual pretrained projection, head and bias with minibatch cross-entropy, learning rate 3, 16 batches per epoch. Select the best of 16 epochs by dev macro-F1. Identical context and schema order for both checkpoints. Undefined metrics score zero.

3,893 train spans, 316 dev spans and 337 public spans from 80/10/10 meetings. Epoch 6 scored .7845 dev. Pooled public macro-F1 changed from .0331 to .7751. DOCUMENT_STATUS scored .357 on 16 spans. Synthetic templates can inflate transfer estimates. S009 and S010 are historical facts misclassified as deadlines. Link deadlines only to adjacent tasks in the same turn. M09 explicitly confirms an unassigned request. M10 remains tentative and M11 withholds authorisation. These downstream rules were written after reading the target transcript. They are tailored to this demonstration and have no independent minutes score.

### Cost and reliability

evaluate.run compares rebuilding CSR for a full sparse product with summing only requested CSC postings. Both calculate dense search and fusion on a warm index. Ten fixed queries, three passes each, no query cache. Same process, baseline first, single BLAS thread. Mean 11.018 versus 4.724 ms. Maximum post-request RSS 298.28 MiB for each, not transient peak. Hybrid top-20 order identical. Dense multiplication and full sorting still scan all passages. At scale measure approximate vector search and top-k selection before considering GPU batching. A GPU cannot fix repeated sparse layout conversion. Try broken PDF for the failing stage and exception type. Source permissions are per browser session. Switching cannot erase already downloaded files or an open tab. There is no authentication or production storage boundary.

## Authorship and individual record

The earlier demonstration archive credited Urnisa Rakshit. It provided reference context for the audit. Its source files, serialized estimators and evaluation summaries are excluded from this implementation. The supplied assessment corpus and annotations retain their original provenance.

ChatGPT/Codex substantially assisted with implementation, annotation selection, training, evaluation, testing and documentation. The reported runs were executed in an assistant-controlled Linux workspace. They do not establish independent execution or human approval of each label. PyMuPDF and Tesseract handle source reading, scikit-learn provides linear models and decomposition, NumPy implements supervised updates, and Flask serves the local interface. See AUDIT.md for the requirements and evidence map.

## Optional browser check

With the server running, open another terminal in the same environment. Install the optional browser tooling with the following commands.

    python -m pip install playwright
    python -m playwright install chromium
    python browser_smoke.py

Set CHROMIUM to an existing Chromium executable if necessary. The recorded browser check used a separately supplied executable.
