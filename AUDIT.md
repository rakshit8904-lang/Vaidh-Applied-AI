# Requirement audit and delivery checklist

The official 13-page PDF controls. All 132 files listed in the pack manifest matched their hashes. The supplied application had a working dashboard structure, example summaries, CSV predictions, setup script, three serialized estimators and a prior report. Inspection of pickle instructions identified scikit-learn components without executing those untrusted files. Installed Windows .venv contents excluded. The README and report named Urnisa Rakshit. See README.md for source attribution and scope of AI assistance.

| PDF requirement | Finding in earlier project | Replacement and check |
|---|---|---|
| 1, 13 Local integrated app | Streamlit rendered artifacts | Flask UI, actual models loaded. Clean install and Chromium smoke passed. All 128 original data files included. |
| 2 Nine specific pages | Summary only, scan CER 1 | evidence.extract and out/pages.json. Nine pages asserted. English 0/318, Hindi 4/307. Check raw Hindi against viewer. |
| 2 Entity links and duplicate | Sample petition entities visible even under B | Documents page with scope and hash checks, alias upload tested. Limited organisation regex. |
| 2 Identity, correction and source maps | Version menu unused | Manifest IDs plus versioned PDF links. v1 bytes verified after v2. Index offsets and highlighted judgments, statutory page links. |
| 3 Full sparse, dense, hybrid | Statistics file without index builder | Index uses BM25, SVD and RRF. Coverage, hashes and offsets checked by test.py. |
| 3 Questions, restrictions, answers and opposition | No question handler | research, question, allowed, answer. Q10 and typed abstention tested. Potentially contradictory extracts require human interpretation. |
| 3, 10 Ten search cases | Prior CSV without executable scoring | evaluate.score and ranking.json. Same-version 50% rule. Scores recomputed from orders. |
| 4 Graph, exact support, filters, paths and answers | Four nodes and two links reported | graph.json has ten records, four supported mentions. Q01, Q03, Q09 on/off. Edges and eligibility checked. Sparse coverage, no cross-record Q09 path. |
| 5–6 Checked labels and split | All 60 old passage lengths disagreed with offsets. Generic reasons | 63 new AI-checked pairs in out/pairs.json. 21 questions, 7 train families, 6 validation questions from 2 families. The source viewer exposes all rows for human checking. Automated checks validate offsets and split integrity only. |
| 5 Validation, ablation and freeze | train.py mostly skipped existing files | search.train logs dev RR and weight files. Both refit, hashes checked, same Hybrid pool rescored. Tie selected Terms before testing. |
| 7 Payment, date, source and counterfactual | Static comparison | app.comparison and evidence.payment. Both versions and missing date tested. Source spans visible. |
| 7, 11 Nine claims | Static checks | verify reads permitted text before scoring. out/claims.json. All nine pass. C07 redacted. |
| 8, 11 Context pretraining, tuning, roles | Logistic checkpoint without role training | meeting.train uses local SVD pretraining and supervised weight updates. Dev logs, both checkpoints, public predictions, per-class counts in out/. Test recomputes F1. No third-party language encoder. |
| 8 Minutes, actions and changes | Existing grouped text | meeting_view uses actual predictions, same-turn dates, M09 unassigned, M10 proposal and M11 decision. Rules specific to A. |
| 9 Isolation, invoice, failure | B displayed A details elsewhere, failure static | Session switch and direct forbidden request tested. Broken PDF produces a real FileDataError. Browser downloads remain outside app control. |
| 9, 11 Performance and scaling | Old timing not reproducible | benchmark.json covers 60 requests, identical rankings. Sampled RSS only. Growth discussed in README. |
| 12 Video and answers | Personal materials unavailable | Personal deliverables are separate from the code archive. |
| 13 Package, disclosure, reproduction | Original included installed environment and incomplete scripts | New source, dependencies, report, artifacts, test.py and README. No form submission, cloud hosting or public-link test. |

## Release checks

- test.py verifies model hashes, data coverage, versioned citations, allowed source paths, ranking and scoring, role predictions and exact label offsets. The tests include a no-vocabulary search, two previously unseen generated PDF pages, negations, ambiguous transfers and a cross-client upload. Results are in out/test.log.
- browser_smoke.py exercises the running local interface. Results are in out/browser.log.
- The three graph tests retain the same settings used for evaluation. Q03 now explains why there is no strong graph sentence to quote.
- This release includes synthetic assessment material and trained checkpoints. Use a trusted local machine. The client switch limits UI access and is not a filesystem access-control system.

A separate rebuild reproduced the pair rows, retrieval averages and all 337 meeting predictions exactly. See out/reproduction.log for the additional run. Runtime and sampled memory vary across processes. The report quotes the original benchmark in out/benchmark.json.
