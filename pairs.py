from common import *

# Each excerpt answers one narrow question. The other two address adjacent issues.
groups = {
    0: """The respondent was appointed|Nabha.|Who appointed the respondent as Nazir and when?|appointment by the Registrar
Disciplinary action for|against the respondent.|What triggered disciplinary proceedings against the respondent?|unauthorised absence
The trial court (Senior|dismissed the suit.|How did the trial court resolve the retirement challenge?|dismissal at trial""",
    1: """This appeal by special|Finance & Ors.|Which High Court order led to the Taxation Bar appeal?|Allahabad order and writ details
Whether advocates|that behalf?|What question did the court raise about advocates acting as a pressure group?|justification for a strike
Until further orders|Sales Tax Act.|Which officer did the court restrain from performing sales tax functions?|restraint on Satti Din""",
    3: """HEADNOTE: Appellant|Corporation after the vesting of the business in the life Insurance Corporation.|What declaration did the insurance employee seek about continued service?|challenge to termination
He further claimed|subsequent period.|What monetary relief did the employee claim for periods before and after vesting?|rent and salary
The Calcutta High Court split|liabilities or not.|Which body did the High Court say could decide successor liability under Rule 12-A?|exclusive Tribunal jurisdiction""",
    4: """HEADNOTE: P executed|same day.|When was the house sale deed executed and presented for registration?|January execution and presentation
On coming to know|February 2, 1946.|When did the appellant make the preemption demand after learning of the sale deed?|February demand
The deed was copied|Registration Act.|Which entry completed registration of the sale deed under section 61?|copy in Registrar's books""",
    5: """This appeal, by special|506 IPC.|Which IPC sections were listed in the challenged May 2004 bail order account?|offence list
Sunil Rathi had|2551 of 2003.|Which special leave petition challenged the initial grant of bail to Sunil Rathi?|2003 petition number
The order dated 30.5.2003|opportunity of hearing.|Who had to be heard on fresh consideration of the bail application?|complainant and State""",
    6: """CIVIL APPEAL NO. 17486|RESPONDENT(S)|Who were the named opposing parties in civil appeal 17486?|State and Ranga Reddy
The challenge in the present|was dismissed.|Why was the appeal dismissed by the High Court at Hyderabad?|res judicata
The brief facts leading|Khairatabad Village|What land area did the first of the three suits against the State cover?|6.08 guntas""",
    7: """Surja Ram and his three|son Brij Lal.|Under which IPC provisions was Surja Ram tried for murder?|302 read with 34
On conclusion of the trial|imprisonment for life.|Who received life imprisonment at trial in the Surja Ram case?|Surja Ram and Mohan Lal
Assailing their acquittal|deceased Tulsa Ram.|Who brought criminal appeal 346 against acquittal in the murder case?|Kamla Devi""",
}


def create():
    pairs = []
    split = rows("clean_corpus/splits")
    refs = [
        r
        for q in rows("evaluation/retrieval_reference_passages")
        for r in q["relevant_passages"]
    ]
    for i, group in groups.items():
        d = split[i]
        key = d["document_id"]
        t = docs[key]["text"]
        assert d["split"] == "train" and all(r["document_id"] != key for r in refs)
        items = [line.split("|") for line in group.splitlines()]
        for j, (_, _, q, why) in enumerate(items):
            for k, (first, last, _, topic) in enumerate(items):
                a = t.index(first)
                z = t.index(last, a) + len(last)
                p = t[a:z]
                assert len(p) < 600 and all(
                    r["exact_text"] not in p and p not in r["exact_text"] for r in refs
                )
                pairs.append(
                    dict(
                        **d,
                        question_id=f"T{i}-{j}",
                        question=q,
                        passage=p,
                        offset_start=a,
                        offset_end=z,
                        label=int(k == j),
                        reason=(
                            "Direct evidence for " + why
                            if j == k
                            else "Same case, addresses " + topic + " instead of " + why
                        ),
                        holdout=i in (6, 7),
                    )
                )
    assert len({p["case_family_id"] for p in pairs}) == 7
    save("pairs", pairs)
    return pairs


if __name__ == "__main__":
    create()
