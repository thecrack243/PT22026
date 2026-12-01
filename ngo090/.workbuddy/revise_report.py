# Pre-submission revision of the technical report (items 2-5, 7-11).
# Item 1 (replay data) and item 6 (TOC) are handled outside this script.
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Emu, Inches, Pt

DOC = "docs/FRAUDINTEL_Technical_Report.docx"
ASSETS = Path("docs/assets")

doc = Document(DOC)
sec = doc.sections[0]
usable_twips = int((sec.page_width - sec.left_margin - sec.right_margin) / 635)
FIG_W = min(Emu(sec.page_width - sec.left_margin - sec.right_margin), Inches(6.2))


def find_para(snippet):
    for p in doc.paragraphs:
        if snippet in p.text:
            return p
    raise SystemExit(f"NOT FOUND: {snippet!r}")


def set_text(p, text):
    """Replace paragraph text, keeping the first run's formatting."""
    for r in p.runs[1:]:
        r._r.getparent().remove(r._r)
    if p.runs:
        p.runs[0].text = text
    else:
        p.add_run(text)


def replace_in_para(p, old, new):
    if old not in p.text:
        raise SystemExit(f"missing {old!r} in: {p.text[:60]!r}")
    set_text(p, p.text.replace(old, new))


def style_run(r, size=None, bold=None, name=None):
    if size is not None:
        r.font.size = size
    if bold is not None:
        r.font.bold = bold
    if name is not None:
        r.font.name = name


def new_para_after(anchor_el, text="", style="Normal", size=None, bold=None,
                   align=None):
    p = doc.add_paragraph(style=style)
    if text:
        r = p.add_run(text)
        style_run(r, size=size, bold=bold, name="Times New Roman")
    if align is not None:
        p.alignment = align
    anchor_el.addnext(p._p)
    return p._p


# ---------------------------------------------------------------- #
# Item 2: test count 576 -> 588
# ---------------------------------------------------------------- #
replace_in_para(find_para("automated suite of 576 tests"),
                "suite of 576 tests", "suite of 588 tests")

# ---------------------------------------------------------------- #
# Item 3: PaySim five transaction types
# ---------------------------------------------------------------- #
replace_in_para(
    find_para("PaySim generates six transaction types"),
    "PaySim generates six transaction types (payment, transfer, cash-in, "
    "cash-out, debit)",
    "PaySim generates five transaction types: PAYMENT, TRANSFER, CASH_IN, "
    "CASH_OUT, and DEBIT")

# ---------------------------------------------------------------- #
# Item 4: leakage explanation
# ---------------------------------------------------------------- #
replace_in_para(
    find_para("a real deployment would never have that field"),
    "A model that sees the sender balance therefore learns a near-perfect "
    "but unusable rule, and a real deployment would never have that field "
    "populated reliably before authorisation.",
    "A model that sees the sender balance therefore learns a near-perfect "
    "but unusable rule. Although oldbalanceOrg is labelled as a "
    "pre-transaction field in PaySim, it is treated as unsuitable for the "
    "audited deployment because it exposes simulator-specific balance "
    "artefacts that may be unavailable, unreliable, or operationally "
    "inconsistent at authorisation time.")

# ---------------------------------------------------------------- #
# Item 5: 150 vs 300 capacity values
# ---------------------------------------------------------------- #
p120 = find_para("where @k flags the top k = 300-per-day capacity")
set_text(p120, p120.text.rstrip() +
         " The application's default Balanced policy allows 150 reviews per "
         "day, while the model benchmark reports Precision@k and Recall@k at "
         "k = 300 to show ranking performance under a separate "
         "higher-capacity evaluation point.")

# ---------------------------------------------------------------- #
# Item 11: strengthen the conclusion
# ---------------------------------------------------------------- #
anchor = find_para("Separating verdict, decision and outcome")._p
new_para_after(
    anchor,
    "The primary contribution is therefore not a new fraud classifier. It is "
    "an auditable decision platform that connects model scores to "
    "operational actions under capacity, cost, and investigation "
    "constraints.")

# ---------------------------------------------------------------- #
# Items 8+9: architecture figure and app screenshots in Section 3.7
# ---------------------------------------------------------------- #
anchor = find_para("the live stream survives page navigation")._p

intro = new_para_after(
    anchor,
    "Figure 1 shows the end-to-end flow from raw PaySim data to the "
    "operational workflow: three heterogeneous detectors feed a learned "
    "stacker, whose risk score a deterministic policy turns into approve, "
    "review or block decisions under an explicit daily capacity and a cost "
    "model. Figures 2-4 show the three surfaces the analyst works from: the "
    "historical replay backtest, per-transaction testing and the append-only "
    "audit log.")

FIGURES = [
    ("architecture.png",
     "Figure 1. System architecture: PaySim data, preprocessing and leakage "
     "audit, three detectors, the risk engine, the verdict language, the "
     "policy decision and the operational workflow with its case and audit "
     "trail."),
    ("shot_replay.png",
     "Figure 2. Historical replay: the shipped policy replaying the test "
     "window hour by hour, with decisions, money impact and the reasons "
     "behind every alert computed live from the shipped artifacts."),
    ("shot_testing.png",
     "Figure 3. Transaction testing: a single large transfer scored at risk "
     "99.9, showing the verdict, the policy decision and the reasons that "
     "raised and lowered the risk."),
    ("shot_audit.png",
     "Figure 4. Audit log: every score, decision and policy version kept on "
     "disk in an append-only log, filterable by decision, policy version and "
     "transaction."),
]

cursor = intro
for fname, caption in FIGURES:
    # image paragraph
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(ASSETS / fname), width=FIG_W)
    cursor.addnext(p._p)
    cursor = p._p
    # caption paragraph
    cursor = new_para_after(cursor, caption, size=Pt(9),
                            align=WD_ALIGN_PARAGRAPH.CENTER)

# ---------------------------------------------------------------- #
# Item 10: system-level policy comparison table in Section 5.4
# ---------------------------------------------------------------- #
CAPTION_SZ = Pt(9)


def clone_table(template, n_rows, n_cols, col_fracs):
    """Deep-copy an existing table and reshape it, keeping cell formatting."""
    tbl = deepcopy(template._tbl)
    ns = {"w": qn("w:tblGrid").split("}")[0].strip("{")}

    grid = tbl.find(qn("w:tblGrid"))
    cols = grid.findall(qn("w:gridCol"))
    while len(cols) > n_cols:
        cols[-1].getparent().remove(cols[-1])
        cols.pop()
    while len(cols) < n_cols:
        new = deepcopy(cols[-1])
        cols[-1].addnext(new)
        cols.append(new)
    widths = [int(usable_twips * f) for f in col_fracs]
    for c, w in zip(cols, widths):
        c.set(qn("w:w"), str(w))

    trs = tbl.findall(qn("w:tr"))
    while len(trs) > n_rows:
        trs[-1].getparent().remove(trs[-1])
        trs.pop()
    while len(trs) < n_rows:
        trs[-1].addnext(deepcopy(trs[-1]))
        trs = tbl.findall(qn("w:tr"))

    for tr in trs:
        tcs = tr.findall(qn("w:tc"))
        while len(tcs) > n_cols:
            tcs[-1].getparent().remove(tcs[-1])
            tcs.pop()
        while len(tcs) < n_cols:
            tcs[-1].addnext(deepcopy(tcs[-1]))
            tcs = tr.findall(qn("w:tc"))
        for tc, w in zip(tcs, widths):
            tcW = tc.find(qn("w:tcPr") + "/" + qn("w:tcW"))
            if tcW is None:
                tcPr = tc.find(qn("w:tcPr"))
                if tcPr is None:
                    tcPr = tc.makeelement(qn("w:tcPr"), {})
                    tc.insert(0, tcPr)
                tcW = tcPr.makeelement(qn("w:tcW"), {})
                tcPr.append(tcW)
            tcW.set(qn("w:w"), str(w))
            tcW.set(qn("w:type"), "dxa")
            # clear all but the first paragraph, set text later
            paras = tc.findall(qn("w:p"))
            for extra in paras[1:]:
                tc.remove(extra)
            runs = paras[0].findall(qn("w:r"))
            for extra in runs[1:]:
                paras[0].remove(extra)
    return tbl


def fill_table(tbl, data):
    trs = tbl.findall(qn("w:tr"))
    assert len(trs) == len(data)
    for tr, row in zip(trs, data):
        tcs = tr.findall(qn("w:tc"))
        assert len(tcs) == len(row)
        for tc, text in zip(tcs, row):
            p = tc.find(qn("w:p"))
            runs = p.findall(qn("w:r"))
            if runs:
                ts = runs[0].findall(qn("w:t"))
                for extra in ts[1:]:
                    runs[0].remove(extra)
                if ts:
                    ts[0].text = text
                else:
                    t = runs[0].makeelement(qn("w:t"), {})
                    t.text = text
                    runs[0].append(t)
            else:
                r = p.makeelement(qn("w:r"), {})
                t = r.makeelement(qn("w:t"), {})
                t.text = text
                r.append(t)
                p.append(r)


def insert_table_after(anchor_el, template, data, col_fracs, caption):
    cap = new_para_after(anchor_el, caption, size=CAPTION_SZ,
                         align=WD_ALIGN_PARAGRAPH.CENTER)
    tbl = clone_table(template, len(data), len(data[0]), col_fracs)
    fill_table(tbl, data)
    cap.addnext(tbl)
    return tbl


anchor = find_para("computed live from the replay sample, is presented in")._p

policy_caption = ("Table 4. The three shipped policies on the identical "
                  "39,102-row replay window under the default cost model "
                  "(net benefit in PaySim currency units).")
policy_data = [
    ["Policy", "Blocked fraud", "Reviewed fraud", "Approved fraud",
     "Review volume", "Net benefit"],
    ["Balanced (default)", "1,131", "847", "674", "1,485", "+3,838.6M"],
    ["Light touch", "271", "472", "1,909", "506", "+2,363.3M"],
    ["Strict", "1,456", "783", "413", "2,817", "+3,949.3M"],
]
policy_fracs = [0.24, 0.15, 0.15, 0.15, 0.15, 0.16]

intro4 = new_para_after(
    anchor,
    "Table 4 widens the view from one operating point to the whole decision "
    "layer. The three shipped policies differ only in configuration - "
    "Balanced auto-blocks at 99.5, reviews at 90 and allows 150 reviews per "
    "day; Light touch (99.9 / 95 / 50 per day) intervenes less; Strict (99.0 "
    "/ 85 / 300 per day) intervenes more - yet on the identical transaction "
    "stream they produce materially different outcomes: Light touch lets "
    "1,909 frauds through with the smallest review burden, Strict catches "
    "the most fraud at triple the review volume, and Balanced trades a "
    "measurable slice of both for a sustainable daily queue. These "
    "differences in blocked, reviewed and approved fraud, review volume and "
    "net benefit are what make the system more than a classifier.")

tbl4 = insert_table_after(intro4, doc.tables[2], policy_data, policy_fracs,
                          policy_caption)

# ---------------------------------------------------------------- #
# Item 7: confusion matrix as Appendix A (after the references)
# ---------------------------------------------------------------- #
last_ref = find_para("Stacked generalization")._p

new_para_after(last_ref, "Appendix A. Confusion matrix at the review line",
               style="Heading 2")

anchorA = find_para("Appendix A. Confusion matrix at the review line")._p
introA = new_para_after(
    anchorA,
    "Table A1 grades the shipped engine as a plain classifier at the review "
    "line (risk \u2265 90) on the 39,102-row labelled replay window, where "
    "fraud prevalence is 6.78%. Of the 6,394 transactions the policy flags "
    "for review, 2,263 are fraud: precision 35.4%, recall 85.3% and F1 "
    "0.500 at the operating point the application actually works at.")

conf_caption = ("Table A1. Confusion matrix of the shipped engine at the "
                "review line (risk \u2265 90), 39,102-row replay window, "
                "6.78% prevalence.")
conf_data = [
    ["Actual \\ Predicted", "Predicted: fraud", "Predicted: legitimate"],
    ["Actual: fraud", "2,263 (TP)", "389 (FN)"],
    ["Actual: legitimate", "4,131 (FP)", "32,319 (TN)"],
]
conf_fracs = [0.34, 0.33, 0.33]

insert_table_after(introA, doc.tables[2], conf_data, conf_fracs, conf_caption)
# a document must not end on a table
new_para_after(doc.element.body.findall(qn("w:p"))[-1], "")

doc.save(DOC)
print("saved", DOC)
