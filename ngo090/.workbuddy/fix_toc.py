# Write real page numbers into the manual TOC's PAGEREF field results,
# and add the missing 'section-references' bookmark at the References heading.
from docx import Document
from docx.oxml.ns import qn

DOC = "docs/FRAUDINTEL_Technical_Report.docx"

PAGES = {
    "section-abstract": 2, "section-1": 5, "section-1-1": 5, "section-1-2": 6,
    "section-1-3": 6, "section-2": 7, "section-2-1": 7, "section-2-2": 7,
    "section-2-3": 8, "section-2-4": 8, "section-3": 9, "section-3-1": 9,
    "section-3-2": 9, "section-3-3": 10, "section-3-4": 10, "section-3-5": 11,
    "section-3-6": 11, "section-3-7": 12, "section-4": 14, "section-4-1": 15,
    "section-4-2": 15, "section-4-3": 15, "section-4-4": 16, "section-5": 16,
    "section-5-1": 16, "section-5-2": 17, "section-5-3": 18, "section-5-4": 19,
    "section-5-5": 20, "section-5-6": 20, "section-6": 21, "section-6-1": 21,
    "section-6-2": 21, "section-references": 22,
}

doc = Document(DOC)

# ---- 1. patch every TOC entry's PAGEREF result -----------------------------
patched = 0
for p in doc.paragraphs:
    style = (p.style.name or "").lower()
    if not style.startswith("toc"):
        continue
    runs = p._p.findall(qn("w:r"))
    pending, in_result = None, False
    for r in runs:
        instr = r.find(qn("w:instrText"))
        if instr is not None and instr.text and "PAGEREF" in instr.text:
            pending = instr.text.split()[1]
            continue
        fld = r.find(qn("w:fldChar"))
        if fld is not None:
            t = fld.get(qn("w:fldCharType"))
            if t == "separate":
                in_result = True
                continue
            if t == "end":
                in_result = False
                pending = None
                continue
        if in_result and pending:
            t = r.find(qn("w:t"))
            if t is not None:
                t.text = str(PAGES[pending])
                patched += 1
                pending, in_result = None, False
print("PAGEREF results patched:", patched)

# ---- 2. add the missing bookmark at the References heading -----------------
for p in doc.paragraphs:
    if p.style.name == "Heading 2" and p.text.strip() == "References":
        pel = p._p
        first_run = pel.find(qn("w:r"))
        bs = pel.makeelement(qn("w:bookmarkStart"), {qn("w:id"): "900",
                                                     qn("w:name"): "section-references"})
        be = pel.makeelement(qn("w:bookmarkEnd"), {qn("w:id"): "900"})
        if first_run is not None:
            first_run.addprevious(bs)
        else:
            pel.append(bs)
        pel.append(be)
        print("bookmark added at References")
        break

doc.save(DOC)
print("saved")
