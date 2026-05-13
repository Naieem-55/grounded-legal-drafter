"""Generate synthetic legal documents for demo + eval.

Outputs to samples/inputs/:
- complaint_clean.pdf     (digital text)
- notice_clean.pdf        (digital text)
- police_report_scan.pdf  (rasterized → OCR path)
- witness_handwritten.png (rendered cursive-style handwriting → low-conf OCR)
- contract_mixed.pdf      (multi-page; mix of digital + scan)

Plus gold labels for eval at samples/inputs/_gold.json.
"""
from __future__ import annotations

import io
import json
import os
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (Image as RLImage, PageBreak, Paragraph,
                                 SimpleDocTemplate, Spacer)
from reportlab.lib.units import inch

OUT = Path(__file__).resolve().parent.parent / "samples" / "inputs"
OUT.mkdir(parents=True, exist_ok=True)


def _wrap_paragraphs(text: str) -> list[Paragraph]:
    styles = getSampleStyleSheet()
    return [Paragraph(p.replace("\n", "<br/>"), styles["Normal"])
            for p in text.split("\n\n") if p.strip()]


def write_clean_pdf(path: Path, title: str, body: str) -> None:
    doc = SimpleDocTemplate(str(path), pagesize=LETTER)
    styles = getSampleStyleSheet()
    flow = [Paragraph(title, styles["Title"]), Spacer(1, 0.2 * inch)]
    flow.extend(_wrap_paragraphs(body))
    doc.build(flow)


def render_text_as_image(text: str, width: int = 1700,
                          font_path: str | None = None,
                          font_size: int = 22,
                          noise_level: int = 8) -> Image.Image:
    """Render plain text as a 'scanned page' image for OCR path tests."""
    try:
        font = ImageFont.truetype(font_path, font_size) if font_path \
            else ImageFont.load_default()
    except OSError:
        font = ImageFont.load_default()
    lines = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        cur = []
        for w in words:
            cur.append(w)
            line = " ".join(cur)
            try:
                bbox = font.getbbox(line)
                w_px = bbox[2] - bbox[0]
            except AttributeError:
                w_px = len(line) * 10
            if w_px > width - 120:
                cur.pop()
                lines.append(" ".join(cur))
                cur = [w]
        if cur:
            lines.append(" ".join(cur))
        lines.append("")
    height = max(900, 60 + (font_size + 6) * len(lines))
    img = Image.new("RGB", (width, height), color=(245, 243, 235))
    draw = ImageDraw.Draw(img)
    y = 50
    for line in lines:
        draw.text((60, y), line, fill=(20, 20, 20), font=font)
        y += font_size + 6
    pixels = img.load()
    rng = random.Random(7)
    for _ in range(width * height // (110 - noise_level * 5)):
        x = rng.randint(0, width - 1)
        yy = rng.randint(0, height - 1)
        v = rng.randint(0, 60)
        pixels[x, yy] = (v, v, v)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    return img


def write_scan_pdf(path: Path, title: str, body: str) -> None:
    """Render body as 'scanned' image, embed in PDF (no text layer)."""
    img = render_text_as_image(f"{title}\n\n{body}", noise_level=12)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    img_path = path.with_suffix(".png")
    img.save(img_path, format="PNG")
    doc = SimpleDocTemplate(str(path), pagesize=LETTER)
    flow = [RLImage(str(img_path), width=6.0 * inch, height=8.5 * inch)]
    doc.build(flow)
    try:
        img_path.unlink(missing_ok=True)
    except OSError:
        pass


def render_handwriting(text: str, path: Path) -> None:
    """Render with a wavy baseline + random kerning to simulate handwriting.

    Tesseract on default English data will struggle here — that is intentional.
    We want low-confidence regions surfaced by the ingestion pipeline.
    """
    width, height = 1200, 1500
    img = Image.new("RGB", (width, height), color=(252, 250, 245))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("comic.ttf", 30)
    except (OSError, IOError):
        try:
            font = ImageFont.truetype("Comic Sans MS.ttf", 30)
        except (OSError, IOError):
            font = ImageFont.load_default()
    rng = random.Random(11)
    y = 80
    for line in text.split("\n"):
        x = 60 + rng.randint(-5, 10)
        for ch in line:
            jitter_y = rng.randint(-6, 6)
            try:
                draw.text((x, y + jitter_y), ch, fill=(15, 15, 60), font=font)
                bbox = font.getbbox(ch)
                w_px = (bbox[2] - bbox[0]) or 20
            except (AttributeError, OSError):
                w_px = 20
            x += int(w_px * (0.9 + rng.random() * 0.3)) + rng.randint(-2, 3)
        y += 55 + rng.randint(-3, 3)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.4))
    img.save(path, format="PNG")


COMPLAINT_BODY = """IN THE SUPERIOR COURT OF NEW YORK COUNTY

JESSICA PEARSON, Plaintiff,
v.
EDWARD DARBY, Defendant.

Case No. 24-CV-00117

COMPLAINT FOR BREACH OF CONTRACT AND FRAUDULENT INDUCEMENT

Plaintiff Jessica Pearson, by and through her undersigned counsel, alleges as follows:

PARTIES

1. Plaintiff Jessica Pearson is a citizen of the State of New York, residing in New York County.
2. Defendant Edward Darby is a citizen of the State of New York, residing in New York County.

JURISDICTION AND VENUE

3. This Court has jurisdiction over this action pursuant to N.Y. C.P.L.R. § 301.
4. Venue is proper in this County because the contract at issue was executed and performed here.

FACTS

5. On January 4, 2024, the parties executed a written merger agreement (the "Agreement") providing for the combination of Pearson Hardman with Darby International.
6. The Agreement provided for an integration payment of $4,500,000 to Plaintiff upon closing.
7. Defendant represented that Darby International held no undisclosed contingent liabilities exceeding $250,000, although Plaintiff possibly knew of a limited matter.
8. On March 12, 2024, Plaintiff learned that Defendant allegedly concealed a pending arbitration in London with an exposure of approximately $7,800,000.
9. As a result, the integration payment was not made and Plaintiff suffered damages.

CAUSES OF ACTION

COUNT I — Breach of Contract
10. Defendant materially breached the Agreement by failing to disclose material liabilities.

COUNT II — Fraudulent Inducement
11. Defendant knowingly induced Plaintiff to enter the Agreement by representations that may have been false.

PRAYER FOR RELIEF

Plaintiff respectfully prays for judgment against Defendant as follows:
a. Compensatory damages in the amount of $4,500,000;
b. Punitive damages of not less than $1,000,000;
c. Pre- and post-judgment interest;
d. Costs and reasonable attorneys' fees;
e. Such other relief as the Court deems just.

Dated: April 10, 2024
Attorney for Plaintiff: Harvey R. Specter, Esq.
"""


NOTICE_BODY = """NOTICE OF DEPOSITION

Case No. 24-CV-00117
Pearson v. Darby

TO: Edward Darby, Defendant, and his counsel of record.

PLEASE TAKE NOTICE that the deposition of Edward Darby will be taken on May 22, 2024, beginning at 10:00 a.m. at the offices of Specter Litt LLP, 1285 Avenue of the Americas, New York, NY.

The deposition will be recorded by stenographic and video means and will continue from day to day until completed. You are required to bring the following:
1. All communications referencing the London arbitration.
2. Board minutes from January 1, 2024 through March 15, 2024.
3. The complete Agreement and all drafts thereof.

Failure to appear may result in sanctions pursuant to applicable rules.

Dated: April 28, 2024
Harvey R. Specter, Esq.
Attorney for Plaintiff
"""


POLICE_REPORT_BODY = """METROPOLITAN POLICE DEPARTMENT
Incident Report No. MPD-2024-08812

Date of Incident: February 18, 2024
Location: 1285 Avenue of the Americas, New York, NY 10019
Reporting Officer: Det. Louis Litt, Shield 4471

NARRATIVE:
On the above date and time, this officer responded to a reported altercation at the listed address. Upon arrival, this officer observed two males in the lobby. The first male, identified as MIKE ROSS, stated he had been physically threatened by the second male, identified as TREVOR EVANS. Mr. Ross reported that Mr. Evans demanded payment of $25,000 in connection with an alleged prior agreement.

WITNESSES:
1. Donna Paulsen, employed at 1285 Avenue of the Americas.
2. Rachel Zane, employed at 1285 Avenue of the Americas.

EVIDENCE COLLECTED:
- One handwritten note recovered from the floor near the elevator.
- CCTV footage covering the lobby from 09:15 to 09:48.

DISPOSITION:
Mr. Evans was issued a desk appearance ticket. Case forwarded to the District Attorney for review.
"""


WITNESS_HW_BODY = """Witness statement of Donna Paulsen
February 18 2024

I was at the front desk when Trevor came in. He asked
for Mike. He looked angry. He raised his voice and said
Mike owed him twenty five thousand dollars from before.
He pointed at Mike's chest. Security arrived in about
four minutes. No one was struck.
"""


CONTRACT_BODY_PAGE1 = """MERGER AGREEMENT

This Merger Agreement (this "Agreement") is made and entered into as of January 4, 2024, by and between PEARSON HARDMAN LLP ("Pearson") and DARBY INTERNATIONAL ("Darby").

RECITALS
WHEREAS, the parties desire to combine their respective law practices under common ownership and management;
WHEREAS, each party has conducted such due diligence as it deems appropriate;
NOW, THEREFORE, the parties agree as follows:

1. INTEGRATION PAYMENT. Darby shall pay to Pearson the sum of $4,500,000 (the "Integration Payment") on the Closing Date.
2. REPRESENTATIONS. Each party represents that, except as disclosed in Schedule 2, there are no undisclosed contingent liabilities exceeding $250,000.
"""

CONTRACT_BODY_PAGE2 = """SCHEDULE 2 — DISCLOSED LIABILITIES

The following matters are disclosed by Darby International:
(a) Settlement obligation under a 2022 employment matter — $180,000 (paid through April 2024).
(b) Pending invoice from a third-party consultant — approximately $42,000.

No other matters require disclosure under Section 2 of this Agreement.

Dated: January 4, 2024
"""


def main() -> None:
    write_clean_pdf(OUT / "complaint_clean.pdf",
                    "Pearson v. Darby — Complaint", COMPLAINT_BODY)
    write_clean_pdf(OUT / "notice_clean.pdf",
                    "Pearson v. Darby — Notice of Deposition", NOTICE_BODY)
    write_scan_pdf(OUT / "police_report_scan.pdf",
                   "Metropolitan Police Department — Incident Report",
                   POLICE_REPORT_BODY)
    render_handwriting(WITNESS_HW_BODY,
                       OUT / "witness_handwritten.png")
    contract_path = OUT / "contract_mixed.pdf"
    doc = SimpleDocTemplate(str(contract_path), pagesize=LETTER)
    styles = getSampleStyleSheet()
    flow = [Paragraph("Pearson-Darby Merger Agreement", styles["Title"]),
            Spacer(1, 0.2 * inch)]
    flow.extend(_wrap_paragraphs(CONTRACT_BODY_PAGE1))
    flow.append(PageBreak())
    scan_img = render_text_as_image(CONTRACT_BODY_PAGE2, noise_level=10)
    img_tmp = contract_path.with_suffix(".tmp.png")
    scan_img.save(img_tmp)
    flow.append(RLImage(str(img_tmp), width=6.0 * inch, height=8.5 * inch))
    doc.build(flow)
    try:
        img_tmp.unlink(missing_ok=True)
    except OSError:
        pass

    gold = {
        "case_id": "pearson_v_darby",
        "documents": [
            "complaint_clean.pdf", "notice_clean.pdf",
            "police_report_scan.pdf", "witness_handwritten.png",
            "contract_mixed.pdf",
        ],
        "fields": {
            "case_number": "24-CV-00117",
            "plaintiffs": ["Jessica Pearson"],
            "defendants": ["Edward Darby"],
            "monetary_amounts": ["$4,500,000", "$250,000", "$7,800,000",
                                  "$1,000,000", "$25,000"],
        },
        "retrieval_questions": [
            {"q": "integration payment amount",
             "expected_terms": ["$4,500,000", "Integration Payment"]},
            {"q": "London arbitration exposure",
             "expected_terms": ["London", "$7,800,000", "arbitration"]},
            {"q": "deposition date and location",
             "expected_terms": ["May 22, 2024", "Specter Litt"]},
            {"q": "witness names",
             "expected_terms": ["Donna Paulsen", "Rachel Zane"]},
            {"q": "filing date of complaint",
             "expected_terms": ["April 10, 2024"]},
        ],
    }
    (OUT / "_gold.json").write_text(json.dumps(gold, indent=2), encoding="utf-8")
    print("Samples generated under", OUT)


if __name__ == "__main__":
    main()
