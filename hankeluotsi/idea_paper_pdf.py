"""Pure, bilingual rendering of an already approved idea-paper snapshot.

Approval and repository checks belong to the calling export service. This module
does not generate, summarize, translate, correct or persist project content.
"""

from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate, CondPageBreak, Frame, HRFlowable, KeepTogether, PageTemplate, Paragraph,
    Spacer, Table, TableStyle,
)

from hankeluotsi.draft_schemas import ApplicationDraft
from hankeluotsi.i18n import APPROVAL_EXPORT_LABEL, APPROVAL_SCOPE, language_code, translate
from hankeluotsi.pdf_exporter import (
    ACCENT, BORDER, DISCLAIMER, MUTED, PALE_BLUE, PRIMARY, TEXT, _register_fonts,
)
from hankeluotsi.schemas import ProjectIdea
from hankeluotsi.partner_provenance import check_partner_provenance
from hankeluotsi.idea_paper_text import (
    LABELS, approval_label as _approval_label, original_idea_rows, partner_role_rows,
)


def _text(value):
    return escape(str(value)).replace("\r\n", "\n").replace("\r", "\n").replace("\n", "<br/>")


def _styles():
    body = ParagraphStyle("IdeaBody", fontName="HankeVera", fontSize=9.5, leading=13.5,
        textColor=TEXT, spaceAfter=4, splitLongWords=True, allowWidows=0, allowOrphans=0)
    return {
        "body": body,
        "title": ParagraphStyle("IdeaTitle", parent=body, fontName="HankeVera-Bold", fontSize=23,
            leading=28, textColor=PRIMARY, spaceAfter=8),
        "subtitle": ParagraphStyle("IdeaSubtitle", parent=body, fontSize=11, leading=15,
            textColor=ACCENT, spaceAfter=8),
        "section": ParagraphStyle("IdeaSection", parent=body, fontName="HankeVera-Bold", fontSize=12.5,
            leading=16.5, textColor=PRIMARY, spaceBefore=9, spaceAfter=6, keepWithNext=True),
        "minor": ParagraphStyle("IdeaMinor", parent=body, fontName="HankeVera-Bold", fontSize=10,
            leading=14, textColor=PRIMARY, spaceBefore=6, spaceAfter=3, keepWithNext=True),
        "small": ParagraphStyle("IdeaSmall", parent=body, fontSize=8.3, leading=11.5,
            textColor=MUTED, spaceAfter=5),
        "cell": ParagraphStyle("IdeaCell", parent=body, fontSize=9, leading=12.5, spaceAfter=0),
        "table_head": ParagraphStyle("IdeaTableHead", parent=body, fontName="HankeVera-Bold",
            fontSize=8.7, leading=12, textColor=colors.white, spaceAfter=0),
        "note": ParagraphStyle("IdeaNote", parent=body, fontSize=8.5, leading=12,
            textColor=PRIMARY, spaceAfter=0),
    }


class _IdeaPaperDocument(BaseDocTemplate):
    pass


def _draw_page(canvas, document):
    width, height = A4
    left, right = document.leftMargin, width - document.rightMargin
    canvas.saveState()
    canvas.setFillColor(PRIMARY)
    canvas.setFont("HankeVera-Bold", 8)
    canvas.drawString(left, height - 13.5 * mm, "HANKELUOTSI AI")
    canvas.setFont("HankeVera", 8)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(right, height - 13.5 * mm, document.label("Project idea paper"))
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(left, height - 17 * mm, right, height - 17 * mm)
    canvas.line(left, 16 * mm, right, 16 * mm)
    canvas.setFont("HankeVera", 7.5)
    canvas.drawString(left, 11 * mm, translate(APPROVAL_EXPORT_LABEL, document.ui_language))
    canvas.drawRightString(right, 11 * mm, translate("Page {number}", document.ui_language, number=document.page))
    canvas.restoreState()


def render_idea_paper_pdf(project_title: str, idea: ProjectIdea, draft: ApplicationDraft,
                          *, approved_at: str, language: str = "en") -> bytes:
    """Render stored content without generating, modifying or inferring project facts.

    The calling service must verify the approval and current persisted snapshot.
    Sparse inputs stay short; exceptionally long inputs may exceed five pages so
    that content is never silently omitted or made unreadably small.
    """
    if not isinstance(project_title, str) or not project_title.strip():
        raise ValueError("A nonempty project title is required")
    if not isinstance(approved_at, str) or not approved_at.strip():
        raise ValueError("The recorded human approval timestamp is required")
    idea = ProjectIdea.model_validate(idea)
    draft = ApplicationDraft.model_validate(draft)
    language = language_code(language)

    def label(value):
        return LABELS.get(value, value) if language == "fi" else value

    _register_fonts()
    styles = _styles()
    output = BytesIO()
    document = _IdeaPaperDocument(output, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=24 * mm, bottomMargin=22 * mm, allowSplitting=True,
        title=project_title, author="HankeLuotsi AI", subject=label("Project idea paper"))
    document.ui_language, document.label = language, label
    frame = Frame(document.leftMargin, document.bottomMargin, document.width, document.height,
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="paper")
    document.addPageTemplates(PageTemplate(id="paper", frames=[frame], onPage=_draw_page))
    story = []

    def paragraph(value, style="body"):
        return Paragraph(_text(value), styles[style])

    def table(headers, rows, proportions, *, lead=()):
        data = [[paragraph(label(item), "table_head") for item in headers]]
        data.extend([[paragraph(item, "cell") for item in row] for row in rows])
        block = Table(data, colWidths=[document.width * x for x in proportions],
            hAlign="LEFT", repeatRows=1, splitByRow=1, splitInRow=1)
        block.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F7FA")]),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT),
            ("LINEBELOW", (0, 1), (-1, -1), 0.3, BORDER),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 4.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ]))
        # Ordinary rows should move intact. In-row splitting is reserved for a
        # row that cannot fit on a full page, avoiding empty continuation rows.
        inner_widths = [document.width * proportion - 14 for proportion in proportions]
        row_heights = [max(cell.wrap(width, document.height)[1]
            for cell, width in zip(row, inner_widths)) + 9 for row in data]
        block.splitInRow = int(any(height > document.height - row_heights[0] - 1
            for height in row_heights[1:]))
        if lead:
            # Keep the heading with the header and a complete first row when
            # possible. Keeping the heading with the entire table wastes space.
            lead_height = sum(item.wrap(document.width, document.height)[1]
                + item.getSpaceBefore() + item.getSpaceAfter() for item in lead)
            header_height = row_heights[0]
            first_height = row_heights[1] if len(row_heights) > 1 else 0
            if lead_height + header_height + first_height > document.height:
                first_height = min(first_height, 2 * styles["cell"].leading + 9)
                block.splitInRow = 1
            story.extend([CondPageBreak(lead_height + header_height + first_height), *lead])
        story.extend([block, Spacer(1, 6)])

    def note(value):
        block = Table([[paragraph(value, "note")]], colWidths=[document.width],
            hAlign="LEFT", splitByRow=1, splitInRow=1)
        block.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), PALE_BLUE),
            ("LINEBEFORE", (0, 0), (0, -1), 2, ACCENT),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        story.extend([block, Spacer(1, 7)])

    def section_heading(number, title):
        return paragraph(f"{number:02d}  {label(title)}", "section")

    def section(number, title):
        story.extend([CondPageBreak(24 * mm), section_heading(number, title)])

    def table_heading(number, title):
        heading = section_heading(number, title)
        heading.keepWithNext = False
        return heading

    def minor(title):
        story.append(paragraph(label(title), "minor"))

    def entries(values, *, empty="Not recorded; requires confirmation."):
        if not values:
            story.append(paragraph(label(empty), "small"))
        items = [paragraph(f"{index}. {value}") for index, value in enumerate(values, 1)]
        # Keep a short list together; for long lists keep only the final pair.
        # Oversized paragraphs remain splittable instead of overflowing a page.
        height = sum(item.wrap(document.width, document.height)[1] + item.getSpaceAfter() for item in items)
        if items and height <= 110:
            headings = []
            while story and isinstance(story[-1], Paragraph) and story[-1].getKeepWithNext():
                headings.insert(0, story.pop())
            story.append(KeepTogether([*headings, *items]))
        elif len(items) >= 2 and sum(item.wrap(document.width, document.height)[1] for item in items[-2:]) <= 110:
            story.extend([*items[:-2], KeepTogether(items[-2:])])
        else:
            story.extend(items)

    story.extend([
        paragraph(project_title, "title"), paragraph(label("Project idea paper"), "subtitle"),
        paragraph(f"{translate(APPROVAL_EXPORT_LABEL, language)}: {_approval_label(approved_at, language)}", "small"),
        paragraph(translate(APPROVAL_SCOPE, language), "small"),
        HRFlowable(width="100%", thickness=1.2, color=ACCENT, spaceAfter=9),
    ])
    note(translate(DISCLAIMER, language))
    for notice in check_partner_provenance(idea, draft):
        note(translate(notice.message, language))
    section(1, "Executive summary")
    story.append(paragraph(draft.project_summary))
    story.append(paragraph(label("The project narrative below is an AI-assisted proposal approved by a person. Approval does not verify facts, partner commitments or funding eligibility. The original user statements are listed separately at the end."), "small"))
    story.append(paragraph(label("Need › objectives › activities › outputs › results › impact"), "small"))

    section(2, "Development need and scope")
    story.append(paragraph(draft.background_need))
    table(["Target groups", "Beneficiaries"], [
        ("\n".join(draft.target_groups), "\n".join(draft.beneficiaries))], [0.5, 0.5])

    section(3, "Objectives and implementation")
    minor("Overall objective")
    story.append(paragraph(draft.general_objective))
    table(["ID", "Specific objective"],
        [(item.id, item.description) for item in draft.objectives], [0.14, 0.86])
    minor("Work packages and activities")
    story.append(paragraph(label("No separate work-package owner fields are stored. Confirm any proposed assignments in the recorded role text; project-level roles alone do not establish confirmed work-package ownership."), "small"))
    for package in draft.work_packages:
        story.append(paragraph(f"{package.id} · {package.description}", "minor"))
        story.append(paragraph(label("Objectives") + ": " + ", ".join(package.objective_ids), "small"))
        story[-1].keepWithNext = True
        activities = [activity for activity in draft.activities if activity.work_package_id == package.id]
        if activities:
            table(["Activity", "Objectives"], [
                (f"{activity.id} · {activity.description}", ", ".join(activity.objective_ids))
                for activity in activities], [0.82, 0.18])
    # Retain every stored activity even when a malformed draft is rendered by a
    # direct caller. The approval-gated export service normally rejects it.
    unassigned = [activity for activity in draft.activities
        if activity.work_package_id not in {item.id for item in draft.work_packages}]
    for activity in unassigned:
        story.append(paragraph(f"{activity.id} · {activity.description} ({activity.work_package_id}; {', '.join(activity.objective_ids)})"))

    section(4, "Outputs, results and indicators")
    minor("Outputs")
    entries(draft.outputs)
    story.append(paragraph(label("Outputs are recorded at project level without structured activity/result links. Confirm any narrative links in the saved text; this export adds no allocations."), "small"))
    for result in draft.expected_results:
        story.append(paragraph(f"{result.id} · {label('Expected result')}", "minor"))
        description = paragraph(result.description)
        description.keepWithNext = True
        story.append(description)
        story.append(paragraph(label("Linked activities") + ": " + ", ".join(result.activity_ids), "small"))
    for indicator in draft.proposed_indicators:
        start = len(story)
        story.append(paragraph(f"{indicator.id} · {label('Indicator')}", "minor"))
        story.append(paragraph(indicator.description))
        story.append(paragraph(label("Linked results") + ": " + ", ".join(indicator.result_ids), "small"))
        minor("Measurement method")
        story.append(paragraph(indicator.measurement_method))
        if sum(item.wrap(document.width, document.height)[1] + item.getSpaceAfter() + item.getSpaceBefore()
               for item in story[start:]) <= 180:
            story[start:] = [KeepTogether(story[start:])]

    table(["Work package", "Recorded implementation period"],
        [(entry.work_package_id, entry.period) for entry in draft.timeline], [0.16, 0.84],
        lead=(table_heading(5, "Schedule and responsibilities"),))
    minor("Project-level roles")
    if draft.partner_roles:
        table(["Organisation", "Recorded status", "Recorded role text"],
            partner_role_rows(draft, language), [0.28, 0.20, 0.52])
    else:
        story.append(paragraph(label("Not recorded; requires confirmation."), "small"))

    table(["Risk", "Mitigation"], [(risk.description, risk.mitigation) for risk in draft.risks], [0.45, 0.55],
        lead=(table_heading(6, "Risks and assumptions"),))
    minor("Assumptions")
    entries(draft.assumptions)

    section(7, "Sustainability and impact")
    minor("Sustainability")
    story.append(paragraph(draft.sustainability))
    minor("Expected long-term impact")
    story.append(paragraph(draft.longer_term_impact))

    section(8, "Open questions for human confirmation")
    entries(draft.open_questions,
        empty="No questions recorded; this does not establish that all information is confirmed.")

    source_note = paragraph(label("These are the exact statements supplied in the original idea, not independently verified facts. A named organisation alone does not establish a confirmed role or commitment."), "small")
    table(["Field", "Recorded user statement"], original_idea_rows(idea, language), [0.24, 0.76],
        lead=(table_heading(9, "User-provided starting information"), source_note))
    document.build(story)
    return output.getvalue()
