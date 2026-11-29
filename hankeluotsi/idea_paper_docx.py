"""Native, editable OOXML for an already approved idea-paper snapshot.

The export service owns approval checks. This renderer never calls a model,
opens a database, changes a source model or writes a file.
"""

from datetime import datetime, timezone
from io import BytesIO
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

from hankeluotsi.draft_schemas import ApplicationDraft
from hankeluotsi.i18n import APPROVAL_EXPORT_LABEL, APPROVAL_SCOPE, language_code, translate
from hankeluotsi.idea_paper_text import label, approval_label, original_idea_rows, partner_role_rows
from hankeluotsi.pdf_exporter import DISCLAIMER
from hankeluotsi.schemas import ProjectIdea
from hankeluotsi.partner_provenance import check_partner_provenance


EDITABLE_COPY = ("This is an editable copy of the approved snapshot. Later edits in Word are outside "
    "HankeLuotsi's approval and checks; they do not update the saved project.")
PRIMARY = "173D63"
MUTED = "566D87"
_XML_INCOMPATIBLE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def _word_text(value):
    """Keep text intact apart from characters XML 1.0 cannot represent."""
    return _XML_INCOMPATIBLE.sub(
        lambda match: "\n" if match.group() in ("\v", "\f") else "\ufffd", str(value))


def _property(parent, name, **attributes):
    element = OxmlElement("w:" + name)
    for key, value in attributes.items():
        element.set(qn("w:" + key), str(value))
    parent.append(element)
    return element


def _configure(document, title, language):
    section = document.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.left_margin = section.right_margin = Mm(18)
    section.top_margin, section.bottom_margin = Mm(22), Mm(20)
    section.header_distance = section.footer_distance = Mm(10)
    styles = document.styles
    for name, size, color in (("Normal", 10.5, "203044"), ("Title", 22, PRIMARY),
            ("Subtitle", 11, MUTED), ("Heading 1", 13, PRIMARY),
            ("Heading 2", 11, PRIMARY), ("Heading 3", 10.5, PRIMARY),
            ("Caption", 9, MUTED), ("Header", 8.5, MUTED), ("Footer", 8.5, MUTED)):
        style = styles[name]
        style.font.name, style.font.size = "Calibri", Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_after = Pt(5)
        style.paragraph_format.widow_control = True
        style.paragraph_format.line_spacing = 1.08
        if name.startswith("Heading"):
            style.paragraph_format.space_before = Pt(9)
            style.paragraph_format.keep_with_next = True
            style.paragraph_format.keep_together = True
    _property(styles["Normal"].element.get_or_add_rPr(), "lang", val="fi-FI" if language == "fi" else "en-GB")
    header = section.header.paragraphs[0]
    header.text = "HANKELUOTSI AI · " + label("Project idea paper", language)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run(translate(APPROVAL_EXPORT_LABEL, language) + " · " + translate("Page {number}", language, number=""))
    _property(footer._p, "fldSimple", instr="PAGE")
    _property(document.settings.element, "updateFields", val="true")
    properties = document.core_properties
    # python-docx limits core metadata strings to 255 characters.
    properties.title, properties.subject = title[:255], label("Project idea paper", language)
    properties.author = properties.last_modified_by = "HankeLuotsi AI"
    properties.created = properties.modified = datetime.now(timezone.utc)


def render_idea_paper_docx(project_title: str, idea: ProjectIdea, draft: ApplicationDraft,
                           *, approved_at: str, language: str = "en") -> bytes:
    """Create editable paragraphs/tables while preserving every approved planning field."""
    if not isinstance(project_title, str) or not project_title.strip():
        raise ValueError("A nonempty project title is required")
    if not isinstance(approved_at, str) or not approved_at.strip():
        raise ValueError("The recorded human approval timestamp is required")
    language = language_code(language)
    idea, draft = ProjectIdea.model_validate(idea), ApplicationDraft.model_validate(draft)
    document = Document()
    project_title = _word_text(project_title)
    _configure(document, project_title, language)
    tr = lambda text: label(text, language)

    def paragraph(text, style=None):
        return document.add_paragraph(_word_text(text), style)

    def section(number, title):
        document.add_heading(f"{number:02d}  {tr(title)}", level=1)

    def minor(title):
        document.add_heading(tr(title), level=2)

    def entries(values, empty="Not recorded; requires confirmation."):
        if not values:
            paragraph(tr(empty), "Caption")
        for index, value in enumerate(values, 1):
            item = paragraph(f"{index}. {value}")
            # A long list/paragraph must remain free to span pages.
            item.paragraph_format.keep_with_next = index < len(values) and sum(len(v) for v in values) < 450

    def table(headers, rows, proportions, *, keep_rows_together=False, keep_block=False):
        block = document.add_table(rows=1, cols=len(headers))
        block.alignment, block.autofit = WD_TABLE_ALIGNMENT.CENTER, False
        block.style = "Table Grid"
        widths = [Mm(174 * value) for value in proportions]
        for column, width in zip(block.columns, widths):
            column.width = width
        for index, cell in enumerate(block.rows[0].cells):
            cell.text = tr(headers[index])
            _property(cell._tc.get_or_add_tcPr(), "shd", fill=PRIMARY)
        _property(block.rows[0]._tr.get_or_add_trPr(), "tblHeader")
        for row in rows:
            for cell, value in zip(block.add_row().cells, row):
                cell.text = _word_text(value)
        for row_index, row in enumerate(block.rows):
            if keep_rows_together or all(len(cell.text) < 600 and cell.text.count("\n") < 12 for cell in row.cells):
                _property(row._tr.get_or_add_trPr(), "cantSplit")
            for cell, width in zip(row.cells, widths):
                cell.width, cell.vertical_alignment = width, WD_CELL_VERTICAL_ALIGNMENT.TOP
                for item in cell.paragraphs:
                    item.paragraph_format.space_after = Pt(0 if keep_block else 3)
                    item.paragraph_format.keep_with_next = row_index == 0 or (
                        keep_block and row_index < len(block.rows) - 1)
                    for run in item.runs:
                        run.font.size = Pt(9.5)
                        if row_index == 0:
                            run.bold, run.font.color.rgb = True, RGBColor(255, 255, 255)

    document.add_heading(project_title, level=0)
    paragraph(tr("Project idea paper"), "Subtitle")
    paragraph(translate(APPROVAL_EXPORT_LABEL, language) + ": " + approval_label(approved_at, language), "Caption")
    paragraph(translate(APPROVAL_SCOPE, language), "Caption")
    paragraph(translate(DISCLAIMER, language))
    paragraph(translate(EDITABLE_COPY, language), "Caption")
    for notice in check_partner_provenance(idea, draft):
        paragraph(translate(notice.message, language), "Caption")

    section(1, "Executive summary")
    paragraph(draft.project_summary)
    paragraph(tr("The project narrative below is an AI-assisted proposal approved by a person. Approval does not verify facts, partner commitments or funding eligibility. The original user statements are listed separately at the end."), "Caption")
    section(2, "Development need and scope")
    paragraph(draft.background_need)
    table(["Target groups", "Beneficiaries"], [("\n".join(draft.target_groups), "\n".join(draft.beneficiaries))], [.5, .5])
    section(3, "Objectives and implementation")
    minor("Overall objective")
    paragraph(draft.general_objective)
    table(["ID", "Specific objective"], [(o.id, o.description) for o in draft.objectives], [.14, .86])
    minor("Work packages and activities")
    paragraph(tr("No separate work-package owner fields are stored. Confirm any proposed assignments in the recorded role text; project-level roles alone do not establish confirmed work-package ownership."), "Caption")
    for package in draft.work_packages:
        document.add_heading(_word_text(package.id + " · " + package.description), level=3)
        links = paragraph(tr("Objectives") + ": " + ", ".join(package.objective_ids), "Caption")
        links.paragraph_format.keep_with_next = True
        activities = [a for a in draft.activities if a.work_package_id == package.id]
        if activities:
            table(["Activity", "Objectives"], [(a.id + " · " + a.description, ", ".join(a.objective_ids)) for a in activities], [.82, .18])
    for activity in draft.activities:
        if activity.work_package_id not in {p.id for p in draft.work_packages}:
            paragraph(f"{activity.id} · {activity.description} ({activity.work_package_id}; {', '.join(activity.objective_ids)})")
    section(4, "Outputs, results and indicators")
    minor("Outputs")
    entries(draft.outputs)
    paragraph(tr("Outputs are recorded at project level without structured activity/result links. Confirm any narrative links in the saved text; this export adds no allocations."), "Caption")
    for result in draft.expected_results:
        document.add_heading(result.id + " · " + tr("Expected result"), level=2)
        paragraph(result.description)
        paragraph(tr("Linked activities") + ": " + ", ".join(result.activity_ids), "Caption")
    for indicator in draft.proposed_indicators:
        document.add_heading(indicator.id + " · " + tr("Indicator"), level=2)
        # Word moves the row intact if it fits on a page and can split an oversized row.
        table(["Indicator", "Linked results", "Measurement method"],
            [(indicator.description, ", ".join(indicator.result_ids), indicator.measurement_method)],
            [.38, .16, .46], keep_rows_together=True)
    section(5, "Schedule and responsibilities")
    table(["Work package", "Recorded implementation period"], [(e.work_package_id, e.period) for e in draft.timeline], [.16, .84])
    minor("Project-level roles")
    if draft.partner_roles:
        table(["Organisation", "Recorded status", "Recorded role text"], partner_role_rows(draft, language), [.28, .2, .52])
    else:
        paragraph(tr("Not recorded; requires confirmation."), "Caption")
    section(6, "Risks and assumptions")
    table(["Risk", "Mitigation"], [(r.description, r.mitigation) for r in draft.risks], [.45, .55])
    minor("Assumptions")
    entries(draft.assumptions)
    section(7, "Sustainability and impact")
    minor("Sustainability")
    paragraph(draft.sustainability)
    minor("Expected long-term impact")
    paragraph(draft.longer_term_impact)
    section(8, "Open questions for human confirmation")
    entries(draft.open_questions, "No questions recorded; this does not establish that all information is confirmed.")
    section(9, "User-provided starting information")
    source_note = paragraph(tr("These are the exact statements supplied in the original idea, not independently verified facts. A named organisation alone does not establish a confirmed role or commitment."), "Caption")
    source_note.paragraph_format.keep_with_next = True
    source_rows = original_idea_rows(idea, language)
    # Keep a compact appendix intact. Let large user text wrap and paginate normally.
    keep_source_block = (sum(len(value) for _, value in source_rows) <= 1350
        and sum(value.count("\n") for _, value in source_rows) <= 8)
    table(["Field", "Recorded user statement"], source_rows, [.24, .76], keep_block=keep_source_block)
    output = BytesIO()
    document.save(output)
    return output.getvalue()
