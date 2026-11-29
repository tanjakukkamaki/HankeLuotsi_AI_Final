"""Context-limited advisories, separate from persisted approval-gating checks."""

from collections import Counter
from datetime import date
import re
import unicodedata

from hankeluotsi.consistency import FindingSeverity
from hankeluotsi.draft_checks import DraftFinding


VERSION = "planning_advisories_v11"
LABEL = re.compile(r"^(?:partner|kumppani)\s*:\s*", re.IGNORECASE)
ISO_DATE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
YEAR = re.compile(r"(?<!\d)(?:19|20|21)\d{2}(?!\d)")
DATE_RANGE = re.compile(
    r"(?P<start>\d{4}-\d{2}-\d{2})\s*(?:to|until|through|–|—|->|\.\.|-)\s*"
    r"(?P<end>\d{4}-\d{2}-\d{2})", re.IGNORECASE)
GENERIC_WORK_PACKAGE = re.compile(r"(?:work package|wp|työpaketti)\s*\d*", re.IGNORECASE)
GENERIC_WORK_PACKAGE_TEXT = {"activities", "implementation", "toimenpiteet", "toteutus"}
GENERIC_OUTPUT_TEXT = {
    "output", "outputs", "deliverable", "deliverables", "report", "documentation", "improvement",
    "results", "tbd", "tbc", "to be decided", "to be confirmed", "tuotos", "tuotokset", "raportti",
    "selvitys", "tulokset", "tarkennetaan", "vahvistetaan myöhemmin",
}
IMPACT_ABSOLUTE = re.compile(
    r"\b(?:guarantee[ds]?|guaranteed|permanently|will eliminate|all regional businesses|"
    r"entire regional economy|taataan|pysyvästi|koko alueen)\b", re.IGNORECASE)
IMPACT_QUALIFIED = re.compile(
    r"\b(?:may|might|could|potential|possible|hypothesis|uncertain|not|cannot|"
    r"mahdollinen|mahdollista|hypoteesi|epävarma|ei|voi|voivat|voisi|voidaan)\b", re.IGNORECASE)
PLACEHOLDERS = {
    "provided", "proposed", "unknown", "tbd", "tbc", "n/a", "?", "-", "...",
    "to be decided", "to be confirmed", "not specified", "role", "partner",
    "annettu", "ehdotettu", "vahvistamatta", "ei tiedossa", "tarkennetaan", "rooli", "kumppani",
}
GENERIC_RESPONSIBILITIES = {"support", "coordination", "cooperation", "participation", "implementation",
    "tuki", "koordinointi", "yhteistyö", "osallistuminen", "toteutus"}
SHORT_WORKSHOP = re.compile(
    r"\b(?:two[ -]day|2[ -]day|one[ -]day|1[ -]day)\s+workshop\b|"
    r"\b(?:kahden|yhden) päivän (?:työpaja|koulutus)|\b(?:kaksi|yksi)päiväinen työpaja", re.I)
BROAD_SCOPE = re.compile(r"\b(?:regional|region|economy|microeconomy|alue\w*|talou\w*)\b", re.I)
ECONOMIC_CHANGE = re.compile(r"\b(?:competitiveness|productivity|employment|growth|transform\w*|"
    r"kilpailuky\w*|tuottavu\w*|työllisy\w*|kasvu\w*)\b", re.I)
OUTCOME_AS_OUTPUT = re.compile(
    r"\b(?:trained participants with|participants? (?:adopt|implement|improve|gain)|"
    r"adoption of|increased (?:skills|competence)|"
    r"osallistuj\w* (?:otta\w* käyttöön|osaaminen paranee|taidot paranevat)|"
    r"osaamisen paraneminen|käyttöönotto osallistuj)\b", re.I)
PERCENTAGE = re.compile(r"%|\b(?:percentage|proportion|percent|osuus|prosent\w*)\b", re.I)
DENOMINATOR = re.compile(r"\b(?:denominator|divided by|out of|all assessed|all participating|"
    r"nimittäjä|jaetaan|kaikista|kaikkien)\b", re.I)
MEASUREMENT_LABEL = re.compile(r"\b(unit|yksikkö|counting rule|laskentasääntö|denominator|nimittäjä|"
    r"criterion|kriteeri|method|menetelmä|timing|ajankohta)\s*:\s*", re.I)
# A complete target clause names a subset of the same cohort, rather than counting repeat events.
SAME_COHORT_TARGET = re.compile(
    r"(?:^|[.;\n])\s*target\s*:\s*([0-9]{1,9})\s+of\s+(?:these|the)\s+same\s+"
    r"([0-9]{1,9})\s+(?:enrolled\s+)?(?:businesses|companies|participants)\s+"
    r"complete\s+the\s+(?:pilot|training|programme|program|course|workshop)(?=[ \t]*(?:[.;\n]|$))", re.I)
COUNT_ENTITY = {
    "organisations": re.compile(r"\b(?:companies|firms|businesses|manufacturers|enterprises|yrity\w*)\b", re.I),
    "participants": re.compile(r"\b(?:participants?|people|persons?|osallistuj\w*|henkil\w*)\b", re.I),
    "applications": re.compile(r"\b(?:applications?|tools?|solutions?|sovellu\w*|tekoälysovellu\w*)\b", re.I),
    "documents": re.compile(r"\b(?:reports?|documents?|raport\w*|asiakirj\w*)\b", re.I),
}
QUARTERS = re.compile(r"\bQ([1-4])\s*(?:[-–—]\s*Q([1-4]))?\s+((?:19|20|21)\d{2})\b", re.I)
PROJECT_START = re.compile(
    r"\b(?:project(?:'s)?\s+(?:start|launch)|(?:hankkeen|projektin)\s+(?:käynnisty|aloit)\w*)", re.I)
MONTHS_BEFORE_NUMBER = re.compile(
    r"\b(?:months?|kuukaudet|kuukausi(?:na)?)\s+(\d{1,3}(?:(?:\s*[-–—,]\s*|\s+(?:and|ja)\s+)\d{1,3})*)", re.I)
MONTHS_AFTER_NUMBER = re.compile(r"\b(\d{1,3})\s+(?:months?|kuukautta|kuukauden)\b", re.I)
RECURRING_TIMING = re.compile(
    r"\b(?:every|monthly|quarterly|annually|ongoing|puolivuosittain|vuosittain|kuukausittain|joka|jatkuvasti)\b", re.I)
FOLLOW_UP_MONTH = re.compile(
    r"(?:month|kuukausi|kuukautena)\s+(?P<follow_up>\d{1,3})\s*\(\s*(?P<delay>\d{1,3})\s+"
    r"(?:months? after training completion in month|"
    r"kuukautta koulutuksen päättymisen jälkeen, päättyminen kuukaudella)\s+"
    r"(?P<completion>\d{1,3})\s*\)\.?", re.I)
TRAINING_DELIVERY_PHASE = re.compile(
    r"^\s*(?:training delivery phase|koulutuksen toteutusvaihe)(?:\s*[.:]|\s*$)", re.I)
SIMPLE_PROJECT_PHASE = re.compile(
    r"(?:months|kuukaudet|kuukausina)\s+(\d{1,3})\s*[-–—]\s*(\d{1,3})"
    r"(?:\s*\([^0-9()]*\))?\.?", re.I)
FINAL_MEASUREMENT_WITH_UNSTATED_ANCHOR = re.compile(
    r"\b(?:final (?:follow-up )?measurement at month|loppumittaus kuukaudella)\s+(\d{1,3})"
    r"\s*\(\s*(\d{1,3})\s+(?:months? after training completion|kuukautta koulutuksen päättymisen jälkeen)"
    r"(?:,\s*(?:proposed|ehdotettu))?\s*\)", re.I)
DISTINCT_FOLLOW_UP_ANCHOR = re.compile(
    r"\b(?:per (?:participant|business|cohort)|each (?:participant|business|cohort)|"
    r"cohort-specific|participant-specific|staggered|rolling|training ends at different times|"
    r"(?:second|another|additional) (?:cohort|training phase)|additional training|"
    r"training (?:ends|completes|completion) in month \d+|"
    r"(?:cohorts?|ryhm\w*)\b[^.!?;]{0,64}\b(?:different (?:times|months)|"
    r"(?:finish|complete|end)\w* (?:training )?in month \d+|eri (?:aikaan|ajankohtina|kuukausina))|"
    r"osallistujakohtai\w*|yrityskohtai\w*|ryhmäkohtai\w*|jokaisen osallistujan|"
    r"eri aikaan|päättymisajat vaihtelevat|porrastet\w*|lisäkoulutus\w*|"
    r"koulutuksen päättyminen kuukaudella \d+|koulutus päättyy kuukaudella \d+)\b", re.I)
FOLLOW_UP_ANCHOR_UNCLEAR = (
    "Confirm which training completion date the final measurement uses. If the proposed training phase "
    "end is the anchor, the stated interval and final measurement month do not align. Clarify whether "
    "follow-up is project-wide or timed from each participant's completion."
)
FOLLOW_UP_SURVEY = re.compile(r"\b(?:follow-up survey|seurantakysely\w*)\b", re.I)
FOLLOW_UP_POINT = re.compile(r"\b(?:month|kuukausi|kuukautena)\s+(\d{1,3})\b", re.I)
WORKFLOW_USE_EN = r"(?:the (?:tested )?workflow is still in use|still use the (?:tested )?workflow)"
WORKFLOW_USE_FI = r"(?:testatun työnkulun käyttö jatkuu|käyttävät edelleen testattua työnkulkua)"
EXPERIMENT_COHORT_EN = r"(?P<cohort>companies|businesses|firms) that completed (?:the )?experiments"
EXPERIMENT_DENOMINATOR_EN = re.compile(
    rf"(?:the )?{EXPERIMENT_COHORT_EN}(?:\s*\(target (?P<size>\d{{1,9}})\))?", re.I)
EXPERIMENT_DENOMINATOR_FI = re.compile(
    r"kokeilun päättäneet yritykset(?:\s*\(tavoite (?P<size>\d{1,9})\))?", re.I)
EXPERIMENT_PROPORTION_EN = re.compile(
    rf"\b(?:proportion|percentage|share) of (?:the )?(?:(?P<size>\d{{1,9}}) )?"
    rf"{EXPERIMENT_COHORT_EN} and {WORKFLOW_USE_EN}\b", re.I)
EXPERIMENT_PROPORTION_FI = re.compile(
    rf"\bosuus (?:(?P<size>\d{{1,9}}) )?kokeilun päättäne(?:istä|estä) yrityks(?:istä|estä)"
    rf",?\s+jotka {WORKFLOW_USE_FI}\b", re.I)
CONTINUED_WORKFLOW_USE = re.compile(rf"\b(?:{WORKFLOW_USE_EN}|{WORKFLOW_USE_FI})\b", re.I)
SEPARATE_MEASURE = re.compile(r"\b(?:separately|separate|also|both|in addition|supplementary|erikseen|erillinen\w*|lisäksi|molemm\w*)\b", re.I)
REPORTED_UNIT_MISMATCH = (
    "The indicator specifies a count, but the follow-up narrative reports a proportion for the same "
    "workflow measure and eligible group. Confirm which unit to report and align the counting rule."
)
FOLLOW_UP_MISMATCH = (
    "The proposed follow-up month does not match the interval from the explicitly stated training completion month. "
    "Confirm the completion month and follow-up interval."
)


def responsibility_needs_confirmation(value):
    """Recognize literal missing-role labels, not the adequacy of arbitrary prose."""
    return (value.strip().casefold() in PLACEHOLDERS
        or _text_key(value) in PLACEHOLDERS | GENERIC_RESPONSIBILITIES)


def _text_key(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split()).rstrip(".!?;:")


def _measurement_parts(text):
    """Read explicit labels in existing prose, not inferred new schema fields."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("÷", "/").replace("⁄", "/")
    labels = list(MEASUREMENT_LABEL.finditer(text))
    return {label[1]: text[label.end():labels[i + 1].start() if i + 1 < len(labels) else len(text)].strip(" .;")
            for i, label in enumerate(labels)}


def _population_ratio(text):
    """Only a written division of two named groups; a 3/5 pass criterion is not this."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("÷", "/").replace("⁄", "/")
    text = re.sub(r"(?<!\w)\d+\s*/\s*\d+(?!\w)", "numeric threshold", text)
    if text.strip() in PLACEHOLDERS:
        return False
    for clause in re.split(r"[.;\n]", text):
        sides = re.split(r"\s*/\s*|\bdivided by\b|\bjaettuna\b", clause)
        if len(sides) == 2 and all(len(re.findall(r"[^\W\d_]", side, re.U)) >= 3 for side in sides):
            if all(_text_key(side) not in PLACEHOLDERS for side in sides):
                axes = [re.match(r"^\s*(before|after|pre|post|ennen|jälkeen)\b", side) for side in sides]
                directions = {"before": 0, "pre": 0, "ennen": 0, "after": 1, "post": 1, "jälkeen": 1}
                named_population = any(pattern.search(side) for side in sides for pattern in COUNT_ENTITY.values())
                counted = any(re.search(r"\b(?:number|count|total|määrä\w*|lukumäärä\w*|lkm)\b", side) for side in sides)
                if all(axes) and {directions[axis[1]] for axis in axes} == {0, 1} and not (named_population or counted):
                    continue  # an explicit label does not turn before/after axes into populations
                count_cue = r"\b(?:number|count|total|all|määrä\w*|lukumäärä\w*|kaikki\w*|kaikista)\b"
                population_cue = r"\b(?:responses|respondents|vastaa\w*)\b"
                quantified = re.search(count_cue, clause) or re.search(r"\b(?:divided by|jaettuna)\b", clause)
                if quantified and all(re.search(count_cue, side) or re.search(population_cue, side) or any(
                    pattern.search(side) for pattern in COUNT_ENTITY.values()
                ) for side in sides):
                    return True
    return False


def _count_subject(text):
    """Find the explicitly counted subject; stop before population/context clauses."""
    text = _text_key(text)
    english = re.match(r"^(?:number|count) of (.+)", text)
    if english:
        return re.split(r"\b(?:in|among|per|with|where|out of)\b|[,;(]", english[1])[0]
    finnish = re.search(r"\b(?:määrä|lukumäärä)\b", text)
    if finnish:
        return text[:finnish.start()] if finnish.start() else re.split(r"[,;(]", text[finnish.end():])[0]
    return ""


def _counted_entity(text):
    subject = _count_subject(text)
    entities = [entity for entity, pattern in COUNT_ENTITY.items() if pattern.search(subject)]
    return entities[0] if len(entities) == 1 else None  # ambiguous prose needs human assessment


def _is_count_unit(unit):
    declared = _count_subject(unit) or re.fullmatch(r"(?:count|number|lukumäärä|määrä)", unit)
    return bool(declared) and not (PERCENTAGE.search(unit) or re.search(r"\b(?:per|kohden)\b|/", unit))


def _indicator_observations(indicator):
    parts = _measurement_parts(indicator.measurement_method)
    unit = parts.get("unit", parts.get("yksikkö", ""))
    rule = parts.get("counting rule", parts.get("laskentasääntö", ""))
    ratio = _population_ratio(rule or indicator.measurement_method)
    findings = []
    recognised = bool(DENOMINATOR.search(indicator.measurement_method))
    if "denominator" in parts or "nimittäjä" in parts:
        population = _text_key(parts.get("denominator", parts.get("nimittäjä", "")))
        recognised = bool(population) and population not in PLACEHOLDERS | {"not defined", "määrittelemättä", "0", "zero", "nolla"}
    if (PERCENTAGE.search(indicator.description) or PERCENTAGE.search(unit)) and not (recognised or ratio):
        findings.append(DraftFinding("INDICATOR_DENOMINATOR_UNCLEAR", FindingSeverity.WARNING,
            "A proportion indicator has no recognized denominator in its measurement method. Confirm the population, counting rule, assessment criterion and follow-up timing; this wording check may miss equivalent definitions.", indicator.id))
    # Require both an explicit declared count and an explicit population division.
    # A denominator label on a count alone is not a numerical inconsistency.
    if _is_count_unit(unit) and rule and _population_ratio(rule):
        findings.append(DraftFinding("INDICATOR_UNIT_FORMULA_MISMATCH", FindingSeverity.WARNING,
            "The declared unit is a count, but the counting rule divides one population by another. Choose a count or a proportion and align the unit, population and rule; this observation does not calculate or correct a value.", indicator.id))
    description_entity, unit_entity = _counted_entity(indicator.description), _counted_entity(unit)
    if description_entity and unit_entity and description_entity != unit_entity:
        findings.append(DraftFinding("INDICATOR_COUNTED_ENTITY_DIFFERS", FindingSeverity.WARNING,
            "The indicator description and its explicitly labelled unit name different counted entities. Confirm what is counted and align the wording; this is a clarification warning, not proof of a false result.", indicator.id))
    # "Target" is not part of the general label parser and may follow the unit in its value.
    declared_unit = re.split(r"[.;\n]", unit, maxsplit=1)[0].strip()
    if declared_unit in {"count", "number"} and any(
        int(target) > int(population)
        for target, population in SAME_COHORT_TARGET.findall(indicator.measurement_method)
    ):
        findings.append(DraftFinding("INDICATOR_TARGET_EXCEEDS_ELIGIBLE_POPULATION", FindingSeverity.WARNING,
            "The stated completion target exceeds the size of the same eligible group named in the target. Check the target and the group size.",
            indicator.id))
    return findings


def _single_follow_up_month(text):
    months = {int(month) for month in FOLLOW_UP_POINT.findall(text)}
    return next(iter(months)) if len(months) == 1 else None


def _experiment_follow_up_unit_observations(draft):
    """Align an explicitly shared post-experiment measure, population and follow-up month."""
    indicators = {}
    for indicator in draft.proposed_indicators:
        parts = _measurement_parts(indicator.measurement_method)
        method = parts.get("method", parts.get("menetelmä", ""))
        month = _single_follow_up_month(parts.get("timing", parts.get("ajankohta", "")))
        if month is None or not FOLLOW_UP_SURVEY.search(method) or not CONTINUED_WORKFLOW_USE.search(method):
            continue
        population = parts.get("denominator", parts.get("nimittäjä", ""))
        en = EXPERIMENT_DENOMINATOR_EN.fullmatch(population)
        fi = EXPERIMENT_DENOMINATOR_FI.fullmatch(population)
        if en or fi:
            cohort = en["cohort"] if en else "fi-experiment-completers"
            unit = parts.get("unit", parts.get("yksikkö", ""))
            rule = parts.get("counting rule", parts.get("laskentasääntö", ""))
            # Multiple matching indicators may deliberately report both units.
            indicators.setdefault((cohort, month), []).append((indicator.id, (en or fi)["size"],
                _is_count_unit(unit) and not _population_ratio(rule)))
    observed = set()
    for narrative in (draft.longer_term_impact, draft.sustainability):
        for sentence in re.split(r"(?<=[.!?])\s+|\n", narrative):
            month = _single_follow_up_month(sentence)
            if month is None or not FOLLOW_UP_SURVEY.search(sentence) or SEPARATE_MEASURE.search(sentence):
                continue
            en = EXPERIMENT_PROPORTION_EN.search(sentence)
            fi = EXPERIMENT_PROPORTION_FI.search(sentence)
            if not (en or fi):
                continue
            cohort = en["cohort"].casefold() if en else "fi-experiment-completers"
            candidates = indicators.get((cohort, month), [])
            if len(candidates) == 1:
                indicator_id, defined_size, is_count = candidates[0]
                reported_size = (en or fi)["size"]
                if is_count and (not defined_size or not reported_size or int(defined_size) == int(reported_size)):
                    observed.add(indicator_id)
    return [DraftFinding("INDICATOR_REPORTED_UNIT_MISMATCH", FindingSeverity.WARNING,
                         REPORTED_UNIT_MISMATCH, indicator_id) for indicator_id in sorted(observed)]


def _relative_month_end(text):
    """Only explicit project-start month dates, never arbitrary duration inference."""
    if not PROJECT_START.search(text) or YEAR.search(text) or RECURRING_TIMING.search(text):
        return None
    if any(int(value) > 120 for value in re.findall(r"(?<!\w)\d+(?!\w)", text)) or re.search(r"\d[.,]\d", text):
        return None  # mixed numeric context or a fractional/ambiguous month needs human reading
    groups = MONTHS_BEFORE_NUMBER.findall(text)
    months = [int(number) for group in groups for number in re.findall(r"\d+", group)]
    months.extend(int(number) for number in MONTHS_AFTER_NUMBER.findall(text))
    return max(months) if months and all(1 <= month <= 120 for month in months) else None


def _follow_up_month_conflicts(text):
    match = FOLLOW_UP_MONTH.fullmatch(text.strip())
    if match is None:
        return False
    follow_up, delay, completion = map(int, match.groups())
    return (all(1 <= month <= 120 for month in (follow_up, delay, completion))
            and completion + delay != follow_up)


def _training_follow_up_anchor_observations(draft):
    """Ask about a possible link between a single training phase and a project-level measurement."""
    training = [package.id for package in draft.work_packages if TRAINING_DELIVERY_PHASE.match(package.description)]
    if len(training) != 1:
        return []
    phases = [entry.period.strip() for entry in draft.timeline if entry.work_package_id == training[0]]
    if len(phases) != 1 or not (phase := SIMPLE_PROJECT_PHASE.fullmatch(phases[0])):
        return []
    start, phase_end = map(int, phase.groups())
    if not 1 <= start <= phase_end <= 120:
        return []
    # A separately stated completion date or different cohort schedule supplies a
    # different anchor. Never use a phase boundary as a participant's finish date.
    descriptions = [*(entry.period for entry in draft.timeline),
        *(package.description for package in draft.work_packages),
        *(activity.description for activity in draft.activities if activity.work_package_id == training[0])]
    for indicator in draft.proposed_indicators:
        parts = _measurement_parts(indicator.measurement_method)
        descriptions.append(parts.get("timing", parts.get("ajankohta", "")))
    if any(DISTINCT_FOLLOW_UP_ANCHOR.search(text) for text in descriptions):
        return []
    checkpoints = [(entry.work_package_id, match) for entry in draft.timeline
                   for match in FINAL_MEASUREMENT_WITH_UNSTATED_ANCHOR.finditer(entry.period)]
    if len(checkpoints) != 1:
        return []
    measurement_package, match = checkpoints[0]
    final_month, lag = map(int, match.groups())
    if (measurement_package == training[0] or not (1 <= final_month <= 120 and 1 <= lag <= 120)
            or final_month == phase_end + lag):
        return []
    return [DraftFinding("TRAINING_FOLLOW_UP_ANCHOR_UNCLEAR", FindingSeverity.WARNING,
        FOLLOW_UP_ANCHOR_UNCLEAR, "timeline", (training[0], measurement_package))]


def _measurement_timing_observations(draft):
    """Trace written measurement dates through existing I -> R -> A -> WP links."""
    periods = {}
    findings = []
    for entry in draft.timeline:
        if _follow_up_month_conflicts(entry.period):
            findings.append(DraftFinding("INDICATOR_FOLLOW_UP_MONTH_MISMATCH", FindingSeverity.WARNING,
                FOLLOW_UP_MISMATCH, "timeline", (entry.work_package_id,)))
        end = _relative_month_end(entry.period)
        if end is not None:
            periods[entry.work_package_id] = max(periods.get(entry.work_package_id, 0), end)
    results = {item.id: item for item in draft.expected_results}
    activities = {item.id: item for item in draft.activities}
    for indicator in draft.proposed_indicators:
        parts = _measurement_parts(indicator.measurement_method)
        timing = parts.get("timing", parts.get("ajankohta", ""))
        linked = {activities[activity].work_package_id for result in indicator.result_ids if result in results
            for activity in results[result].activity_ids if activity in activities}
        if _follow_up_month_conflicts(timing):
            findings.append(DraftFinding("INDICATOR_FOLLOW_UP_MONTH_MISMATCH", FindingSeverity.WARNING,
                FOLLOW_UP_MISMATCH, indicator.id))
        end = _relative_month_end(timing)
        if end is None:
            continue
        later = tuple(sorted(package for package in linked if periods.get(package, 0) > end))
        if later:
            findings.append(DraftFinding("INDICATOR_MEASUREMENT_BEFORE_DELIVERY_END", FindingSeverity.WARNING,
                "Explicit project-relative measurement dates end before the linked work-package delivery period ends. Confirm whether an endline or later assessment is needed; earlier measurements may be intentional baseline or interim checks.",
                indicator.id, later))
    return findings


def _content_observations(draft):
    """Exact repeats are observable; generic/impact wording rules are only heuristics."""
    findings = []
    for section in ("objectives", "work_packages", "activities", "expected_results", "proposed_indicators",
                    "outputs", "assumptions", "open_questions", "risks"):
        grouped = {}
        for item in getattr(draft, section):
            key = _text_key(item if isinstance(item, str) else item.description)
            grouped.setdefault(key, []).append(item)
        for key, items in grouped.items():
            if key and len(items) > 1:
                findings.append(DraftFinding("DUPLICATE_PLANNING_TEXT", FindingSeverity.WARNING,
                    "Descriptions repeat within this section after normalizing spacing, case and final punctuation. Verify whether distinct content is needed.",
                    section, tuple(item.id for item in items if hasattr(item, "id"))))
    for package in draft.work_packages:
        key = _text_key(package.description)
        if key in GENERIC_WORK_PACKAGE_TEXT or GENERIC_WORK_PACKAGE.fullmatch(key):
            findings.append(DraftFinding("WORK_PACKAGE_DESCRIPTION_GENERIC", FindingSeverity.WARNING,
                "A work-package description uses generic wording. This wording heuristic cannot assess feasibility; clarify its purpose and delivery in context.",
                package.id))
    if any(_text_key(output) in GENERIC_OUTPUT_TEXT for output in draft.outputs):
        findings.append(DraftFinding("OUTPUT_DESCRIPTION_GENERIC", FindingSeverity.WARNING,
            "An output uses generic or undecided wording. This wording heuristic cannot assess quality; clarify the tangible deliverable and how it will be checked.",
            "outputs"))
    output_keys = {_text_key(output) for output in draft.outputs}
    overlap = tuple(result.id for result in draft.expected_results if _text_key(result.description) in output_keys)
    if overlap:
        findings.append(DraftFinding("OUTPUT_RESULT_TEXT_OVERLAP", FindingSeverity.WARNING,
            "An output repeats a result description. Verify whether the tangible deliverable and the change it supports have been distinguished.",
            "outputs", overlap))
    # A repeated opening is observable, while the output/outcome interpretation
    # stays advisory. Do not pretend this recognises every semantic confusion.
    for result in draft.expected_results:
        words = re.findall(r"\w+", _text_key(result.description))
        if result.id not in overlap and len(words) >= 4 and any(
                words[:4] == re.findall(r"\w+", _text_key(output))[:4] for output in draft.outputs):
            findings.append(DraftFinding("RESULT_MAY_REPEAT_OUTPUT", FindingSeverity.WARNING,
                "A result repeats the opening wording of a recorded output. Check whether it describes an observable change in skills or practice rather than only a deliverable; similar wording alone does not prove a planning error.", result.id))
    for field in ("general_objective", "longer_term_impact"):
        text = getattr(draft, field)
        if IMPACT_ABSOLUTE.search(text) and not IMPACT_QUALIFIED.search(text):
            findings.append(DraftFinding("IMPACT_CLAIM_NEEDS_EVIDENCE", FindingSeverity.WARNING,
                "This text contains unqualified absolute or broad impact wording. This heuristic does not prove the claim false; check its evidence, scale and causal link to the activities.",
                field))
    return findings


def _professional_observations(draft):
    observations = []
    if not draft.partner_roles:
        observations.append(DraftFinding("PARTNER_RESPONSIBILITY_MISSING", FindingSeverity.WARNING,
            "No partner responsibilities are recorded. Confirm who owns delivery, assessment and follow-up where relevant; this does not establish a funding requirement.", "partner_roles"))
    for role in draft.partner_roles:
        if responsibility_needs_confirmation(role.role) or _text_key(role.role) == _text_key(role.partner):
            observations.append(DraftFinding("PARTNER_RESPONSIBILITY_UNCLEAR", FindingSeverity.WARNING,
                "A partner responsibility is only a status, name or generic label. Confirm who performs which task and delivers which output; the recorded status is not a responsibility.",
                "partner_roles", (role.partner,)))
    # These are wording/traceability observations, not semantic validation errors.
    for index, output in enumerate(draft.outputs):
        if OUTCOME_AS_OUTPUT.search(output):
            observations.append(DraftFinding("OUTPUT_MAY_DESCRIBE_OUTCOME", FindingSeverity.WARNING,
                "An output describes participant skills or adoption. Check whether it is an outcome; identify the tangible deliverable separately and trace it to an activity and result without inventing links.",
                "outputs", (str(index + 1),)))
    for indicator in draft.proposed_indicators:
        observations.extend(_indicator_observations(indicator))
    small_delivery = len(draft.activities) == 1 and SHORT_WORKSHOP.search(draft.activities[0].description)
    for field in ("general_objective", "longer_term_impact"):
        claim = getattr(draft, field)
        if small_delivery and BROAD_SCOPE.search(claim) and ECONOMIC_CHANGE.search(claim) and not IMPACT_QUALIFIED.search(claim):
            observations.append(DraftFinding("SCOPE_DELIVERY_NEEDS_JUSTIFICATION", FindingSeverity.WARNING,
                "Regional or economic change is paired with a single short workshop and no other recorded activities. Verify the causal pathway, reach, resources and follow-up; narrow the promise or confirm an evidenced delivery plan. This is not a minimum work-package rule.",
                field, (draft.activities[0].id,)))
    # Only exact placeholder values are flagged; legitimate prose containing
    # 'proposed' or 'unknown' is not rejected, and status metadata is excluded.
    texts = [(field, getattr(draft, field)) for field in (
        "project_summary", "background_need", "general_objective", "longer_term_impact", "sustainability")]
    for field in ("outputs", "assumptions", "open_questions", "target_groups", "beneficiaries"):
        texts.extend((field, value) for value in getattr(draft, field))
    for field in ("objectives", "work_packages", "activities", "expected_results", "proposed_indicators"):
        texts.extend((item.id, item.description) for item in getattr(draft, field))
    texts.extend((item.id, item.measurement_method) for item in draft.proposed_indicators)
    texts.extend(("timeline", item.period) for item in draft.timeline)
    texts.extend(("risks", text) for item in draft.risks for text in (item.description, item.mitigation))
    for reference, text in texts:
        if text.strip().casefold() in PLACEHOLDERS or _text_key(text) in PLACEHOLDERS:
            observations.append(DraftFinding("PLACEHOLDER_PLANNING_TEXT", FindingSeverity.WARNING,
                "A planning field contains only a placeholder. Record the actual decision or an explicit question for human confirmation; do not invent missing information.", reference))
    return observations


def check_planning_advisories(draft, *, reference_date):
    if type(reference_date) is not date:
        raise ValueError("An explicit planning reference date is required")
    observations, names = [], []
    for partner in draft.partner_roles:
        name = unicodedata.normalize("NFKC", partner.partner).strip()
        if LABEL.match(name):
            observations.append(DraftFinding("PARTNER_NAME_HAS_LABEL", FindingSeverity.WARNING,
                "A partner name includes a field label. Verify it and use only the organisation name.", "partner_roles"))
        while LABEL.match(name):
            name = LABEL.sub("", name, count=1).strip()
        # Repeated missing-identity labels do not identify a repeated organisation.
        # Their roles still need confirmation through the separate provenance check.
        identity = _text_key(name)
        if identity and identity not in PLACEHOLDERS | {"tuntematon"}:
            names.append(" ".join(name.casefold().split()))
    if any(count > 1 for name, count in Counter(names).items() if name):
        observations.append(DraftFinding("DUPLICATE_PARTNER_NAME", FindingSeverity.WARNING,
            "Partner names repeat after normalizing labels, spacing and case. Verify identity and whether separate roles are intentional.",
            "partner_roles"))
    absolute_periods = {}
    for entry in draft.timeline:
        matches = ISO_DATE.findall(entry.period)
        dates = []
        try:
            dates = [date.fromisoformat(value) for value in matches]
        except ValueError:
            observations.append(DraftFinding("TIMELINE_INVALID_DATE", FindingSeverity.WARNING,
                "An absolute timeline date could not be parsed. Verify its format and intended date.",
                "timeline", (entry.work_package_id,)))
            continue
        if dates:
            for match in DATE_RANGE.finditer(entry.period):
                start, end = date.fromisoformat(match["start"]), date.fromisoformat(match["end"])
                if end < start:
                    observations.append(DraftFinding("TIMELINE_RANGE_REVERSED", FindingSeverity.WARNING,
                        "An explicit date range ends before it starts. Verify the intended dates; no corrected schedule has been inferred.",
                        "timeline", (entry.work_package_id,)))
                elif DATE_RANGE.fullmatch(entry.period.strip()):
                    absolute_periods.setdefault(entry.work_package_id, set()).add((start, end))
            other_years = [int(value) for value in YEAR.findall(ISO_DATE.sub("", entry.period))]
            if max(dates) < reference_date and not any(year >= reference_date.year for year in other_years):
                observations.append(DraftFinding("TIMELINE_DATES_IN_PAST", FindingSeverity.WARNING,
                    "All explicit dates in this timeline entry precede the reference date. Verify whether it is outdated or intentionally historical.",
                    "timeline", (entry.work_package_id,)))
        else:
            years = [int(value) for value in YEAR.findall(entry.period)]
            if years and max(years) < reference_date.year:
                observations.append(DraftFinding("TIMELINE_YEARS_IN_PAST", FindingSeverity.WARNING,
                    "All explicit years in this timeline entry precede the reference year. Verify whether it is outdated or intentionally historical.",
                    "timeline", (entry.work_package_id,)))
            elif (quarter := QUARTERS.fullmatch(entry.period.strip())):
                # Quarter end is unambiguous; mixed/relative prose is left for review.
                last_quarter = int(quarter[2] or quarter[1])
                end_month = last_quarter * 3
                end_day = 31 if end_month in (3, 12) else 30
                if int(quarter[1]) <= last_quarter and date(int(quarter[3]), end_month, end_day) < reference_date:
                    observations.append(DraftFinding("TIMELINE_QUARTERS_IN_PAST", FindingSeverity.WARNING,
                        "The explicit implementation quarter ends before the reference date. Confirm whether the proposal is for future execution or intentionally describes historical work.",
                        "timeline", (entry.work_package_id,)))
    for identifier, periods in absolute_periods.items():
        if len(periods) > 1:
            observations.append(DraftFinding("TIMELINE_MULTIPLE_PERIODS", FindingSeverity.WARNING,
                "A work package has distinct explicit date ranges. Verify whether these are intentional phases or conflicting schedule versions; overlap alone is not an error.",
                "timeline", (identifier,)))
    observations.extend(_content_observations(draft))
    observations.extend(_professional_observations(draft))
    observations.extend(_measurement_timing_observations(draft))
    observations.extend(_training_follow_up_anchor_observations(draft))
    observations.extend(_experiment_follow_up_unit_observations(draft))
    return observations
