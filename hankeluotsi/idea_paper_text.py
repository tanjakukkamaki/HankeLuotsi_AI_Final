"""Shared labels and faithful data rows for approved PDF/Word idea papers.

No layout, generation, database access or inferred project facts.
"""

from datetime import datetime, timedelta

from hankeluotsi.planning_quality import responsibility_needs_confirmation
from hankeluotsi.partner_provenance import partner_status_label


LABELS = {
    "Project idea paper": "Hankeideapaperi",
    "Human-approved snapshot": "Ihmisen hyväksymä tilannekuva",
    "Approved": "Hyväksytty",
    "Executive summary": "Tiivistelmä",
    "Development need and scope": "Kehittämistarve ja kohdentaminen",
    "Target groups": "Kohderyhmät",
    "Beneficiaries": "Hyödynsaajat",
    "Objectives and implementation": "Tavoitteet ja toteutus",
    "Overall objective": "Yleistavoite",
    "Specific objective": "Erityistavoite",
    "ID": "Tunnus",
    "Work packages and activities": "Työpaketit ja toimenpiteet",
    "Objectives": "Tavoitteet",
    "Activity": "Toimenpide",
    "Outputs, results and indicators": "Tuotokset, tulokset ja mittarit",
    "Outputs": "Tuotokset",
    "Expected result": "Odotettu tulos",
    "Linked activities": "Liittyvät toimenpiteet",
    "Indicator": "Mittari",
    "Linked results": "Liittyvät tulokset",
    "Measurement method": "Mittaustapa",
    "Schedule and responsibilities": "Aikataulu ja vastuut",
    "Work package": "Työpaketti",
    "Recorded implementation period": "Kirjattu toteutusjakso",
    "Project-level roles": "Hanketason tehtävät",
    "Organisation": "Organisaatio",
    "Recorded status": "Kirjattu tila",
    "Role": "Tehtävä",
    "Recorded role text": "Kirjattu tehtäväteksti",
    "Responsibility requires confirmation; the recorded text does not specify a concrete task.":
        "Vastuu on vahvistettava; kirjattu teksti ei määrittele konkreettista tehtävää.",
    "Provided, unverified": "Annettu, ei varmennettu",
    "Proposed": "Ehdotettu",
    "Unknown": "Vahvistamatta",
    "Risks and assumptions": "Riskit ja oletukset",
    "Risk": "Riski",
    "Mitigation": "Hallintakeino",
    "Assumptions": "Suunnittelun oletukset",
    "Sustainability and impact": "Jatkuvuus ja vaikuttavuus",
    "Sustainability": "Jatkuvuus",
    "Expected long-term impact": "Odotettu pitkän aikavälin vaikuttavuus",
    "Open questions for human confirmation": "Ihmisen vahvistusta edellyttävät kysymykset",
    "User-provided starting information": "Käyttäjän antamat lähtötiedot",
    "Field": "Tieto",
    "Recorded user statement": "Käyttäjän kirjaama tieto",
    "Project title": "Hankkeen nimi",
    "Development need": "Kehittämistarve",
    "Expected change": "Odotettu muutos",
    "Geography": "Toteutusalue",
    "Named partners": "Nimetyt kumppanit",
    "Funding context": "Rahoitustausta",
    "Not recorded; requires confirmation.": "Ei kirjattu; vahvistettava.",
    "No questions recorded; this does not establish that all information is confirmed.":
        "Kysymyksiä ei ole kirjattu; tämä ei osoita, että kaikki tiedot olisi vahvistettu.",
    "The project narrative below is an AI-assisted proposal approved by a person. Approval does not verify facts, partner commitments or funding eligibility. The original user statements are listed separately at the end.":
        "Seuraava hankekuvaus on ihmisen hyväksymä, tekoälyavusteinen ehdotus. Hyväksyntä ei varmenna tietoja, kumppanisitoumuksia tai rahoituskelpoisuutta. Alkuperäiset käyttäjän tiedot on erotettu loppuosaan.",
    "No separate work-package owner fields are stored. Confirm any proposed assignments in the recorded role text; project-level roles alone do not establish confirmed work-package ownership.":
        "Erillisiä työpakettikohtaisia vastuukenttiä ei ole tallennettu. Vahvista tehtävätekstissä mahdollisesti ehdotettu työnjako; hanketason roolit eivät yksin vahvista työpaketin vastuuta.",
    "Outputs are recorded at project level without structured activity/result links. Confirm any narrative links in the saved text; this export adds no allocations.":
        "Tuotokset on kirjattu hanketasolle ilman rakenteisia toimenpide- ja tulosviittauksia. Vahvista tallennetun tekstin mahdolliset yhteydet; vienti ei lisää kohdennuksia.",
    "These are the exact statements supplied in the original idea, not independently verified facts. A named organisation alone does not establish a confirmed role or commitment.":
        "Nämä ovat alkuperäiseen ideaan annetut tiedot, eivät riippumattomasti varmennettuja tosiasioita. Organisaation nimi ei yksin vahvista sen tehtävää tai sitoutumista.",
    "Need › objectives › activities › outputs › results › impact":
        "Tarve › tavoitteet › toimenpiteet › tuotokset › tulokset › vaikutukset",
}


def label(value, language):
    return LABELS.get(value, value) if language == "fi" else value


def approval_label(value, language):
    try:
        approved = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    date_format = "%d.%m.%Y %H:%M" if language == "fi" else "%Y-%m-%d %H:%M"
    label = approved.strftime(date_format)
    if approved.utcoffset() == timedelta(0):
        return label + " UTC"
    return label + (" " + approved.strftime("%z") if approved.tzinfo else "")


def partner_role_rows(draft, language):
    rows = []
    for role in draft.partner_roles:
        text = role.role
        if responsibility_needs_confirmation(text) or text.strip().casefold() == role.partner.strip().casefold():
            text += "\n" + label("Responsibility requires confirmation; the recorded text does not specify a concrete task.", language)
        rows.append((role.partner, partner_status_label(role.status, language), text))
    return rows


def original_idea_rows(idea, language):
    missing = label("Not recorded; requires confirmation.", language)
    return [
        (label("Project title", language), idea.title),
        (label("Development need", language), idea.development_need),
        (label("Target groups", language), "\n".join(idea.target_groups)),
        (label("Expected change", language), idea.expected_change),
        (label("Geography", language), idea.geography),
        (label("Named partners", language), "\n".join(idea.partners or []) or missing),
        (label("Funding context", language), idea.funding_context or missing),
    ]
