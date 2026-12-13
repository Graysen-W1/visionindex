# Copyright 2026 Graysen Wargo
# Licensed under the Apache License, Version 2.0

"""
VisionIndex — Affidavit / Plaintiff Fact Sheet Document Type Handler.

Knows the structure of affidavit documents:
  - Case Information
  - Personal Information
  - Addresses
  - General Employment History (table)
  - Criminal History
  - Legal Claims
  - Military Involvement
  - Illnesses / Injuries / Conditions
  - Educational History (table)
  - Family Information
  - Substance Use
  - Cancer Background
  - Chemical Plant Work (checkboxes + detailed table)
  - Symptoms (neurological, musculoskeletal, etc.)
  - Insurance / Claims
  - Medical Providers (table)
  - Witnesses (table)
  - Electronic Information
  - Declaration / Signatures

Each section has optimized extraction prompts and table formats.
"""

from typing import Dict

from visionindex.doctypes.base import BaseDocTypeHandler, SectionConfig


class AffidavitHandler(BaseDocTypeHandler):
    """Handler for affidavit and plaintiff fact sheet documents."""

    @property
    def doc_type(self) -> str:
        return "affidavit"

    @property
    def sections(self) -> Dict[str, SectionConfig]:
        return {
            "employment": SectionConfig(
                name="General Employment",
                keywords=["employment", "employer", "work history", "job", "occupation",
                         "worked at", "worked for", "general employment"],
                extraction_prompt=(
                    "Extract ALL employment entries from this page. "
                    "Look for a table with columns: Employer Name/Address, Occupation/Job Duties, Dates. "
                    "Return JSON array: [{\"employer\": \"name and address\", \"occupation\": \"job title/duties\", \"dates\": \"period\"}]. "
                    "If no employment data, return []."
                ),
                table_header="| Employer (Name & Address) | Occupation / Job Duties | Dates | Page |",
                table_separator="|---|---|---|---|",
                fields=["employer", "occupation", "dates"],
                node_hint="Select sections about employment history, employers, occupations, personal information.",
            ),
            "employment_detailed": SectionConfig(
                name="Detailed Job Duties",
                keywords=["job duties", "work details", "chemical plant", "cell room",
                         "cell house", "supervisor", "duties at"],
                extraction_prompt=(
                    "Extract ALL detailed job entries from this page. "
                    "Look for a table with: Dates, Employer, Job Title, Duties/Location, Supervisors, Cell Room. "
                    "Return JSON array: [{\"dates\": \"..\", \"employer\": \"..\", \"job_title\": \"..\", "
                    "\"duties\": \"..\", \"supervisors\": \"..\", \"cell_room\": \"Yes/No\"}]. "
                    "If no data, return []."
                ),
                table_header="| Dates | Employer | Job Title | Duties / Location | Supervisors | Cell Room | Page |",
                table_separator="|---|---|---|---|---|---|---|",
                fields=["dates", "employer", "job_title", "duties", "supervisors", "cell_room"],
                node_hint="Select sections about job duties, work details, chemical plant, supervisors, cell room.",
            ),
            "medical_providers": SectionConfig(
                name="Medical Providers",
                keywords=["medical provider", "doctor", "hospital", "treatment",
                         "medical history", "inpatient", "outpatient", "dental", "psychological"],
                extraction_prompt=(
                    "Extract ALL medical provider entries. "
                    "Return JSON array: [{\"name\": \"..\", \"address\": \"..\", \"specialty\": \"..\", \"dates\": \"..\"}]. "
                    "If no medical data, return []."
                ),
                table_header="| Provider Name | Address | Specialty | Dates | Page |",
                table_separator="|---|---|---|---|---|",
                fields=["name", "address", "specialty", "dates"],
                node_hint="Select sections about medical providers, treatment, doctors, hospitals.",
            ),
            "education": SectionConfig(
                name="Educational History",
                keywords=["education", "school", "degree", "college", "university", "courses"],
                extraction_prompt=(
                    "Extract ALL education entries. "
                    "Return JSON array: [{\"school\": \"..\", \"city_state\": \"..\", \"dates\": \"..\", "
                    "\"courses\": \"..\", \"degree\": \"..\"}]. "
                    "If no education data, return []."
                ),
                table_header="| School | City & State | Dates | Courses | Degree | Page |",
                table_separator="|---|---|---|---|---|---|",
                fields=["school", "city_state", "dates", "courses", "degree"],
                node_hint="Select sections about education, schools, degrees.",
            ),
            "symptoms": SectionConfig(
                name="Symptoms",
                keywords=["symptom", "neurological", "musculoskeletal", "gastrointestinal",
                         "renal", "respiratory", "cardiovascular", "skin", "dental",
                         "vision", "reproductive", "condition"],
                extraction_prompt=(
                    "Extract ALL symptoms. Look for checkboxes: [X]=Yes, [ ]=No. "
                    "Return JSON array: [{\"category\": \"..\", \"symptom\": \"..\", \"reported\": \"Yes/No\", \"details\": \"..\"}]. "
                    "Only include symptoms marked as reported. If no symptoms, return []."
                ),
                table_header="| Category | Symptom | Reported | Details | Page |",
                table_separator="|---|---|---|---|---|",
                fields=["category", "symptom", "reported", "details"],
                node_hint="Select sections about symptoms, conditions, neurological, musculoskeletal.",
            ),
            "cancer": SectionConfig(
                name="Cancer Background",
                keywords=["cancer", "tumor", "oncology", "diagnosed with cancer", "cancer background"],
                extraction_prompt=(
                    "Extract ALL cancer-related information. Look for checkboxes about diagnosis. "
                    "If checkbox says 'never diagnosed' or is unchecked, state that clearly. "
                    "Return JSON array: [{\"field\": \"..\", \"value\": \"..\"}]. If no cancer info, return []."
                ),
                table_header="| Field | Value | Page |",
                table_separator="|---|---|---|",
                fields=["field", "value"],
                node_hint="Select sections about cancer, tumors, cancer background.",
            ),
            "family": SectionConfig(
                name="Family Information",
                keywords=["family", "spouse", "children", "parent", "dependent", "household"],
                extraction_prompt=(
                    "Extract ALL family member info. "
                    "Return JSON array: [{\"relationship\": \"..\", \"name\": \"..\", \"details\": \"..\"}]. "
                    "If no family info, return []."
                ),
                table_header="| Relationship | Name | Details | Page |",
                table_separator="|---|---|---|---|",
                fields=["relationship", "name", "details"],
                node_hint="Select sections about family, spouse, parents, children.",
            ),
            "personal_info": SectionConfig(
                name="Personal Information",
                keywords=["personal information", "date of birth", "driver's license",
                         "social security", "name", "address"],
                extraction_prompt=(
                    "Extract ALL personal information as field-value pairs. "
                    "Return JSON array: [{\"field\": \"Full Name\", \"value\": \"..\"}, "
                    "{\"field\": \"DOB\", \"value\": \"..\"}]. If no personal info, return []."
                ),
                table_header="| Field | Value | Page |",
                table_separator="|---|---|---|",
                fields=["field", "value"],
                node_hint="Select sections about personal information, plaintiff details.",
            ),
            "military": SectionConfig(
                name="Military Involvement",
                keywords=["military", "armed forces", "veteran", "service", "navy", "army", "marines"],
                extraction_prompt=(
                    "Extract military service information. Look for checkboxes about military status. "
                    "If checkbox indicates no military service, state that. "
                    "Return JSON array: [{\"field\": \"..\", \"value\": \"..\"}]. If no military info, return []."
                ),
                table_header="| Field | Value | Page |",
                table_separator="|---|---|---|",
                fields=["field", "value"],
                node_hint="Select sections about military involvement, armed forces, veteran status.",
            ),
            "witnesses": SectionConfig(
                name="Witnesses",
                keywords=["witness", "testimony"],
                extraction_prompt=(
                    "Extract ALL witness information. "
                    "Return JSON array: [{\"name\": \"..\", \"address\": \"..\", \"telephone\": \"..\"}]. "
                    "If no witnesses, return []."
                ),
                table_header="| Name | Address | Telephone | Page |",
                table_separator="|---|---|---|---|",
                fields=["name", "address", "telephone"],
                node_hint="Select sections about witnesses.",
            ),
            "insurance": SectionConfig(
                name="Insurance / Claims",
                keywords=["insurance", "claim", "workers comp", "disability"],
                extraction_prompt=(
                    "Extract ALL insurance and claim information. "
                    "Return JSON array: [{\"type\": \"..\", \"provider\": \"..\", \"details\": \"..\"}]. "
                    "If no insurance info, return []."
                ),
                table_header="| Type | Provider | Details | Page |",
                table_separator="|---|---|---|---|",
                fields=["type", "provider", "details"],
                node_hint="Select sections about insurance, claims, workers compensation.",
            ),
            "general": SectionConfig(
                name="General",
                keywords=[],
                extraction_prompt=(
                    "Extract ALL relevant information from this page that answers the query. "
                    "Return JSON array: [{\"category\": \"..\", \"information\": \"..\", \"details\": \"..\"}]. "
                    "If no relevant info, return []."
                ),
                table_header="| Category | Information | Details | Page |",
                table_separator="|---|---|---|---|",
                fields=["category", "information", "details"],
                node_hint="Select all sections that could be relevant.",
            ),
        }


# Registry of document type handlers
DOCUMENT_TYPE_HANDLERS = {
    "affidavit": AffidavitHandler,
}


def get_handler(doc_type: str) -> BaseDocTypeHandler:
    """Get the handler for a document type. Returns AffidavitHandler for 'affidavit', etc."""
    handler_class = DOCUMENT_TYPE_HANDLERS.get(doc_type)
    if handler_class:
        return handler_class()
    return None
