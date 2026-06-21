"""
schema_registry.py
──────────────────
Defines the canonical schema that Stage 2 validates IR against.
In production, load this from a database catalogue or YAML config.

Structure
---------
RELATIONS   : table_name → {field_name → field_meta}
JOIN_PATHS  : frozenset({table_a, table_b}) → join condition string
AGGREGATABLE: field names that are valid aggregation targets
TEMPORAL    : field names that carry datetime semantics
"""

from typing import Dict, Any, FrozenSet

# ── Field type constants ─────────────────────────────────────────────────────
TEXT    = "TEXT"
INTEGER = "INTEGER"
FLOAT   = "FLOAT"
TS      = "TIMESTAMP"
BOOL    = "BOOLEAN"

FieldMeta = Dict[str, Any]  # {"type": ..., "nullable": bool}

# ── Schema definition ────────────────────────────────────────────────────────
RELATIONS: Dict[str, Dict[str, FieldMeta]] = {
    # IoT Base Operational Logs
    "WEIRD_LOG": {
        "ID":           {"type": INTEGER,   "nullable": False},
        "NOTICE":       {"type": TEXT,      "nullable": False},
        "SEVERITY":     {"type": INTEGER,   "nullable": True},
        "CREATED_AT":   {"type": TS,        "nullable": False},
        "SOURCE":       {"type": TEXT,      "nullable": True},
        "RESOLVED":     {"type": BOOL,      "nullable": True},
    },
    "HTTP_LOG": {
        "SESSION_ID":   {"type": TEXT,      "nullable": False},
        "SOURCE_IP":    {"type": TEXT,      "nullable": False},
        "DESTINATION_IP":{"type": TEXT,     "nullable": False},
        "HOST_NAME":    {"type": TEXT,      "nullable": True},
        "URI":          {"type": TEXT,      "nullable": False},
        "MIME_TYPE":    {"type": TEXT,      "nullable": True},
        "TIMESTAMP":    {"type": TS,        "nullable": False},
    },
    "FILES_LOG": {
        "FILE_ID":      {"type": TEXT,      "nullable": False},
        "SOURCE_IP":    {"type": TEXT,      "nullable": False},
        "DESTINATION_IP":{"type": TEXT,     "nullable": False},
        "MIME_TYPE":    {"type": TEXT,      "nullable": True},
        "TIMESTAMP":    {"type": TS,        "nullable": False},
    },
    "DNS_LOG": {
        "SESSION_ID":   {"type": TEXT,      "nullable": False},
        "SOURCE_IP":    {"type": TEXT,      "nullable": False},
        "DESTINATION_IP":{"type": TEXT,     "nullable": False},
        "QUERY":        {"type": TEXT,      "nullable": False},
        "TIMESTAMP":    {"type": TS,        "nullable": False},
    },
    "NTP_LOG": {
        "SESSION_ID":   {"type": TEXT,      "nullable": False},
        "TIMESTAMP":    {"type": TS,        "nullable": False},
    },
    "CONN_LOG": {
        "SESSION_ID":   {"type": TEXT,      "nullable": False},
        "SOURCE_IP":    {"type": TEXT,      "nullable": False},
        "DESTINATION_IP":{"type": TEXT,     "nullable": False},
        "IS_TIMEDOUT":  {"type": BOOL,      "nullable": False},
        "TRUNCATED_FLAG":{"type": BOOL,     "nullable": False},
        "TIMESTAMP":    {"type": TS,        "nullable": False},
    },
    "MOTION_LOG": {
        "LOCATION_ID":  {"type": TEXT,      "nullable": False},
        "MOTION_ACTIVITY":{"type": TEXT,    "nullable": False},
        "TIMESTAMP":    {"type": TS,        "nullable": False},
    },

    # Dataset Domain Relational Extents
    "RACES": {
        "ENTITY_NAME":  {"type": TEXT,      "nullable": False},
        "DATE":         {"type": TS,        "nullable": False},
    },
    "PROGRAM": {
        "PROGRAM_ID":   {"type": INTEGER,   "nullable": False},
        "ENTITY_NAME":  {"type": TEXT,      "nullable": False},
    },
    "BROADCAST": {
        "PROGRAM_ID":   {"type": INTEGER,   "nullable": False},
        "TIME_OF_DAY":  {"type": TEXT,      "nullable": False},
    },
    "REF_COLORS": {
        "COLOR_CODE":   {"type": TEXT,      "nullable": False},
    },
    "PRODUCTS": {
        "COLOR_CODE":   {"type": TEXT,      "nullable": False},
        "ENTITY_NAME":  {"type": TEXT,      "nullable": False},
        "PRODUCT_PRICE":{"type": FLOAT,     "nullable": True},
        "MANUFACTURER": {"type": TEXT,      "nullable": True},
    },
    "INSTRUCTOR": {
        "ENTITY_NAME":  {"type": TEXT,      "nullable": False},
        "DEPT_NAME":    {"type": TEXT,      "nullable": False},
    },
    "MILL": {
        "ENTITY_NAME":  {"type": TEXT,      "nullable": False},
        "BUILT_YEAR":   {"type": INTEGER,   "nullable": False},
        "TYPE":         {"type": TEXT,      "nullable": False},
    },
    "DRIVER": {
        "PARTY":        {"type": TEXT,      "nullable": False},
        "HOME_CITY":    {"type": TEXT,      "nullable": False},
        "AGE":          {"type": INTEGER,   "nullable": False},
    },
    "AIRCRAFT": {
        "ENTITY_NAME":  {"type": TEXT,      "nullable": False},
        "DISTANCE":     {"type": FLOAT,     "nullable": False},
    },
    "DEPARTMENT": {
        "DEPT_NAME":    {"type": TEXT,      "nullable": False},
        "BUILDING":     {"type": TEXT,      "nullable": False},
        "BUDGET":       {"type": FLOAT,     "nullable": False},
        "SCHOOL_CODE":  {"type": TEXT,      "nullable": True},
        "DEPT_ADDRESS": {"type": TEXT,      "nullable": True},
    },
    "STUDENT": {
        "STUDENT_ID":   {"type": INTEGER,   "nullable": False},
        "ADVISOR":      {"type": TEXT,      "nullable": True},
        "STUID":        {"type": INTEGER,   "nullable": True},
    },
    "MOVIE": {
        "MID":          {"type": INTEGER,   "nullable": False},
        "TITLE":        {"type": TEXT,      "nullable": False},
        "DISTINCT TITLE":{"type": TEXT,     "nullable": False},
        "DIRECTOR":     {"type": TEXT,      "nullable": True},
        "YEAR":         {"type": INTEGER,   "nullable": False},
    },
    "CUSTOMERS": {
        "CUSTOMER_ID":  {"type": INTEGER,   "nullable": False},
        "FIRST_NAME":   {"type": TEXT,      "nullable": False},
        "LAST_NAME":    {"type": TEXT,      "nullable": False},
        "PHONE_NUMBER": {"type": TEXT,      "nullable": True},
        "EMAIL_ADDRESS":{"type": TEXT,      "nullable": True},
        "AMOUNT_OUTSTANDING":{"type": FLOAT,"nullable": True},
    },
    "UNIVERSITY": {
        "SCHOOL":       {"type": TEXT,      "nullable": False},
        "LOCATION":     {"type": TEXT,      "nullable": False},
        "AFFILIATION":  {"type": TEXT,      "nullable": False},
    },
    "PATIENT": {
        "ENTITY_NAME":  {"type": TEXT,      "nullable": False},
        "SSN":          {"type": TEXT,      "nullable": False},
    },
    "PRESCRIBES": {
        "PATIENT":      {"type": TEXT,      "nullable": False},
        "MEDICATION":   {"type": TEXT,      "nullable": False},
    },
    "MEDICATION": {
        "CODE":         {"type": TEXT,      "nullable": False},
        "ENTITY_NAME":  {"type": TEXT,      "nullable": False},
    },
    "ROLES": {
        "ROLE_ID":      {"type": INTEGER,   "nullable": False},
    },
    "ACCOUNTS": {
        "ACCOUNT_NAME": {"type": TEXT,      "nullable": False},
        "CUSTOMER_ID":  {"type": INTEGER,   "nullable": False},
        "CUSTOMER_FIRST_NAME":{"type": TEXT,"nullable": True},
        "CUSTOMER_LAST_NAME":{"type": TEXT, "nullable": True},
    },
    "PLAYER": {
        "TEAM":         {"type": TEXT,      "nullable": False},
    },
    "REF_ATTRACTION_TYPES": {
        "ATTRACTION_TYPE_CODE":{"type": TEXT,"nullable": False},
        "ATTRACTION_TYPE_DESCRIPTION":{"type": TEXT,"nullable": False},
    },
    "TOURIST_ATTRACTIONS": {
        "ATTRACTION_TYPE_CODE":{"type": TEXT,"nullable": False},
    },
    "EXHIBITION_RECORD": {
        "EXHIBITION_ID":{"type": INTEGER,   "nullable": False},
    },
    "EXHIBITION": {
        "EXHIBITION_ID":{"type": INTEGER,   "nullable": False},
        "ARTIST_ID":    {"type": INTEGER,   "nullable": False},
    },
    "ARTIST": {
        "ARTIST_ID":    {"type": INTEGER,   "nullable": True},
        "ENTITY_NAME":  {"type": TEXT,      "nullable": False},
        "ARTIST_NAME":  {"type": TEXT,      "nullable": True},
        "COUNTRY":      {"type": TEXT,      "nullable": True},
    },
    "MANUFACTURERS": {
        "CODE":         {"type": TEXT,      "nullable": False},
        "ENTITY_NAME":  {"type": TEXT,      "nullable": False},
        "REVENUE":      {"type": FLOAT,     "nullable": False},
        "HEADQUARTER":  {"type": TEXT,      "nullable": True},
    },
    "CUSTOMER": {
        "CUSTOMERID":   {"type": INTEGER,   "nullable": False},
        "ADDRESS":      {"type": TEXT,      "nullable": False},
        "COUNTRY":      {"type": TEXT,      "nullable": False},
    },
    "INVOICE": {
        "CUSTOMERID":   {"type": INTEGER,   "nullable": False},
    },
    "RATING": {
        "STARS":        {"type": INTEGER,   "nullable": False},
        "MID":          {"type": INTEGER,   "nullable": True},
        "RID":          {"type": INTEGER,   "nullable": True},
        "RATING":       {"type": FLOAT,     "nullable": True},
    },
    "DOCUMENT_DRAFTS": {
        "DOCUMENT_ID":  {"type": INTEGER,   "nullable": False},
        "DRAFT_DETAILS":{"type": TEXT,      "nullable": False},
    },
    "SCHEDULE": {
        "CINEMA_ID":    {"type": INTEGER,   "nullable": False},
    },
    "CINEMA": {
        "CINEMA_ID":    {"type": INTEGER,   "nullable": False},
        "ENTITY_NAME":  {"type": TEXT,      "nullable": False},
        "SHOW_TIMES_PER_DAY":{"type": INTEGER,"nullable": False},
    },
    "REVIEWER": {
        "RID":          {"type": INTEGER,   "nullable": False},
        "ENTITY_NAME":  {"type": TEXT,      "nullable": False},
    },
    "SHIP": {
        "ENTITY_NAME":  {"type": TEXT,      "nullable": False},
        "NATIONALITY":  {"type": TEXT,      "nullable": False},
    },
    "SONG": {
        "SONG_NAME":    {"type": TEXT,      "nullable": False},
        "LANGUAGES":    {"type": TEXT,      "nullable": True},
        "ARTIST_NAME":  {"type": TEXT,      "nullable": False},
        "GENRE_IS":     {"type": TEXT,      "nullable": True},
        "RATING":       {"type": FLOAT,     "nullable": True},
    },
    "LIVES_IN": {
        "STUID":        {"type": INTEGER,   "nullable": False},
        "DORMID":       {"type": INTEGER,   "nullable": False},
    },
    "DORM": {
        "DORMID":       {"type": INTEGER,   "nullable": False},
        "DORM_NAME":    {"type": TEXT,      "nullable": False},
    },
    "PERSON": {
        "AGE":          {"type": INTEGER,   "nullable": False},
        "JOB":          {"type": TEXT,      "nullable": False},
    },
    "COURSE": {
        "INSTRUCTOR":   {"type": TEXT,      "nullable": True},
        "COURSE_ID":    {"type": INTEGER,   "nullable": True},
        "TITLE":        {"type": TEXT,      "nullable": True},
        "CREDITS":      {"type": INTEGER,   "nullable": True},
        "DEPT_NAME":    {"type": TEXT,      "nullable": True},
    },
    "FACULTY": {
        "FACID":        {"type": TEXT,      "nullable": False},
        "FNAME":        {"type": TEXT,      "nullable": False},
        "LNAME":        {"type": TEXT,      "nullable": False},
    },
    "BUDGET": {
        "SCHOOL_ID":    {"type": INTEGER,   "nullable": False},
        "BUDGETED":     {"type": FLOAT,     "nullable": False},
    },
    "SCHOOL": {
        "SCHOOL_ID":    {"type": INTEGER,   "nullable": False},
        "SCHOOL_NAME":  {"type": TEXT,      "nullable": False},
    },
    "STUDENTS": {
        "STUDENT_ID":   {"type": INTEGER,   "nullable": False},
    },
    "STUDENT_COURSE_REGISTRATIONS": {
        "COURSE_ID":    {"type": INTEGER,   "nullable": False},
        "REGISTRATION_DATE":{"type": TS,    "nullable": False},
    },
    "COURSES": {
        "COURSE_ID":    {"type": INTEGER,   "nullable": False},
        "COURSE_NAME":  {"type": TEXT,      "nullable": False},
    },
    "PREREQ": {
        "COURSE_ID":    {"type": INTEGER,   "nullable": False},
    },
    "DORM_AMENITY": {
        "AMENITY_ID":   {"type": INTEGER,   "nullable": False},
    },
    "INST": {
        "INSTID":       {"type": INTEGER,   "nullable": False},
    },
    "AUTHORSHIP": {
        "INSTID":       {"type": INTEGER,   "nullable": False},
    },
    "PAPERS": {
        "PAPER_ID":     {"type": INTEGER,   "nullable": False},
    },
    "MATCH_SEASON": {
        "COUNTRY":      {"type": TEXT,      "nullable": False},
    }
}

# ── Join Paths Map ───────────────────────────────────────────────────────────
JOIN_PATHS: Dict[FrozenSet[str], str] = {
    frozenset({"PROGRAM", "BROADCAST"}): "T1.PROGRAM_ID = T2.PROGRAM_ID",
    frozenset({"ACCOUNTS", "CUSTOMERS"}): "T1.CUSTOMER_ID = T2.CUSTOMER_ID",
    frozenset({"REF_ATTRACTION_TYPES", "TOURIST_ATTRACTIONS"}): "T1.ATTRACTION_TYPE_CODE = T2.ATTRACTION_TYPE_CODE",
    frozenset({"EXHIBITION", "EXHIBITION_RECORD"}): "T1.EXHIBITION_ID = T2.EXHIBITION_ID",
    frozenset({"EXHIBITION", "ARTIST"}): "T3.ARTIST_ID = T2.ARTIST_ID",
    frozenset({"CUSTOMER", "INVOICE"}): "T1.CUSTOMERID = T2.CUSTOMERID",
    frozenset({"SCHEDULE", "CINEMA"}): "T1.CINEMA_ID = T2.CINEMA_ID",
    frozenset({"RATING", "MOVIE"}): "T1.MID = T2.MID",
    frozenset({"RATING", "REVIEWER"}): "T1.RID = T3.RID",
    frozenset({"STUDENT", "LIVES_IN"}): "T1.STUID = T2.STUID",
    frozenset({"DORM", "LIVES_IN"}): "T3.DORMID = T2.DORMID",
    frozenset({"COURSE", "FACULTY"}): "T1.INSTRUCTOR = T2.FACID",
    frozenset({"BUDGET", "SCHOOL"}): "T1.SCHOOL_ID = T2.SCHOOL_ID",
    frozenset({"PATIENT", "PRESCRIBES"}): "T2.PATIENT = T1.SSN",
    frozenset({"MEDICATION", "PRESCRIBES"}): "T2.MEDICATION = T3.CODE",
    frozenset({"ARTIST", "SONG"}): "T1.ARTIST_NAME = T2.ARTIST_NAME",
    frozenset({"PRODUCTS", "MANUFACTURERS"}): "T1.MANUFACTURER = T2.CODE",
    frozenset({"COURSES", "STUDENT_COURSE_REGISTRATIONS"}): "T1.COURSE_ID = T2.COURSE_ID",
    frozenset({"COURSE", "PREREQ"}): "T1.COURSE_ID = T2.COURSE_ID",
    frozenset({"COUNTRY", "MATCH_SEASON"}): "T1.COUNTRY_ID = T2.COUNTRY",
}

# ── Aggregation-safe fields (numeric types) ─────────────────────────────────
AGGREGATABLE_TYPES = {INTEGER, FLOAT}

# ── Temporal fields (used by temporal repair loops) ─────────────────────────
def temporal_fields() -> Dict[str, str]:
    """Return {relation.field: relation} for all TIMESTAMP fields across the schema."""
    result = {}
    for rel, fields in RELATIONS.items():
        for field, meta in fields.items():
            if meta["type"] == TS:
                result[f"{rel}.{field}"] = rel
    return result

def field_exists(relation: str, field: str) -> bool:
    rel = RELATIONS.get(relation.upper())
    if rel is None:
        return False
    return field.upper() in rel or field == "*"

def relation_exists(relation: str) -> bool:
    return relation.upper() in RELATIONS

def get_field_type(relation: str, field: str) -> str | None:
    rel = RELATIONS.get(relation.upper())
    if rel is None:
        return None
    meta = rel.get(field.upper())
    return meta["type"] if meta else None

def is_nullable(relation: str, field: str) -> bool:
    rel = RELATIONS.get(relation.upper())
    if rel is None:
        return True
    meta = rel.get(field.upper(), {})
    return meta.get("nullable", True)

def join_path(table_a: str, table_b: str) -> str | None:
    return JOIN_PATHS.get(frozenset({table_a.upper(), table_b.upper()}))