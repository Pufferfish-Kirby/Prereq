import requests
import json
import time
import xml.etree.ElementTree as ET

all_courses = []
page = 1
page_size = 100
max_retries = 3

# Maps TTB's short delivery-mode codes (e.g. "INPER") to readable labels.
# Normalised once here so downstream code and the advisor prompt never have to
# decode the raw codes.
DELIVERY_MODE_MAP: dict[str, str] = {
    "INPER":    "In Person",
    "ONLSYNC":  "Online Synchronous",
    "ONLASYNC": "Online Asynchronous",
    "HYBR":     "Hybrid",
    "SYNCHR":   "Synchronous",
    "ASYNCH":   "Asynchronous",
}


def to_slim(raw: dict) -> dict:
    """
    Convert one raw TTB course record into the compact shape used by courses_slim.json.

    Pulled out into its own function because the raw payload is deeply nested and
    inconsistent (some fields are single dicts, others lists, and they shift
    between years) — keeping the messy extraction here keeps the main loop clean.
    """
    cm = raw.get("cmCourseInfo") or {}

    # Sessions can be a bare string or a list inside a wrapper dict,
    # depending on whether the XML-to-dict conversion collapsed them.
    raw_sessions = raw.get("sessions") or {}
    if isinstance(raw_sessions, dict):
        sess_val = raw_sessions.get("sessions", [])
    else:
        sess_val = raw_sessions
    if isinstance(sess_val, str):
        sess_val = [sess_val]
    sessions: list[str] = sess_val if isinstance(sess_val, list) else []

    # Breadth requirements have the same wrapper-dict pattern.
    raw_breadths = (cm.get("breadthRequirements") or {})
    if isinstance(raw_breadths, dict):
        br_val = raw_breadths.get("breadthRequirements", [])
    else:
        br_val = raw_breadths
    if isinstance(br_val, str):
        br_val = [br_val]
    breadths: list[str] = br_val if isinstance(br_val, list) else []

    # Credit comes from the H/Y letter in the course code (calendar: H = 0.5,
    # Y = 1.0). It used to come from sectionCode, which is the timetable term
    # (F/S/Y), and mis-weighted 24 courses such as CSC110Y1 and ETH401H1.
    code = raw.get("code", "")
    credit_value = 1.0 if code[6:7] == "Y" else 0.5
    # Kept separately: sectionCode "Y" on an H course means one half-course
    # spread over Fall and Winter, which the sessions list can't show.
    section_code = raw.get("sectionCode", "")

    # Department can be a plain string (XML path) or a {"code":…,"name":…} dict.
    dept_raw = raw.get("department", "")
    department = dept_raw.get("name", "") if isinstance(dept_raw, dict) else str(dept_raw)

    # Build section_types: one entry per unique teachMethod, mapped to its
    # delivery mode.  Sections can arrive as a single dict or a list.
    raw_sections_wrapper = raw.get("sections") or {}
    if isinstance(raw_sections_wrapper, dict):
        secs_val = raw_sections_wrapper.get("sections", [])
    else:
        secs_val = raw_sections_wrapper
    if isinstance(secs_val, dict):
        secs_val = [secs_val]
    sections_list: list[dict] = secs_val if isinstance(secs_val, list) else []

    section_types: dict[str, str] = {}
    for sec in sections_list:
        if not isinstance(sec, dict):
            continue
        method = sec.get("teachMethod", "")
        if not method or method in section_types:
            continue
        # Grab the first delivery mode code for this section.
        dm_wrapper = sec.get("deliveryModes") or {}
        dm_val = dm_wrapper.get("deliveryModes", []) if isinstance(dm_wrapper, dict) else []
        if isinstance(dm_val, dict):
            dm_val = [dm_val]
        mode_code = ""
        if dm_val and isinstance(dm_val, list) and isinstance(dm_val[0], dict):
            mode_code = dm_val[0].get("mode", "")
        section_types[method] = DELIVERY_MODE_MAP.get(mode_code, mode_code or "In Person")

    return {
        "code":                   raw.get("code", ""),
        "name":                   raw.get("name", ""),
        "campus":                 raw.get("campus", ""),
        "sessions":               sessions,
        "department":             department,
        "description":            cm.get("description", ""),
        "prerequisites":          cm.get("prerequisitesText", ""),
        "corequisites":           cm.get("corequisitesText", ""),
        "exclusions":             cm.get("exclusionsText", ""),
        "recommended_preparation": cm.get("recommendedPreparation", ""),
        "breadth_requirements":   breadths,
        "credit_value":           credit_value,
        "section_code":           section_code,
        "section_types":          section_types,
    }


def xml_element_to_dict(element: ET.Element) -> dict | str:
    """
    Convert a course XML element into a nested Python dict.

    Done recursively so we keep every field without hardcoding keys, which keeps
    the scraper working even when TTB adds or removes subfields.
    """
    children = list(element)
    if not children:
        return (element.text or "").strip()

    result: dict[str, object] = {}
    for child in children:
        child_value = xml_element_to_dict(child)
        if child.tag in result:
            existing = result[child.tag]
            if isinstance(existing, list):
                existing.append(child_value)
            else:
                result[child.tag] = [existing, child_value]
        else:
            result[child.tag] = child_value
    return result


def parse_ttb_xml(text: str) -> dict:
    """
    Parse TTB XML payload into the same shape used by the JSON path:
    { "payload": { "pageableCourse": { "courses": [...] } } }
    """
    root = ET.fromstring(text)
    course_nodes = root.findall(".//payload/pageableCourse/courses/courses")
    parsed_courses = [xml_element_to_dict(node) for node in course_nodes]
    return {"payload": {"pageableCourse": {"courses": parsed_courses}}}


def fetch_json_with_retries(url: str, payload: dict, headers: dict, retries: int) -> dict | None:
    """
    Fetch a page, retrying on transient failures instead of crashing.

    The TTB endpoint sometimes returns non-JSON (rate limiting, gateway pages),
    which would kill the whole scrape mid-run — so we retry and log enough
    context to debug the ones that keep failing.
    """
    for attempt in range(1, retries + 1):
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=20)
        except requests.RequestException as exc:
            print(f"Request error on page {payload.get('page')} (attempt {attempt}/{retries}): {exc}")
            time.sleep(1.5 * attempt)
            continue

        if response.status_code != 200:
            print(
                f"HTTP {response.status_code} on page {payload.get('page')} "
                f"(attempt {attempt}/{retries}). Body preview: {response.text[:200]!r}"
            )
            time.sleep(1.5 * attempt)
            continue

        content_type = (response.headers.get("Content-Type") or "").lower()
        if "json" in content_type:
            try:
                return response.json()
            except requests.exceptions.JSONDecodeError:
                print(
                    f"Invalid JSON body on page {payload.get('page')} "
                    f"(attempt {attempt}/{retries}). Body preview: {response.text[:200]!r}"
                )
                time.sleep(1.5 * attempt)
                continue

        if "xml" in content_type:
            try:
                return parse_ttb_xml(response.text)
            except ET.ParseError:
                print(
                    f"Invalid XML body on page {payload.get('page')} "
                    f"(attempt {attempt}/{retries}). Body preview: {response.text[:200]!r}"
                )
                time.sleep(1.5 * attempt)
                continue

        print(
            f"Unexpected content-type on page {payload.get('page')} "
            f"(attempt {attempt}/{retries}), content-type={content_type!r}. "
            f"Body preview: {response.text[:200]!r}"
        )
        time.sleep(1.5 * attempt)

    return None

while True:
    payload = {
        "courseCodeAndTitleProps": {
            "courseCode": "",
            "courseTitle": "",
            "courseSectionCode": "",
            "searchCourseDescription": False
        },
        "departmentProps": [],
        "campuses": [],
        # 20269 = Fall 2026, 20271 = Winter 2027.  These are the official
        # TTB session codes for the 2026-2027 academic year.
        "sessions": ["20269", "20271", "20269-20271"],
        "requirementProps": [],
        "instructor": "",
        "courseLevels": [],
        "deliveryModes": [],
        "dayPreferences": [],
        "timePreferences": [],
        "divisions": ["ARTSC"],
        "creditWeights": [],
        "availableSpace": False,
        "waitListable": False,
        "page": page,
        "pageSize": page_size,
        "direction": "asc"
    }

    data = fetch_json_with_retries(
        url="https://api.easi.utoronto.ca/ttb/getPageableCourses",
        payload=payload,
        headers={
            "Content-Type": "application/json",
            # A browser-like UA helps avoid being treated as a bot by some CDNs.
            "User-Agent": "Mozilla/5.0 (compatible; MyUofT/1.0; +https://github.com/)",
        },
        retries=max_retries,
    )
    if data is None:
        print(f"Stopping at page {page} after repeated failures.")
        break

    courses = data.get("payload", {}).get("pageableCourse", {}).get("courses", [])

    if not courses:
        break

    all_courses.extend(courses)
    print(f"Page {page}: got {len(courses)} courses, total so far: {len(all_courses)}")

    page += 1
    time.sleep(0.5)  # be polite, don't hammer their server

with open("courses.json", "w") as f:
    json.dump(all_courses, f, indent=2)

print(f"Done! Saved {len(all_courses)} courses to courses.json")

# Convert to slim format and deduplicate by course code.
# TTB returns a course once per session it runs in, so we merge those duplicates'
# session lists into one entry instead of bloating the catalog Claude reads.
slim_by_code: dict[str, dict] = {}
for raw_course in all_courses:
    slim = to_slim(raw_course)
    code = slim["code"]
    if code not in slim_by_code:
        slim_by_code[code] = slim
    else:
        # Merge sessions from the duplicate into the existing entry.
        existing_sessions = set(slim_by_code[code]["sessions"])
        existing_sessions.update(slim["sessions"])
        slim_by_code[code]["sessions"] = sorted(existing_sessions, key=lambda s: int(s.replace("-", "0")))

slim_courses = sorted(slim_by_code.values(), key=lambda c: c["code"])

with open("courses_slim.json", "w", encoding="utf-8") as f:
    json.dump(slim_courses, f, indent=2, ensure_ascii=False)

print(f"Converted and saved {len(slim_courses)} unique courses to courses_slim.json")