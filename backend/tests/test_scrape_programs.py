"""
Tests for the program scraper's parsing of one Completion Requirements block
(scripts/scrape_programs.py).

Mocking boundary: none. No network is touched: each test feeds a small HTML
snippet, copied from the shape of the live calendar page, straight into the
parser functions. The scraper needs BeautifulSoup, which the backend venv
doesn't install, so the whole module is skipped there; run it with an
interpreter that has bs4 (e.g. `python -m pytest tests/test_scrape_programs.py`).
"""
import sys
from pathlib import Path

import pytest

bs4 = pytest.importorskip("bs4")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import scrape_programs as sp  # noqa: E402

# Trimmed copy of https://artsci.calendar.utoronto.ca/program/asmin1478.
# Edge cases it carries: the third-year heading is split across two <em> tags,
# its only requirement has no course code, and the first-year <ol> holds two
# separate requirements in two <li>s.
_ECON_MINOR_HTML = """
<div class="field__item">
<p><em><strong>Program Course Requirements: 4.0 credits</strong></em></p>
<p><em>First Year (2.0 credits)</em>:</p>
<ol>
<li>( <a href="/course/ECO101H1">ECO101H1</a> and <a href="/course/ECO102H1">ECO102H1</a>)/ <a href="/course/ECO105Y1">ECO105Y1</a></li>
<li><a href="/course/MAT133Y1">MAT133Y1</a>/ <a href="/course/MAT137Y1">MAT137Y1</a></li>
</ol>
<p><em>Second Year (Core Courses, 1.0 credit)</em>:</p>
<ul><li><a href="/course/ECO200Y1">ECO200Y1</a>/ <a href="/course/ECO204Y1">ECO204Y1</a></li></ul>
<p><em>Third and Higher Years (ECO Electives, 1.0 credit</em><em>):</em></p>
<ul><li>1.0 credit from 300+ level ECO courses</li></ul>
<p><em>Notes:</em></p>
<ol><li>Students enrolled in this program cannot be simultaneously enrolled in any other Economics program.</li></ol>
</div>
"""


@pytest.fixture(scope="module")
def econ_minor() -> dict:
    soup = bs4.BeautifulSoup(_ECON_MINOR_HTML, "html.parser")
    return sp._parse_completion_field(soup.find("div"))


def test_third_and_higher_years_heading_is_an_upper_year_section():
    assert sp.classify_year_heading("Third and Higher Years (ECO Electives, 1.0 credit") == "upper_years"
    # Edge case: the new "higher year" phrase must not steal plain year headings.
    assert sp.classify_year_heading("Second year") == "second_year"


def test_heading_split_across_em_tags_is_read_whole():
    soup = bs4.BeautifulSoup("<p><em>Third and Higher Years (1.0 credit</em><em>):</em></p>", "html.parser")
    assert sp.italic_heading_text(soup.p) == "Third and Higher Years (1.0 credit)"


def test_econ_minor_gets_its_third_year_section(econ_minor):
    upper = econ_minor["upper_years"]
    assert upper["heading"] == "Third and Higher Years (ECO Electives, 1.0 credit)"
    assert upper["requirements"] == ["1.0 credit from 300+ level ECO courses"]
    # The program notes follow the third-year list, so they now land there
    # instead of on second year.
    assert econ_minor["second_year"]["notes"] == []
    assert len(upper["notes"]) == 1


def test_each_list_item_is_its_own_requirement(econ_minor):
    assert econ_minor["first_year"]["requirements"] == [
        "(ECO101H1 and ECO102H1) OR ECO105Y1",
        "MAT133Y1 OR MAT137Y1",
    ]


def test_prose_without_codes_or_credit_amounts_is_still_dropped():
    # Edge case: the credit-pool exception must not let advice sentences in.
    pieces = sp._split_requirements_text("Consult the Undergraduate Office for advice\n1.0 credit from 300+ level ECO courses")
    assert pieces == ["1.0 credit from 300+ level ECO courses"]


def test_at_least_credit_level_line_is_kept():
    # The Economics Major words its 400-level rule this way (no course code).
    assert sp._split_requirements_text("At least a 0.5 credit 400-level ECO course") == [
        "At least a 0.5 credit 400-level ECO course"
    ]
