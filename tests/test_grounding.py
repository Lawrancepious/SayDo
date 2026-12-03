from agents.grounding import ground_quote

PAGES = [
    "Opening remarks by the moderator.",
    "CFO: We expect EBITDA mar-\ngins to reach 20%   by Q3,\nhelped by lower input costs.",
    "CEO: The new plant will be commissioned\nin the third",
    "quarter, adding 40,000 tonnes of capacity.",
]


def test_finds_quote_despite_pdf_artifacts():
    result = ground_quote("We expect EBITDA margins to reach 20% by Q3", PAGES)
    assert result.found and result.page == 2


def test_ignores_typographic_differences():
    assert ground_quote("We expect EBITDA margins to reach 20% by Q3, helped by", PAGES).found
    assert ground_quote("“We expect EBITDA margins — to reach 20% by Q3”", PAGES).found


def test_rejects_changed_words():
    assert not ground_quote("We expect EBITDA margins to reach 22% by Q3", PAGES).found
    assert not ground_quote("We are confident EBITDA margins will reach 20% by Q3", PAGES).found


def test_quote_across_page_break():
    result = ground_quote("will be commissioned in the third quarter, adding 40,000 tonnes", PAGES)
    assert result.found and result.page == 3


def test_ellipsis_segments_must_appear_in_order():
    assert ground_quote("We expect EBITDA margins ... helped by lower input costs", PAGES).found
    assert not ground_quote("helped by lower input costs ... We expect EBITDA margins", PAGES).found


def test_tolerates_dropped_ligatures_and_range_hyphens():
    # Real pypdf output from TCS transcripts, where "ff" ligature glyphs were lost.
    pages = [
        "we want to inch closer to our 26% to 28% band and we'll make all e orts to climb",
        "This is all past service costs, and hence called as one o . We expect the ongoing",
        "somewhere closer to about US$ 3839 billion for the year, which will be one of",
        "transforming their global HR operations to double operational e iciency and",
        "this would be e ciency in a font that drops the whole ffi ligature",
    ]
    assert ground_quote("we'll make all efforts to climb", pages).page == 1
    assert ground_quote("hence called as one off. We expect the ongoing", pages).page == 2
    assert ground_quote("closer to about US$38-39 billion for the year", pages).page == 3
    assert ground_quote("HR operations to double operational efficiency", pages).page == 4
    assert ground_quote("this would be efficiency in a font", pages).page == 5


def test_fallback_still_rejects_changed_figures_and_words():
    pages = ["somewhere closer to about US$ 3839 billion for the year, we'll make all e orts"]
    assert not ground_quote("closer to about US$38-40 billion for the year", pages).found
    assert not ground_quote("closer to about US$ 3839 million for the year", pages).found
    assert not ground_quote("we will make all efforts", pages).found


def test_too_short_quotes_are_rejected():
    assert not ground_quote("20% by Q3", PAGES).found


def test_hint_page_does_not_hide_other_pages():
    result = ground_quote("Opening remarks by the moderator", PAGES, hint_page=3)
    assert result.found and result.page == 1
