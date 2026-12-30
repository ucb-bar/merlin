"""Keep the visual emphasis in the docs sparse and preserve copyable text."""

import re

from docs.site.highlights import (
    CALLS,
    FIELDS,
    OPTIONS,
    band_tokens,
    explain_highlights,
    style_emphasis,
)


def test_only_author_selected_terms_get_color():
    source = (
        '<p>A convolution and a <strong>convolution</strong>. '
        '<strong><code>--design</code></strong> <strong>Run all</strong></p>'
    )
    assert style_emphasis(source) == (
        '<p>A convolution and a <mark class="band-compute">convolution</mark>. '
        '<mark class="band-hardware"><code>--design</code></mark> <strong>Run all</strong></p>'
    )


def test_explain_only_used_colors_once_outside_the_example():
    snippet = '<div><pre><code><span class="option band-check">--check</span></code></pre></div>'
    prose = '<p><mark class="band-check">check</mark> <mark class="band-compute">convolution</mark></p>'
    note = '<p class="highlight-note">Highlights identify checks (rose) and computation (gold).</p>'
    assert explain_highlights(snippet + prose) == snippet + note + prose
    assert explain_highlights(prose) == prose + note
    assert explain_highlights("<p>Plain text</p>") == "<p>Plain text</p>"
    table = '<table><tr><td><mark class="band-check">Checks</mark></td></tr></table>' + prose
    assert explain_highlights(table) == table


def test_token_roles_preserve_text_and_limit_repetition():
    flags = ["--design", "--target", "--check", "--buffer", "--host"]
    source = " ".join(f'<span class="option">{flag}</span>' for flag in flags)
    result = band_tokens(source, OPTIONS, "option")
    assert re.findall(r"band-(\w+)", result) == ["hardware", "check", "move"]
    assert re.sub(r" band-\w+", "", result) == source
    assert 'band-resident' in band_tokens('<span class="operation">Memory</span>', CALLS, "operation")
    field = '<span class="nt">"held_out"</span><span class="s2">"unit"</span>'
    assert band_tokens(field, FIELDS, "nt") == field.replace('class="nt"', 'class="nt band-check"')
