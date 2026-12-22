"""
Off-device tests for the think-tag parser (issue #228), a port of Ollama v0.40.21
thinking/parser.go. The cases of its test file (thinking/parser_test.go, TestExtractThinking and
TestThinkingStreaming) run here step by step, with the state after each step, then the
edges the port had to get right: Go's whitespace, the case of the tags, the hold-back of a
partial tag, the opening tag fed first when the prompt ends with it.

The REAL format_utils.py is loaded by file path with its heavy imports stubbed
(harness of test_tool_calls.py).
"""
import pytest

from test_tool_calls import _load_format_utils


@pytest.fixture
def fu(monkeypatch):
    return _load_format_utils(monkeypatch, "_test_thinking_parser_format_utils")


def run_steps(fu, steps):
    """Feed each input to a new parser; return the (thinking, content, state) of every step."""
    parser = fu.ThinkingParser()
    results = []
    for text in steps:
        thinking, content = parser.add_content(text)
        results.append((thinking, content, parser.state))
    return results


# --- TestExtractThinking ----------------------------------------------------------------

@pytest.mark.parametrize("text, want_thinking, want_content", [
    ("<think> internal </think> world", "internal ", "world"),
    ("<think>a</think><think>b</think>c", "a", "<think>b</think>c"),
    ("no think", "", "no think"),
])
def test_extract_thinking_from_one_text(fu, text, want_thinking, want_content):
    assert fu.ThinkingParser().add_content(text) == (want_thinking, want_content)


# --- TestThinkingStreaming: each case is (input, thinking, content, state after) ----------

STREAMING_CASES = {
    "content without a thinking tag": [
        ("  abc", "", "  abc", "ThinkingDone"),
        # the buffer must be cleared when going to ThinkingDone, or the first step comes out twice
        ("def", "", "def", "ThinkingDone"),
    ],
    "content before a thinking tag nerfs the thinking tag": [
        ("  abc <think>def</think> ghi", "", "  abc <think>def</think> ghi", "ThinkingDone"),
    ],
    "building up a thinking tag partially": [
        ("  <th", "", "", "LookingForOpening"),
        ("in", "", "", "LookingForOpening"),
        ("k>a", "a", "", "Thinking"),
    ],
    "partial closing tag": [
        ("<think>abc</th", "abc", "", "Thinking"),
        ("ink>def", "", "def", "ThinkingDone"),
    ],
    "partial closing tag fakeout": [
        ("<think>abc</th", "abc", "", "Thinking"),
        ("ing>def", "</thing>def", "", "Thinking"),
        ("ghi</thi", "ghi", "", "Thinking"),
        ("nk>jkl", "", "jkl", "ThinkingDone"),
    ],
    "whitespace after thinking tag": [
        ("  <think>abc</think>\n\ndef", "abc", "def", "ThinkingDone"),
    ],
    "whitespace after thinking tag (incremental)": [
        ("  <think>abc</think>", "abc", "", "ThinkingDoneEatingWhitespace"),
        ("\n\ndef", "", "def", "ThinkingDone"),
    ],
    "whitespace after thinking tag with content and more whitespace": [
        ("  <think>abc</think>\n\ndef ", "abc", "def ", "ThinkingDone"),
        (" ghi", "", " ghi", "ThinkingDone"),
    ],
    "token by token": [
        ("<think>", "", "", "ThinkingStartedEatingWhitespace"),
        ("\n", "", "", "ThinkingStartedEatingWhitespace"),
        ("</think>", "", "", "ThinkingDoneEatingWhitespace"),
        ("\n\n", "", "", "ThinkingDoneEatingWhitespace"),
        ("Hi", "", "Hi", "ThinkingDone"),
        (" there", "", " there", "ThinkingDone"),
    ],
    "leading thinking whitespace": [
        ("  <think>   \t ", "", "", "ThinkingStartedEatingWhitespace"),
        ("  these are some ", "these are some ", "", "Thinking"),
        ("thoughts </think>  ", "thoughts ", "", "ThinkingDoneEatingWhitespace"),
        ("  more content", "", "more content", "ThinkingDone"),
    ],
}


@pytest.mark.parametrize("description", list(STREAMING_CASES), ids=list(STREAMING_CASES))
def test_thinking_streaming(fu, description):
    steps = STREAMING_CASES[description]
    got = run_steps(fu, [step[0] for step in steps])
    assert got == [(thinking, content, state) for _, thinking, content, state in steps]


# --- what the port had to get right beyond the Go cases -----------------------------------

def test_the_tags_are_case_sensitive(fu):
    # the code before issue #228 lowercased the token; Ollama does not (parser.go compares the tag bytes)
    assert fu.ThinkingParser().add_content("<THINK>a</THINK>b") == ("", "<THINK>a</THINK>b")
    parser = fu.ThinkingParser()
    assert parser.add_content("<think>a</THINK>b") == ("a</THINK>b", "")
    assert parser.state == "Thinking"


# Every character of Go's unicode.IsSpace, written out and not read from format_utils.GO_SPACE: a
# character missing there must fail here
GO_IS_SPACE = [
    "\t", "\n", "\v", "\f", "\r", " ", "\u0085", "\u00a0", "\u1680",
    "\u2000", "\u2001", "\u2002", "\u2003", "\u2004", "\u2005", "\u2006", "\u2007", "\u2008", "\u2009", "\u200a",
    "\u2028", "\u2029", "\u202f", "\u205f", "\u3000",
]


@pytest.mark.parametrize("space", GO_IS_SPACE, ids=[f"U+{ord(space):04X}" for space in GO_IS_SPACE])
def test_go_whitespace_is_trimmed_around_the_tags(fu, space):
    assert fu.ThinkingParser().add_content(f"{space}<think>{space}a</think>{space}b") == ("a", "b")


@pytest.mark.parametrize("separator", ["\x1c", "\x1d", "\x1e", "\x1f"])
def test_python_only_whitespace_is_not_trimmed(fu, separator):
    # str.isspace() holds U+001C..U+001F, Go's unicode.IsSpace does not: the text starts with one, so
    # it is content before any tag (nothing is trimmed, the tag is not an opening tag)
    text = f"{separator}<think>a</think>b"
    assert fu.ThinkingParser().add_content(text) == ("", text)


def test_a_closing_tag_split_in_every_place_is_found(fu):
    text = "<think>abc</think>def"
    for cut in range(1, len(text)):
        parser = fu.ThinkingParser()
        first = parser.add_content(text[:cut])
        second = parser.add_content(text[cut:])
        assert (first[0] + second[0], first[1] + second[1]) == ("abc", "def"), cut


def test_a_partial_closing_tag_is_held_back_not_sent(fu):
    parser = fu.ThinkingParser()
    assert parser.add_content("<think>abc</") == ("abc", "")
    assert parser.acc == "</"


def test_text_held_at_the_end_of_the_answer_is_never_returned(fu):
    # Ollama's done chunk adds no text: what the parser still holds is dropped
    parser = fu.ThinkingParser()
    assert parser.add_content("<think>abc</thi") == ("abc", "")
    assert parser.add_content("") == ("", "")
    only_space = fu.ThinkingParser()
    assert only_space.add_content("  \n") == ("", "")
    partial_opening = fu.ThinkingParser()
    assert partial_opening.add_content("<thi") == ("", "")


def test_a_closing_tag_alone_before_anything_is_content(fu):
    # no opening tag was seen (and none fed): the text is content, tags and all
    assert fu.ThinkingParser().add_content("</think>answer") == ("", "</think>answer")


def test_a_second_closing_tag_stays_in_the_content(fu):
    assert fu.ThinkingParser().add_content("<think>a</think>b</think>c") == ("a", "b</think>c")


def test_an_unknown_state_raises(fu):
    # parser.go panics: a new state without its branch must not send the text out as an answer
    parser = fu.ThinkingParser()
    parser.state = "bogus"
    with pytest.raises(RuntimeError, match="unknown think-tag parser state: 'bogus'"):
        parser.add_content("text")


# --- new_thinking_parser: the opening tag fed first --------------------------------------

def test_no_parser_with_thinking_off(fu):
    assert fu.new_thinking_parser(False, "<think>") is None
    assert fu.new_thinking_parser(None, "<think>") is None


@pytest.mark.parametrize("prompt", ["<|im_start|>assistant\n<think>\n", "x<think>", "x<think>  \n\t"])
def test_a_prompt_ending_with_the_opening_tag_starts_the_answer_as_thinking(fu, prompt):
    parser = fu.new_thinking_parser(True, prompt)
    assert parser.state == "ThinkingStartedEatingWhitespace"
    assert parser.add_content("abc</think>def") == ("abc", "def")


@pytest.mark.parametrize("prompt", ["<|im_start|>assistant\n", "<think>\n</think>\n\n", "<think> x", "", None])
def test_a_prompt_not_ending_with_the_opening_tag_waits_for_the_model_to_open(fu, prompt):
    parser = fu.new_thinking_parser(True, prompt)
    assert parser.state == "LookingForOpening"
    assert parser.add_content("<think>abc</think>def") == ("abc", "def")
