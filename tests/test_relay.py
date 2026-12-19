"""Tests for relay.py -- pure stdlib marker/content/projection logic."""

from copy import deepcopy

import pytest

import relay

MARKER_PREFIX = "[[hermes-tool-image-relay:"
MARKER_SUFFIX = "]]"
SYNTHETIC_USER_TEXT = "Image(s) below were attached automatically from a tool result, not uploaded by the user:"


def marker(image_id: str) -> str:
    return f"{MARKER_PREFIX}{image_id}{MARKER_SUFFIX}"


def image_part(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


def make_lookup(mapping, calls=None):
    def lookup(image_id):
        if calls is not None:
            calls.append(image_id)
        return mapping.get(image_id)

    return lookup


# --- constants -------------------------------------------------------------


def test_constants_exact_values():
    assert relay.MARKER_PREFIX == "[[hermes-tool-image-relay:"
    assert relay.MARKER_SUFFIX == "]]"
    assert relay.SYNTHETIC_USER_TEXT == "Image(s) below were attached automatically from a tool result, not uploaded by the user:"
    assert relay.IMAGE_ID_RE == r"^[A-Za-z0-9_-]{1,80}$"


# --- make_marker -----------------------------------------------------------


def test_make_marker():
    assert relay.make_marker("abc") == "[[hermes-tool-image-relay:abc]]"
    assert relay.make_marker("AbZ09_-") == "[[hermes-tool-image-relay:AbZ09_-]]"
    assert relay.make_marker("a" * 80) == MARKER_PREFIX + "a" * 80 + MARKER_SUFFIX


# --- find_markers ----------------------------------------------------------


def test_find_markers_empty_text():
    assert relay.find_markers("") == []
    assert relay.find_markers("no markers here") == []


def test_find_markers_single_and_order_of_appearance():
    text = "start " + marker("one") + " middle " + marker("two") + " end"
    assert relay.find_markers(text) == ["one", "two"]


def test_find_markers_keeps_duplicates():
    text = marker("dup") + " x " + marker("other") + " y " + marker("dup")
    assert relay.find_markers(text) == ["dup", "other", "dup"]
    assert relay.find_markers(marker("same") + marker("same")) == ["same", "same"]


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "bad!id",
        "bad id",
        "bad.id",
        "bad/id",
        "bad:id",
        "äbc",
    ],
)
def test_find_markers_ignores_malformed_ids(bad_id):
    assert relay.find_markers(marker(bad_id)) == []


def test_find_markers_id_length_bounds():
    assert relay.find_markers(marker("a")) == ["a"]
    assert relay.find_markers(marker("a" * 80)) == ["a" * 80]
    assert relay.find_markers(marker("a" * 81)) == []


def test_find_markers_malformed_marker_between_valid_ones():
    text = marker("bad!id") + " " + marker("ok1") + " " + marker("ok2")
    assert relay.find_markers(text) == ["ok1", "ok2"]


def test_find_markers_prefix_without_suffix_is_not_a_marker():
    text = MARKER_PREFIX + "abc"
    assert relay.find_markers(text) == []
    assert relay.find_markers("x " + MARKER_PREFIX + "abc " + marker("real")) == ["real"]


# --- clean_tool_text -------------------------------------------------------


def test_clean_tool_text_without_marker_is_exact_unchanged():
    text = "  plain output\n no markers here  "
    assert relay.clean_tool_text(text) == text
    assert relay.clean_tool_text("") == ""


def test_clean_tool_text_malformed_marker_is_left_unchanged():
    text = "  start [[hermes-tool-image-relay:bad!]] end  "
    assert relay.clean_tool_text(text) == text


def test_clean_tool_text_removes_single_marker_and_strips():
    assert relay.clean_tool_text("  " + marker("abc") + " hello  ") == "hello"
    assert relay.clean_tool_text(marker("abc") + " hello") == "hello"
    assert relay.clean_tool_text("hello " + marker("abc")) == "hello"
    assert relay.clean_tool_text("  " + marker("abc") + "  ") == ""


def test_clean_tool_text_removes_all_marker_occurrences():
    text = "  " + marker("a") + "\n" + marker("b") + "  middle " + marker("a") + "  "
    assert relay.clean_tool_text(text) == "middle"


def test_clean_tool_text_removes_marker_keeping_surrounding_text():
    text = "before " + marker("x") + " middle " + marker("y") + " after"
    assert relay.clean_tool_text(text) == "before  middle  after"


# --- split_content ---------------------------------------------------------


def test_split_content_str():
    assert relay.split_content("hello") == ("hello", [])
    assert relay.split_content("") == ("", [])
    assert relay.split_content("  spaced \n") == ("  spaced \n", [])


def test_split_content_none_and_other_types():
    assert relay.split_content(None) == ("", [])
    assert relay.split_content(42) == ("", [])
    assert relay.split_content({"type": "text", "text": "x"}) == ("", [])
    assert relay.split_content(("a",)) == ("", [])


def test_split_content_list_text_and_images():
    img1 = image_part("u1")
    img2 = {"type": "image_url", "image_url": {"url": "u2"}, "extra": "kept"}
    content = [
        {"type": "text", "text": "first"},
        img1,
        {"type": "text", "text": "second"},
        {"type": "input_audio", "input_audio": {}},
        img2,
        {"text": "no type"},
        {"type": "text", "text": 123},
        {"type": "text"},
    ]
    text, images = relay.split_content(content)
    assert text == "first\nsecond"
    assert images == [img1, img2]
    assert images[0] is not img1
    assert images[1] is not img2
    assert images[1]["extra"] == "kept"
    # shallow copies: nested values shared
    assert images[1]["image_url"] is img2["image_url"]


def test_split_content_list_images_only_and_empty_list():
    img = image_part("u1")
    text, images = relay.split_content([img])
    assert text == ""
    assert images == [img]
    assert relay.split_content([]) == ("", [])


# --- build_synthetic_user_message -----------------------------------------


def test_build_synthetic_user_message_exact_shape_and_order():
    imgs = [image_part("u1"), image_part("u2")]
    msg = relay.build_synthetic_user_message(imgs)
    assert msg == {
        "role": "user",
        "content": [
            {"type": "text", "text": SYNTHETIC_USER_TEXT},
            {"type": "image_url", "image_url": {"url": "u1"}},
            {"type": "image_url", "image_url": {"url": "u2"}},
        ],
    }
    assert list(msg.keys()) == ["role", "content"]
    assert list(msg["content"][0].keys()) == ["type", "text"]
    assert msg["content"][0] == {"type": "text", "text": "Image(s) below were attached automatically from a tool result, not uploaded by the user:"}
    assert msg["content"][1:] == imgs


def test_build_synthetic_user_message_empty_raises_value_error():
    with pytest.raises(ValueError):
        relay.build_synthetic_user_message([])


# --- project_messages ------------------------------------------------------


def test_project_messages_empty_list():
    calls = []
    assert relay.project_messages([], make_lookup({}, calls)) == []
    assert calls == []


def test_project_messages_passthrough_when_nothing_to_do():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "tool", "content": "  plain tool output  "},
    ]
    calls = []
    result = relay.project_messages(msgs, make_lookup({}, calls))
    assert result == msgs
    assert calls == []


def test_project_messages_tool_list_text_parts_without_images_untouched():
    content = [
        {"type": "text", "text": "part one"},
        {"type": "text", "text": "part two"},
    ]
    msgs = [{"role": "tool", "content": content}]
    result = relay.project_messages(msgs, make_lookup({}))
    assert result == msgs
    assert result[0]["content"] == content


def test_project_messages_does_not_mutate_input():
    tool_content = [
        {"type": "text", "text": "look " + marker("img1")},
        image_part("inline-1"),
    ]
    msgs = [
        {"role": "user", "content": "question"},
        {"role": "tool", "content": tool_content},
        {"role": "assistant", "content": "answer"},
    ]
    snapshot = deepcopy(msgs)
    result = relay.project_messages(
        msgs, make_lookup({"img1": "data:image/png;base64,A"})
    )
    assert msgs == snapshot
    assert result != msgs


def test_project_messages_output_is_isolated_from_input():
    msgs = [
        {"role": "user", "content": "question"},
        {"role": "tool", "content": marker("img1")},
    ]
    result = relay.project_messages(
        msgs, make_lookup({"img1": "data:image/png;base64,A"})
    )
    result[0]["content"] = "mutated"
    assert msgs[0]["content"] == "question"


def test_project_messages_single_marker_lookup_hit():
    url = "data:image/png;base64,AAAA"
    msgs = [
        {"role": "user", "content": "question"},
        {"role": "tool", "content": "see this " + marker("img1")},
        {"role": "assistant", "content": "answer"},
    ]
    calls = []
    result = relay.project_messages(msgs, make_lookup({"img1": url}, calls))

    assert [m["role"] for m in result] == ["user", "tool", "user", "assistant"]
    assert calls == ["img1"]
    assert result[1]["content"] == "see this"
    assert result[2] == {
        "role": "user",
        "content": [
            {"type": "text", "text": SYNTHETIC_USER_TEXT},
            image_part(url),
        ],
    }
    assert result[3] == {"role": "assistant", "content": "answer"}


@pytest.mark.parametrize("lookup_value", [None, ""])
def test_project_messages_marker_lookup_miss_becomes_unavailable_text(lookup_value):
    msgs = [
        {"role": "user", "content": "q"},
        {"role": "tool", "content": "before " + marker("gone") + " after"},
        {"role": "assistant", "content": "a"},
    ]
    result = relay.project_messages(msgs, make_lookup({"gone": lookup_value}))

    assert [m["role"] for m in result] == ["user", "tool", "assistant"]
    assert result[1]["content"] == "before [image unavailable] after"


def test_project_messages_lookup_miss_adds_no_synthetic_message():
    msgs = [{"role": "tool", "content": "x " + marker("gone")}]
    result = relay.project_messages(msgs, make_lookup({}))
    assert result == [{"role": "tool", "content": "x [image unavailable]"}]


def test_project_messages_mixed_hit_and_miss_markers():
    hit_url = "data:image/png;base64,HIT"
    content = marker("miss1") + marker("hit") + marker("miss2") + " done"
    msgs = [
        {"role": "tool", "content": content},
        {"role": "assistant", "content": "ok"},
    ]
    calls = []
    lookup_map = {"miss1": None, "hit": hit_url, "miss2": None}
    result = relay.project_messages(msgs, make_lookup(lookup_map, calls))

    assert calls == ["miss1", "hit", "miss2"]
    assert [m["role"] for m in result] == ["tool", "user", "assistant"]
    assert result[0]["content"] == "[image unavailable][image unavailable] done"
    assert result[1]["content"] == [
        {"type": "text", "text": SYNTHETIC_USER_TEXT},
        image_part(hit_url),
    ]


def test_project_messages_duplicate_markers_keep_all_occurrences():
    content = marker("a") + " " + marker("b") + " " + marker("a")
    msgs = [{"role": "tool", "content": content}]
    calls = []
    lookup_map = {"a": "data:a", "b": "data:b"}
    result = relay.project_messages(msgs, make_lookup(lookup_map, calls))

    assert calls == ["a", "b", "a"]
    assert [m["role"] for m in result] == ["tool", "user"]
    assert result[0]["content"] == ""
    assert result[1]["content"] == [
        {"type": "text", "text": SYNTHETIC_USER_TEXT},
        image_part("data:a"),
        image_part("data:b"),
        image_part("data:a"),
    ]


def test_project_messages_marker_images_precede_inline_images():
    content = [
        {"type": "text", "text": "look " + marker("m1")},
        image_part("inline1"),
        image_part("inline2"),
    ]
    msgs = [{"role": "tool", "content": content}, {"role": "assistant", "content": "a"}]
    result = relay.project_messages(msgs, make_lookup({"m1": "data:m1"}))

    assert [m["role"] for m in result] == ["tool", "user", "assistant"]
    assert result[0]["content"] == "look"
    assert result[1]["content"] == [
        {"type": "text", "text": SYNTHETIC_USER_TEXT},
        image_part("data:m1"),
        image_part("inline1"),
        image_part("inline2"),
    ]


def test_project_messages_inline_images_without_markers():
    content = [{"type": "text", "text": "look here"}, image_part("inline1")]
    msgs = [{"role": "tool", "content": content}, {"role": "assistant", "content": "a"}]
    calls = []
    result = relay.project_messages(msgs, make_lookup({}, calls))

    assert calls == []
    assert [m["role"] for m in result] == ["tool", "user", "assistant"]
    assert result[0]["content"] == "look here"
    assert result[1]["content"] == [
        {"type": "text", "text": SYNTHETIC_USER_TEXT},
        image_part("inline1"),
    ]


def test_project_messages_contiguous_tool_run_gets_one_synthetic_message():
    tool2_content = [
        {"type": "text", "text": "t2 " + marker("m2")},
        image_part("inline2"),
    ]
    msgs = [
        {"role": "user", "content": "u"},
        {"role": "tool", "content": "t1 " + marker("m1")},
        {"role": "tool", "content": tool2_content},
        {"role": "tool", "content": "t3 plain"},
        {"role": "assistant", "content": "a"},
    ]
    lookup_map = {"m1": "data:m1", "m2": "data:m2"}
    result = relay.project_messages(msgs, make_lookup(lookup_map))

    assert [m["role"] for m in result] == [
        "user",
        "tool",
        "tool",
        "tool",
        "user",
        "assistant",
    ]
    assert result[1]["content"] == "t1"
    assert result[2]["content"] == "t2"
    assert result[3]["content"] == "t3 plain"
    assert result[4]["content"] == [
        {"type": "text", "text": SYNTHETIC_USER_TEXT},
        image_part("data:m1"),
        image_part("data:m2"),
        image_part("inline2"),
    ]


def test_project_messages_two_tool_runs_separated_by_assistant_gets_two_synthetic_messages():
    msgs = [
        {"role": "user", "content": "u"},
        {"role": "tool", "content": marker("a")},
        {"role": "assistant", "content": "between"},
        {"role": "tool", "content": marker("b")},
        {"role": "user", "content": "next"},
    ]
    result = relay.project_messages(
        msgs, make_lookup({"a": "data:a", "b": "data:b"})
    )

    assert [m["role"] for m in result] == [
        "user",
        "tool",
        "user",
        "assistant",
        "tool",
        "user",
    ]
    assert result[2]["content"] == [
        {"type": "text", "text": SYNTHETIC_USER_TEXT},
        image_part("data:a"),
    ]
    assert result[3]["content"] == "between"
    # the following user message absorbs the image (no two consecutive user rows)
    assert result[5]["content"] == [
        {"type": "text", "text": "next"},
        {"type": "text", "text": SYNTHETIC_USER_TEXT},
        image_part("data:b"),
    ]
    synthetic_messages = [
        m for m in result if m["role"] == "user" and isinstance(m["content"], list)
    ]
    assert len(synthetic_messages) == 2


def test_project_messages_trailing_tool_run_appends_synthetic_at_end():
    msgs = [
        {"role": "user", "content": "u"},
        {"role": "tool", "content": "t " + marker("m")},
    ]
    result = relay.project_messages(msgs, make_lookup({"m": "data:m"}))

    assert [m["role"] for m in result] == ["user", "tool", "user"]
    assert result[1]["content"] == "t"
    assert result[2]["content"] == [
        {"type": "text", "text": SYNTHETIC_USER_TEXT},
        image_part("data:m"),
    ]


def test_project_messages_trailing_multi_tool_run_single_synthetic_at_end():
    msgs = [
        {"role": "tool", "content": marker("a")},
        {"role": "tool", "content": marker("b")},
        {"role": "tool", "content": "plain"},
    ]
    result = relay.project_messages(
        msgs, make_lookup({"a": "data:a", "b": "data:b"})
    )

    assert [m["role"] for m in result] == ["tool", "tool", "tool", "user"]
    assert result[2]["content"] == "plain"
    assert result[3]["content"] == [
        {"type": "text", "text": SYNTHETIC_USER_TEXT},
        image_part("data:a"),
        image_part("data:b"),
    ]


def test_project_messages_pending_resets_between_runs_without_leaking_images():
    msgs = [
        {"role": "tool", "content": marker("first")},
        {"role": "assistant", "content": "ok"},
        {"role": "tool", "content": "no images here"},
    ]
    result = relay.project_messages(msgs, make_lookup({"first": "data:first"}))

    assert [m["role"] for m in result] == ["tool", "user", "assistant", "tool"]
    assert result[1]["content"][1:] == [image_part("data:first")]
    assert result[3]["content"] == "no images here"


def test_project_messages_is_deterministic():
    msgs = [
        {"role": "user", "content": "u"},
        {
            "role": "tool",
            "content": [
                {"type": "text", "text": "t " + marker("m")},
                image_part("inline"),
            ],
        },
        {"role": "assistant", "content": "a"},
        {"role": "tool", "content": marker("miss")},
    ]
    lookup_map = {"m": "data:m"}
    snapshot = deepcopy(msgs)
    first = relay.project_messages(msgs, make_lookup(lookup_map))
    second = relay.project_messages(msgs, make_lookup(lookup_map))
    assert first == second
    assert msgs == snapshot


# --- should_project --------------------------------------------------------


@pytest.mark.parametrize(
    "supports_vision,rejects_tool_images,enabled,expected",
    [
        (True, True, True, True),
        (True, True, False, False),
        (True, False, True, False),
        (True, False, False, False),
        (False, True, True, False),
        (False, True, False, False),
        (False, False, True, False),
        (False, False, False, False),
    ],
)
def test_should_project_truth_table(
    supports_vision, rejects_tool_images, enabled, expected
):
    assert relay.should_project(supports_vision, rejects_tool_images, enabled) is expected


def test_should_project_default_enabled():
    assert relay.should_project(True, True) is True
    assert relay.should_project(True, False) is False
    assert relay.should_project(False, True) is False
    assert relay.should_project(False, False) is False


# --- has_tool_images -------------------------------------------------------


def test_has_tool_images_str_marker():
    msgs = [{"role": "tool", "content": "see " + marker("m1")}]
    assert relay.has_tool_images(msgs) is True


def test_has_tool_images_list_text_part_marker():
    content = [{"type": "text", "text": "see " + marker("m1")}]
    msgs = [{"role": "tool", "content": content}]
    assert relay.has_tool_images(msgs) is True


def test_has_tool_images_inline_image_part():
    content = [{"type": "text", "text": "x"}, image_part("inline")]
    msgs = [{"role": "tool", "content": content}]
    assert relay.has_tool_images(msgs) is True


def test_has_tool_images_false_cases():
    msgs = [
        {"role": "user", "content": marker("m1")},
        {"role": "assistant", "content": "no"},
        {"role": "tool", "content": "plain"},
        {"role": "tool", "content": [{"type": "text", "text": "plain list"}]},
    ]
    assert relay.has_tool_images(msgs) is False
    assert relay.has_tool_images([]) is False


# --- merge into a following user message -----------------------------------


def test_project_messages_merges_into_following_user_message():
    msgs = [
        {"role": "tool", "content": marker("m")},
        {"role": "user", "content": "next"},
    ]
    result = relay.project_messages(msgs, make_lookup({"m": "data:m"}))

    assert [m["role"] for m in result] == ["tool", "user"]
    assert result[0]["content"] == ""
    assert result[1]["content"] == [
        {"type": "text", "text": "next"},
        {"type": "text", "text": SYNTHETIC_USER_TEXT},
        image_part("data:m"),
    ]


def test_project_messages_merges_into_following_user_list_content():
    msgs = [
        {"role": "tool", "content": marker("m")},
        {"role": "user", "content": [{"type": "text", "text": "next"}]},
    ]
    result = relay.project_messages(msgs, make_lookup({"m": "data:m"}))

    assert [m["role"] for m in result] == ["tool", "user"]
    assert result[1]["content"] == [
        {"type": "text", "text": "next"},
        {"type": "text", "text": SYNTHETIC_USER_TEXT},
        image_part("data:m"),
    ]


def test_project_messages_following_user_unchanged_without_pending():
    msgs = [
        {"role": "tool", "content": "plain"},
        {"role": "user", "content": "next"},
    ]
    result = relay.project_messages(msgs, make_lookup({}))
    assert result == msgs


# --- neutralize_tool_markers ----------------------------------------------


def test_neutralize_tool_markers_str_and_list():
    msgs = [
        {"role": "user", "content": "keep " + marker("u")},
        {"role": "tool", "content": "before " + marker("a") + " after"},
        {"role": "tool", "content": [{"type": "text", "text": "x " + marker("b")}]},
    ]
    snapshot = deepcopy(msgs)
    result = relay.neutralize_tool_markers(msgs)

    assert msgs == snapshot
    assert result[0] == msgs[0]  # user message untouched
    assert result[1]["content"] == "before [image unavailable] after"
    assert result[2]["content"] == [{"type": "text", "text": "x [image unavailable]"}]


def test_neutralize_tool_markers_no_markers_is_equal_copy():
    msgs = [{"role": "tool", "content": "plain"}]
    result = relay.neutralize_tool_markers(msgs)
    assert result == msgs
    assert result[0] is not msgs[0]


# --- deep marker scan / scrub (non-chat wires: anthropic blocks, codex input) -----


def test_has_markers_deep_finds_markers_in_any_shape():
    m = marker("abc")
    assert relay.has_markers_deep("x " + m) is True
    assert relay.has_markers_deep({"role": "user", "content": [{"type": "tool_result", "content": "x " + m}]}) is True
    assert relay.has_markers_deep([{"role": "assistant", "content": [{"type": "text", "text": m}]}]) is True
    assert relay.has_markers_deep({"input": [{"type": "function_call_output", "output": "x " + m}]}) is True
    assert relay.has_markers_deep({"total": 3, "ok": True, "none": None}) is False
    assert relay.has_markers_deep([]) is False
    assert relay.has_markers_deep("plain [[not-a-marker]]") is False


def test_neutralize_markers_deep_scrubs_all_strings_without_mutating():
    m = marker("abc")
    obj = {
        "messages": [
            {"role": "user", "content": [{"type": "tool_result", "content": "a " + m + " b"}]},
        ],
        "n": 2,
        "flag": True,
        "nil": None,
    }
    snapshot = deepcopy(obj)
    out = relay.neutralize_markers_deep(obj)

    assert obj == snapshot
    assert out["messages"][0]["content"][0]["content"] == "a [image unavailable] b"
    assert out["n"] == 2 and out["flag"] is True and out["nil"] is None


def test_neutralize_markers_deep_keeps_plain_strings_exact():
    obj = {"a": "plain text", "b": ["no markers here", 5]}
    out = relay.neutralize_markers_deep(obj)
    assert out == obj
    assert out is not obj


# --- prompt-cache prefix stability ------------------------------------------


def test_projection_prefix_is_stable_as_history_grows_turn_by_turn():
    """An append-only history must project to the same leading messages on every later turn."""
    lookup = make_lookup({"a": "data:a", "b": "data:b"})
    history = [{"role": "user", "content": "hello"}]
    projections = [relay.project_messages(history, lookup)]

    steps = [
        [{"role": "assistant", "content": "let me look"}],
        [{"role": "tool", "content": '{"image_loaded": true}\n' + marker("a")}],
        [{"role": "assistant", "content": "I see it"}],
        [{"role": "tool", "content": '{"image_loaded": true}\n' + marker("b")}],
        [{"role": "assistant", "content": "done"}],
        [{"role": "user", "content": "next"}],
    ]
    for extra in steps:
        history = history + extra
        proj = relay.project_messages(history, lookup)
        prev = projections[-1]
        assert proj[: len(prev)] == prev
        projections.append(proj)

    # same history → byte-identical output on repeat
    assert relay.project_messages(history, lookup) == projections[-1]


def test_projection_is_deterministic_across_calls_and_order():
    msgs = [
        {"role": "user", "content": "q"},
        {"role": "tool", "content": "p\n" + marker("a")},
        {"role": "assistant", "content": "a"},
    ]
    lookup = make_lookup({"a": "data:a"})
    first = relay.project_messages(msgs, lookup)
    second = relay.project_messages(deepcopy(msgs), lookup)
    assert first == second
    # rebuilding the lookup mapping (fresh dict / function) gives the same bytes
    third = relay.project_messages(msgs, make_lookup({"a": "data:a"}))
    assert third == first
