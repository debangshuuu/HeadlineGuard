"""Tests for headlineguard.tools.toolbox."""

import pytest

from headlineguard.tools.toolbox import ToolBox, get_tool_schemas


def test_schemas_define_all_four_tools_and_return_fresh_copies():
    schemas = get_tool_schemas()
    names = [s["function"]["name"] for s in schemas]
    assert names == [
        "lookup_listing",
        "memory_lookup",
        "search_web",
        "fetch_article",
    ]
    for schema in schemas:
        assert schema["type"] == "function"
        params = schema["function"]["parameters"]
        assert params["type"] == "object"
        assert len(params["required"]) == 1

    schemas[0]["function"]["name"] = "mutated"
    assert ToolBox().schemas()[0]["function"]["name"] == "lookup_listing"


def test_toolbox_dispatches_and_records_summary_and_cache_hit():
    box = ToolBox(
        {
            "lookup_listing": lambda args: {
                "matches": [{"symbol": "INFY", "company_name": "Infosys Limited", "exchange": "NSE"}],
                "_cache_hit": True,
            },
            "search_web": lambda args: {
                "results": [{"title": "A", "url": "https://a.test", "snippet": "S"}]
            },
        }
    )

    payload, record = box.call("lookup_listing", {"query": "Infosys"}, step=1)
    assert "_cache_hit" not in payload
    assert len(payload["matches"]) == 1
    assert record.step == 1
    assert record.tool == "lookup_listing"
    assert record.ok is True
    assert record.cache_hit is True
    assert record.result_summary == "1 match(es)"
    assert record.duration_ms >= 0

    search_payload, search_record = box.call("search_web", {"query": "Infosys"}, step=2)
    assert len(search_payload["results"]) == 1
    assert search_record.ok is True
    assert search_record.cache_hit is False
    assert search_record.result_summary == "1 result(s)"


def test_toolbox_handles_unknown_unconfigured_and_invalid_args():
    box = ToolBox({"lookup_listing": lambda args: {"matches": []}})

    payload, record = box.call("unknown_tool", {"query": "x"}, step=1)
    assert record.ok is False
    assert "Unknown tool" in payload["error"]

    payload, record = box.call("search_web", {"query": "x"}, step=2)
    assert record.ok is False
    assert "not configured" in payload["error"]

    payload, record = box.call("lookup_listing", None, step=3)
    assert record.ok is False
    assert "JSON object" in payload["error"]

    payload, record = box.call("lookup_listing", {"query": "   "}, step=4)
    assert record.ok is False
    assert "non-empty string 'query'" in payload["error"]


def test_toolbox_catches_handler_exceptions_and_fetch_failures():
    def boom(_args):
        raise RuntimeError("network timeout")

    box = ToolBox(
        {
            "search_web": boom,
            "fetch_article": lambda args: {"url": args["url"], "ok": False, "error": "404"},
        }
    )

    payload, record = box.call("search_web", {"query": "test"}, step=1)
    assert record.ok is False
    assert payload == {"error": "network timeout"}
    assert "network timeout" in record.result_summary

    fetch_payload, fetch_record = box.call(
        "fetch_article", {"url": "https://example.com"}, step=2
    )
    assert fetch_payload["ok"] is False
    assert fetch_record.ok is False
    assert "404" in fetch_record.result_summary


def test_toolbox_register_rejects_unknown_tool():
    box = ToolBox()
    with pytest.raises(ValueError, match="Unknown tool"):
        box.register("not_a_tool", lambda args: {})


def test_toolbox_preserves_reused_handler_result_cache_hit():
    shared = {"matches": [], "_cache_hit": True}
    box = ToolBox({"lookup_listing": lambda _args: shared})

    first_payload, first_record = box.call("lookup_listing", {"query": "Infosys"}, step=1)
    second_payload, second_record = box.call("lookup_listing", {"query": "Infosys"}, step=2)

    assert first_record.cache_hit is True
    assert second_record.cache_hit is True
    assert "_cache_hit" not in first_payload
    assert "_cache_hit" not in second_payload
    assert shared["_cache_hit"] is True


def test_toolbox_rejects_unexpected_keys_without_invoking_handler():
    called = False

    def handler(_args):
        nonlocal called
        called = True
        return {"matches": []}

    box = ToolBox({"lookup_listing": handler})
    payload, record = box.call(
        "lookup_listing", {"query": "Infosys", "extra": True}, step=1
    )

    assert called is False
    assert record.ok is False
    assert "unexpected argument" in payload["error"]
    assert "extra" in payload["error"]
