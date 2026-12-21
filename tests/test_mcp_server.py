"""MCP 서버 테스트. 도구가 모두 등록되고, MCP 호출로 도구 결과가 나오는지 확인한다."""
import asyncio
import json

import pytest

pytest.importorskip("mcp")
from yaio import mcp_server, tools


def test_mcp_server_lists_and_calls_tools(processed, monkeypatch):
    monkeypatch.setattr(tools, "DIR", processed)
    tools._cache.clear()
    listed = asyncio.run(mcp_server.mcp.list_tools())
    assert [tool.name for tool in listed] == [function.__name__ for function in tools.TOOLS]
    by_name = {tool.name: tool for tool in listed}
    assert by_name["fa_contract"].input_schema["required"] == ["player"] and "오버페이" in by_name["fa_contract"].description
    result = asyncio.run(mcp_server.mcp.call_tool("standings", {"team": "나"}))
    assert [row["구단"] for row in json.loads(result.content[0].text)["구단"]] == ["나"]
