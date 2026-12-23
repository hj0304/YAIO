"""YAIO MCP 서버: Claude Desktop, Claude Code 같은 MCP 클라이언트가 YAIO의 도구를 직접 부르게 한다.

    python -m yaio.mcp_server      # 표준 입출력(stdio)으로 뜬다. 클라이언트 설정에 이 명령을 적는다

도구는 Agent와 API 서버가 쓰는 yaio/tools.py의 함수 그대로다. 함수의 인자와 설명글이 도구 설명이 된다.
"""
from mcp.server.mcpserver import MCPServer  # mcp 2.x. 1.x에서는 FastMCP였다

from . import tools

mcp = MCPServer("yaio", instructions="KBO FA 계약 판정, FA 시장 거품 지수, 다음 시즌 순위 예측, 보상선수·행선지 예측, 선수 가치, "
              "KBO 규정집·기록류(가이드북·레코드북·연감)·2026 배번부 검색, 루머 트래커와 언론사 적중률 분석 도구다. "
              "숫자는 YAIO 모델이 미리 계산한 값이며 도구 결과의 '출처'와 '설명'을 함께 전한다.")
for _function in tools.TOOLS:
    mcp.tool()(_function)

if __name__ == "__main__":
    mcp.run()
