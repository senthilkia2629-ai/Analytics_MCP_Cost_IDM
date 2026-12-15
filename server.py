import argparse
import logging
from mcp.server import MCPServer

#from tools.calcrote import calcrote
#from tools.getdata import getdata
#from tools.scase import scase
from tools.semantic_tools import (
    answer_question,
    describe_entity,
    entities_resource,
    get_glossary,
    glossary_resource,
    list_entities,
    list_metrics,
    query,
    run_sql,
    search_semantics,
)

# Log to stderr instead of stdout so stdio transport stays clean
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

mcp = MCPServer(
    name="costidm5",
    instructions=(
        "You answer questions about Cost IDM - Integrated Data Model and the SQLite data product "
        "through a governed semantic layer.\n"
        "For semantic layer queries: (1) call list_entities or search_semantics to find "
        "the right entity; (2) call describe_entity for exact field names, metric definitions "
        "and caveats; (3) call query with a JSON spec of entity + metrics + dimensions + filters. "
        "Always prefer query over run_sql. Never invent metric names, never sum a column "
        "yourself when a metric exists, and always state the time range and filters you used."
    ),
)

# Register individual tools imported from tools/
#mcp.add_tool(scase)
#mcp.add_tool(getdata)
#mcp.add_tool(calcrote)

# Register semantic layer tools imported from tools/
mcp.add_tool(list_entities)
mcp.add_tool(describe_entity)
mcp.add_tool(list_metrics)
mcp.add_tool(search_semantics)
mcp.add_tool(get_glossary)
mcp.add_tool(query)
mcp.add_tool(run_sql)

# Register semantic layer resources and prompt
mcp.resource("semantic://glossary", name="glossary", mime_type="application/json")(
    glossary_resource
)
mcp.resource("semantic://entities", name="entities", mime_type="application/json")(
    entities_resource
)
mcp.prompt(
    name="answer_question",
    description="Template for answering a data question with the semantic layer.",
)(answer_question)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the mcp-costidm MCP server.")
    parser.add_argument(
        "--transport",
        choices=["streamable-http", "stdio"],
        default="streamable-http",
        help="MCP transport to use (default: streamable-http)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000)")
    args = parser.parse_args()

    if args.transport == "streamable-http":
        mcp.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")
