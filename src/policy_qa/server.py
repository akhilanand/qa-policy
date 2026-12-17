"""MCP server: three read-only tools over the policy graph. Run it with `policy-qa serve`."""

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

from .graph import PolicyGraph

INSTRUCTIONS = "Read-only access to Larkfield's policies and the systems they apply to."


def build_server(graph: PolicyGraph) -> MCPServer:
    server = MCPServer("policy-qa", instructions=INSTRUCTIONS)
    read_only = ToolAnnotations(read_only_hint=True)

    @server.tool(annotations=read_only)
    def search_policies(query: str, limit: int = 5) -> dict:
        """Search the text of every policy section by keyword and return the best matches.

        Start here for questions about what a rule says. Each match has a section_id such as
        AC-01.3, which is the id to cite. This is keyword search, so use the words a policy
        would use and search again with synonyms if the first results miss. limit is 1 to 10.
        """
        return {"matches": graph.search(query, max(1, min(limit, 10)))}

    @server.tool(annotations=read_only)
    def get_policy(policy_id: str) -> dict:
        """Return one whole policy: owner, version, effective date, sections and references.

        Use it when a search result needs its surrounding sections, or to follow a reference
        from one policy to another. policy_id looks like AC-01.
        """
        policy = graph.policy(policy_id)
        if policy is None:
            raise ToolError(f"No policy {policy_id!r}. Use search_policies to find its id.")
        return policy

    @server.tool(annotations=read_only)
    def get_system(system: str | None = None) -> dict:
        """Look up a system: its owner, data class, dependencies, and the policies on it.

        Use it whenever a question names a system or asks which systems or owners are affected.
        Each policy comes with the reason it applies: the policy names the system, or the system
        holds a class of data the policy covers. Text search cannot find the second kind.
        dependents are the systems that stop working without this one. system is an id or a full
        name; leave it out to list every system with its owner and data class.
        """
        if not system:
            return {"systems": graph.systems()}
        found = graph.system(system)
        if found is None:
            known = ", ".join(f"{s['system_id']} ({s['name']})" for s in graph.systems())
            raise ToolError(f"No system {system!r}. Known systems: {known}")
        return found

    return server


def main() -> None:
    with PolicyGraph.from_env() as graph:
        build_server(graph).run("stdio")


if __name__ == "__main__":
    main()
