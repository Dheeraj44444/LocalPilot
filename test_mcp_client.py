
import asyncio

from mcp import Client


async def main():
    async with Client("http://127.0.0.1:8001/mcp") as client:
        tools = await client.list_tools()

        print("Available MCP tools:")
        for tool in tools.tools:
            print(f"- {tool.name}: {tool.description}")

        print("\nCalling list_tasks...")
        result = await client.call_tool(
            "list_tasks",
            {"limit": 10},
        )

        print(result)


if __name__ == "__main__":
    asyncio.run(main())
