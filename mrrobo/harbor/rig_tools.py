"""Stdio MCP server. Only the Harbor adapter can run commands in the guest."""

import base64
import json
import socket
import sys

try:
    from mcp.server.mcpserver import Image, MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer
    from mcp.server.fastmcp import Image

server = MCPServer("rig")


def request(kind, value):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect(sys.argv[1])
        sock.sendall(json.dumps([kind, value]).encode() + b"\n")
        response = json.loads(sock.makefile("rb").readline())
        if "error" in response:
            raise ValueError(response["error"])
        return response["output"]


@server.tool()
def shell(command: str) -> str:
    """Run a shell command in the robot container. Files persist across calls."""
    return request("shell", command)


@server.tool()
def view_image(path: str) -> Image:
    """View a JPEG or PNG saved in the robot container."""
    data = base64.b64decode(request("image", path), validate=True)
    return Image(data=data, format="png" if data.startswith(b"\x89PNG") else "jpeg")


if __name__ == "__main__":
    server.run()
