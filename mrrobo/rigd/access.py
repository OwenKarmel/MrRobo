"""Rigd dispatch authority. The listener is selected by the server, never by the client."""

from types import MappingProxyType

# Keep the target as part of the key. Only a canonical *value* can reach the
# episode owner. The verifier checks this same table, including the default deny.
ROUTES = MappingProxyType(
    {
        (listener, method, path, authenticated): path
        for listener, endpoints in {
            "tcp": (("GET", "/health"),),
            "collector": (("POST", "/end"), ("GET", "/result")),
            "operator": (
                ("POST", "/end"),
                ("GET", "/result"),
                ("GET", "/log"),
                ("GET", "/safety"),
                ("POST", "/reset"),
                ("POST", "/judge"),
                ("POST", "/park"),
                ("POST", "/hold"),
                ("POST", "/cancel"),
                ("POST", "/release"),
                ("POST", "/estop"),
            ),
        }.items()
        for method, path in endpoints
        for authenticated in (False, True)
        if listener != "operator" or authenticated
    }
)
authorize = ROUTES.get
