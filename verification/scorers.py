"""Extract possible verifier file operations from the two small generated scripts.

This accepts a deliberately small Python syntax with literal paths and ordinary
JSON values. It traverses inactive branches as well. Never run the task script
during extraction.
"""

import ast
from pathlib import Path

from mrrobo.harbor.isolation import require

# Match the entire shell layer, including quoted here-document delimiters.
_SHELL = "#!/bin/sh\nset -eu\npython3 -I -S - <<'{}'\n"
_IMPORTS = {"inspect": "import json\nfrom pathlib import Path\n", "rig": "import json, math, pathlib\n"}
_NODES = (
    ast.Assign, ast.BoolOp, ast.Compare, ast.Constant, ast.Dict, ast.Expr, ast.For,
    ast.GeneratorExp, ast.If, ast.Raise, ast.Subscript, ast.Tuple, ast.UnaryOp,
    ast.With, ast.comprehension, ast.withitem, ast.And, ast.Or, ast.Not, ast.Eq,
    ast.NotEq, ast.Lt, ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.Load, ast.Store,
)
_LOCALS = {
    "backend", "task", "result", "seconds", "log", "first", "last", "line",
    "key", "reward", "outcome", "rewards",
}
_CALLS = {
    "ValueError", "any", "float", "isinstance", "json.dumps", "json.loads",
    "math.isfinite", "next", "outcome.get", "print", "result.get", "type",
}
_COMPONENTS = {
    "inspect-export", "rig-export", "logs", "artifacts", "agent", "verifier",
    "result.json", "reward.json", "episode.jsonl",
}


def _literal(node):
    require(isinstance(node, ast.Constant) and type(node.value) is str, "expected literal verifier path")
    return node.value


def _path(node):
    require(isinstance(node, ast.Call) and ast.unparse(node.func) in {"Path", "pathlib.Path"}
            and not node.keywords and len(node.args) == 1, "unexpected verifier path constructor")
    return _literal(node.args[0])


class _Files(ast.NodeVisitor):
    def __init__(self, root):
        self.root = root
        self.reads = []
        self.writes = []

    def generic_visit(self, node):
        require(isinstance(node, _NODES), f"unexpected verifier syntax {type(node).__name__}")
        super().generic_visit(node)

    def visit_Name(self, node):
        require(node.id in _LOCALS or (isinstance(node.ctx, ast.Load)
                and node.id in {"bool", "dict", "int", "float", "str"}), "unexpected verifier variable")

    def visit_Call(self, node):
        fn = node.func
        if isinstance(fn, ast.Attribute) and fn.attr in {"open", "read_bytes", "write_text"}:
            path = fn.value
            if isinstance(path, ast.BinOp):
                require(isinstance(path.op, ast.Div) and isinstance(path.left, ast.Name)
                        and path.left.id == "root" and self.root is not None, "unexpected relative verifier path")
                name = self.root + "/" + _literal(path.right)
            else:
                name = _path(path)
            parts = tuple(name.split("/")[1:])
            require(name.startswith("/") and parts and set(parts) <= _COMPONENTS, "unknown verifier path")
            write = fn.attr == "write_text"
            require(not node.keywords and len(node.args) == int(write), "unexpected verifier file mode")
            (self.writes if write else self.reads).append(parts)
        else:
            name = ast.unparse(fn)
            require(name in _CALLS, "unexpected verifier call")
            require(not node.keywords or (name == "json.dumps"
                    and all(k.arg == "allow_nan" for k in node.keywords)), "unexpected verifier keyword")
            for keyword in node.keywords:
                self.visit(keyword.value)
        for arg in node.args:
            self.visit(arg)


def operations(path: Path, role: str):
    script = path.read_bytes().decode()
    delimiter = "PYTHON" if role == "inspect" else "PY"
    header = _SHELL.format(delimiter) + _IMPORTS[role]
    lines = script.split("\n")
    require(script.isascii() and script.startswith(header) and lines[-2:] == [delimiter, ""]
            and lines.count(delimiter) == 1 and "\r" not in script, "unexpected verifier shell")
    statements = ast.parse(script.removeprefix(header).removesuffix(delimiter + "\n")).body
    root = None
    if role == "rig":
        # Rigd assigns backend, task, then the literal export root once.
        require(len(statements) >= 3, "missing verifier root")
        assignment = statements.pop(2)
        require(isinstance(assignment, ast.Assign) and len(assignment.targets) == 1
                and isinstance(assignment.targets[0], ast.Name) and assignment.targets[0].id == "root",
                "unexpected verifier root")
        root = _path(assignment.value)
    scanner = _Files(root)
    for stmt in statements:
        scanner.visit(stmt)
    return tuple(scanner.reads), tuple(scanner.writes)
