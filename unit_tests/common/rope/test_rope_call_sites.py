"""Check import boundaries between models, the RoPE API and kernels."""

import ast
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
ROPE_KERNEL_MODULES = re.compile(r"^lightllm\.common\.rope\.kernels(\.|$)")
MODEL_SIDE_MODULES = re.compile(r"^lightllm\.(models|common\.basemodel)(\.|$)")


def _is_type_checking_block(node: ast.AST) -> bool:
    test = getattr(node, "test", None)
    return isinstance(node, ast.If) and (
        (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING")
        or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")
    )


def _runtime_imports(path: pathlib.Path):
    tree = ast.parse(path.read_text(), filename=str(path))
    package = ".".join(path.relative_to(ROOT).with_suffix("").parts[:-1])
    stack = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.rsplit(".", node.level - 1)[0] if node.level > 1 else package
                module = f"{base}.{node.module}" if node.module else base
            else:
                module = node.module or ""
            yield node.lineno, module
            for alias in node.names:
                yield node.lineno, f"{module}.{alias.name}"
        children = list(ast.iter_child_nodes(node))
        if _is_type_checking_block(node):
            children = list(node.orelse)
        stack.extend(children)


def test_models_do_not_import_rope_kernels():
    files = sorted(
        {
            path
            for pattern in ("lightllm/models/**/*.py", "lightllm/common/basemodel/**/*.py")
            for path in ROOT.glob(pattern)
        }
    )
    offenders = [
        f"{path.relative_to(ROOT)}:{lineno} imports {module}"
        for path in files
        for lineno, module in _runtime_imports(path)
        if ROPE_KERNEL_MODULES.match(module)
    ]
    assert not offenders, "call RoPE through lightllm.common.rope public API:\n" + "\n".join(offenders)


def test_rope_package_does_not_import_model_side_code():
    files = sorted(ROOT.glob("lightllm/common/rope/**/*.py"))
    assert files
    offenders = [
        f"{path.relative_to(ROOT)}:{lineno} imports {module}"
        for path in files
        for lineno, module in _runtime_imports(path)
        if MODEL_SIDE_MODULES.match(module)
    ]
    assert not offenders, "lightllm.common.rope must not depend on models or basemodel:\n" + "\n".join(offenders)


def test_rope_package_has_no_upward_or_triton_imports():
    code = (
        "import sys, lightllm.common.rope\n"
        "forbidden = ('triton', 'lightllm.models', 'lightllm.common.basemodel', 'lightllm.utils.envs_utils')\n"
        "found = [m for m in sys.modules if m.startswith(forbidden)]\n"
        "assert not found, f'unexpected imports: {found}'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
