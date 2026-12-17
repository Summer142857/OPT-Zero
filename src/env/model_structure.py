"""Variable references in the explicit model syntax, including bounded sums."""
import ast
import re


def variable_tokens(text):
    text = str(text or '')
    try:
        root = ast.parse(text, mode='eval')
    except SyntaxError:
        return set(re.findall(r'\b[A-Za-z_][A-Za-z0-9_]*\b', text))
    names = set()

    def integer(node, bindings):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name) and node.id in bindings:
            return bindings[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -integer(node.operand, bindings)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            a, b = integer(node.left, bindings), integer(node.right, bindings)
            return a+b if isinstance(node.op, ast.Add) else a-b if isinstance(node.op, ast.Sub) else a*b
        raise ValueError('Nonconstant index/range')

    def visit(node, bindings):
        if isinstance(node, ast.GeneratorExp):
            if len(node.generators) != 1:
                return
            gen = node.generators[0]
            call = gen.iter
            if (not isinstance(gen.target, ast.Name) or gen.ifs or
                not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or
                call.func.id != 'range' or len(call.args) not in (1, 2)):
                return
            args = [integer(a, bindings) for a in call.args]
            values = range(*args)
            if len(values) > 10000:
                raise ValueError('Model sum too large')
            for i in values:
                visit(node.elt, {**bindings, gen.target.id: i})
            return
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            names.add(f'{node.value.id}{integer(node.slice, bindings)}')
            return
        if isinstance(node, ast.Name):
            if node.id not in bindings:
                names.add(node.id)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, bindings)

    visit(root, {})
    return names
