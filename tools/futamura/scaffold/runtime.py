"""Filesystem ABI for generated scaffold targets."""

from pathlib import Path


def generate(plan, environment, context, output):
    """Run precompiled directory and file plans in a fresh output directory."""
    def render(value):
        if isinstance(value, str):
            return value
        template = environment.template_class.from_module_dict(
            environment, value(environment), environment.globals
        )
        return template.render(**context)

    output = Path(output).resolve()

    def destination(name, base):
        path = (base / render(name)).resolve()
        if path == base or not path.is_relative_to(base):
            raise ValueError(f"invalid rendered path: {path}")
        return path

    root_name, directories, files = plan
    root = destination(root_name, output)
    root.mkdir(parents=True)
    for name in directories:
        destination(name, root).mkdir(parents=True, exist_ok=True)
    for name, mode, body, newline in files:
        path = destination(name, root)
        if path.is_dir():
            continue
        if isinstance(body, bytes):
            path.write_bytes(body)
        else:
            line_ending = context["cookiecutter"].get("_new_lines") or newline
            path.write_text(render(body), encoding="utf-8", newline=line_ending)
        path.chmod(mode)
    return root.name
