"""Build colab/kwa_colab_bundled.ipynb: the Colab notebook with the project code embedded, so it runs
with "Runtime -> Run all" and no Git repository or zip upload. Rebuild after changing the code:

    python colab/build_bundled.py
"""
import base64
import io
import json
import os
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATTERNS = {"kwa": ".py", "scripts": ".py", "configs": ".yaml", "tests": ".py"}


def bundle() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(os.path.join(ROOT, "pyproject.toml"), "pyproject.toml")
        for folder, ext in PATTERNS.items():
            for name in sorted(os.listdir(os.path.join(ROOT, folder))):
                if name.endswith(ext) and (not name.startswith("_") or name == "__init__.py"):
                    tar.add(os.path.join(ROOT, folder, name), f"{folder}/{name}")
    return base64.b64encode(buf.getvalue()).decode()


def main():
    with open(os.path.join(ROOT, "colab", "kwa_colab.ipynb")) as f:
        nb = json.load(f)
    data = bundle()
    cell = (
        "# The project code is embedded in this cell (built by colab/build_bundled.py).\n"
        "import base64, io, os, tarfile\n"
        f'CODE = "{data}"\n'
        "os.makedirs('/content/qwen-train', exist_ok=True)\n"
        "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode='r:gz') as tar:\n"
        "    tar.extractall('/content/qwen-train', filter='data')\n"
        "%cd /content/qwen-train\n"
        "!find . -name '*.py' -o -name '*.yaml' | sort"
    )
    cells = []
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "markdown" and src.startswith("## 1. Get the code"):
            c = {**c, "source": "## 1. Unpack the code\n\nThe project code is embedded in the next cell."}
        elif c["cell_type"] == "code" and "REPO_URL" in src:
            c = {**c, "source": cell}
        cells.append(c)
    nb["cells"] = cells
    out = os.path.join(ROOT, "colab", "kwa_colab_bundled.ipynb")
    with open(out, "w") as f:
        json.dump(nb, f, indent=1)
    print(f"wrote {out} ({len(data) // 1024} KB of embedded code)")


if __name__ == "__main__":
    main()
