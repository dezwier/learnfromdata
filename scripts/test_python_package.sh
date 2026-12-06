#!/bin/sh
# Install one Python package (with all its extras) in a fresh venv and run its tests.
# Usage: sh scripts/test_python_package.sh shared/feedback/python   (CI: .github/workflows/python.yml)
set -e
d="$1"
venv="${VENV_DIR:-/tmp/lfd-venv-$(echo "$d" | tr / _)}"
python3 -m venv "$venv"
. "$venv/bin/activate"
pip install -q --upgrade pip
if [ -f "$d/pyproject.toml" ]; then
  # Other shared packages the tests need: [tool.lfd] local-deps in pyproject.toml.
  for dep in $(python3 -c "import tomllib,sys;print(' '.join(tomllib.load(open(sys.argv[1],'rb')).get('tool',{}).get('lfd',{}).get('local-deps',[])))" "$d/pyproject.toml"); do
    pip install -q -e "$dep"
  done
  extras=$(python3 -c "import tomllib,sys;print(','.join(tomllib.load(open(sys.argv[1],'rb')).get('project',{}).get('optional-dependencies',{})))" "$d/pyproject.toml")
  pip install -q -e "$d${extras:+[$extras]}" pytest httpx
else
  pip install -q -r "$d/requirements.txt" pytest httpx
fi
cd "$d" && python -m pytest -q -p no:cacheprovider
