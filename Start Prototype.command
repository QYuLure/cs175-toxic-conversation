#!/bin/zsh
cd "${0:A:h}"
if [[ ! -x .venv/bin/python ]]; then
  echo "Create the Python environment first; see README.md."
  read "?Press Return to close."
  exit 1
fi
echo "Open http://127.0.0.1:8175 in your browser. Keep this window open."
echo "Press Control-C to stop the prototype."
.venv/bin/python scripts/app.py
read "?Press Return to close."
