#!/usr/bin/env bash
# Check the whole project in one command (host, about 2 minutes). It works on a copy in a temporary folder,
# so it changes nothing here. The copy holds only the files git would commit: a missing file shows up as an error.
#
#   bash tests/check_all.sh           everything
#   bash tests/check_all.sh tests     only one or more of: tests plots latex notes
#
# tests: the host unit tests, and the ones for venv-p2.     plots: every plot script; lists the plots that changed.
# latex: every brief, deck and report.                      notes: the private notes, if this computer has them.
# Not covered: the values in results/ against the searches (12 minutes, see README), PDF plots, PyTorchSim (container), test_p4_ideas_torch.py (SmolVLA weights, 2 minutes), hw/tb.
set -uo pipefail
main() {  # one function, so that editing this file does not disturb a running check
root="$(cd "$(dirname "$0")/.." && pwd)"
what="${*:-tests plots latex notes}"
work="$(mktemp -d)"; copy="$work/repo"; logs="$work/logs"; mkdir -p "$copy" "$logs"
cd "$root"
git ls-files -co --exclude-standard -z | while IFS= read -r -d '' f; do [ -e "$f" ] && printf '%s\0' "$f"; done |
  tar --null -T - -cf - | tar xf - -C "$copy"
[ -d external ] && ln -s "$root/external" "$copy/external"
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
failed=0; plots=(); docs=()

run() {  # run <label> <folder> <command...>: in the background, one log per job
  local label="$1" dir="$2"; shift 2
  ( cd "$copy/$dir" && "$@" > "$logs/$label.log" 2>&1; echo $? > "$logs/$label.code" ) &
}
test_files() {
  # test_p3_mem_dse.py runs two independent searches: its tests go to two processes, "off" and the rest
  { echo "test_p3_mem_dse.py off"; echo "test_p3_mem_dse.py rest"; ls tests/test_*.py | xargs -n1 basename | grep -v test_p3_mem_dse.py; } |
    xargs -P 6 -L 1 python3 -c '
import io, sys, time, unittest
name, part = sys.argv[1], (sys.argv[2:] or [""])[0]
def tests(s):
    for t in s:
        yield from tests(t) if isinstance(t, unittest.TestSuite) else [t]
off = lambda t: ".OffEquals3a." in t.id() or t.id().endswith("PowerObjective.test_off")
suite = [t for t in tests(unittest.defaultTestLoader.discover("tests", name)) if not part or off(t) == (part == "off")]
out, start = io.StringIO(), time.time()
res = unittest.TextTestRunner(out).run(unittest.TestSuite(suite))
print(f"{time.time() - start:.0f}s {name} {part} Ran {res.testsRun} tests, skipped {len(res.skipped)}"
      + ("" if res.wasSuccessful() else "\n" + out.getvalue()[-3000:]), flush=True)
sys.exit(not res.wasSuccessful())'
}
latex() {
  latexmk -pdf -interaction=nonstopmode -halt-on-error "$1" || return 1
  ! grep -nE "LaTeX Warning: (Reference|Citation).*undefined|There were undefined" "${1%.tex}.log"
}

for w in $what; do case "$w" in
  tests)
    # one process per test file, 6 at a time; test_files prints the time and result of each
    run tests-host . test_files
    [ -x external/venv-p2/bin/python ] && run tests-venv-p2 tests "$root/external/venv-p2/bin/python" -m unittest test_p3_fakequant ||
      echo "NOT RUN tests-venv-p2: external/venv-p2 is missing" ;;
  plots)
    for f in src/*/plots/make_all.py; do run "plots-$(echo "$f" | cut -d/ -f2)" . python3 "$f"; plots+=($!); done
    for f in src/p4_ideas/memo_plots.py src/p4_rtl/plots/plot_p4.py; do run "plots-$(echo "$f" | cut -d/ -f2)" . python3 "$f"; plots+=($!); done ;;
  latex) : ;;
  notes)
    [ -f internal/tools/check_notes.py ] && { python3 internal/tools/check_notes.py > "$logs/notes.log" 2>&1; echo $? > "$logs/notes.code"; } ||
      echo "NOT RUN notes: they are not on this computer" ;;
  *) echo "unknown check: $w"; return 2 ;;
esac; done
# after the plots, because the documents use them; next to the tests
[ ${#plots[@]} -gt 0 ] && wait "${plots[@]}"
if [[ " $what " == *" latex "* ]]; then
  for f in briefs/*.tex presentations/*.tex report/*/main.tex; do
    [ "$(basename "$f")" = template.tex ] && continue
    run "latex-$(echo "${f%.tex}" | tr / -)" "$(dirname "$f")" latex "$(basename "$f")"
    docs+=($!); [ ${#docs[@]} -ge 5 ] && { wait "${docs[@]}"; docs=(); }
  done
fi
wait

for c in "$logs"/*.code; do
  [ -e "$c" ] || continue
  label="$(basename "$c" .code)"
  if [ "$(cat "$c")" = 0 ]; then
    echo "ok      $label$(awk '/Ran [0-9]+ test/ {for (i = 1; i < NF; i++) if ($i == "Ran") n += $(i + 1); if (match($0, /skipped [0-9]+/)) s += substr($0, RSTART + 8, RLENGTH - 8)}
      END {if (n) printf "  (%d tests, %d of them skipped)", n, s}' "$logs/$label.log")"
  else failed=1; echo "FAILED  $label"; tail -n 12 "$logs/$label.log" | sed 's/^/          /'
    grep -E '^(FAIL|ERROR): ' "$logs/$label.log" | sort -u | sed 's/^/          /'; fi
done
if [[ " $what " == *" plots "* ]]; then
  while IFS= read -r p; do
    cmp -s "$copy/$p" "$root/$p" || { failed=1; echo "OLD     $p: the script now draws something else; run its make_all.py"; }
  done < <(cd "$copy" && find figures/plots -name '*.png')
fi
[ $failed = 0 ] && { echo "No check failed."; rm -rf "$work"; } || echo "Logs: $logs"
return $failed
}
main "$@"; exit
