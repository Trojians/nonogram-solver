# Nonogram solver

Solves a set of 10 nonograms (`/input/<id>/puzzle.txt`) and writes
`/output/<id>/solution.txt` for each, in one run under Node 22.

Method: exact line solving by forward/backward DP, propagated to a fixed
point over dirty rows and columns; full probing (every unknown cell tried
both ways); depth-first search branching on the first unknown cell of the
shortest line. All budgets are counted in line solves, never in wall-clock
time, so two runs on the same set produce byte-identical output.

Run: `node main.ts` (env `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` stand
in for `/input` / `/output` outside the grader).
