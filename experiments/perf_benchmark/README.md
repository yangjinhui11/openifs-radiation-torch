# Run times (paper, Section 5)

`benchmark_perf_v2.py` measures, in eager mode and without compiler
optimization,

- the shortwave and longwave schemes on one GPU for 1 to 131,072 (shortwave)
  and 16,384 (longwave) copies of the equatorial column of the paper,
- the shortwave scheme of the port on one CPU thread,
- the unmodified Fortran shortwave band solvers on one CPU thread, called for
  blocks of 1 to 8,192 columns as the model does, and the Fortran longwave
  chain column by column.

Result: `perf_benchmark_v2.json`; the figure (`perf_scaling`) is drawn by
`experiments/plot_all_v2.py`. The node should be otherwise idle when the
benchmark runs; the GPU model is recorded in the result file.

Environment: `RAD_ROOT` (package root), `RAD_OUT` (result directory),
`LD_LIBRARY_PATH` including the reference libraries.
