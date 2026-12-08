"""The runtime for the LCLS longitudinal phase space (bunch length and energy spread) controller, ported from the
FACET-II two-bunch runner: reads the XTCAV screen and PVs, proposes moves, and writes the six RF setpoints only through
actuate.py. See README.md and docs/LCLS_DIFFERENCES.md."""
