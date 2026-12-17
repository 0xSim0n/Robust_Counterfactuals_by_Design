"""DiCE counterfactual survival for incremental River classifiers under concept drift."""
import os

# Limit BLAS threads: parallel ProcessPool workers otherwise oversubscribe RAM on Windows.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
