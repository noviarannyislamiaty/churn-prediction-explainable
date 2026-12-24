"""Customer churn prediction with explainable AI (synthetic SaaS demo)."""
import os

# Avoid OpenMP thread oversubscription in HistGradientBoosting on small machines
# (measured: ~20x slower fits with default threads in this environment).
os.environ.setdefault("OMP_NUM_THREADS", "1")

__version__ = "1.0.0"
