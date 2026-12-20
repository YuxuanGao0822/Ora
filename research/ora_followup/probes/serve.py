"""Private policy child, launched by the unmodified ABC worker's _policy."""
import importlib.util
import os
from pathlib import Path
import sys


def main():
    service = Path(os.environ["ORA_REPO"]) / "research/ora_sim/serve.py"
    spec = importlib.util.spec_from_file_location("probe_original_abc_service", service)
    stock = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = stock
    spec.loader.exec_module(stock)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from policy import install

    install(stock)
    stock.main()


if __name__ == "__main__":
    main()
