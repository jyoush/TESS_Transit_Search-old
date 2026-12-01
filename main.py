from pathlib import Path
from time import perf_counter

from src.experiments import run_experiments
from src.visualise import make_figures


def main():
    start = perf_counter()
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    _, _, summary, demo = run_experiments(output)
    make_figures(output, demo, summary)
    print(summary.to_string(index=False))
    print(f"Runtime: {perf_counter() - start:.2f} seconds")


if __name__ == "__main__":
    main()
