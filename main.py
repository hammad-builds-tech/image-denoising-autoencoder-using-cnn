"""
main.py - the ONE file to run.

    python main.py

1. If model.keras is missing, it trains the model first (train.py).
2. If the evaluation results are missing, it runs the full evaluation
   (evaluate.py) and saves tables and figures in outputs/.
3. Prints the results summary (PSNR / SSIM, comparison with filters).
4. Opens the GUI: open any photo (e.g. one taken with your phone), then
   - choose Gaussian or Salt & Pepper to damage it and see it repaired, or
   - choose "Fix my photo" to repair a photo that is already noisy/blurry.
"""

import sys

import config


def main():
    if not config.MODEL_PATH.is_file():
        print("No trained model found - training first (about 30 min on a GPU) ...")
        import train
        train.main()

    summary = config.OUTPUT_DIR / "evaluation_summary.txt"
    if not summary.is_file():
        print("Running the evaluation (a few minutes, only once) ...")
        import evaluate
        evaluate.main()
    print(summary.read_text())
    print("Figures and tables are in: %s" % config.OUTPUT_DIR)
    print("\nOpening the GUI ...")

    import gui
    return gui.main()


if __name__ == "__main__":
    sys.exit(main())
