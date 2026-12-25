"""Run the whole pipeline, or test all of it on a tiny sample.

python main.py                 uses finished training results if they exist, otherwise trains
python main.py --smoke-test    trains tiny runs on a few reports; its scores mean nothing
"""
import argparse
import shutil

from src import data, graph, links, pilot, preprocess, report, train

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--smoke-test", action="store_true")
smoke_test = parser.parse_args().smoke_test

cfg = data.load_config()
if smoke_test:
    cfg = links.smoke(train.smoke_config(cfg))
    shutil.rmtree(data.storage_dir(cfg) / "checkpoints_smoke", ignore_errors=True)      # really train again
folder = data.ROOT / cfg["output_dir"] / "extraction"

steps = [("1. Dataset pilot", pilot.run), ("2. Preprocessing", preprocess.run)]
if smoke_test or not (folder / "selection.json").exists():
    steps.append(("3. Train both models and select on validation", train.run))
if smoke_test or not (folder / "test_scores.json").exists():
    steps.append(("   Score both models on the test set", train.evaluate_test))
if smoke_test or not (folder / "extracted.json").exists():
    steps.append(("   Extract triples with the selected model", train.extract_all))
steps += [("4. Build the graph", graph.run), ("5. Link prediction", links.run), ("6. Final report", report.run)]
for name, step in steps:
    print(name, flush=True)
    step(cfg)
print("Smoke test passed. Its scores mean nothing." if smoke_test else "Done. See the outputs folder.")
