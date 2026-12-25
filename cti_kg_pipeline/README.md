# CTI extraction and knowledge graph (AID 413)

Compares BERT-base and SecureBERT at extracting cyber threat facts, builds a traceable knowledge graph, and tests link prediction with a GCN.

**Status: all six milestones are finished.** A simple explanation of the work and results is in `../CTI_PIPELINE_EXPLAINED.md`.

## Set up

Python 3.12. From this folder:

```
pip install -r requirements.txt
```

Model weights and checkpoints are large. They go to `storage_dir` in `configs/config.yaml` (`D:/cti_kg_storage`). On another computer, change it or set the environment variable `CTI_STORAGE`.

## Run

| Command | What it does |
|---|---|
| `python main.py` | Runs all steps. Uses finished training results if they exist, otherwise trains (needs a GPU to be quick) |
| `python main.py --smoke-test` | Trains and runs everything on a tiny sample. Its scores mean nothing |
| `python -m pytest` | Runs the automatic checks |
| `python -m src.train` | Training only. Run it again to resume after an interruption |

`notebooks/main.ipynb` shows the same steps with explanations.

## Train on a GPU in Colab

Finished results are already in `outputs/extraction`, so this is only needed to train again.

1. Upload this folder to Google Drive, mount Drive, and `%cd` into the folder.
2. `!pip install transformers==5.5.0 tokenizers==0.22.2 torch_geometric==2.8.1`
3. Move `outputs/extraction` away, set `micro_batch_size: 4` in `configs/config.yaml`, then run
   `!CTI_STORAGE=/content/storage CTI_BACKUP=finished_runs python main.py`

`CTI_BACKUP` keeps finished runs on Drive, so a disconnect does not lose them.

## Folders

| Path | Contents |
|---|---|
| `data/raw/` | CTINexus annotations, unchanged (MIT licence, commit in `configs/config.yaml`) |
| `configs/` | Settings, and the frozen split and label mapping |
| `src/` | Code, one file per step |
| `tests/` | Offsets, metrics, leakage, graph checks |
| `outputs/` | Results of each step |
