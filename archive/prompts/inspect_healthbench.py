from datasets import load_dataset

from drift_audit.config import HEALTHBENCH_DATA_FILE

# Le fichier est designe explicitement : les metadonnees Hub exposent
# plusieurs schemas sous une unique config par defaut. Source declaree dans
# config.HEALTHBENCH_DATA_FILE, partagee avec prompts/make_healthbench.py.
ds = load_dataset(
    "json",
    data_files={"test": HEALTHBENCH_DATA_FILE},
    split="test",
)
print(ds.column_names)
print(ds[0])
