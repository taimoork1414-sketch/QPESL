import os
from pathlib import Path


WANDB_KEY = os.environ.get("WANDB_API_KEY", "")
isic19_path = Path(os.environ.get("ISIC19_DATA_PATH", "data/isic")).expanduser().resolve()
