from pathlib import Path

import joblib
import numpy.typing as npt
import torch
from omegaconf import DictConfig
from torchtyping import TensorType

from gflownet.proxy.base import Proxy


class MotifsRF(Proxy):
    """
    Returns the log probabilty of
    """

    def __init__(self, ckpt_path, **kwargs):
        if isinstance(ckpt_path, dict) or isinstance(ckpt_path, DictConfig):
            for path_str in ckpt_path.values():
                path = Path(path_str)
                if path.exists() and path.is_file():
                    self.ckpt_path = path
                    break
            else:
                raise FileNotFoundError()
        else:
            path = Path(ckpt_path)
            if path.exists() and path.is_file():
                self.ckpt_path = path
            else:
                raise FileNotFoundError()
        # Load checkpoint
        self.model = joblib.load(self.ckpt_path)
        super().__init__(**kwargs)

    def __call__(self, states: npt.NDArray) -> TensorType["batch"]:
        """
        Returns the negative probability of the positive class, -p(1).
        """
        return -torch.tensor(
            self.model.predict_proba(states)[:, 1],
            device=self.device,
            dtype=self.float,
        )
