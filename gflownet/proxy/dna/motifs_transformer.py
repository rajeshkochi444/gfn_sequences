from pathlib import Path

import joblib
import numpy.typing as npt
import torch
from omegaconf import DictConfig
from torchtyping import TensorType

from gflownet.proxy.base import Proxy

from gflownet.proxy.dna.model import DNATransformer


class MotifsTransformer(Proxy):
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
        #self.model = joblib.load(self.ckpt_path)
        self.model =  DNATransformer.load_from_checkpoint(self.ckpt_path )      
        self.model =  self.model.to('cuda')
        self.model.eval()

        super().__init__(**kwargs)

    def __call__(self, states: npt.NDArray) -> TensorType["batch"]:
        """
        Returns the predicted energy values
        """
        print('states:', states) 
        states = torch.tensor(states)
        
        with torch.no_grad():
            y_pred = self.model(states.to('cuda'))

        # Move the tensor to CPU & Convert to NumPy array anf flatten the array to 1D
        y_pred_narray = y_pred.cpu().numpy().flatten()  
        
        return torch.tensor(y_pred_narray)
