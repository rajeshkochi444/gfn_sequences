import lightning.pytorch as pl
import torch.optim.lr_scheduler as lr_scheduler
import torchmetrics
from torch import nn
from torch.optim import AdamW
from transformers.optimization import get_scheduler

from gflownet.proxy.dna.transformer import  Transformer, TransformerRegressor

class DNATransformer(pl.LightningModule):
    def __init__(self, ntoken, d_model, nhead, d_hid, nlayers, dropout, lr):
        super().__init__()

        self.ntoken = ntoken
        self.d_model = d_model
        self.nhead = nhead
        self.d_hid = d_hid
        self.nlayers = nlayers
        self.dropout = dropout
        self.transformer_encoder = Transformer(
            self.ntoken,
            self.d_model,
            self.nhead,
            self.d_hid,
            self.nlayers,
            self.dropout,
        )
        self.transformer_regressor = TransformerRegressor(
            self.transformer_encoder, self.d_model
        )

        # Metrics
        self.mse = torchmetrics.MeanSquaredError()
        self.mae = torchmetrics.MeanAbsoluteError()
        self.r2_score = torchmetrics.R2Score()

        # optimzer parameters
        self.lr = lr

        # save hyper-parameters to self.hparams (auto-logged by W&B)
        self.save_hyperparameters()

    def forward(self, x):
        output = self.transformer_regressor(x)
        return output

    def training_step(self, batch, batch_idx):
        loss, mse, mae = self.common_step(batch)

        # Log loss and metric
        self.log("train_loss", loss)
        self.log("train_mse", mse)
        self.log("train_mae", mae)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, mse, mae = self.common_step(batch)
        # Log loss and metric
        self.log("val_loss", loss)
        self.log("val_mse", mse)
        self.log("val_mae", mae)
        return loss

    def test_step(self, batch, batch_idx):
        loss, mse, mae = self.common_step(batch)
        # Log loss and metric
        self.log("test_loss", loss)
        self.log("test_mse", mse)
        self.log("test_mae", mae)
        return loss

    def common_step(self, batch):
        x, y = batch
        y_pred = self.forward(x)
        loss = nn.functional.mse_loss(y_pred, y)
        mse = self.mse(y_pred, y)
        mae = self.mae(y_pred, y)
        return loss, mse, mae

    def predict_step(self, batch, batch_idx):
        x, y = batch
        y_pred = self.forward(x)
        return y_pred

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.lr)

        scheduler = get_scheduler(
            name="linear",
            optimizer=optimizer,
            num_warmup_steps=0,
            num_training_steps=self.trainer.estimated_stepping_batches,
        )
        scheduler = {"scheduler": scheduler, "interval": "step", "frequency": 1}
        return [optimizer], [scheduler]
