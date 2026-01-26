# Copyright (c) Meta Platforms, Inc. and affiliates.

from pathlib import Path

import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from torchmetrics import MeanMetric, MetricCollection
import torch.nn.functional as F
from . import logger
from .models import get_model
import torch.nn as nn
def load_partial_weights(model, pretrained_path, partial_keys):
    pretrained_dict = torch.load(pretrained_path)
    model_dict = model.state_dict()

    # Filter out unnecessary keys
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in partial_keys}

    # Update the model's dictionary with the pre-trained weights
    model_dict.update(pretrained_dict)

    # Load the modified state dict into the model
    model.load_state_dict(model_dict)
def random_initialize_new_modules(model):
    # 遍历模型的所有模块，对新增模块进行随机初始化
    for module in model.children():
        if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
            # 这里假设新增模块是 nn.Conv2d 或 nn.Linear，你可以根据实际情况进行修改
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Module):
            # 如果模块是 nn.Module 的子类，递归调用该函数
            random_initialize_new_modules(module)
class AverageKeyMeter(MeanMetric):
    def __init__(self, key, *args, **kwargs):
        self.key = key
        super().__init__(*args, **kwargs)

    def update(self, dict):
        value = dict[self.key]
        value = value[torch.isfinite(value)]
        return super().update(value)


class GenericModule(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        # 这里读的是 orienternet.yaml配置文件
        name = cfg.model.get("name")
        print(name)
        name = "orienternet_fusion" if name in ("localizer_bev_depth", None) else name
        print(name)
        self.model = get_model(name)(cfg.model)
        self.cfg = cfg
        self.save_hyperparameters(cfg)
        self.metrics_val = MetricCollection(self.model.metrics(), prefix="val/")
        self.losses_val = None  # we do not know the loss keys in advance

    def forward(self, batch):
        return self.model(batch)
    
    def training_step(self, batch):
        pred = self(batch)
        losses = self.model.loss(pred, batch)
        self.log_dict(
            {f"loss/{k}/train": v.mean() for k, v in losses.items()},
            prog_bar=True,
            rank_zero_only=True,
        )
        return losses["total"].mean()

    # def training_step(self, batch, stage="bla"):
    #     pred = self(batch)
    #     loss_val, losses_dict = self.model.loss(pred, batch, stage="bla")
    #     if loss_val is None or losses_dict is None:
    #         raise ValueError("model.loss returned None. Make sure stage='bla' returns (loss, dict).")
    #     self.log_dict(
    #         {f"loss/{k}/train": v.mean() for k, v in losses_dict.items()},
    #         prog_bar=True,
    #         rank_zero_only=True,
    #     )
    #     return loss_val


    def validation_step(self, batch, batch_idx):
        pred = self(batch)
        losses = self.model.loss(pred, batch)
        if self.losses_val is None:
            self.losses_val = MetricCollection(
                {k: AverageKeyMeter(k).to(self.device) for k in losses},
                prefix="loss/",
                postfix="/val",
            )
        self.metrics_val(pred, batch)
        self.log_dict(self.metrics_val, sync_dist=True)
        self.losses_val.update(losses)
        self.log_dict(self.losses_val, sync_dist=True)


    # def validation_step(self, batch, batch_idx, stage="bla"):
    #     pred = self(batch)
    #     loss_val, losses = self.model.loss(pred, batch, stage=stage)

    #     if self.losses_val is None:
    #         self.losses_val = MetricCollection(
    #             {k: AverageKeyMeter(k).to(self.device) for k in losses},
    #             prefix="loss/",
    #             postfix="/val",
    #         )

    #     self.metrics_val(pred, batch)
    #     self.log_dict(self.metrics_val, sync_dist=True)
    #     self.losses_val.update(losses)
    #     self.log_dict(self.losses_val, sync_dist=True)

    #     return loss_val

    def validation_epoch_start(self, batch):
        self.losses_val = None

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.cfg.training.lr)
        ret = {"optimizer": optimizer}
        cfg_scheduler = self.cfg.training.get("lr_scheduler")
        if cfg_scheduler is not None:
            scheduler = getattr(torch.optim.lr_scheduler, cfg_scheduler.name)(
                optimizer=optimizer, **cfg_scheduler.get("args", {})
            )
            ret["lr_scheduler"] = {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
                "monitor": "loss/total/val",
                "strict": True,
                "name": "learning_rate",
            }
        return ret

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path,
        map_location=None,
        hparams_file=None,
        strict=True,
        cfg=None,
        find_best=False,
    ):
        assert hparams_file is None, "hparams are not supported."
        print("checkpoint_path",checkpoint_path)

        #在这里！！修改模型加载的权重-----
        # checkpoint_path = "/data/huikong/dongcan/experiment/OrienterNet_0828_2_caption/checkpoint-epoch=30.ckpt"
        checkpoint = torch.load(
            checkpoint_path, map_location=map_location or (lambda storage, loc: storage)
        )
        #--------
        # print("Checkpoint Keys:")
        # print(checkpoint.keys())
        # # print("Shape of a Specific Weight:")
        # print(checkpoint['state_dict']['model.map_encoder.encoder.adaptation.0.0.weight'].shape)
        if find_best:
            best_score, best_name = None, None
            modes = {"min": torch.lt, "max": torch.gt}
            for key, state in checkpoint["callbacks"].items():
                if not key.startswith("ModelCheckpoint"):
                    continue
                mode = eval(key.replace("ModelCheckpoint", ""))["mode"]
                if best_score is None or modes[mode](
                    state["best_model_score"], best_score
                ):
                    best_score = state["best_model_score"]
                    best_name = Path(state["best_model_path"]).name
            logger.info("Loading best checkpoint %s", best_name)
            if best_name != checkpoint_path:
                return cls.load_from_checkpoint(
                    Path(checkpoint_path).parent / best_name,
                    map_location,
                    hparams_file,
                    strict,
                    cfg,
                    find_best=False,
                )

        logger.info(
            "Using checkpoint %s from epoch %d and step %d.",
            # checkpoint_path.name,
            checkpoint_path,
            checkpoint["epoch"],
            checkpoint["global_step"],
        )
        cfg_ckpt = checkpoint[cls.CHECKPOINT_HYPER_PARAMS_KEY]
        if list(cfg_ckpt.keys()) == ["cfg"]:  # backward compatibility
            cfg_ckpt = cfg_ckpt["cfg"]
        cfg_ckpt = OmegaConf.create(cfg_ckpt)

        if cfg is None:
            cfg = {}
        if not isinstance(cfg, DictConfig):
            cfg = OmegaConf.create(cfg)
        with open_dict(cfg_ckpt):
            cfg = OmegaConf.merge(cfg_ckpt, cfg)

        return pl.core.saving._load_state(cls, checkpoint, strict=strict, cfg=cfg)
