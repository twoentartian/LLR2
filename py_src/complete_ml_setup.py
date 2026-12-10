"""Training hyperparameter presets - optimizers, LR schedulers, and epoch counts.

Ported from DFL_torch/py_src/complete_ml_setup.py and adapted for LLR2's MLSetup.
"""

import math
import torch

from py_src.ml_setup.ml_setup import MLSetup
from py_src.ml_setup_model import ModelType
from py_src.ml_setup_dataset import DatasetType


# ---------------------------------------------------------------------------
# Language-model optimizer recipes: masked diffusion LM (MDLM) and its AR baseline
# ---------------------------------------------------------------------------
# Optimizer and LR-schedule values as published. ``reference`` records the
# source's own batch, context and budget; it is documentation only, since the
# TinyStories runs choose their own batch and token budget. Warmup lasts
# max(warmup_fraction * total, warmup_steps) updates; the LR rises linearly
# from 0 and then follows ``schedule`` down to ``min_learning_rate``.
# ``weight_decay_scope``: "all" = every parameter, "matrices" = tensors with
# ndim >= 2 only (biases and LayerNorm undecayed).
# tool/pythia_pile/misalignment_pythia.py --recipe reads this same table.
LANGUAGE_MODEL_RECIPES = {
    # Nie et al., "Scaling up Masked Diffusion Models on Text" (ICLR 2025),
    # github.com/ML-GSAI/SMDM pretrain/train_mdm.py: the smallest published
    # MDMs (Diff_LLaMA_6M: 6 layers, 4 heads, width 256, 6.3M non-embedding
    # parameters; 19M: 8 layers, width 384). The code's LR 2e-4/2e-5 is used;
    # the paper's App. B.2 text says 4e-4/4e-5. Warmup is 1% of the steps,
    # but at least 100. The AR baseline (train_ar.py) uses the same optimizer.
    # Prabhudesai et al., "Diffusion Beats Autoregressive in Data-Constrained
    # Settings" (arXiv 2507.15857, Sec. 8) use exactly these values for MDMs of
    # 7M-2.5B parameters (smallest: 3 layers, width 128) trained up to 800 epochs.
    "smdm": {
        "learning_rate": 2e-4, "min_learning_rate": 2e-5, "betas": (0.9, 0.95), "eps": 1e-8,
        "weight_decay": 0.1, "weight_decay_scope": "all", "schedule": "cosine",
        "warmup_fraction": 0.01, "warmup_steps": 100, "clip_grad_norm": 1.0,
        "reference": {"batch_sequences": 256, "sequence_length": 2048, "budget": "IsoFLOP, 6e18-1e20 FLOPs",
                      "dataset": "SlimPajama", "tokenizer": "Llama-2 (32000)"},
    },
    # Sahoo et al., "Simple and Effective Masked Diffusion Language Models"
    # (NeurIPS 2024), github.com/kuleshov-group/mdlm configs/config.yaml
    # (OpenWebText): AdamW, constant LR after 2500 linear warmup steps.
    # Not reproduced here: EMA 0.9999 of the weights and DiT dropout 0.1.
    "mdlm": {
        "learning_rate": 3e-4, "min_learning_rate": 3e-4, "betas": (0.9, 0.999), "eps": 1e-8,
        "weight_decay": 0.0, "weight_decay_scope": "all", "schedule": "constant",
        "warmup_fraction": 0.0, "warmup_steps": 2500, "clip_grad_norm": 1.0,
        "reference": {"batch_sequences": 512, "sequence_length": 1024, "steps": 1_000_000,
                      "dataset": "OpenWebText", "tokenizer": "GPT-2", "model": "DiT 12x768 (small)",
                      "ema": 0.9999, "dropout": 0.1},
    },
    # The repository's Pythia-14M recipe (tool/pythia_pile/README_pile_pythia.md,
    # following EleutherAI pythia/models/14M/pythia-14m.yml), as used for the
    # Pythia@TinyStories runs. Using it for the MDLM keeps the optimizer
    # identical to the AR baseline, as SMDM and Prabhudesai et al. do.
    "pythia": {
        "learning_rate": 1e-3, "min_learning_rate": 1e-4, "betas": (0.9, 0.95), "eps": 1e-8,
        "weight_decay": 0.1, "weight_decay_scope": "matrices", "schedule": "cosine",
        "warmup_fraction": 0.01, "warmup_steps": 0, "clip_grad_norm": 1.0,
        "reference": {"batch_sequences": 1024, "sequence_length": 2048, "dataset": "Pile (deduplicated)"},
    },
}
# FastTrainingSetup preset -> recipe for mdlm_14m@tinystories.
MDLM_PRESET_RECIPES = {0: "smdm", 1: "mdlm", 2: "pythia"}
# One pass over the TinyStories train split (~544M tokens, ~39 tokens per
# parameter). Not from a published recipe: no source trains an MDM on it.
LANGUAGE_MODEL_TINYSTORIES_EPOCHS = 1


def language_model_optimizer_scheduler(model, recipe, total_steps):
    """AdamW plus a per-update LambdaLR for one LANGUAGE_MODEL_RECIPES entry."""
    parameters = [p for p in model.parameters() if p.requires_grad]
    if recipe["weight_decay_scope"] == "all":
        groups = [{"params": parameters, "weight_decay": recipe["weight_decay"]}]
    elif recipe["weight_decay_scope"] == "matrices":
        groups = [{"params": [p for p in parameters if p.ndim >= 2], "weight_decay": recipe["weight_decay"]},
                  {"params": [p for p in parameters if p.ndim < 2], "weight_decay": 0.0}]
    else:
        raise ValueError(f"unknown weight_decay_scope {recipe['weight_decay_scope']!r}")
    peak, minimum = recipe["learning_rate"], recipe["min_learning_rate"]
    optimizer = torch.optim.AdamW(groups, lr=peak, betas=recipe["betas"], eps=recipe["eps"])
    total_steps = max(1, int(total_steps))
    warmup = min(total_steps - 1, max(int(recipe["warmup_fraction"] * total_steps), recipe["warmup_steps"]))

    def factor(step):
        if step < warmup:
            return step / warmup
        if recipe["schedule"] == "constant":
            return 1.0
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return (minimum + (peak - minimum) * 0.5 * (1 + math.cos(math.pi * progress))) / peak

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class FastTrainingSetup:
    @staticmethod
    def get_optimizer_lr_scheduler_epoch(
        arg_ml_setup: MLSetup,
        model,
        preset: int = 0,
        override_dataset=None,
        override_batch_size=None,
        override_steps_per_epoch=None,
        override_epochs=None,
    ):
        """``override_epochs`` sets the schedule length of the language-model
        presets (other presets keep their own epoch count)."""
        err = NotImplementedError(
            f"no preset for {arg_ml_setup.model_type} @ {arg_ml_setup.dataset_type} preset={preset}"
        )

        training_data = arg_ml_setup.training_data if override_dataset is None else override_dataset
        batch_size = arg_ml_setup.default_batch_size if override_batch_size is None else override_batch_size
        if override_steps_per_epoch is None:
            steps_per_epoch = len(training_data) // batch_size + 1
        else:
            steps_per_epoch = max(1, int(override_steps_per_epoch))

        mt = arg_ml_setup.model_type
        dt = arg_ml_setup.dataset_type

        if mt == ModelType.bnn:
            if dt != DatasetType.cifar10 or preset not in (0, 1):
                raise err
            from py_src.ml_setup_model.bnn import BinaryAdam
            if override_steps_per_epoch is None:
                steps_per_epoch = math.ceil(len(training_data) / batch_size)
            optimizer = BinaryAdam(model, lr=0.001, betas=(0.9, 0.999), weight_decay=0)
            # Upstream decays BEFORE one-based epochs 100/200/300/400.
            # Our engine steps AFTER each batch, hence (epoch - 1) here.
            milestones = [(epoch - 1) * steps_per_epoch for epoch in (100, 200, 300, 400)]
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1)
            return optimizer, scheduler, 500

        if mt == ModelType.bnn_floating:
            if dt != DatasetType.cifar10 or preset not in (0, 1):
                raise err
            if override_steps_per_epoch is None:
                steps_per_epoch = math.ceil(len(training_data) / batch_size)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999), weight_decay=0)
            milestones = [(epoch - 1) * steps_per_epoch for epoch in (100, 200, 300, 400)]
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1)
            return optimizer, scheduler, 500

        elif mt in (ModelType.lenet5, ModelType.lenet4):
            if dt == DatasetType.mnist:
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
                return optimizer, None, 20
            elif dt == DatasetType.random_mnist:
                lr, epochs = 0.01, 100
                optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=2e-4)
                scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, steps_per_epoch=steps_per_epoch, epochs=epochs)
                return optimizer, scheduler, epochs
            else:
                raise err

        elif mt == ModelType.lenet5_large_fc:
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
            return optimizer, None, 20

        elif mt in (ModelType.resnet18_bn, ModelType.resnet18_gn):
            if dt in (DatasetType.cifar10,):
                lr, epochs = 0.1, 70
                if preset == 0:
                    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
                    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, steps_per_epoch=steps_per_epoch, epochs=epochs)
                elif preset == 1:
                    optimizer = torch.optim.SGD(model.parameters(), lr=lr * 2, momentum=0.9, weight_decay=1e-4)
                    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr * 2, steps_per_epoch=steps_per_epoch, epochs=epochs)
                elif preset == 2:
                    epochs = 100
                    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
                    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, steps_per_epoch=steps_per_epoch, epochs=epochs)
                else:
                    raise err
                return optimizer, scheduler, epochs
            elif dt == DatasetType.cifar100:
                lr, epochs = 0.1, 70
                if preset == 0:
                    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
                    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, steps_per_epoch=steps_per_epoch, epochs=epochs)
                elif preset == 1:
                    optimizer = torch.optim.SGD(model.parameters(), lr=lr * 2, momentum=0.9, weight_decay=1e-4)
                    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr * 2, steps_per_epoch=steps_per_epoch, epochs=epochs)
                else:
                    raise err
                return optimizer, scheduler, epochs
            elif dt == DatasetType.svhn:
                lr, epochs = 0.1, 100
                optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
                scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, steps_per_epoch=steps_per_epoch, epochs=epochs)
                return optimizer, scheduler, epochs
            elif dt in (DatasetType.imagenet10, DatasetType.imagenet100, DatasetType.imagenet1k,
                        DatasetType.imagenet1k_sam_mask_random_noise, DatasetType.imagenet1k_sam_mask_black):
                epochs = 100
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=1e-4, momentum=0.9)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=epochs * steps_per_epoch, eta_min=1e-3,
                )
                return optimizer, scheduler, epochs
            else:
                raise err

        elif mt == ModelType.resnet34:
            if dt in (DatasetType.imagenet1k,):
                epochs = 100
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=1e-4, momentum=0.9)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=epochs * steps_per_epoch, eta_min=1e-3,
                )
                return optimizer, scheduler, epochs
            else:
                raise err

        elif mt == ModelType.resnet50:
            if dt in (DatasetType.imagenet1k, DatasetType.imagenet100):
                epochs = 100
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=1e-4, momentum=0.9)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=epochs * steps_per_epoch, eta_min=1e-3,
                )
                return optimizer, scheduler, epochs
            else:
                raise err

        elif mt == ModelType.simplenet:
            lr, epochs = 0.1, 150
            optimizer = torch.optim.Adadelta(model.parameters(), lr=lr, rho=0.9, eps=1e-3, weight_decay=0.001)
            milestones = [steps_per_epoch * i for i in [100, 190, 306, 390, 440, 540]]
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1)
            return optimizer, scheduler, epochs

        elif mt == ModelType.vgg11_bn:
            if dt == DatasetType.cifar10:
                epochs = 120
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=1e-4, momentum=0.9)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)
                return optimizer, scheduler, epochs
            else:
                raise err

        elif mt == ModelType.vgg11_no_bn:
            if dt == DatasetType.cifar10:
                epochs = 120
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=1e-4, momentum=0.9)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)
                return optimizer, scheduler, epochs
            else:
                raise err

        elif mt in (ModelType.cct_7_3x1_32, ModelType.binary_attention_cct_7_3x1_32):
            if dt in (DatasetType.cifar10,):
                if preset == 0:
                    weight_decay, initial_lr = 6e-2, 55e-5
                elif preset == 1:
                    weight_decay, initial_lr = 1e-2, 100e-5
                else:
                    raise err
            elif dt == DatasetType.cifar100:
                weight_decay, initial_lr = 6e-2, 6e-4
            else:
                raise err
            warmup_lr, min_lr = 1e-5, 1e-5
            warmup_epochs, epochs, cooldown_epochs = 10, 300, 10
            warmup_steps = warmup_epochs * steps_per_epoch
            cosine_steps = (epochs - warmup_epochs) * steps_per_epoch
            optimizer = torch.optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=weight_decay)
            def lr_lambda(step):
                if step < warmup_steps:
                    lr = warmup_lr + (initial_lr - warmup_lr) * (step / warmup_steps)
                elif step < warmup_steps + cosine_steps:
                    t = step - warmup_steps
                    lr = min_lr + 0.5 * (initial_lr - min_lr) * (1 + math.cos(math.pi * t / cosine_steps))
                else:
                    lr = min_lr
                return lr / initial_lr
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
            return optimizer, scheduler, epochs
        
        elif mt == ModelType.cct_14_7x2_224:
            if dt == DatasetType.imagenet1k:
                warmup_epochs, epochs = 25, 300
                weight_decay, initial_lr = 5e-2, 5e-4
                warmup_lr, min_lr = 0.000001, 0.00001
            elif dt == DatasetType.imagenet21k_p:
                # Adopt the 90-epoch / 5-epoch warmup budget used for
                # ImageNet-21K/22K Transformer pretraining (not a CCT recipe):
                # https://github.com/microsoft/Swin-Transformer/blob/main/configs/swin/swin_base_patch4_window7_224_22k.yaml
                warmup_epochs, epochs = 5, 90
                weight_decay, initial_lr = 5e-2, 3e-4
                warmup_lr, min_lr = 0.000001, 0.00001
            else:
                raise err
            warmup_steps = warmup_epochs * steps_per_epoch
            cosine_steps = (epochs - warmup_epochs) * steps_per_epoch
            optimizer = torch.optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=weight_decay)
            def lr_lambda(step):
                if step < warmup_steps:
                    lr = warmup_lr + (initial_lr - warmup_lr) * (step / warmup_steps)
                elif step < warmup_steps + cosine_steps:
                    t = step - warmup_steps
                    lr = min_lr + 0.5 * (initial_lr - min_lr) * (1 + math.cos(math.pi * t / cosine_steps))
                else:
                    lr = min_lr
                return lr / initial_lr
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
            return optimizer, scheduler, epochs

        elif mt == ModelType.convnext_tiny and dt == DatasetType.imagenet21k_p:
            # ConvNeXt CVPR 2022, Table 5: 90/5, effective batch 4096, lr=.004.
            # override_steps_per_epoch counts optimizer updates, as provided
            # by the training entry point after accounting for accumulation.
            accumulation = arg_ml_setup.gradient_accumulate_every
            if accumulation < 1:
                raise ValueError("gradient_accumulate_every must be positive")
            updates_per_epoch = (steps_per_epoch if override_steps_per_epoch is not None
                                 else math.ceil(steps_per_epoch / accumulation))
            effective_batch = batch_size * accumulation
            peak_lr = 4e-3 * effective_batch / 4096
            minimum_lr = 1e-6 * effective_batch / 4096
            decay, no_decay = [], []
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    # torchvision stores LayerScale as [C,1,1], whereas the
                    # official implementation stores the same vector as [C].
                    exempt = parameter.ndim == 1 or name.endswith((".bias", ".layer_scale"))
                    (no_decay if exempt else decay).append(parameter)
            optimizer = torch.optim.AdamW(
                [{"params": decay, "weight_decay": 0.05},
                 {"params": no_decay, "weight_decay": 0.0}],
                lr=peak_lr, betas=(0.9, 0.999), eps=1e-8,
            )
            warmup_steps, total_steps = 5 * updates_per_epoch, 90 * updates_per_epoch

            def convnext_lr(step):
                # Match the official array schedule: first update uses zero LR,
                # the final warmup update reaches peak, then cosine to 1e-6.
                if step < warmup_steps:
                    return step / max(1, warmup_steps - 1)
                progress = min(1.0, (step - warmup_steps) / (total_steps - warmup_steps))
                return (minimum_lr + 0.5 * (peak_lr - minimum_lr) * (1 + math.cos(math.pi * progress))) / peak_lr

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, convnext_lr)
            return optimizer, scheduler, 90

        elif mt in (ModelType.vit_b_32, ModelType.vit_b_32_reg4, ModelType.vit_b_32_rope, ModelType.vit_b_32_swiglu):
            if dt in (DatasetType.imagenet1k, DatasetType.imagenet21k_p):
                # All four ViT variants use the same 90/5 budget on 1k and 21k-p.
                # LLR2 steps the scheduler after every optimizer update.
                initial_lr = 5e-4 if dt == DatasetType.imagenet1k else 3e-4
                weight_decay = 5e-2
                warmup_decay, warmup_epochs, epochs = 0.033, 5, 90
                warmup_steps = warmup_epochs * steps_per_epoch
                total_steps = epochs * steps_per_epoch

                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=initial_lr,
                    weight_decay=weight_decay,
                )
                warmup = torch.optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=warmup_decay,
                    end_factor=1.0,
                    total_iters=warmup_steps,
                )
                cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=total_steps - warmup_steps,
                    eta_min=0.0,
                )
                scheduler = torch.optim.lr_scheduler.SequentialLR(
                    optimizer,
                    schedulers=[warmup, cosine],
                    milestones=[warmup_steps],
                )
                return optimizer, scheduler, epochs
            else:
                raise err

        elif mt == ModelType.mobilenet_v2:
            if dt == DatasetType.cifar10:
                epochs = 200
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=4e-5, momentum=0.9)
                milestones = [steps_per_epoch * 100]
                scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1)
            elif dt == DatasetType.cifar100:
                epochs = 120
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=4e-5, momentum=0.9)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)
            else:
                raise err
            return optimizer, scheduler, epochs

        elif mt == ModelType.efficientnet_b0:
            if dt in (DatasetType.cifar10, DatasetType.cifar100):
                epochs = 120
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=1e-4, momentum=0.9)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)
                return optimizer, scheduler, epochs
            else:
                raise err

        elif mt == ModelType.shufflenet_v2:
            if dt == DatasetType.cifar10:
                epochs = 300
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=4e-5, momentum=0.9)
                milestones = [steps_per_epoch * i for i in [150, 225]]
                scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1)
            elif dt == DatasetType.cifar100:
                epochs = 200
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=4e-5, momentum=0.9)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)
            else:
                raise err
            return optimizer, scheduler, epochs

        elif mt in (ModelType.densenet121, ModelType.densenet_cifar):
            if dt == DatasetType.cifar10:
                epochs = 120
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=1e-4, momentum=0.9)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)
                return optimizer, scheduler, epochs
            else:
                raise err

        elif mt == ModelType.regnet_x_200mf:
            if dt in (DatasetType.cifar10, DatasetType.cifar100):
                epochs = 120
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=1e-4, momentum=0.9)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)
                return optimizer, scheduler, epochs
            else:
                raise err

        elif mt == ModelType.dla_46_c:
            if dt == DatasetType.imagenet10:
                epochs = 120
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=1e-4, momentum=0.9)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=epochs * steps_per_epoch,
                )
                return optimizer, scheduler, epochs
            else:
                raise err

        elif mt == ModelType.dla:
            if dt in (DatasetType.cifar10, DatasetType.cifar100):
                epochs = 120
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=1e-4, momentum=0.9)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=epochs * steps_per_epoch,
                )
                return optimizer, scheduler, epochs
            else:
                raise err

        elif mt == ModelType.efficientnet_v2_s:
            if dt == DatasetType.imagenet1k:
                epochs = 100
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=1e-4, momentum=0.9)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=epochs * steps_per_epoch, eta_min=1e-3,
                )
                return optimizer, scheduler, epochs
            else:
                raise err

        elif mt == ModelType.efficientnet_b1:
            if dt == DatasetType.imagenet1k:
                epochs = 100
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=1e-4, momentum=0.9)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=epochs * steps_per_epoch, eta_min=1e-3,
                )
                return optimizer, scheduler, epochs
            else:
                raise err

        elif mt == ModelType.mobilenet_v3_large:
            if dt == DatasetType.imagenet1k:
                epochs = 100
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, weight_decay=1e-4, momentum=0.9)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=epochs * steps_per_epoch, eta_min=1e-3,
                )
                return optimizer, scheduler, epochs
            else:
                raise err

        elif mt == ModelType.ddpm_cifar10:
            if dt == DatasetType.cifar10:
                epochs = 512
                optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
                return optimizer, None, epochs
            else:
                raise err

        elif mt == ModelType.ddpm_flowers102:
            if dt == DatasetType.flowers102:
                epochs = 700
                optimizer = torch.optim.Adam(model.parameters(), lr=8e-5, weight_decay=1e-6)
                return optimizer, None, epochs
            else:
                raise err

        elif mt == ModelType.nanoclip_default:
            if dt == DatasetType.flickr30k:
                epochs, warmup_epochs, lr = 400, 5, 1e-3
                weight_decay = 4e-4
                optimizer_params = [
                    {"params": model.img_encoder.parameters(), "lr": lr, "weight_decay": weight_decay},
                    {"params": model.txt_encoder.parameters(), "lr": lr, "weight_decay": weight_decay},
                ]
                optimizer = torch.optim.AdamW(optimizer_params)
                total_steps = epochs * steps_per_epoch
                warmup_steps = warmup_epochs * steps_per_epoch
                warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_steps)
                cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-5)
                scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])
                return optimizer, scheduler, epochs
            else:
                raise err

        elif mt in (ModelType.mdlm_14m, ModelType.pythia_14m):
            # Gradient clipping (recipe["clip_grad_norm"]) is the ml_setup's
            # max_grad_norm; preset 0 SMDM, 1 MDLM, 2 Pythia for the MDLM.
            if dt != DatasetType.tinystories:
                raise err
            if mt == ModelType.mdlm_14m and preset in MDLM_PRESET_RECIPES:
                recipe = LANGUAGE_MODEL_RECIPES[MDLM_PRESET_RECIPES[preset]]
            elif mt == ModelType.pythia_14m and preset == 0:
                recipe = LANGUAGE_MODEL_RECIPES["pythia"]
            else:
                raise err
            epochs = LANGUAGE_MODEL_TINYSTORIES_EPOCHS if override_epochs is None else int(override_epochs)
            optimizer, scheduler = language_model_optimizer_scheduler(model, recipe, epochs * steps_per_epoch)
            return optimizer, scheduler, epochs

        elif mt == ModelType.transformer_for_grokking:
            if dt in (DatasetType.arithmetic_addition, DatasetType.arithmetic_cubepoly, DatasetType.arithmetic_cube2):
                total_steps, warmup_steps = 150000, 10
                optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0, lr=1e-3, betas=(0.9, 0.98), eps=1e-8)
                warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_steps)
                cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-4)
                scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])
                return optimizer, scheduler, total_steps
            else:
                raise err

        else:
            raise err


class TransferTrainingSetup:
    @staticmethod
    def get_optimizer_lr_scheduler_epoch(
        src_dataset_type: DatasetType,
        arg_ml_setup: MLSetup,
        model,
        preset: int = 0,
        override_steps_per_epoch=None,
    ):
        err = NotImplementedError(
            f"no transfer preset for {arg_ml_setup.model_type} @ {arg_ml_setup.dataset_type} from {src_dataset_type}"
        )
        mt, dt = arg_ml_setup.model_type, arg_ml_setup.dataset_type
        if override_steps_per_epoch is None:
            steps_per_epoch = len(arg_ml_setup.training_data) // arg_ml_setup.default_batch_size + 1
        else:
            steps_per_epoch = max(1, int(override_steps_per_epoch))

        if mt == ModelType.resnet18_bn:
            if dt == DatasetType.svhn and src_dataset_type == DatasetType.cifar10:
                lr, epochs = 0.01, 30
                optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
                scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, steps_per_epoch=steps_per_epoch, epochs=epochs)
                return optimizer, scheduler, epochs
            else:
                raise err
        else:
            raise err
