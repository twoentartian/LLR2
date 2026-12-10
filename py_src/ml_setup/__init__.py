from .factory import get_ml_setup_from_config
from .ml_setup import MLSetup, ApplicationType
from py_src.ml_setup_model import ModelType
from py_src.ml_setup_dataset import DatasetType

from .alexnet import alexnet_imagenet1k
from .bnn import bnn_cifar10, bnn_floating_cifar10
from .convnext import conveNeXt_tiny_imagenet1k, convnext_tiny_imagenet1k, convnext_tiny_imagenet21k_p
from .densenet import densenet121_cifar10, densenet121_imagenet1k, densenet_cifar_cifar10
from .dla import dla_cifar10, dla_cifar100, dla46c_imagenet10
from .efficientnet import efficientnet_b0_cifar10, efficientnet_b0_cifar100, efficientnet_v2_s_imagenet1k, efficientnet_b1_imagenet1k
from .lenet import lenet4_mnist, lenet5_large_fc_mnist, lenet5_mnist
from .mnasnet import mnasnet0_5_imagenet1k, mnasnet1_0_imagenet1k
from .mobilenet import mobilenet_v2_cifar10, mobilenet_v2_cifar100, mobilenet_v3_large_imagenet1k
from .regnet import regnet_x_200mf_cifar10, regnet_x_200mf_cifar100, regnet_y_400mf_imagenet1k
from .resnet import resnet18_cifar10, resnet18_cifar100
from .resnet import resnet18_imagenet10, resnet18_imagenet100, resnet18_imagenet1k, resnet34_imagenet1k, resnet50_imagenet100, resnet50_imagenet1k
from .resnext import resnext50_32x4d_imagenet1k
from .shufflenet import shufflenet_v2_cifar10, shufflenet_v2_cifar100
from .simplenet import simplenet_cifar10, simplenet_cifar100
from .squeezenet import squeezenet1_1_imagenet1k
from .vgg import vgg11_bn_cifar10, vgg11_bn_imagenet1k, vgg11_no_bn_cifar10
from .vit import (
    vit_b_32_imagenet1k, vit_b_32_reg4_imagenet1k,
    vit_b_32_rope_imagenet1k, vit_b_32_swiglu_imagenet1k,
    vit_b_32_imagenet21k_p, vit_b_32_reg4_imagenet21k_p,
    vit_b_32_rope_imagenet21k_p, vit_b_32_swiglu_imagenet21k_p,
)

from .cct import (
    binary_attention_cct_7_3x1_cifar10,
    cct_7_3x1_cifar10,
    cct_7_3x1_cifar100,
    cct14_7x2_imagenet1k,
    cct14_7x2_imagenet21k_p,
)

from .ddpm_cifar import ddpm_cifar10
from .ddpm_flowers import ddpm_flowers102
from .grokking import (arithmetic_addition_grokking,arithmetic_cubepoly_grokking,arithmetic_cube2_grokking,arithmetic_unknown_exp_grokking)
from .nanoclip import nanoclip_flickr30k_default
from .pythia import pythia14m_tinystories
from .mdlm import mdlm14m_tinystories

# Compatibility name used by DFL_torch simulator configuration files.
MlSetup = MLSetup

__all__ = [
    "get_ml_setup_from_config", "MLSetup", "MlSetup", "ApplicationType", "ModelType", "DatasetType",
    "alexnet_imagenet1k",
    "bnn_cifar10",
    "bnn_floating_cifar10",
    "conveNeXt_tiny_imagenet1k", "convnext_tiny_imagenet1k", "convnext_tiny_imagenet21k_p",
    "densenet121_cifar10", "densenet121_imagenet1k", "densenet_cifar_cifar10",
    "dla_cifar10", "dla_cifar100", "dla46c_imagenet10",
    "efficientnet_b0_cifar10", "efficientnet_b0_cifar100", "efficientnet_v2_s_imagenet1k", "efficientnet_b1_imagenet1k",
    "lenet4_mnist", "lenet5_large_fc_mnist", "lenet5_mnist",
    "mnasnet0_5_imagenet1k", "mnasnet1_0_imagenet1k",
    "mobilenet_v2_cifar10", "mobilenet_v2_cifar100", "mobilenet_v3_large_imagenet1k",
    "regnet_x_200mf_cifar10", "regnet_x_200mf_cifar100", "regnet_y_400mf_imagenet1k",
    "resnet18_cifar10", "resnet18_cifar100",
    "resnet18_imagenet10", "resnet18_imagenet100", "resnet18_imagenet1k", "resnet34_imagenet1k", "resnet50_imagenet100", "resnet50_imagenet1k",
    "resnext50_32x4d_imagenet1k",
    "shufflenet_v2_cifar10", "shufflenet_v2_cifar100",
    "simplenet_cifar10", "simplenet_cifar100",
    "squeezenet1_1_imagenet1k",
    "vgg11_bn_cifar10", "vgg11_bn_imagenet1k", "vgg11_no_bn_cifar10",
    "vit_b_32_imagenet1k",
    "vit_b_32_reg4_imagenet1k",
    "vit_b_32_rope_imagenet1k",
    "vit_b_32_swiglu_imagenet1k",
    "vit_b_32_imagenet21k_p", "vit_b_32_reg4_imagenet21k_p",
    "vit_b_32_rope_imagenet21k_p", "vit_b_32_swiglu_imagenet21k_p",
    "binary_attention_cct_7_3x1_cifar10",
    "cct_7_3x1_cifar10", "cct_7_3x1_cifar100", "cct14_7x2_imagenet1k", "cct14_7x2_imagenet21k_p",
    "ddpm_cifar10", "ddpm_flowers102",
    "arithmetic_addition_grokking",
    "arithmetic_cubepoly_grokking",
    "arithmetic_cube2_grokking",
    "arithmetic_unknown_exp_grokking",
    "nanoclip_flickr30k_default",
    "pythia14m_tinystories",
    "mdlm14m_tinystories",
    ]
