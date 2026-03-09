from typing import Dict

from models.layers import UNet2D
from models.layers import UNet3D
from models.layers import CorrMLP3D
from models.layers import TransMorph3D

from models.models import FlowMapReg
from models.models import FlowMapReg2D


def build_model(config: Dict) -> FlowMapReg:
    model_type = config.get('model_type')
    loss_type = config.get('loss_type', 'ncc')
    architecture_configs = config.get('architecture')

    assert model_type in ['unet', 'corrmlp', 'hvit', 'transmorph'], f'{model_type} is not implemented.'

    
    if model_type == 'unet':
        backbone = UNet3D(**architecture_configs)
    elif model_type == 'corrmlp':
        backbone = CorrMLP3D(**architecture_configs)
    elif model_type == 'transmorph':
        backbone = TransMorph3D(**architecture_configs)
    else:
        raise NotImplementedError()

    flownet = FlowMapReg(backbone=backbone, loss_type=loss_type)

    return flownet

def build_model_2d(config: Dict) -> FlowMapReg:
    model_type = config.get('model_type')
    loss_type = config.get('loss_type', 'ncc')
    architecture_configs = config.get('architecture')

    assert model_type in ['unet'], f'{model_type} is not implemented.'
    
    backbone = UNet2D(**architecture_configs)
    
    flownet = FlowMapReg2D(backbone=backbone, loss_type=loss_type)

    return flownet
