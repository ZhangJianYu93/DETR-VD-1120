# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Backbone modules.
"""
from collections import OrderedDict

import torch
import torch.nn.functional as F  # type: ignore
import torchvision
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter
from typing import Dict, List

from util.misc import NestedTensor, is_main_process

from .position_encoding import build_position_encoding


class FrozenBatchNorm2d(torch.nn.Module):
    """
    BatchNorm2d where the batch statistics and the affine parameters are fixed.

    Copy-paste from torchvision.misc.ops with added eps before rqsrt,
    without which any other models than torchvision.models.resnet[18,34,50,101]
    produce nans.
    """

    def __init__(self, n):
        super(FrozenBatchNorm2d, self).__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        num_batches_tracked_key = prefix + 'num_batches_tracked'
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        super(FrozenBatchNorm2d, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):
        # move reshapes to the beginning
        # to make it fuser-friendly
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = 1e-5
        scale = w * (rv + eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


class BackboneBase(nn.Module):

    def __init__(self, backbone: nn.Module, train_backbone: bool, num_channels: int, return_interm_layers: bool):
        super().__init__()
        for name, parameter in backbone.named_parameters():
            if not train_backbone or 'layer2' not in name and 'layer3' not in name and 'layer4' not in name:
                parameter.requires_grad_(False)
        if return_interm_layers:
            return_layers = {"layer1": "0", "layer2": "1", "layer3": "2", "layer4": "3"}
        else:
            return_layers = {'layer4': "0"}
        self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)
        self.num_channels = num_channels

    def forward(self, tensor_list: NestedTensor):
        xs = self.body(tensor_list.tensors)
        out: Dict[str, NestedTensor] = {}
        for name, x in xs.items():
            m = tensor_list.mask
            assert m is not None
            mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
            out[name] = NestedTensor(x, mask)
        return out


class Backbone(BackboneBase):
    """ResNet backbone with frozen BatchNorm."""
    def __init__(self, name: str,
                 train_backbone: bool,
                 return_interm_layers: bool,
                 dilation: bool):
        backbone = getattr(torchvision.models, name)(
            replace_stride_with_dilation=[False, False, dilation],
            pretrained=is_main_process(), norm_layer=FrozenBatchNorm2d)
        num_channels = 512 if name in ('resnet18', 'resnet34') else 2048
        super().__init__(backbone, train_backbone, num_channels, return_interm_layers)


class Joiner(nn.Sequential):
    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)

    def forward(self, tensor_list: NestedTensor):
        xs = self[0](tensor_list)
        out: List[NestedTensor] = []
        pos = []
        for name, x in xs.items():
            out.append(x)
            # position encoding
            pos.append(self[1](x).to(x.tensors.dtype))

        return out, pos

"""
Multi-Scale Backbone modules.
"""
# 在Backbone类之后添加以下内容

class MultiScaleBackboneBase(nn.Module):
    """多尺度骨干网络基类"""
    
    def __init__(self, backbone: nn.Module, train_backbone: bool, num_channels: int, return_interm_layers: bool):
        super().__init__()
        # 冻结部分层参数
        for name, parameter in backbone.named_parameters():
            if not train_backbone or 'layer2' not in name and 'layer3' not in name and 'layer4' not in name:
                parameter.requires_grad_(False)
        
        # 返回所有中间层用于多尺度特征
        return_layers = {"layer1": "0", "layer2": "1", "layer3": "2", "layer4": "3"}
        self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)
        self.num_channels = num_channels
        
        # FPN特征金字塔网络
        self.fpn = FPN(in_channels_list=[256, 512, 1024, 2048], out_channels=256)

    def forward(self, tensor_list: NestedTensor):
        xs = self.body(tensor_list.tensors)
        
        # 构建多尺度特征字典
        backbone_features = {}
        for name, x in xs.items():
            m = tensor_list.mask
            assert m is not None
            mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
            backbone_features[name] = NestedTensor(x, mask)
        
        # 通过FPN进行多尺度特征融合
        fused_features = self.fpn(backbone_features)
        return fused_features


class MultiScaleBackbone(nn.Module):
    """多尺度ResNet骨干网络"""
    
    def __init__(self, name: str, train_backbone: bool, dilation: bool):
        super().__init__()
        backbone = getattr(torchvision.models, name)(
            replace_stride_with_dilation=[False, False, dilation],
            pretrained=is_main_process(), norm_layer=FrozenBatchNorm2d)
        
        # 计算通道数
        if name in ('resnet18', 'resnet34'):
            num_channels = 512
        else:
            num_channels = 2048
            
        self.backbone = MultiScaleBackboneBase(backbone, train_backbone, num_channels, return_interm_layers=True)

    def forward(self, tensor_list: NestedTensor):
        return self.backbone(tensor_list)
    


    # 在MultiScaleBackboneBase之前添加FPN类

class FPN(nn.Module):
    """特征金字塔网络，用于多尺度特征融合"""
    
    def __init__(self, in_channels_list, out_channels=256):
        super().__init__()
        self.out_channels = out_channels
        
        # 横向连接（1x1卷积调整通道）
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, 1)
            for in_channels in in_channels_list
        ])
        
        # 融合卷积（3x3卷积平滑特征）
        self.fusion_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
            for _ in range(len(in_channels_list))
        ])

    def forward(self, backbone_features):
        """
        backbone_features: Dict containing features from different layers
        Returns: Dict with fused multi-scale features
        """
        # 获取各层特征 [C2, C3, C4, C5]
        features = [
            backbone_features['0'].tensors,  # layer1 -> C2
            backbone_features['1'].tensors,  # layer2 -> C3  
            backbone_features['2'].tensors,  # layer3 -> C4
            backbone_features['3'].tensors   # layer4 -> C5
        ]
        
        # 应用横向连接
        laterals = []
        for i, (feat, lateral_conv) in enumerate(zip(features, self.lateral_convs)):
            laterals.append(lateral_conv(feat))
        
        # 自上而下路径 + 特征融合
        merged_features = {}
        prev_feature = None
        
        # 从高层到底层处理 (P5 -> P4 -> P3 -> P2)
        for i in range(len(laterals)-1, -1, -1):
            lateral = laterals[i]
            
            if prev_feature is not None:
                # 上采样并相加
                target_size = lateral.shape[-2:]
                upsampled = F.interpolate(
                    prev_feature, size=target_size, mode='nearest'
                )
                lateral = lateral + upsampled
            
            # 应用融合卷积
            fused = self.fusion_convs[i](lateral)
            prev_feature = fused
            
            # 存储融合后的特征
            layer_name = f'p{5-i}'  # p2, p3, p4, p5
            mask = F.interpolate(
                backbone_features[str(i)].mask[None].float(), 
                size=fused.shape[-2:]
            ).to(torch.bool)[0]
            merged_features[layer_name] = NestedTensor(fused, mask)
        
        return merged_features
    


class MultiScaleJoiner(nn.Sequential):
    """多尺度Joiner，处理多尺度特征和位置编码"""
    
    def __init__(self, backbone, position_embedding, use_scale='p3'):
        super().__init__(backbone, position_embedding)
        self.use_scale = use_scale  # 指定使用哪个尺度作为主要特征

    def forward(self, tensor_list: NestedTensor):
        # 获取多尺度特征
        multi_scale_features = self[0](tensor_list)
        
        # 选择主要特征尺度
        main_features = multi_scale_features[self.use_scale]
        
        # 为选择的主要特征生成位置编码
        pos = self[1](main_features).to(main_features.tensors.dtype)
        
        # 返回主要特征和位置编码，同时保留多尺度特征供后续使用
        out: List[NestedTensor] = [main_features]
        pos_list: List[Tensor] = [pos]
        
        return out, pos_list, multi_scale_features
    


def build_backbone(args):
    position_embedding = build_position_encoding(args)
    train_backbone = args.lr_backbone > 0
    
    # 检查是否使用多尺度
    if hasattr(args, 'multi_scale') and args.multi_scale:
        # 使用多尺度骨干网络
        backbone = MultiScaleBackbone(args.backbone, train_backbone, args.dilation)
        
        # 确定使用哪个尺度
        use_scale = getattr(args, 'use_scale', 'p3')  # 默认使用p3尺度
        
        model = MultiScaleJoiner(backbone, position_embedding, use_scale=use_scale)
        model.num_channels = 256  # FPN输出通道数
        
    else:
        # 原始单尺度骨干网络
        return_interm_layers = args.masks
        backbone = Backbone(args.backbone, train_backbone, return_interm_layers, args.dilation)
        model = Joiner(backbone, position_embedding)
        model.num_channels = backbone.num_channels
        
    return model    




'''
def build_backbone(args):
    position_embedding = build_position_encoding(args)
    train_backbone = args.lr_backbone > 0
    return_interm_layers = args.masks
    backbone = Backbone(args.backbone, train_backbone, return_interm_layers, args.dilation)
    model = Joiner(backbone, position_embedding)
    model.num_channels = backbone.num_channels
    return model
'''