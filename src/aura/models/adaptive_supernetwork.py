"""Shared-weight adaptive supernetwork."""

from typing import Dict, Iterable, Optional, Tuple

import torch
from torch import nn

from .adaptive_blocks import AdaptiveConvBlock
from .classification_heads import ClassificationHead
from .early_exit import EarlyExitPolicy


class AdaptiveSuperNetwork(nn.Module):
    """A 12-block CIFAR supernetwork with shared width slices and exits."""

    def __init__(self, num_classes: int = 100, max_depth: int = 12,
                 max_channels: int = 512, exit_depths=(3, 6, 9, 12)):
        super().__init__()
        if max_depth != 12:
            raise ValueError("Phase 1 requires max_depth=12")
        self.num_classes = num_classes
        self.max_depth = max_depth
        self.max_channels = max_channels
        self.exit_depths = tuple(exit_depths)

        self.stem = nn.Conv2d(3, max_channels, kernel_size=3, padding=1,
                              bias=False)
        self.stem_bn = nn.BatchNorm2d(max_channels)
        self.blocks = nn.ModuleList([
            AdaptiveConvBlock(max_channels, stride=2 if i in (4, 8) else 1)
            for i in range(max_depth)
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.heads = nn.ModuleDict({
            str(depth): ClassificationHead(max_channels, num_classes)
            for depth in self.exit_depths
        })
        self.final_head = ClassificationHead(max_channels, num_classes)

    def forward_features(self, x: torch.Tensor, depth: int,
                         channels: int) -> Dict[int, torch.Tensor]:
        if depth < 3 or depth > self.max_depth:
            raise ValueError("depth must be between 3 and 12")
        if channels not in (64, 128, 256, 512):
            raise ValueError("channels must be one of 64, 128, 256, 512")

        stem_weight = self.stem.weight[:channels]
        x = torch.nn.functional.conv2d(x, stem_weight, None, padding=1)
        x = torch.nn.functional.batch_norm(
            x,
            self.stem_bn.running_mean[:channels],
            self.stem_bn.running_var[:channels],
            self.stem_bn.weight[:channels],
            self.stem_bn.bias[:channels],
            self.training,
            self.stem_bn.momentum,
            self.stem_bn.eps,
        )
        x = torch.relu(x)

        features = {}
        for i, block in enumerate(self.blocks[:depth], start=1):
            x = block(x, channels)
            features[i] = x
        return features

    def forward(self, x: torch.Tensor, depth: int = 12,
                channels: int = 512,
                thresholds: Optional[Dict] = None) -> Dict[str, torch.Tensor]:
        features = self.forward_features(x, depth, channels)
        logits_by_exit = {}
        exited_logits = []
        policy = EarlyExitPolicy(thresholds or {}, minimum_depth=3)

        for exit_depth in self.exit_depths:
            if exit_depth > depth:
                continue
            pooled = self.pool(features[exit_depth]).flatten(1)
            logits = self.heads[str(exit_depth)](pooled, channels)
            logits_by_exit[str(exit_depth)] = logits
            predictions, confidence, should_exit = policy.route(logits, exit_depth)
            exited_logits.append((exit_depth, logits, should_exit))

        final_pooled = self.pool(features[depth]).flatten(1)
        selected = self.final_head(final_pooled, channels)
        return {
            "logits": selected,
            "logits_by_exit": logits_by_exit,
            "features": features,
        }

    @torch.inference_mode()
    def forward_adaptive(self, x: torch.Tensor, depth: int = 12, channels: int = 512,
                         minimum_confidence: float = 0.80,
                         maximum_entropy: float = 0.50,
                         distribution_shift: bool = False):
        """Execute per sample and stop at a suitable trained exit; existing forward is unchanged."""
        if x.ndim!=4:raise ValueError("expected NCHW image batch")
        if depth<3 or depth>self.max_depth:raise ValueError("depth must be between 3 and max_depth")
        if channels not in (64,128,256,512) or channels>self.max_channels:raise ValueError("unsupported channel width")
        outputs=[];depths=[];confidences=[];abstentions=[]
        for sample in x:
            current=sample.unsqueeze(0)
            sw=self.stem.weight[:channels]
            current=torch.relu(torch.nn.functional.batch_norm(
                torch.nn.functional.conv2d(current,sw,None,padding=1),
                self.stem_bn.running_mean[:channels],self.stem_bn.running_var[:channels],
                self.stem_bn.weight[:channels],self.stem_bn.bias[:channels],False,self.stem_bn.momentum,self.stem_bn.eps))
            selected=None;selected_depth=depth
            for block_depth,block in enumerate(self.blocks[:depth],start=1):
                current=block(current,channels)
                if block_depth not in self.exit_depths or block_depth>depth:continue
                pooled=self.pool(current).flatten(1);logits=self.heads[str(block_depth)](pooled,channels)
                probabilities=torch.softmax(logits.float(),dim=-1);confidence=probabilities.max(-1).values.item()
                entropy=(-(probabilities*probabilities.clamp_min(1e-12).log()).sum(-1)/torch.log(torch.tensor(float(probabilities.shape[-1]),device=probabilities.device))).item()
                if not distribution_shift and confidence>=minimum_confidence and entropy<=maximum_entropy:
                    selected=logits;selected_depth=block_depth;break
            if selected is None:
                selected=self.final_head(self.pool(current).flatten(1),channels)
                prob=torch.softmax(selected.float(),dim=-1);confidence=prob.max(-1).values.item()
            outputs.append(selected);depths.append(selected_depth);confidences.append(confidence);abstentions.append(confidence<minimum_confidence)
        return {"logits":torch.cat(outputs,dim=0),"exit_depths":depths,"confidence":confidences,"abstain":abstentions}

