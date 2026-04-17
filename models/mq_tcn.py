import torch
import torch.nn as nn
from models.tcn_components import TCNBlock

class MultiHeadTCN(nn.Module):
    def __init__(self, in_channels, num_heads=3, hidden_channels=16, use_ttq=True, t=0.05):
        super().__init__()
        self.num_heads = num_heads
        self.heads = nn.ModuleList()
        for i in range(num_heads):
            dilation = 2 ** i
            self.heads.append(nn.Sequential(
                TCNBlock(in_channels, hidden_channels, dilation=dilation, use_ttq=use_ttq, t=t),
                TCNBlock(hidden_channels, hidden_channels, dilation=dilation*2, use_ttq=use_ttq, t=t)
            ))
        self.pointwise_conv = nn.Conv1d(hidden_channels * num_heads, hidden_channels, 1)

    def forward(self, x):
        head_outputs = []
        for head in self.heads:
            head_outputs.append(head(x))
        out = torch.cat(head_outputs, dim=1)
        return self.pointwise_conv(out)

class MQTCN(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, use_ttq=True, t=0.05):
        super().__init__()
        self.multi_head_tcn = MultiHeadTCN(in_channels, use_ttq=use_ttq, t=t)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(16, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.multi_head_tcn(x)
        x = self.global_avg_pool(x).squeeze(-1)
        x = self.classifier(x)
        return x

def build_mtcn(in_channels=3, num_classes=2):
    return MQTCN(in_channels, num_classes, use_ttq=False)

def build_mqtcn(in_channels=3, num_classes=2, t=0.05):
    return MQTCN(in_channels, num_classes, use_ttq=True, t=t)