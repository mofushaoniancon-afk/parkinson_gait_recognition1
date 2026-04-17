import torch
import torch.nn as nn
import torch.nn.functional as F


class Chomp1d(nn.Module):

    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class HSwish(nn.Module):

    def forward(self, x):
        return x * F.relu6(x + 3) / 6


class TTQ(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, t=0.05):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.t = t

        self.full_weight = nn.Parameter(torch.Tensor(out_channels, in_channels, kernel_size))
        self.Wn = nn.Parameter(torch.tensor(1.0))
        self.Wp = nn.Parameter(torch.tensor(1.0))

        nn.init.kaiming_normal_(self.full_weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        weight = self.full_weight
        abs_weight = torch.abs(weight)
        sorted_weight = torch.sort(abs_weight.flatten())[0]
        threshold_idx = int((1 - self.t) * len(sorted_weight))
        delta = sorted_weight[threshold_idx]

        ternary_weight = torch.zeros_like(weight)
        ternary_weight[weight > delta] = self.Wp
        ternary_weight[weight < -delta] = -self.Wn

        return F.conv1d(x, ternary_weight, stride=self.stride, padding=self.padding, dilation=self.dilation)


class TCNBlock(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, use_ttq=True, t=0.05):
        super().__init__()
        padding = (kernel_size - 1) * dilation

        if use_ttq:
            self.conv1 = TTQ(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation, t=t)
            self.conv2 = TTQ(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation, t=t)
        else:
            self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
            self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation)

        self.chomp1 = Chomp1d(padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.hswish1 = HSwish()

        self.chomp2 = Chomp1d(padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.hswish2 = HSwish()

        # 残差连接
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.hswish = HSwish()

    def forward(self, x):
        out = self.conv1(x)
        out = self.chomp1(out)
        out = self.bn1(out)
        out = self.hswish1(out)

        out = self.conv2(out)
        out = self.chomp2(out)
        out = self.bn2(out)
        out = self.hswish2(out)

        res = self.downsample(x)
        return self.hswish(out + res)