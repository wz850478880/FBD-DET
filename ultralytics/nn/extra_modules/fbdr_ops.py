"""
Foreground-Background Decoupled Recalibration (FBDR)
第三创新点：前景—背景解耦重校准模块

特点：
1) 作为普通 YAML 模块插入网络，支持一键开关，便于消融；
2) 不修改 TBDSMulti / TBDSDSIMulti 原始代码；
3) 不改 matcher / criterion / train engine；
4) 输入输出尺寸与通道完全一致，可分别作用于 P4/P5；
5) 使用小初始化残差，避免训练初期破坏 DEIM 原始特征。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    """Conv + BN + SiLU，保持与当前 DEIM 扩展模块风格一致。"""
    def __init__(self, c1, c2, k=1, s=1, p=None, groups=1, act=True):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DWConvBNAct(nn.Module):
    """Depthwise separable conv，用于降低 FBDR 计算量。"""
    def __init__(self, c1, c2, k=3, act=True):
        super().__init__()
        self.dw = ConvBNAct(c1, c1, k=k, groups=c1, act=act)
        self.pw = ConvBNAct(c1, c2, k=1, act=act)

    def forward(self, x):
        return self.pw(self.dw(x))


class FBDR(nn.Module):
    """
    FBDR: Foreground-Background Decoupled Recalibration
    前景—背景解耦重校准模块。

    推荐放置位置：TBDSDSIMulti 之后，TransformerEncoderBlock 之前。

    输入：
        feat: [B, C, H, W]
    输出：
        out : [B, C, H, W]

    核心思想：
        TBDS 负责发现目标—背景差异结构；
        DSI 负责把语义一致的结构注入检测特征；
        FBDR 进一步把注入后的响应解耦为 foreground-likely 与 background-likely 两部分，
        对真实小目标相关响应做轻量补偿，对伪目标背景响应做残差抑制。

    该模块是一个普通网络层，可以通过 YAML 添加/删除，便于消融实验。
    """
    def __init__(
        self,
        channels,
        hidden_channels=32,
        center_kernel=3,
        surround_kernel=7,
        init_gamma=0.03,
        init_beta=0.03,
        use_channel_gate=True,
    ):
        super().__init__()
        assert center_kernel % 2 == 1 and surround_kernel % 2 == 1
        assert surround_kernel > center_kernel, "surround_kernel 应大于 center_kernel"

        self.channels = int(channels)
        self.hidden_channels = int(hidden_channels)
        self.center_kernel = int(center_kernel)
        self.surround_kernel = int(surround_kernel)
        self.use_channel_gate = bool(use_channel_gate)

        self.proj = ConvBNAct(channels, hidden_channels, k=1)

        # 差异表征：原特征、中心-邻域差异、局部方差
        self.decouple_fuse = nn.Sequential(
            ConvBNAct(hidden_channels * 3, hidden_channels, k=1),
            DWConvBNAct(hidden_channels, hidden_channels, k=3),
        )

        # 前景响应：倾向于保留局部突出的紧凑响应
        self.fg_gate = nn.Sequential(
            DWConvBNAct(hidden_channels, hidden_channels, k=3),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        # 背景响应：倾向于抑制大面积纹理、道路/海浪/建筑边缘等伪目标背景
        self.bg_gate = nn.Sequential(
            DWConvBNAct(hidden_channels, hidden_channels, k=3),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        self.fg_delta = nn.Sequential(
            ConvBNAct(hidden_channels, channels, k=1),
            ConvBNAct(channels, channels, k=3, groups=channels, act=False),
        )
        self.bg_delta = nn.Sequential(
            ConvBNAct(hidden_channels, channels, k=1),
            ConvBNAct(channels, channels, k=3, groups=channels, act=False),
        )

        if self.use_channel_gate:
            mid = max(hidden_channels // 2, 8)
            self.channel_gate = nn.Sequential(
                nn.Conv2d(hidden_channels, mid, kernel_size=1, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(mid, channels, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.channel_gate = None

        # 小初始化，保证加入模块后训练初期接近恒等映射
        self.gamma = nn.Parameter(torch.tensor(float(init_gamma)))
        self.beta = nn.Parameter(torch.tensor(float(init_beta)))

        # 仅用于可视化/调试，不参与训练逻辑
        self.last_fg_gate = None
        self.last_bg_gate = None

    def _local_stats(self, z):
        ck = self.center_kernel
        sk = self.surround_kernel
        center = F.avg_pool2d(z, kernel_size=ck, stride=1, padding=ck // 2)
        surround = F.avg_pool2d(z, kernel_size=sk, stride=1, padding=sk // 2)

        # 中心-邻域差异：小目标通常表现为局部紧凑突变
        center_surround = (center - surround).abs()

        # 局部方差：刻画背景纹理起伏与目标局部响应差异
        mean = surround
        mean_sq = F.avg_pool2d(z * z, kernel_size=sk, stride=1, padding=sk // 2)
        var = (mean_sq - mean * mean).clamp_min(0.0)
        return center_surround, var

    def forward(self, feat):
        z = self.proj(feat)
        cs, var = self._local_stats(z)
        decouple = self.decouple_fuse(torch.cat([z, cs, var], dim=1))

        fg = self.fg_gate(decouple)

        # hard background proxy：背景门控需要避开前景门控，防止目标被同时增强和抑制
        bg = self.bg_gate(decouple) * (1.0 - fg)

        if self.channel_gate is not None:
            ch = self.channel_gate(F.adaptive_avg_pool2d(decouple, 1))
        else:
            ch = 1.0

        fg_delta = self.fg_delta(decouple)
        bg_delta = self.bg_delta(decouple)

        out = feat + self.gamma * fg * ch * fg_delta - self.beta * bg * ch * bg_delta

        self.last_fg_gate = fg.detach()
        self.last_bg_gate = bg.detach()
        return out
