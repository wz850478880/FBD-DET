import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    """Conv + BN + SiLU，和当前工程中的卷积风格保持一致"""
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
    """深度可分离卷积，降低 DSI 的计算量"""
    def __init__(self, c1, c2, k=3, act=True):
        super().__init__()
        self.dw = ConvBNAct(c1, c1, k=k, groups=c1, act=act)
        self.pw = ConvBNAct(c1, c2, k=1, act=act)

    def forward(self, x):
        return self.pw(self.dw(x))


class FixedStructureExtractor(nn.Module):
    """
    固定结构提取器：
    使用 Sobel + Laplacian 提取边界和轮廓响应。
    这些响应不直接作为最终增强结果，而是作为目标—背景差异建模的基础线索。
    """
    def __init__(self):
        super().__init__()

        sobel_x = torch.tensor(
            [[1, 0, -1],
             [2, 0, -2],
             [1, 0, -1]], dtype=torch.float32
        ).view(1, 1, 3, 3)

        sobel_y = torch.tensor(
            [[1, 2, 1],
             [0, 0, 0],
             [-1, -2, -1]], dtype=torch.float32
        ).view(1, 1, 3, 3)

        laplace = torch.tensor(
            [[0, 1, 0],
             [1, -4, 1],
             [0, 1, 0]], dtype=torch.float32
        ).view(1, 1, 3, 3)

        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)
        self.register_buffer("laplace", laplace)

    def _depthwise_conv(self, x, kernel):
        c = x.shape[1]
        weight = kernel.to(device=x.device, dtype=x.dtype).repeat(c, 1, 1, 1)
        return F.conv2d(x, weight, padding=1, groups=c)

    def forward(self, x):
        gx = self._depthwise_conv(x, self.sobel_x)
        gy = self._depthwise_conv(x, self.sobel_y)
        gl = self._depthwise_conv(x, self.laplace)

        edge = gx.abs() + gy.abs()
        contour = gl.abs()

        return edge, contour


class LocalTextureContrast(nn.Module):
    """
    局部纹理差异分支：
    用局部残差和局部方差描述小目标与周围背景之间的细微纹理差异。
    """
    def __init__(self, channels, hidden_channels, kernel_size=5):
        super().__init__()
        assert kernel_size % 2 == 1
        self.kernel_size = kernel_size
        self.proj = ConvBNAct(channels * 2, hidden_channels, k=1)

    def forward(self, x):
        k = self.kernel_size
        pad = k // 2

        local_mean = F.avg_pool2d(x, kernel_size=k, stride=1, padding=pad)
        local_mean_sq = F.avg_pool2d(x * x, kernel_size=k, stride=1, padding=pad)

        # 局部高频残差
        residual = (x - local_mean).abs()

        # 局部方差，反映邻域纹理起伏
        variance = (local_mean_sq - local_mean * local_mean).clamp_min(0.0)

        return self.proj(torch.cat([residual, variance], dim=1))


class CenterSurroundContrast(nn.Module):
    """
    中心—邻域差异分支：
    小窗口表示局部目标响应，大窗口表示邻域背景趋势。
    二者差异越明显，说明该区域越可能包含小目标结构。
    """
    def __init__(self, channels, hidden_channels, small_kernel=3, large_kernel=7):
        super().__init__()
        assert small_kernel % 2 == 1 and large_kernel % 2 == 1
        assert large_kernel > small_kernel

        self.small_kernel = small_kernel
        self.large_kernel = large_kernel
        self.proj = ConvBNAct(channels, hidden_channels, k=1)

    def forward(self, x):
        sk = self.small_kernel
        lk = self.large_kernel

        small = F.avg_pool2d(x, kernel_size=sk, stride=1, padding=sk // 2)
        large = F.avg_pool2d(x, kernel_size=lk, stride=1, padding=lk // 2)

        contrast = (small - large).abs()
        return self.proj(contrast)


class DiscriminativeStructureInjection(nn.Module):
    """
    DSI：判别式结构注入模块

    输入：
        feat      : 当前检测特征，如 P4/P5，形状 [B, C, H, W]
        structure : TBDS 输出的结构特征，形状 [B, hidden, H, W]
        tb_map    : 目标—背景差异响应图，形状 [B, 1, H, W]

    作用：
        不是简单把结构特征加到检测特征上，
        而是根据“语义特征—结构特征”的一致性，选择性注入目标相关结构信息。
    """
    def __init__(self, channels, hidden_channels=32, init_gamma=0.05, use_structure_map=True):
        super().__init__()
        self.use_structure_map = use_structure_map

        # 将检测语义特征压缩到 hidden 维度，用于和结构特征比较
        self.semantic_proj = ConvBNAct(channels, hidden_channels, k=1)

        # 结构特征转换到检测特征通道
        self.structure_to_feat = nn.Sequential(
            ConvBNAct(hidden_channels, channels, k=1),
            ConvBNAct(channels, channels, k=3, groups=channels, act=False)
        )

        # 空间门控：判断哪些位置适合注入结构信息
        # 输入包含 semantic、structure、差异项、交互项和 tb_map
        gate_in = hidden_channels * 4 + 1
        self.spatial_gate = nn.Sequential(
            ConvBNAct(gate_in, hidden_channels, k=1),
            DWConvBNAct(hidden_channels, hidden_channels, k=3),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # 通道门控：判断哪些通道更需要结构信息
        mid = max(hidden_channels // 2, 8)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(hidden_channels * 2, mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

        # 残差增强系数，初始化较小，避免训练初期破坏原始 DEIM 特征
        self.gamma = nn.Parameter(torch.tensor(float(init_gamma)))

        self.last_spatial_gate = None

    def forward(self, feat, structure, tb_map):
        sem = self.semantic_proj(feat)

        # 语义和结构的一致性建模
        diff = (sem - structure).abs()
        interact = sem * structure

        gate_input = torch.cat([sem, structure, diff, interact, tb_map], dim=1)
        spatial = self.spatial_gate(gate_input)

        # 结构响应图和学习到的空间门控进行融合
        # 这样既保留 TBDS 的目标—背景差异先验，又允许模型自适应调整注入位置
        if self.use_structure_map:
            spatial = 0.5 * spatial + 0.5 * tb_map

        # 通道门控使用全局语义与全局结构共同决定
        channel_context = torch.cat([
            F.adaptive_avg_pool2d(sem, 1),
            F.adaptive_avg_pool2d(structure, 1)
        ], dim=1)
        channel = self.channel_gate(channel_context)

        delta = self.structure_to_feat(structure)

        out = feat + self.gamma * spatial * channel * delta

        self.last_spatial_gate = spatial.detach()
        return out


class TBDSDSIMulti(nn.Module):
    """
    TBDS + DSI 联合模块

    输入：
        x = [source_feat, target_feat1, target_feat2, ...]
        推荐用法：
        x = [P3_proj, P4_proj, P5_proj]

    输出：
        enhanced_feats = [enhanced_P4, enhanced_P5]

    设计目标：
        TBDS 负责提取目标—背景差异结构；
        DSI 负责判断结构信息与检测语义是否一致，并选择性注入。
    """
    def __init__(
        self,
        c_list,
        hidden_channels=32,
        texture_kernel=5,
        small_kernel=3,
        large_kernel=7,
        init_gamma=0.05,
        use_structure_map=True
    ):
        super().__init__()

        assert isinstance(c_list, (list, tuple)) and len(c_list) >= 2, \
            "TBDSDSIMulti 需要输入 [source_ch, target_ch1, target_ch2, ...]"

        self.source_ch = c_list[0]
        self.target_channels = list(c_list[1:])
        self.hidden_channels = hidden_channels

        # 结构源特征投影
        self.source_proj = ConvBNAct(self.source_ch, hidden_channels, k=1)

        self.structure_extractor = FixedStructureExtractor()

        self.edge_proj = ConvBNAct(hidden_channels, hidden_channels, k=3)
        self.contour_proj = ConvBNAct(hidden_channels, hidden_channels, k=3)

        self.texture_branch = LocalTextureContrast(
            hidden_channels,
            hidden_channels,
            kernel_size=texture_kernel
        )

        self.center_surround_branch = CenterSurroundContrast(
            hidden_channels,
            hidden_channels,
            small_kernel=small_kernel,
            large_kernel=large_kernel
        )

        # 融合边界、轮廓、纹理、中心—邻域差异
        self.structure_fuse = nn.Sequential(
            ConvBNAct(hidden_channels * 5, hidden_channels, k=1),
            DWConvBNAct(hidden_channels, hidden_channels, k=3)
        )

        # 生成目标—背景差异响应图
        self.map_head = nn.Sequential(
            ConvBNAct(hidden_channels, hidden_channels, k=3, groups=hidden_channels),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # 每个尺度一个 DSI，避免不同尺度强行共享门控
        self.injectors = nn.ModuleList([
            DiscriminativeStructureInjection(
                channels=c,
                hidden_channels=hidden_channels,
                init_gamma=init_gamma,
                use_structure_map=use_structure_map
            )
            for c in self.target_channels
        ])

        self.last_tb_maps = None
        self.last_gates = None

    def forward(self, x):
        assert isinstance(x, (list, tuple)), "TBDSDSIMulti 输入必须是 list/tuple"
        assert len(x) == len(self.target_channels) + 1, \
            f"输入数量不匹配，期望 {len(self.target_channels) + 1} 个，实际 {len(x)} 个"

        source_feat = x[0]
        target_feats = list(x[1:])

        # 1. 结构源特征
        src = self.source_proj(source_feat)

        # 2. 边界与轮廓
        edge, contour = self.structure_extractor(src)
        edge = self.edge_proj(edge)
        contour = self.contour_proj(contour)

        # 3. 局部纹理差异
        texture = self.texture_branch(src)

        # 4. 中心—邻域背景差异
        center_surround = self.center_surround_branch(src)

        # 5. 得到目标—背景差异结构特征
        structure = self.structure_fuse(
            torch.cat([src, edge, contour, texture, center_surround], dim=1)
        )

        # 6. 结构响应图
        tb_map = self.map_head(structure)

        enhanced_feats = []
        tb_maps = []
        gates = []

        for feat, injector in zip(target_feats, self.injectors):
            target_size = feat.shape[-2:]

            structure_s = F.interpolate(
                structure,
                size=target_size,
                mode="bilinear",
                align_corners=False
            )
            tb_map_s = F.interpolate(
                tb_map,
                size=target_size,
                mode="bilinear",
                align_corners=False
            )

            enhanced = injector(feat, structure_s, tb_map_s)

            enhanced_feats.append(enhanced)
            tb_maps.append(tb_map_s.detach())

            if injector.last_spatial_gate is not None:
                gates.append(injector.last_spatial_gate.detach())

        self.last_tb_maps = tb_maps
        self.last_gates = gates

        return enhanced_feats


class SelectIndex(nn.Module):
    """从 list 输出中取某一个尺度特征，配合 YOLO-style YAML 使用"""
    def __init__(self, index=0):
        super().__init__()
        self.index = index

    def forward(self, x):
        return x[self.index]