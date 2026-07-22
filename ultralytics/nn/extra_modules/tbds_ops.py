import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    """Conv + BN + SiLU，保持和当前工程风格一致"""
    def __init__(self, c1, c2, k=1, s=1, p=None, groups=1, act=True):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class FixedStructureExtractor(nn.Module):
    """
    固定结构提取器：
    使用 Sobel + Laplacian 提取边界和轮廓响应。
    注意：这里不是直接增强所有边缘，而是为后续“目标-背景差异建模”提供基础结构线索。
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

    def _dw_conv(self, x, kernel):
        c = x.shape[1]
        weight = kernel.to(device=x.device, dtype=x.dtype).repeat(c, 1, 1, 1)
        return F.conv2d(x, weight, padding=1, groups=c)

    def forward(self, x):
        gx = self._dw_conv(x, self.sobel_x)
        gy = self._dw_conv(x, self.sobel_y)
        gl = self._dw_conv(x, self.laplace)

        # abs 比 sqrt 更稳定，计算也更轻
        edge = gx.abs() + gy.abs()
        contour = gl.abs()

        return edge, contour


class LocalTextureContrast(nn.Module):
    """
    局部纹理差异建模：
    小目标像素少，绝对纹理不一定丰富，但它与周围背景之间常存在局部差异。
    这里用局部残差和局部方差描述这种细粒度纹理变化。
    """
    def __init__(self, channels, hidden_channels, kernel_size=5):
        super().__init__()
        assert kernel_size % 2 == 1, "texture kernel_size 必须是奇数"
        self.kernel_size = kernel_size
        self.proj = ConvBNAct(channels * 2, hidden_channels, k=1)

    def forward(self, x):
        k = self.kernel_size
        pad = k // 2

        local_mean = F.avg_pool2d(x, kernel_size=k, stride=1, padding=pad)
        local_mean_sq = F.avg_pool2d(x * x, kernel_size=k, stride=1, padding=pad)

        # 高频残差：刻画局部突变
        residual = (x - local_mean).abs()

        # 局部方差：刻画邻域纹理起伏
        variance = (local_mean_sq - local_mean * local_mean).clamp_min(0.0)

        texture = torch.cat([residual, variance], dim=1)
        return self.proj(texture)


class CenterSurroundContrast(nn.Module):
    """
    中心-邻域差异建模：
    small window 近似局部目标结构，large window 近似邻域背景趋势。
    二者差异越明显，越可能是独立小目标或目标边界区域。
    """
    def __init__(self, channels, hidden_channels, small_kernel=3, large_kernel=9):
        super().__init__()
        assert small_kernel % 2 == 1 and large_kernel % 2 == 1
        assert large_kernel > small_kernel, "large_kernel 应大于 small_kernel"

        self.small_kernel = small_kernel
        self.large_kernel = large_kernel
        self.proj = ConvBNAct(channels, hidden_channels, k=1)

    def forward(self, x):
        sk = self.small_kernel
        lk = self.large_kernel

        local_small = F.avg_pool2d(x, kernel_size=sk, stride=1, padding=sk // 2)
        local_large = F.avg_pool2d(x, kernel_size=lk, stride=1, padding=lk // 2)

        # 中心区域与邻域背景的相对差异
        contrast = (local_small - local_large).abs()
        return self.proj(contrast)


class SelectIndex(nn.Module):
    """
    从列表输出中取指定索引。
    用于配合 YOLO-style YAML：TBDSMulti 输出 [enhanced_P4, enhanced_P5]，
    后续通过 SelectIndex 分别取出 P4 和 P5。
    """
    def __init__(self, index=0):
        super().__init__()
        self.index = index

    def forward(self, x):
        return x[self.index]


class TBDSMulti(nn.Module):
    """
    Target-Background Differential Structure Module
    目标—背景差异结构表征模块

    输入：
        x = [shallow_feat, feat_l1, feat_l2, ...]
        例如 [P2, P4, P5]

    输出：
        enhanced_feats = [enhanced_P4, enhanced_P5]

    核心思想：
        不直接增强所有边缘，而是建模“潜在目标区域与邻域背景之间的结构差异”。
        通过边界、轮廓、局部纹理、中心-邻域差异共同生成判别式结构响应，
        再结合深层语义特征进行尺度自适应增强。
    """
    def __init__(
        self,
        c_list,
        hidden_channels=64,
        texture_kernel=5,
        small_kernel=3,
        large_kernel=9,
        init_gamma=0.05,
        use_semantic_guide=True,
    ):
        super().__init__()

        assert isinstance(c_list, (list, tuple)) and len(c_list) >= 2, \
            "TBDSMulti 的输入通道 c_list 至少应包含 [shallow_ch, target_ch]"

        self.shallow_ch = c_list[0]
        self.target_channels = list(c_list[1:])
        self.hidden_channels = hidden_channels
        self.use_semantic_guide = use_semantic_guide

        # 浅层特征投影，降低计算量
        self.shallow_proj = ConvBNAct(self.shallow_ch, hidden_channels, k=1)

        # 固定边界/轮廓提取
        self.structure_extractor = FixedStructureExtractor()

        self.edge_proj = ConvBNAct(hidden_channels, hidden_channels, k=3)
        self.contour_proj = ConvBNAct(hidden_channels, hidden_channels, k=3)

        # 局部纹理差异
        self.texture_branch = LocalTextureContrast(
            hidden_channels,
            hidden_channels,
            kernel_size=texture_kernel
        )

        # 中心-邻域差异
        self.center_surround_branch = CenterSurroundContrast(
            hidden_channels,
            hidden_channels,
            small_kernel=small_kernel,
            large_kernel=large_kernel
        )

        # 融合浅层结构线索，形成基础结构表示
        self.base_fuse = nn.Sequential(
            ConvBNAct(hidden_channels * 5, hidden_channels, k=1),
            ConvBNAct(hidden_channels, hidden_channels, k=3)
        )

        # 深层语义引导分支：用于抑制无关背景边缘
        if use_semantic_guide:
            self.semantic_projs = nn.ModuleList([
                ConvBNAct(c, hidden_channels, k=1) for c in self.target_channels
            ])

            # base_structure、semantic_guide、二者交互项
            guide_in_channels = hidden_channels * 3
        else:
            self.semantic_projs = None
            guide_in_channels = hidden_channels

        # 每个目标尺度使用独立的判别图生成器
        self.level_fuse = nn.ModuleList([
            nn.Sequential(
                ConvBNAct(guide_in_channels, hidden_channels, k=1),
                ConvBNAct(hidden_channels, hidden_channels, k=3)
            )
            for _ in self.target_channels
        ])

        self.map_heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_channels, hidden_channels // 2, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(hidden_channels // 2),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden_channels // 2, 1, kernel_size=1),
                nn.Sigmoid()
            )
            for _ in self.target_channels
        ])

        # 将结构特征映射到对应目标层通道
        self.out_projs = nn.ModuleList([
            ConvBNAct(hidden_channels, c, k=1) for c in self.target_channels
        ])

        # 残差增强强度，初始化较小，避免训练初期破坏 DEIM 原有特征
        self.gamma = nn.Parameter(torch.ones(len(self.target_channels)) * float(init_gamma))

        # 便于后续可视化调试
        self.last_tb_maps = None

    def forward(self, x):
        """
        x: list[Tensor]
           x[0] 为浅层特征，如 P2/4
           x[1:] 为需要增强的深层特征，如 P4/16、P5/32
        """
        assert isinstance(x, (list, tuple)) and len(x) == len(self.target_channels) + 1, \
            f"TBDSMulti 期望输入 {len(self.target_channels) + 1} 个特征，实际得到 {len(x)} 个"

        shallow_feat = x[0]
        target_feats = list(x[1:])

        # 1. 浅层特征统一投影
        shallow = self.shallow_proj(shallow_feat)

        # 2. 提取边界与轮廓结构
        edge, contour = self.structure_extractor(shallow)
        edge = self.edge_proj(edge)
        contour = self.contour_proj(contour)

        # 3. 提取局部纹理差异
        texture = self.texture_branch(shallow)

        # 4. 提取中心-邻域背景差异
        center_surround = self.center_surround_branch(shallow)

        # 5. 融合得到基础结构表示
        # shallow 保留原始浅层信息，edge/contour/texture/center_surround 提供结构差异线索
        base_structure = self.base_fuse(
            torch.cat([shallow, edge, contour, texture, center_surround], dim=1)
        )

        enhanced_feats = []
        tb_maps_for_vis = []

        for i, feat in enumerate(target_feats):
            target_size = feat.shape[-2:]

            if self.use_semantic_guide:
                # 6. 深层语义引导：利用目标层语义信息过滤无关背景边缘
                semantic = self.semantic_projs[i](feat)
                semantic = F.interpolate(
                    semantic,
                    size=base_structure.shape[-2:],
                    mode="bilinear",
                    align_corners=False
                )

                # 结构-语义交互项：只有结构线索和语义线索一致时才更容易被增强
                joint = torch.cat(
                    [base_structure, semantic, base_structure * semantic],
                    dim=1
                )
            else:
                joint = base_structure

            # 7. 当前尺度的目标-背景差异结构特征
            level_structure = self.level_fuse[i](joint)

            # 8. 当前尺度的目标-背景差异响应图
            tb_map = self.map_heads[i](level_structure)

            # 9. 使用响应图进行门控，抑制背景无效边缘
            level_structure = level_structure * tb_map

            # 10. 对齐到目标特征尺度
            level_structure = F.interpolate(
                level_structure,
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

            # 11. 通道对齐并残差注入
            structure_out = self.out_projs[i](level_structure)

            # gamma 初始较小，训练后自动学习增强强度
            enhanced = feat + self.gamma[i] * tb_map_s * structure_out

            enhanced_feats.append(enhanced)
            tb_maps_for_vis.append(tb_map_s.detach())

        self.last_tb_maps = tb_maps_for_vis
        return enhanced_feats