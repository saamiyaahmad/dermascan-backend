"""TriHybrid model architecture copied from the user's training notebook."""
import torch
from torch import nn
import timm

CNN_MODEL_NAME = "convnextv2_tiny.fcmae_ft_in22k_in1k"
TRANSFORMER_MODEL_NAME = "swin_tiny_patch4_window7_224"


class StructuralFeatureBranch(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        self.edge_conv = nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False)
        self._init_sobel(self.edge_conv)
        self.color_stats = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.backbone = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(256, out_dim)

    @staticmethod
    def _init_sobel(conv):
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = sobel_x.t()
        with torch.no_grad():
            for i in range(conv.out_channels):
                kernel = sobel_x if i % 2 == 0 else sobel_y
                for c in range(conv.in_channels):
                    conv.weight[i, c] = kernel + 0.01 * torch.randn_like(kernel)

    def forward(self, x):
        edges = self.edge_conv(x)
        colors = self.color_stats(x)
        feat = torch.cat([edges, colors], dim=1)
        feat = self.backbone(feat).flatten(1)
        return self.proj(feat)


class GatedMultiBranchFusion(nn.Module):
    def __init__(self, cnn_dim, trans_dim, struct_dim, fused_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.cnn_proj = nn.Linear(cnn_dim, fused_dim)
        self.trans_proj = nn.Linear(trans_dim, fused_dim)
        self.struct_proj = nn.Linear(struct_dim, fused_dim)
        self.cnn_to_trans_attn = nn.MultiheadAttention(
            fused_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.trans_to_cnn_attn = nn.MultiheadAttention(
            fused_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm_cnn = nn.LayerNorm(fused_dim)
        self.norm_trans = nn.LayerNorm(fused_dim)
        self.gate = nn.Sequential(
            nn.Linear(fused_dim * 3, fused_dim),
            nn.GELU(),
            nn.Linear(fused_dim, 3),
        )
        self.out_mlp = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, cnn_tokens, trans_tokens, struct_vec):
        c = self.cnn_proj(cnn_tokens)
        t = self.trans_proj(trans_tokens)
        s = self.struct_proj(struct_vec)
        c_att, _ = self.cnn_to_trans_attn(query=c, key=t, value=t)
        t_att, _ = self.trans_to_cnn_attn(query=t, key=c, value=c)
        c = self.norm_cnn(c + c_att).mean(dim=1)
        t = self.norm_trans(t + t_att).mean(dim=1)
        gate_input = torch.cat([c, t, s], dim=1)
        gate_weights = torch.softmax(self.gate(gate_input), dim=1)
        stacked = torch.stack([c, t, s], dim=1)
        fused = (stacked * gate_weights.unsqueeze(-1)).sum(dim=1)
        return self.out_mlp(fused), gate_weights


class TriHybridModel(nn.Module):
    def __init__(
        self,
        num_classes,
        cnn_name=CNN_MODEL_NAME,
        trans_name=TRANSFORMER_MODEL_NAME,
        fused_dim=512,
        struct_dim=256,
        pretrained=True,
        drop_path_rate=0.2,
    ):
        super().__init__()
        self.cnn_branch = timm.create_model(
            cnn_name, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path_rate
        )
        self.trans_branch = timm.create_model(trans_name, pretrained=pretrained, num_classes=0)
        self.struct_branch = StructuralFeatureBranch(out_dim=struct_dim)
        cnn_dim = self.cnn_branch.num_features
        trans_dim = self.trans_branch.num_features
        self.fusion = GatedMultiBranchFusion(cnn_dim, trans_dim, struct_dim, fused_dim=fused_dim)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(fused_dim, num_classes))

    def forward(self, x, return_gates=False):
        cnn_feat = self.cnn_branch.forward_features(x)
        trans_feat = self.trans_branch.forward_features(x)
        struct_feat = self.struct_branch(x)
        cnn_tokens = cnn_feat.flatten(2).transpose(1, 2)
        trans_tokens = trans_feat.flatten(1, 2)
        fused, gate_weights = self.fusion(cnn_tokens, trans_tokens, struct_feat)
        logits = self.classifier(fused)
        if return_gates:
            return logits, gate_weights
        return logits


def build_model(num_classes, pretrained=False):
    # The deployment loads trained weights, so pretrained downloads are unnecessary.
    return TriHybridModel(num_classes=num_classes, pretrained=pretrained)
