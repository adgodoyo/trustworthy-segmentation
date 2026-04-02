"""2.5D U-Net backbone for abdominal segmentation."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Double convolution block: Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> ReLU."""
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None

    def forward(self, x):
        x = self.conv(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return x


class Encoder(nn.Module):
    """U-Net encoder with 4 downsampling blocks."""
    def __init__(self, in_channels=5, channels=[64, 128, 256, 512], dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.pools = nn.ModuleList()

        prev_ch = in_channels
        for ch in channels:
            self.blocks.append(ConvBlock(prev_ch, ch, dropout=dropout))
            self.pools.append(nn.MaxPool2d(2))
            prev_ch = ch

        # Alias for Grad-CAM target
        self.layer4 = self.blocks[-1]

    def forward(self, x):
        features = []
        for block, pool in zip(self.blocks, self.pools):
            x = block(x)
            features.append(x)
            x = pool(x)
        return x, features


class Decoder(nn.Module):
    """U-Net decoder with skip connections."""
    def __init__(self, channels=[512, 256, 128, 64], bottleneck_ch=1024, dropout=0.1):
        super().__init__()
        self.ups = nn.ModuleList()
        self.blocks = nn.ModuleList()

        prev_ch = bottleneck_ch
        for ch in channels:
            self.ups.append(nn.ConvTranspose2d(prev_ch, ch, 2, stride=2))
            self.blocks.append(ConvBlock(ch * 2, ch, dropout=dropout))
            prev_ch = ch

    def forward(self, x, encoder_features):
        for up, block, skip in zip(self.ups, self.blocks, reversed(encoder_features)):
            x = up(x)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
            x = block(x)
        return x


class EvidentialUNet(nn.Module):
    """
    2.5D Evidential U-Net.

    Input: (B, window_size, H, W) - stack of adjacent slices
    Output: dict with predictions, uncertainty maps, and embeddings
    """
    def __init__(self, config: dict):
        super().__init__()
        model_cfg = config.get('model', {})
        enc_channels = model_cfg.get('encoder_channels', [64, 128, 256, 512])
        bottleneck_ch = model_cfg.get('bottleneck_channels', 1024)
        dropout = model_cfg.get('dropout', 0.1)
        num_classes = config.get('classes', {}).get('num_classes', 8)
        window_size = config.get('preprocessing', {}).get('window_size', 5)

        self.num_classes = num_classes
        self.evidential = model_cfg.get('evidential', True)

        self.encoder = Encoder(in_channels=window_size, channels=enc_channels, dropout=dropout)
        self.bottleneck = ConvBlock(enc_channels[-1], bottleneck_ch, dropout=dropout)
        self.decoder = Decoder(channels=list(reversed(enc_channels)), bottleneck_ch=bottleneck_ch, dropout=dropout)

        self.head = nn.Conv2d(enc_channels[0], num_classes, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        enc_out, features = self.encoder(x)
        bottleneck = self.bottleneck(enc_out)
        bottleneck_spatial = bottleneck
        embedding = F.adaptive_avg_pool2d(bottleneck, 1).squeeze(-1).squeeze(-1)
        dec_out = self.decoder(bottleneck, features)
        raw_output = self.head(dec_out)

        if self.evidential:
            evidence = F.softplus(raw_output)
            alpha = evidence + 1
            S = alpha.sum(dim=1, keepdim=True)
            probs = alpha / S
            epistemic = self.num_classes / S
            aleatoric = -(probs * torch.log(probs + 1e-10)).sum(dim=1, keepdim=True)
            segmentation = probs.argmax(dim=1)

            return {
                'logits': evidence,
                'alpha': alpha,
                'probs': probs,
                'epistemic': epistemic,
                'aleatoric': aleatoric,
                'bottleneck_spatial': bottleneck_spatial,
                'embedding': embedding,
                'segmentation': segmentation,
            }
        else:
            probs = F.softmax(raw_output, dim=1)
            return {
                'logits': raw_output,
                'probs': probs,
                'bottleneck_spatial': bottleneck_spatial,
                'embedding': embedding,
                'segmentation': probs.argmax(dim=1),
            }
