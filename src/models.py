import torch
import torch.nn as nn
import torchvision.models as models

from .config import CONFIG


class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super(AttentionBlock, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class SpatialAttentionPooling(nn.Module):
    def __init__(self, in_channels):
        super(SpatialAttentionPooling, self).__init__()
        self.att_conv = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        b, c, h, w = x.size()
        att_map = self.att_conv(x)
        att_map = att_map.view(b, 1, -1)
        att_map = self.softmax(att_map)
        att_map = att_map.view(b, 1, h, w)
        x_weighted = x * att_map
        out = torch.sum(x_weighted, dim=(2, 3), keepdim=True)
        return out


class YNet(nn.Module):
    def __init__(self, n_shapes=5, mode='full'):
        super(YNet, self).__init__()
        self.mode = mode

        resnet = models.resnet34(pretrained=True)
        self.first_conv = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.first_conv.weight.data = resnet.conv1.weight.data.sum(dim=1, keepdim=True)
        self.enc0 = nn.Sequential(self.first_conv, resnet.bn1, resnet.relu)
        self.pool = resnet.maxpool
        self.enc1 = resnet.layer1
        self.enc2 = resnet.layer2
        self.enc3 = resnet.layer3
        self.enc4 = resnet.layer4

        if self.mode != 'reg_only':
            self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.att1 = AttentionBlock(F_g=512, F_l=256, F_int=128)
            self.conv1 = DoubleConv(512 + 256, 256)

            self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.att2 = AttentionBlock(F_g=256, F_l=128, F_int=64)
            self.conv2 = DoubleConv(256 + 128, 128)

            self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.att3 = AttentionBlock(F_g=128, F_l=64, F_int=32)
            self.conv3 = DoubleConv(128 + 64, 64)

            self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.att4 = AttentionBlock(F_g=64, F_l=64, F_int=32)
            self.conv4 = DoubleConv(64 + 64, 32)

            self.up5 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv5 = nn.Conv2d(32, 1, kernel_size=1)
            self.att_pool_dec = SpatialAttentionPooling(32)

        if self.mode != 'seg_only':
            self.att_pool_enc = SpatialAttentionPooling(512)
            self.embedding_dim = 32
            self.shape_embedding = nn.Embedding(n_shapes, self.embedding_dim)

            if self.mode == 'full':
                self.reg_input_dim = 512 + 32 + self.embedding_dim
            else:
                self.reg_input_dim = 512 + self.embedding_dim

            self.reg_head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(self.reg_input_dim, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, CONFIG['NUM_POINTS'] * 2),
                nn.Sigmoid()
            )

    def forward(self, x, shape_ids):
        x0 = self.enc0(x)
        x_pool = self.pool(x0)
        x1 = self.enc1(x_pool)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)

        crack_out, curve_out = None, None

        if self.mode != 'reg_only':
            d1 = self.up1(x4)
            x3_att = self.att1(g=d1, x=x3)
            d1 = self.conv1(torch.cat([d1, x3_att], dim=1))

            d2 = self.up2(d1)
            x2_att = self.att2(g=d2, x=x2)
            d2 = self.conv2(torch.cat([d2, x2_att], dim=1))

            d3 = self.up3(d2)
            x1_att = self.att3(g=d3, x=x1)
            d3 = self.conv3(torch.cat([d3, x1_att], dim=1))

            d4 = self.up4(d3)
            x0_att = self.att4(g=d4, x=x0)
            d4 = self.conv4(torch.cat([d4, x0_att], dim=1))

            crack_out = self.conv5(self.up5(d4))

        if self.mode != 'seg_only':
            feat_enc = self.att_pool_enc(x4)
            emb = self.shape_embedding(shape_ids).view(shape_ids.size(0), self.embedding_dim, 1, 1)

            if self.mode == 'full':
                feat_dec = self.att_pool_dec(d4)
                feat_fused = torch.cat([feat_enc, feat_dec, emb], dim=1)
            elif self.mode in ['reg_only', 'mtl_no_bridge']:
                feat_fused = torch.cat([feat_enc, emb], dim=1)

            curve_out = self.reg_head(feat_fused)

        return crack_out, curve_out
