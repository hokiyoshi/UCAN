import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from einops import rearrange
from timm.layers import to_2tuple, trunc_normal_

from basicsr.archs.ucan_arch import (ESA, LKSA, SGFN, FastInference, HybridBlock, MBConv, PatchEmbed, PatchUnEmbed,
                                     Upsample, UpsampleOneStep, WindowsAttention)
from basicsr.utils.registry import ARCH_REGISTRY


# ------------------------------------------- Main part -------------------------------------------
class BasicLayer(nn.Module):
    """Body of one residual group of UCAN-L.

    High performance block (SGFN + large-window attention) -> MBConv -> HybridBlocks
    -> convolutional blocks (SGFN + LKSA on the first 16 channels).

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        drop_path (float | list[float]): Stochastic depth rate of the HybridBlocks. Default: 0.0
        large_window_size (int): Window size of the high performance block. Default: 32
        window_size (int): Window size of the HybridBlocks. Default: 16
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 2.
        local_mlp_ratio (float): Ratio of mlp hidden dim in the high performance block. Default: 1.5
        depth (int): Number of HybridBlocks. Default: 3
        norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: True
        mhsa_num_heads (int): Number of heads in multi-head self-attention. Default: 2
        dfl_num_heads (int): Number of heads in the linear attention. Default: 1
        conv_depth (int): Number of convolutional blocks. Default: 5
        share (str): 'N' computes attention maps, 'F' reuses the maps of the previous group.
    """

    lk_channels = 16  # channels that go through the large kernel attention

    def __init__(self,
                 dim,
                 input_resolution,
                 drop_path=0.,
                 large_window_size=32,
                 window_size=16,
                 mlp_ratio=2.,
                 local_mlp_ratio=1.5,
                 depth=3,
                 norm_layer=nn.LayerNorm,
                 use_checkpoint=True,
                 mhsa_num_heads=2,
                 dfl_num_heads=1,
                 conv_depth=5,
                 share='N'):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.mlp_ratio = mlp_ratio
        self.use_checkpoint = use_checkpoint
        self.depth = depth
        self.share = share
        self.conv_depth = conv_depth
        self.large_window_size = large_window_size

        # High performance block
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.sgfn1 = SGFN(in_features=dim, hidden_features=int(dim * local_mlp_ratio), act_layer=nn.GELU)
        self.attn1 = WindowsAttention(
            dim,
            window_size=to_2tuple(large_window_size),
            num_heads=mhsa_num_heads,
            qkv_bias=False,
            flash=True)

        self.blocks = nn.ModuleList([
            HybridBlock(
                dim=dim,
                input_resolution=input_resolution,
                mhsa_num_heads=mhsa_num_heads,
                dfl_num_heads=dfl_num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                share=share)
            for i in range(depth)])
        self.mbconv = MBConv(dim, dim)

        # Convolutional blocks
        self.blocks_2 = nn.ModuleList([
            LKSA(dim=self.lk_channels, k=23)
            for _ in range(conv_depth)])
        self.block_conv = nn.ModuleList([
            SGFN(in_features=dim, hidden_features=int(dim * mlp_ratio))
            for _ in range(conv_depth)])
        self.block_merge = nn.ModuleList([
            nn.Conv2d(dim, dim, 1, padding=0, groups=dim)
            for _ in range(conv_depth)])

        self.norm_out = norm_layer(dim)

    def check_image_size(self, x, win_size):
        x = x.permute(0, 3, 1, 2).contiguous()
        _, _, h, w = x.size()
        mod_pad_h = (win_size[0] - h % win_size[0]) % win_size[0]
        mod_pad_w = (win_size[1] - w % win_size[1]) % win_size[1]

        if mod_pad_h >= h or mod_pad_w >= w:
            pad_h, pad_w = h - 1, w - 1
            x = F.pad(x, (0, pad_w, 0, pad_h), 'reflect')
        else:
            pad_h, pad_w = 0, 0

        mod_pad_h = mod_pad_h - pad_h
        mod_pad_w = mod_pad_w - pad_w

        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        x = x.permute(0, 2, 3, 1).contiguous()
        return x

    def forward(self, x, x_size, layer_share_attn=None, layer_share_qk=None):
        b, n, c = x.shape
        h, w = x_size
        ws = self.large_window_size

        # High performance block
        x = self.sgfn1(self.norm1(x), x_size)
        x = x.view(b, h, w, c)
        x = self.norm2(x)

        x_win = self.check_image_size(x, (ws, ws))
        _, h_pad, w_pad, _ = x_win.shape  # shape after padding

        x_windows = rearrange(x_win, 'b (nh ws1) (nw ws2) c -> (b nh nw) (ws1 ws2) c',
                              nh=h_pad // ws, ws1=ws, nw=w_pad // ws, ws2=ws)
        x_windows, _ = self.attn1(x_windows)
        x_windows = rearrange(x_windows, '(b nh nw) (ws1 ws2) c -> b (nh ws1) (nw ws2) c',
                              nh=h_pad // ws, ws1=ws, nw=w_pad // ws, ws2=ws)

        x_win = x_windows[:, :h, :w, :].contiguous()
        x = (x + x_win).view(b, -1, c)

        # HybridBlocks
        new_layer_share_attn = []
        new_layer_share_qk = []
        x = self.mbconv(x, x_size)
        for i, blk in enumerate(self.blocks):
            if self.use_checkpoint:
                if self.share == 'N':
                    x, attn, share_qk = torch.utils.checkpoint.checkpoint(blk, x, x_size, use_reentrant=False)
                    new_layer_share_attn.append(attn)
                    new_layer_share_qk.append(share_qk)
                else:
                    x = torch.utils.checkpoint.checkpoint(
                        blk, x, x_size, attn=layer_share_attn[i], share_qk=layer_share_qk[i], use_reentrant=False)
            else:
                if self.share == 'N':
                    x, attn, share_qk = blk(x, x_size)
                    new_layer_share_attn.append(attn)
                    new_layer_share_qk.append(share_qk)
                else:
                    x = blk(x, x_size, attn=layer_share_attn[i], share_qk=layer_share_qk[i])

        # Convolutional blocks
        for i, cvl in enumerate(self.blocks_2):
            shortcut = x
            x = self.block_conv[i](x, x_size)
            x = x.transpose(-1, -2).reshape(b, c, h, w)
            x1, x_loc = x.split([self.lk_channels, self.dim - self.lk_channels], 1)
            x1 = cvl(x1)
            x = self.block_merge[i](torch.cat((x1, x_loc), dim=1))
            x = x.reshape(b, c, n).permute(0, 2, 1) + shortcut

        x = self.norm_out(x)

        if self.share == 'N':
            return x, new_layer_share_attn, new_layer_share_qk
        else:
            return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}'


class ResidualGroup(nn.Module):
    """Residual Group (RG).

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of HybridBlocks per group.
        window_size (int): Window size of the HybridBlocks. Default: 16
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 2.
        conv_depth (int): Number of convolutional blocks (LKSA + SGFN) in BasicLayer. Default: 5.
        drop_path (float | list[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
        img_size (int): Input image size.
        patch_size (int): Patch size.
        mhsa_num_heads (int): Number of attention heads in multi-head self-attention. Default: 2.
        dfl_num_heads (int): Number of attention heads in the linear attention. Default: 1.
        resi_connection (str): The convolutional block before residual connection. '1conv'/'3conv'.
        share (str): Whether this group shares attention maps from a previous group. 'N' (no) or 'F' (full).
    """

    def __init__(self,
                 dim,
                 input_resolution,
                 depth,
                 window_size=16,
                 mlp_ratio=2,
                 conv_depth=5,
                 drop_path=0.,
                 norm_layer=nn.LayerNorm,
                 use_checkpoint=False,
                 img_size=60,
                 patch_size=None,
                 mhsa_num_heads=2,
                 dfl_num_heads=1,
                 resi_connection='1conv',
                 share='N'):
        super(ResidualGroup, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution  # [64, 64]
        self.share = share

        self.residual_group = BasicLayer(
            dim=dim,
            input_resolution=input_resolution,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            conv_depth=conv_depth,
            drop_path=drop_path,
            norm_layer=norm_layer,
            depth=depth,
            use_checkpoint=use_checkpoint,
            mhsa_num_heads=mhsa_num_heads,
            dfl_num_heads=dfl_num_heads,
            share=share)

        # build the last conv layer in each residual group
        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 1, 1, 0)
        elif resi_connection == '3conv':
            # to save parameters and memory
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1))

        self.esa = ESA(max(dim // 4, 16), dim)
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)

    def forward(self, x, x_size, layer_share_attn=None, layer_share_qk=None):
        if self.share == 'N':
            out, new_layer_attn_share, new_layer_qk_share = self.residual_group(x, x_size)
            out = self.patch_unembed(out, x_size)
            out = self.patch_embed(self.esa(self.conv(out) + self.patch_unembed(x, x_size)))
            return out, new_layer_attn_share, new_layer_qk_share
        else:
            out = self.residual_group(x, x_size, layer_share_attn=layer_share_attn, layer_share_qk=layer_share_qk)
            out = self.patch_unembed(out, x_size)
            return self.patch_embed(self.esa(self.conv(out) + self.patch_unembed(x, x_size)))


@ARCH_REGISTRY.register()
class UCAN_L(FastInference, nn.Module):
    r""" UCAN-L: the large variant of UCAN.

    Compared with UCAN it uses six residual groups of three HybridBlocks instead of four groups of
    four. The groups work in pairs: the first one of a pair computes the attention maps and the
    second one reuses them.

       Args:
           img_size (int | tuple(int)): Input image size. Default: 64
           patch_size (int | tuple(int)): Patch size. Default: 1
           in_chans (int): Number of input image channels. Default: 3
           embed_dim (int): Patch embedding dimension. Default: 96
           drop_rate (float): Dropout rate. Default: 0
           drop_path_rate (float): Stochastic depth rate. Default: 0.1
           window_size (int): Window size for local attention. Default: 8
           mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 1.5
           conv_depth (int): Number of convolutional blocks (LKSA + SGFN) per group. Default: 5
           mhsa_num_heads (int): Number of heads in multi-head self-attention. Default: 2
           dfl_num_heads (int): Number of heads in the linear attention. Default: 1
           norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm
           patch_norm (bool): If True, add normalization after patch embedding. Default: True
           use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False
           upscale (int): Upscale factor. 2/3/4 for image SR.
           img_range (float): Image range. 1. or 255.
           upsampler (str): Reconstruction module. 'pixelshuffle' / 'pixelshuffledirect' / None
           resi_connection (str): Convolutional block before residual connection. '1conv' / '3conv'
           fast (bool | str): Faster inference, False / True / 'triton'. See FastInference. Default: False
       """

    # (group that computes attention maps, group that reuses them).
    # The names are the ones in the released checkpoints, so they load with strict=True.
    group_pairs = (('rg_1', 'rg_2'), ('rg_4', 'rg_5'), ('rg_6', 'rg_7'))
    depth = 3  # HybridBlocks per group

    def __init__(self,
                 img_size=64,
                 patch_size=1,
                 in_chans=3,
                 embed_dim=96,
                 drop_rate=0.,
                 drop_path_rate=0.1,
                 window_size=8,
                 mlp_ratio=1.5,
                 conv_depth=5,
                 mhsa_num_heads=2,
                 dfl_num_heads=1,
                 norm_layer=nn.LayerNorm,
                 patch_norm=True,
                 use_checkpoint=False,
                 upscale=2,
                 img_range=1.,
                 upsampler='pixelshuffledirect',
                 resi_connection='1conv',
                 fast=False,
                 **kwargs):
        super(UCAN_L, self).__init__()
        num_in_ch = in_chans
        num_out_ch = in_chans
        num_feat = 64
        self.img_range = img_range
        self.use_checkpoint = use_checkpoint
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)
        self.upscale = upscale
        self.upsampler = upsampler
        self.mlp_ratio = mlp_ratio
        # ------------------------- 1, shallow feature extraction ------------------------- #
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        # ------------------------- 2, deep feature extraction ------------------------- #
        self.num_layers = 2 * len(self.group_pairs)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.window_size = window_size

        # transfer 2D feature map into 1D token sequence, pay attention to whether using normalization
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # return 2D feature map from 1D token sequence
        self.patch_unembed = PatchUnEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth (training only). UCAN-L was trained with the same three rates in every
        # group: entries 6 to 8 of a 24-step ramp from 0 to drop_path_rate.
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, 24)][6:6 + self.depth]

        # build Residual Groups (RG)
        for independent, sharing in self.group_pairs:
            for name, share in ((independent, 'N'), (sharing, 'F')):
                self.add_module(name, ResidualGroup(
                    dim=embed_dim,
                    input_resolution=(patches_resolution[0], patches_resolution[1]),
                    depth=self.depth,
                    window_size=window_size,
                    mlp_ratio=self.mlp_ratio,
                    conv_depth=conv_depth,
                    mhsa_num_heads=mhsa_num_heads,
                    dfl_num_heads=dfl_num_heads,
                    drop_path=dpr,
                    norm_layer=norm_layer,
                    use_checkpoint=use_checkpoint,
                    img_size=img_size,
                    patch_size=patch_size,
                    resi_connection=resi_connection,
                    share=share))

        self.norm = norm_layer(self.num_features)

        # build the last conv layer in the end of all residual groups
        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == '3conv':
            # to save parameters and memory
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))

        # -------------------------3. high-quality image reconstruction ------------------------ #
        if self.upsampler == 'pixelshuffle':
            # for classical SR
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        elif self.upsampler == 'pixelshuffledirect':
            # for lightweight SR (to save parameters)
            self.upsample = UpsampleOneStep(upscale, embed_dim, num_out_ch)

        else:
            # for image denoising
            self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)
        self.set_fast(fast)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)  # N,L,C

        x = self.pos_drop(x)

        for independent, sharing in self.group_pairs:
            x, new_attn_map, new_qk_map = getattr(self, independent)(x, x_size)
            x = getattr(self, sharing)(x, x_size, new_attn_map, new_qk_map)

        x = self.norm(x)  # b seq_len c
        x = self.patch_unembed(x, x_size)

        return x

    def _forward(self, x):
        # padding
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')

        # UCAN-L was trained without subtracting the mean from the input (it is only added to the
        # output below), so the input must stay as it is for the released weights.
        if self.upsampler == 'pixelshuffle':
            # for classical SR
            x = self.conv_first(x)
            x = self.conv_after_body(self.forward_features(x)) + x
            x = self.conv_before_upsample(x)
            x = self.conv_last(self.upsample(x))

        elif self.upsampler == 'pixelshuffledirect':
            # for lightweight SR
            x = self.conv_first(x)
            x = self.conv_after_body(self.forward_features(x)) + x
            x = self.upsample(x)

        else:
            # for image denoising
            x_first = self.conv_first(x)
            res = self.conv_after_body(self.forward_features(x_first)) + x_first
            x = x + self.conv_last(res)

        x = x / self.img_range + self.mean.to(x.device)

        # unpadding
        x = x[..., :h * self.upscale, :w * self.upscale]

        return x


if __name__ == '__main__':
    model = UCAN_L(
        upscale=2,
        img_size=64,
        embed_dim=48,
        window_size=16,
        img_range=1.,
        mlp_ratio=1.,
        upsampler='pixelshuffledirect')

    # Model Size
    total = sum([param.nelement() for param in model.parameters()])
    print("Number of parameter: %.3fM" % (total / 1e6))
    trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(trainable_num)

    # Test
    _input = torch.randn([2, 3, 64, 64])
    output = model(_input)
    print(output.shape)
