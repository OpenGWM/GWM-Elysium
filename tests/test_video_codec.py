"""The offline and live decoders must agree across tile seams and the last partial chunk."""

import torch

from gwm_elysium.models.minimax_h3_vae import AutoencoderKLMiniMaxH3
from gwm_elysium.models.video_encoder import MiniMaxH3VideoCausalConv3d


@torch.no_grad()
def test_large_live_convolutions_keep_temporal_context():
    clip = torch.randn(1, 4, 17, 10, 12, dtype=torch.float64)
    for stride, pad in ((1, (1, 1)), (2, (0, 1))):
        layer = MiniMaxH3VideoCausalConv3d(4, 8, 3, stride=stride, temporal_padding=2).double()
        original = layer(clip, pad)
        # Force several windows and a partial tail at a small test resolution.
        layer.max_conv_elements = 8 * (10 + sum(pad)) * (12 + sum(pad)) * 7
        torch.testing.assert_close(layer(clip, pad), original, rtol=1e-12, atol=1e-12)


@torch.no_grad()
def test_video_tiles_and_temporal_overlap():
    torch.manual_seed(42)
    codec = AutoencoderKLMiniMaxH3(
        latent_channels=4,
        block_out_channels=(8, 8, 8, 8),
        layers_per_block=1,
        spatial_downsample_factors=(2, 2, 2, 2),
        temporal_downsample_factors=(1, 2, 2, 1),
        norm_num_groups=4,
        decoder_num_layers=1,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=16,
    ).eval()
    keyframe = torch.randn(1, 3, 1, 64, 64)
    assert codec.encode_moments(keyframe).shape == (1, 8, 1, 4, 4)

    # Two overlapping 256-pixel tiles and a final two-latent tail.
    z = torch.randn(1, 4, 7, 4, 18)
    expected = codec.decode(z)
    assert expected.shape == (1, 3, 22, 64, 288)
    codec.batch_decode = True
    torch.testing.assert_close(codec.decode(z), expected)

    def decode_shards(clip):
        tiles, ys, xs = codec.tiles(clip, codec.spatial_compression_ratio)
        parts = [codec.decoder(codec.post_quant_conv(tile)) for tile in tiles]
        assert len(parts) == 2
        assert parts[0].shape[2] == clip.shape[2] * codec.temporal_compression_ratio
        return codec.stitch_tiles(parts, ys, xs)

    torch.testing.assert_close(codec.decode(z, decode_clip=decode_shards), expected, rtol=0, atol=0)
