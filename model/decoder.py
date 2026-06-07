import torch.nn as nn
import torch
import torch.nn.functional as F
from options import HiDDenConfiguration
from model.conv_bn_relu import ConvBNRelu


class Decoder(nn.Module):
    """
    Decoder module. Receives a watermarked image and extracts the watermark.
    The input image may have various kinds of noise applied to it,
    such as Crop, JpegCompression, and so on. See Noise layers for more.
    """
    def __init__(self, config: HiDDenConfiguration):

        super(Decoder, self).__init__()
        self.channels = config.decoder_channels
        self.message_length = config.message_length
        self.block_size = max(int(getattr(config, 'block_size', 0)), 0)
        self.grid_h, self.grid_w = self._resolve_grid(config.H, config.W, self.block_size)

        layers = [ConvBNRelu(3, self.channels)]
        for _ in range(config.decoder_blocks - 1):
            layers.append(ConvBNRelu(self.channels, self.channels))

        layers.append(ConvBNRelu(self.channels, self.message_length))

        layers.append(nn.AdaptiveAvgPool2d(output_size=(1, 1)))
        self.layers = nn.Sequential(*layers)

        self.linear = nn.Linear(self.message_length, self.message_length)
        self.last_block_probs = None
        self.last_block_logits = None
        self.last_majority = None
        self.last_majority_prob = None
        self.last_majority_hard = None

    @staticmethod
    def _resolve_grid(height: int, width: int, block_size: int):
        if block_size <= 0 or block_size >= min(height, width):
            return 1, 1
        if height % block_size != 0 or width % block_size != 0:
            raise ValueError(
                f'block_size={block_size} must divide both H={height} and W={width}.'
            )
        return height // block_size, width // block_size

    def _decode_single_block(self, image_block):
        x = self.layers(image_block)
        x = x.squeeze(3).squeeze(2)
        return self.linear(x)

    def forward(self, image_with_wm):
        if self.grid_h == 1 and self.grid_w == 1:
            logits = self._decode_single_block(image_with_wm)
            self.last_block_logits = logits.unsqueeze(1)
            probs = torch.sigmoid(logits)
            self.last_block_probs = probs.unsqueeze(1)
            self.last_majority_prob = probs
            self.last_majority_hard = (probs > 0.5).float()
            self.last_majority = self.last_majority_prob
            return probs

        _, channels, height, width = image_with_wm.shape
        if channels != 3:
            raise ValueError(f'Expected 3 input channels, got {channels}.')
        if height % self.grid_h != 0 or width % self.grid_w != 0:
            raise ValueError(
                f'Image size {height}x{width} is not compatible with '
                f'grid {self.grid_h}x{self.grid_w}.'
            )

        bh = height // self.grid_h
        bw = width // self.grid_w
        batch_size = image_with_wm.shape[0]
        blocks = F.unfold(image_with_wm, kernel_size=(bh, bw), stride=(bh, bw))
        _, _, num_blocks = blocks.shape
        blocks = blocks.transpose(1, 2).contiguous().view(batch_size * num_blocks, 3, bh, bw)

        block_logits = self._decode_single_block(blocks).view(batch_size, num_blocks, self.message_length)
        block_probs = torch.sigmoid(block_logits)

        num_blocks = block_probs.shape[1]
        block_bits = (block_probs > 0.5).float()
        ones = block_bits.sum(dim=1)
        zeros = num_blocks - ones
        majority_hard = (ones >= zeros).float()
        majority_prob = block_probs.mean(dim=1)

        self.last_block_logits = block_logits
        self.last_block_probs = block_probs
        self.last_majority_prob = majority_prob
        self.last_majority_hard = majority_hard
        self.last_majority = self.last_majority_prob
        return majority_prob
