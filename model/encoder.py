import torch
import torch.nn as nn
import torch.nn.functional as F
from options import HiDDenConfiguration
from model.conv_bn_relu import ConvBNRelu


class Encoder(nn.Module):
    """
    Inserts a watermark into an image.
    """
    def __init__(self, config: HiDDenConfiguration):
        super(Encoder, self).__init__()
        self.H = config.H
        self.W = config.W
        self.conv_channels = config.encoder_channels
        self.num_blocks = config.encoder_blocks
        self.message_length = config.message_length
        self.block_size = max(int(getattr(config, 'block_size', 0)), 0)
        self.block_context = max(int(getattr(config, 'block_context', 0)), 0)
        self.grid_h, self.grid_w = self._resolve_grid(self.H, self.W, self.block_size)

        layers = [ConvBNRelu(3, self.conv_channels)]

        for _ in range(config.encoder_blocks-1):
            layer = ConvBNRelu(self.conv_channels, self.conv_channels)
            layers.append(layer)

        self.conv_layers = nn.Sequential(*layers)
        self.after_concat_layer = ConvBNRelu(self.conv_channels + 3 + self.message_length,
                                             self.conv_channels)

        self.final_layer = nn.Conv2d(self.conv_channels, 3, kernel_size=1)

    @staticmethod
    def _resolve_grid(height: int, width: int, block_size: int):
        if block_size <= 0 or block_size >= min(height, width):
            return 1, 1
        if height % block_size != 0 or width % block_size != 0:
            raise ValueError(
                f'block_size={block_size} must divide both H={height} and W={width}.'
            )
        return height // block_size, width // block_size

    def _encode_block(self, block, message):
        expanded_message = message.unsqueeze(-1).unsqueeze(-1)
        expanded_message = expanded_message.expand(-1, -1, block.shape[2], block.shape[3])
        encoded_image = self.conv_layers(block)
        concat = torch.cat([expanded_message, encoded_image, block], dim=1)
        im_w = self.after_concat_layer(concat)
        return self.final_layer(im_w)

    def forward(self, image, message):
        if message.shape[1] != self.message_length:
            raise ValueError(
                f'Expected message length {self.message_length}, got {message.shape[1]}.'
            )

        if self.grid_h == 1 and self.grid_w == 1:
            return self._encode_block(image, message)

        _, channels, height, width = image.shape
        if channels != 3:
            raise ValueError(f'Expected 3 input channels, got {channels}.')
        if height % self.grid_h != 0 or width % self.grid_w != 0:
            raise ValueError(
                f'Image size {height}x{width} is not compatible with '
                f'grid {self.grid_h}x{self.grid_w}.'
            )

        bh = height // self.grid_h
        bw = width // self.grid_w
        watermarked_image = torch.zeros_like(image)
        context = min(self.block_context, height - 1, width - 1)
        if context > 0:
            padded_image = F.pad(image, (context, context, context, context), mode='reflect')

        for i in range(self.grid_h):
            for j in range(self.grid_w):
                h0 = i * bh
                h1 = (i + 1) * bh
                w0 = j * bw
                w1 = (j + 1) * bw
                if context > 0:
                    block = padded_image[:, :, h0:h1 + 2 * context, w0:w1 + 2 * context]
                    encoded_block = self._encode_block(block, message)
                    encoded_block = encoded_block[:, :, context:context + bh, context:context + bw]
                else:
                    block = image[:, :, h0:h1, w0:w1]
                    encoded_block = self._encode_block(block, message)
                watermarked_image[:, :, h0:h1, w0:w1] = encoded_block

        return watermarked_image
