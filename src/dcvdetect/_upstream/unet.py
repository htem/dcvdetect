"""unet.py -- the DCV detector's network: a 2D U-Net, used as 2.5D.

GENERATED FILE -- do not edit by hand. Regenerate with tools/vendor_upstream.py.

The released models are UNet(in_channels=z_context=3, out_channels=1, depth=4,
initial_features=16): the 3 input channels are the section being predicted and its
two neighbours, and the single output channel is a logit (sigmoid -> probability).

The code below is KMD's, lifted verbatim (comments included) from htem/dcv-segmentation;
each block says which file it came from, and manifest.json holds the sha256 of each
definition and the upstream commit. Only the imports above the first block were written
for dcvdetect.
"""

import torch
import torch.nn as nn


# ---- lifted verbatim from train/models.py

class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, depth=4, initial_features=16, final_activation=None):
        super().__init__()

        assert depth < 10, "Max supported depth is 9" # Good safety check
        if final_activation is not None:
            assert isinstance(final_activation, nn.Module), "Activation must be torch module"

        self.depth = depth
        self.initial_features = initial_features # Starting number of features

        # Modules for encoder, base, decoder, pooling, upsampling
        self.encoder = nn.ModuleList()
        self.poolers = nn.ModuleList([nn.MaxPool2d(2) for _ in range(depth)])
        self.upsamplers = nn.ModuleList()
        self.decoder = nn.ModuleList()

        # Build Encoder
        current_in_channels = in_channels
        encoder_features_list = [] # To store feature counts for skip connections

        for i in range(depth):
            out_features = initial_features * (2 ** i)
            self.encoder.append(self._conv_block(current_in_channels, out_features))
            encoder_features_list.append(out_features)
            current_in_channels = out_features
        
        # Base (Bottleneck)
        base_in_features = current_in_channels
        base_out_features = current_in_channels * 2 # Double features at the bottleneck
        self.base = self._conv_block(base_in_features, base_out_features)

        # Build Decoder
        current_in_channels = base_out_features # Input to first upsampler/decoder comes from base

        for i in range(depth - 1, -1, -1): # Iterate backwards for decoder
            skip_features = encoder_features_list[i]
            
            # Up-sampling layer: reduces channels by half for subsequent concatenation
            upsampler_out_features = current_in_channels // 2
            self.upsamplers.append(self._upsampler(current_in_channels, upsampler_out_features))

            # Decoder conv block: input is upsampled features + skip features
            decoder_conv_in_features = upsampler_out_features + skip_features
            decoder_conv_out_features = skip_features # Output features match the skip connection's features
            self.decoder.append(self._conv_block(decoder_conv_in_features, decoder_conv_out_features))
            
            current_in_channels = decoder_conv_out_features # For the next level's input

        # Output convolution and activation
        self.out_conv = nn.Conv2d(initial_features, out_channels, kernel_size=1) # Last decoder output is initial_features
        self.activation = final_activation

    # Convolutional block: Conv -> BN -> ReLU -> Conv -> BN -> ReLU (or LeakyReLU)
    def _conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False), # No bias with BN
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True), # or nn.LeakyReLU(inplace=True)
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False), # No bias with BN
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True), # or nn.LeakyReLU(inplace=True)
            nn.Dropout2d(p=0.1) # Optional: add dropout here or after pooling
        )

    # Upsampling via transposed 2d convolutions
    def _upsampler(self, in_channels, out_channels):
        return nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, input):
        x = input
        
        # Apply encoder path
        encoder_out = []
        for level in range(self.depth):
            x = self.encoder[level](x)
            encoder_out.append(x)
            x = self.poolers[level](x)

        # Apply base
        x = self.base(x)

        # Apply decoder path
        # Iterate decoder and upsamplers in reverse order
        for level in range(self.depth):
            # Upsample
            x = self.upsamplers[level](x)
            
            # Get corresponding skip connection from encoder_out (reversed)
            skip_connection = encoder_out[self.depth - 1 - level] 
            
            # If the sizes don't perfectly match due to padding/striding, you might need to crop:
            # x = F.interpolate(x, size=skip_connection.shape[2:], mode='bilinear', align_corners=False)
            # Or ensure your input dimensions are suitable for the U-Net downsampling/upsampling factors.

            # Concatenate with skip connection
            x = torch.cat((x, skip_connection), dim=1)
            
            # Apply decoder conv block
            x = self.decoder[level](x)

        # Apply output conv and activation (if given)
        x = self.out_conv(x)
        if self.activation is not None:
            x = self.activation(x)
        return x
