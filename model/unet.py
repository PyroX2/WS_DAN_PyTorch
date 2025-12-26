import torch
from torch import nn
import torch.nn.functional as F


class UNet(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()

        self.e1_conv = nn.Conv2d(input_channels, 16, kernel_size=(3, 3), padding="same")
        self.e2_conv = nn.Conv2d(16, 32, kernel_size=(3, 3), padding="same")
        self.e3_conv = nn.Conv2d(32, 64, kernel_size=(3, 3), padding="same")
        self.e4_conv = nn.Conv2d(64, 128, kernel_size=(3, 3), padding="same")
        self.e5_conv = nn.Conv2d(128, 256, kernel_size=(3, 3), padding="same")

        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=(1, 1)),
            nn.ReLU(),
            nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        )

        self.d1_conv = nn.ConvTranspose2d(512, 128, kernel_size=2, stride=2)
        self.d2_conv = nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2)
        self.d3_conv = nn.ConvTranspose2d(128, 32, kernel_size=2, stride=2)
        self.d4_conv = nn.ConvTranspose2d(64, 16, kernel_size=2, stride=2)
        self.d5_conv = nn.Conv2d(32, output_channels, kernel_size=3, padding="same")

        self.classification_head = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(128, 128, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=5, stride=5)
        )
        self.mlp = nn.Sequential(
            nn.Linear(2048, 1000),
            nn.ReLU(),
            nn.Linear(1000, output_channels)
        )

    def forward(self, x):
        x_e1 = F.relu(self.e1_conv(x))
        x_e2 = F.relu(self.e2_conv(F.max_pool2d(x_e1, (2, 2))))
        x_e3 = F.relu(self.e3_conv(F.max_pool2d(x_e2, (2, 2))))
        x_e4 = F.relu(self.e4_conv(F.max_pool2d(x_e3, (2, 2))))
        x_e5 = F.relu(self.e5_conv(F.max_pool2d(x_e4, (2, 2))))

        x_bottleneck = F.relu(self.bottleneck(F.max_pool2d(x_e5, (2, 2))))

        x_d1 = F.relu(self.d1_conv(torch.cat([x_bottleneck, x_e5], dim=1)))
        x_d2 = F.relu(self.d2_conv(torch.cat([x_d1, x_e4], dim=1)))
        x_d3 = F.relu(self.d3_conv(torch.cat([x_d2, x_e3], dim=1)))
        x_d4 = F.relu(self.d4_conv(torch.cat([x_d3, x_e2], dim=1)))
        x_d5 = self.d5_conv(torch.cat([x_d4, x_e1], dim=1))
        attention_maps = F.sigmoid(x_d5)

        raw_classification_features = self.classification_head(x_bottleneck)
        output = self.mlp(raw_classification_features.flatten(start_dim=1))

        return attention_maps, raw_classification_features, output