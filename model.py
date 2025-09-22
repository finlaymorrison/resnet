from torch import nn

class StandardResidualBlock(nn.Module):
    def __init__(self, in_channels, channels, downsample=False):
        super().__init__()

        self.out_channels = channels

        self.conv1 = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=self.out_channels,
                kernel_size=3,
                stride=2 if channels>in_channels else 1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(num_features=self.out_channels),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(
                in_channels=self.out_channels,
                out_channels=self.out_channels,
                kernel_size=3,
                padding=1,
                stride=1,
                bias=False
            ),
            nn.BatchNorm2d(num_features=self.out_channels)
        )

        if channels>in_channels:
            self.mapping = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=self.out_channels,
                    kernel_size=1,
                    stride=2,
                    bias=False
                ),
                nn.BatchNorm2d(num_features=self.out_channels)
            )
        else:
            self.mapping = nn.Identity()

        self.activation = nn.ReLU()

    def forward(self, x):
        y = self.conv1(x)
        y = self.conv2(y)
        y = y + self.mapping(x)
        return self.activation(y)

class BottleneckResidualBlock(nn.Module):
    def __init__(self, in_channels, channels, downsample=False):
        super().__init__()

        self.out_channels = 4*channels

        self.conv1 = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=channels,
                kernel_size=1,
                stride=2 if in_channels>channels and downsample else 1,
                bias=False
            ),
            nn.BatchNorm2d(num_features=channels),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(
                in_channels=channels,
                out_channels=channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(num_features=channels),
            nn.ReLU()
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(
                in_channels=channels,
                out_channels=self.out_channels,
                kernel_size=1,
                stride=1,
                bias=False
            ),
            nn.BatchNorm2d(num_features=self.out_channels)
        )

        if in_channels != self.out_channels:
            self.mapping = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=self.out_channels,
                    kernel_size=1,
                    stride=2 if in_channels>channels and downsample else 1,
                    bias=False
                ),
                nn.BatchNorm2d(num_features=self.out_channels)
            )
        else:
            self.mapping = nn.Identity()

        self.activation = nn.ReLU()

    def forward(self, x):
        y = self.conv1(x)
        y = self.conv2(y)
        y = self.conv3(y)
        x = self.mapping(x)
        return self.activation(y + x)

class ResidualBlockGroup(nn.Module):
    def __init__(self, block_class, num_blocks, in_channels, channels):
        super().__init__()

        blocks = []
        for i in range(num_blocks):
            blocks.append(block_class(
                in_channels=in_channels,
                channels=channels,
                downsample=i==0
            ))
            in_channels = blocks[-1].out_channels
        self.blocks = nn.Sequential(*blocks)

        self.out_channels = blocks[-1].out_channels

    def forward(self, x):
        return self.blocks(x)

RESNET_CONFIGS = {
    "resnet18": {
        "block": StandardResidualBlock,
        "layers": [2, 2, 2, 2]
    },
    "resnet34": {
        "block": StandardResidualBlock,
        "layers": [3, 4, 6, 3]
    },
    "resnet50": {
        "block": BottleneckResidualBlock,
        "layers": [3, 4, 6, 3]
    },
    "resnet101": {
        "block": BottleneckResidualBlock,
        "layers": [3, 4, 23, 3]
    },
    "resnet152": {
        "block": BottleneckResidualBlock,
        "layers": [3, 8, 36, 3]
    }

}

class ResNet(nn.Module):
    def __init__(self, model_name, classes):
        super().__init__()

        if model_name not in RESNET_CONFIGS:
            raise ValueError(f"{model_name} is not a valid model name")
        config = RESNET_CONFIGS[model_name]

        self.prepconv = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False
            ),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU()
        )
        self.downscale = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        channels = [64, 128, 256, 512]

        block_groups = []
        in_channels = 64
        for block_count, channels in zip(config["layers"], channels):
            block_groups.append(ResidualBlockGroup(
                block_class=config["block"],
                num_blocks=block_count,
                in_channels=in_channels,
                channels=channels
            ))
            in_channels = block_groups[-1].out_channels

        self.block_groups = nn.Sequential(*block_groups)

        self.head = nn.Sequential(
            nn.AvgPool2d(7),
            nn.Flatten(),
            nn.Linear(in_features=block_groups[-1].out_channels, out_features=classes)
        )

    def forward(self, x):
        y = self.prepconv(x)
        y = self.downscale(y)
        y = self.block_groups(y)
        return self.head(y)