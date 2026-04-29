import torch.nn as nn


class SegNet(nn.Module):

    def __init__(self, in_channels=3, num_classes=32):
        """
        No softmax because we will later use nn.CrossEntropyLoss() which expects logits
        """
        super().__init__()
        
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True)
        self.unpool = nn.MaxUnpool2d(kernel_size=2, stride=2)

        def _conv(in_channels, out_channels, repetition):
            if repetition == 2:
                seq = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                return seq
            
            elif repetition == 3:
                seq = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                return seq
                
        self.encoder1 = _conv(in_channels, 64, repetition=2)
        self.encoder2 = _conv(64, 128, repetition=2)
        self.encoder3 = _conv(128, 256, repetition=3)
        self.encoder4 = _conv(256, 512, repetition=3)
        self.encoder5 = _conv(512, 512, repetition=3)
            
        self.decoder1 = _conv(512, 512, repetition=3)
        self.decoder2 = _conv(512, 256, repetition=3)
        self.decoder3 = _conv(256, 128, repetition=3)
        self.decoder4 = _conv(128, 64, repetition=2)
        self.decoder5 = _conv(64, num_classes, repetition=2)
        

    def forward(self, x):
        x = self.encoder1(x)
        x, indices_pool3 = self.pool(x)
        x = self.encoder2(x)
        x, indices_pool6 = self.pool(x)
        x = self.encoder3(x)
        x, indices_pool10 = self.pool(x)
        x = self.encoder4(x)
        x, indices_pool14 = self.pool(x)
        x = self.encoder5(x)
        x, indices_pool18 = self.pool(x)

        x = self.unpool(x, indices_pool18)
        x = self.decoder1(x)
        x = self.unpool(x, indices_pool14)
        x = self.decoder2(x)
        x = self.unpool(x, indices_pool10)
        x = self.decoder3(x)
        x = self.unpool(x, indices_pool6)
        x = self.decoder4(x)
        x = self.unpool(x, indices_pool3)
        x = self.decoder5(x)
        
        return x