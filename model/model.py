import torch
import torch.nn as nn

class MultiTaskModel(nn.Module):
    def __init__(self, encoder, decoder, num_classes_segmentation, num_classes_classification):
        super(MultiTaskModel, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.segmentation_head = nn.Conv2d(decoder.out_channels, num_classes_segmentation, kernel_size=1)
        self.classification_head = nn.Linear(decoder.out_channels, num_classes_classification)

    def forward(self, x):
        features = self.encoder(x)
        segmentation_output = self.segmentation_head(self.decoder(features))
        classification_output = self.classification_head(features.mean(dim=[2, 3]))  # Global average pooling
        return segmentation_output, classification_output