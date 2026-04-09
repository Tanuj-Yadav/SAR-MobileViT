import timm
import torch.nn as nn

def get_mobilevit_model(num_classes):
    model = timm.create_model("mobilevit_xxs", pretrained=True)
    model.reset_classifier(num_classes)  # ✅ replaces classifier in a safe way
    return model


