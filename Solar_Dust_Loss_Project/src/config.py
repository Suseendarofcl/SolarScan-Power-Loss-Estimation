"""Project-wide settings."""

# Cleaning-decision thresholds on predicted power loss (%).
#   loss <  5%          -> "No action"
#   5% <= loss < 15%    -> "Clean soon"
#   loss >= 15%         -> "Clean now"
# Justify these in your report, e.g. cleaning cost (water + labour) vs. the
# value of energy lost per day for a typical rooftop system.
DECISION_THRESHOLDS = (5.0, 15.0)
DECISIONS = ["No action", "Clean soon", "Clean now"]

# ImageNet statistics (used because the backbones are ImageNet-pretrained)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

ARCHS = ["baseline", "efficientnet_b0", "mobilenet_v3"]
