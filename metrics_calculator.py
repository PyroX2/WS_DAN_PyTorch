import torch
from torcheval.metrics import BinaryAccuracy, BinaryF1Score, BinaryAUPRC, BinaryAUROC
from typing import List, Tuple


class MetricsCalculator:
    def __init__(self):
        self.accuracy = BinaryAccuracy()
        self.f1_score = BinaryF1Score()
        self.auprc = BinaryAUPRC()
        self.auroc = BinaryAUROC()
    
    def calculate(self, outputs: List, targets: List) -> Tuple:
        outputs = torch.tensor(outputs, dtype=torch.float32)
        targets = torch.tensor(targets, dtype=torch.float32)

        outputs = outputs.flatten()
        targets = targets.flatten()

        self.accuracy.update(outputs, targets)
        accuracy = self.accuracy.compute()

        self.f1_score.update(outputs, targets)
        f1_score = self.f1_score.compute()

        self.auprc.update(outputs, targets)
        auprc = self.auprc.compute()

        self.auroc.update(outputs, targets)
        auroc = self.auroc.compute()

        self.accuracy.reset()
        self.f1_score.reset()
        self.auprc.reset()
        self.auroc.reset()

        return accuracy, f1_score, auprc, auroc