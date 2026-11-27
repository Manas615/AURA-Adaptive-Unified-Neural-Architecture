"""Knowledge distillation losses."""

import torch
import torch.nn.functional as F


def distillation_loss(student_logits: torch.Tensor,
                      teacher_logits: torch.Tensor,
                      labels: torch.Tensor,
                      temperature: float = 4.0,
                      alpha: float = 0.7) -> torch.Tensor:
    hard_loss = F.cross_entropy(student_logits, labels)
    soft_student = F.log_softmax(student_logits / temperature, dim=1)
    soft_teacher = F.softmax(teacher_logits.detach() / temperature, dim=1)
    soft_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean")
    soft_loss *= temperature * temperature
    return alpha * soft_loss + (1.0 - alpha) * hard_loss

