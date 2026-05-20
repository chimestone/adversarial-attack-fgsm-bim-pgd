import torch
import torch.nn.functional as F
from torchvision import transforms


_normalizer = transforms.Normalize((0.1307,), (0.3081,))


def fgsm_attack(model, image, target, epsilon):
    """FGSM: 单步梯度符号攻击. x_adv = x + eps * sign(grad_x L)"""
    if epsilon <= 0:
        return image.detach()
    image.requires_grad = True
    model.zero_grad()
    output = model(_normalizer(image))
    loss = F.nll_loss(output, target)
    loss.backward()
    grad_sign = image.grad.data.sign()
    x_adv = image + epsilon * grad_sign
    x_adv = torch.clamp(x_adv, 0, 1)
    return x_adv.detach()


def bim_attack(model, image, target, epsilon, steps=10, alpha=None):
    """BIM / I-FGSM: 迭代 FGSM, 每步小步长, 无随机初始化."""
    if epsilon <= 0:
        return image.detach()
    if alpha is None:
        alpha = epsilon / max(steps, 1)
    x_orig = image.detach()
    x_adv = x_orig.clone()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        model.zero_grad()
        out = model(_normalizer(x_adv))
        loss = F.nll_loss(out, target)
        loss.backward()
        grad_sign = x_adv.grad.detach().sign()
        x_adv = x_adv + alpha * grad_sign
        x_adv = torch.max(torch.min(x_adv, x_orig + epsilon), x_orig - epsilon)
        x_adv = torch.clamp(x_adv, 0, 1).detach()
    return x_adv


def pgd_attack(model, image, target, epsilon, steps=10, alpha=None):
    """PGD: 迭代攻击, 带随机初始化 (random start)."""
    if epsilon <= 0:
        return image.detach()
    if alpha is None:
        alpha = epsilon / max(steps, 1)
    x_orig = image.detach()
    x_adv = x_orig + torch.empty_like(x_orig).uniform_(-epsilon, epsilon)
    x_adv = torch.clamp(x_adv, 0, 1)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        model.zero_grad()
        out = model(_normalizer(x_adv))
        loss = F.nll_loss(out, target)
        loss.backward()
        grad_sign = x_adv.grad.detach().sign()
        x_adv = x_adv + alpha * grad_sign
        x_adv = torch.max(torch.min(x_adv, x_orig + epsilon), x_orig - epsilon)
        x_adv = torch.clamp(x_adv, 0, 1).detach()
    return x_adv
