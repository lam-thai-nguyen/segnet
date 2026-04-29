import torch
import matplotlib.pyplot as plt
import numpy as np


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def show(img1, img2):
    fig, (ax1, ax2) = plt.subplots(1,2,figsize=(10,5))
    
    if isinstance(img1, np.ndarray) and isinstance(img2, np.ndarray):
        ax1.imshow(img1)
        ax2.imshow(img2)

    plt.show()


def pixel_accuracy(pred, label, ignore_index=None):
    """pred - tensor(1,K,H,W), label - tensor(H,W)"""
    _,_,h,w = pred.shape
    pred = pred.softmax(dim=1).argmax(dim=1).squeeze(0)  # (H,W)
    pred = pred.view(-1)
    label = label.view(-1)
    
    if ignore_index is None:
        return torch.sum(pred == label) / (h*w)
    
    mask = (label != ignore_index)
    return torch.sum(pred[mask] == label[mask]) / torch.sum(mask)


def train_one_epoch(model, img, label, loss_fn, optimizer, ignore_index):

    model.train()

    img = img.to(DEVICE)
    label = label.to(DEVICE)

    pred = model(img)
    ce_loss = loss_fn(pred, label)
    pa = pixel_accuracy(pred, label, ignore_index)

    l2_lambda = 1e-4
    l2_reg = sum(p.pow(2).sum() for p in model.parameters())
    l2_loss = l2_lambda * l2_reg

    loss = ce_loss + l2_loss

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return ce_loss, pa


def train(model, img, label, loss_fn, optimizer, epochs, ignore_index=30):

    history_loss = []
    history_pa = []
    for i in range(epochs):
        loss, pa = train_one_epoch(model, img, label, loss_fn, optimizer, ignore_index)
        history_loss.append(loss.item())
        history_pa.append(pa.item())
        if i % 20 == 0:
            print(f"Epoch {i} Loss {loss:.4f} \tPA {pa:.4f}")
    return history_loss, history_pa


def plot_loss_pa(history_loss, history_pa):
    plt.figure(figsize=(4,4))
    plt.plot(history_loss, label="loss")
    plt.plot(history_pa, label="pixel accuracy")
    plt.legend()
    plt.show()


def pred_to_mask(pred):
    """turn pred - tesor(1,K,H,W) to (H,W)"""
    return pred.softmax(dim=1).argmax(dim=1).squeeze(0)
