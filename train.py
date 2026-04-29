import torch
import torch.nn as nn
import torch.optim as optim
from segnet import SegNet, CamVid, train_transform, CAMVID
from torch.utils.data import DataLoader
from utils import train, show, plot_loss_pa, pred_to_mask 



if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("using", device)

    # preparation
    model = SegNet().to(device)
    training_set = CamVid(
        root=CAMVID,
        train=True,
        transform=train_transform
    )

    train_loader = DataLoader(training_set, batch_size=1, shuffle=False)
    it = iter(train_loader)
    for _ in range(30):
        next(it)
    fixed_img, fixed_label = next(it)

    criterion = nn.CrossEntropyLoss(ignore_index=30)
    optimizer = optim.SGD(model.parameters(), lr=3e-2)

    # train
    history_loss, history_pa = train(model, fixed_img, fixed_label, criterion, optimizer, 1)

    # log
    plot_loss_pa(history_loss, history_pa)

    # visualize
    img = fixed_img.to(device)
    label = fixed_label.to(device)

    pred = model(img)
    mask = pred_to_mask(pred)
    img_denormalized = (img.squeeze(0).permute(1,2,0).cpu() * torch.tensor([0.229, 0.224, 0.225]) + torch.tensor([0.485, 0.456, 0.406])).clamp(0,1).numpy()

    show(img_denormalized, mask.cpu().numpy())  # image vs pred
    show(label.squeeze(0).cpu().numpy(), mask.cpu().numpy())  # label vs pred
