import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from utils.dice_score import multiclass_dice_coeff, dice_coeff, dice_loss


@torch.inference_mode()
def evaluate(net, dataloader, device, amp):
    net.eval()
    num_val_batches = len(dataloader)
    dice_score = 0

    # iterate over the validation set
    with torch.autocast(device.type if device.type != 'mps' else 'cpu', enabled=amp):
        for batch in tqdm(dataloader, total=num_val_batches, desc='Validation round', unit='batch', leave=False):
            image, mask_true = batch['image'], batch['mask']

            # move images and labels to correct device and type
            image = image.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
            mask_true = mask_true.to(device=device, dtype=torch.long)

            # predict the mask
            mask_pred = net(image)

            if net.module.n_classes == 1:
                assert mask_true.min() >= 0 and mask_true.max() <= 1, 'True mask indices should be in [0, 1]'
                mask_pred = (F.sigmoid(mask_pred) > 0.5).float()
                # compute the Dice score
                dice_score += dice_coeff(mask_pred, mask_true, reduce_batch_first=False)
            else:
                assert mask_true.min() >= 0 and mask_true.max() < net.module.n_classes, 'True mask indices should be in [0, n_classes['
                # convert to one-hot format
                mask_true = F.one_hot(mask_true, net.module.n_classes).permute(0, 3, 1, 2).float()
                mask_pred = F.one_hot(mask_pred.argmax(dim=1), net.module.n_classes).permute(0, 3, 1, 2).float()
                # compute the Dice score, ignoring background
                dice_score += multiclass_dice_coeff(mask_pred[:, 1:], mask_true[:, 1:], reduce_batch_first=False)
    
    # above code runs for all batches one by one, and continously adds to final dice score - this is then divided by total no of batches

    net.train()
    return dice_score / max(num_val_batches, 1)
    
def loss_val(net, dataloader, device, amp):
    torch.cuda.empty_cache()
    net.eval()
    with torch.no_grad():
        criterion = nn.CrossEntropyLoss() if net.module.n_classes > 1 else nn.BCEWithLogitsLoss()
        num_val_batches = len(dataloader)
        loss_score = 0

        # iterate over the validation set
        with torch.autocast(device.type if device.type != 'mps' else 'cpu', enabled=amp):
            for batch in tqdm(dataloader, total=num_val_batches, desc='Validation round', unit='batch', leave=False):
                image, mask_true = batch['image'], batch['mask']

                # move images and labels to correct device and type
                image = image.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                mask_true = mask_true.to(device=device, dtype=torch.long)

                # predict the mask
                mask_pred = net(image)

                if net.module.n_classes == 1:
                    assert mask_true.min() >= 0 and mask_true.max() <= 1, 'True mask indices should be in [0, 1]'
                    loss = criterion(mask_pred.squeeze(1), mask_true.float())
                    loss += dice_loss(F.sigmoid(mask_pred.squeeze(1)), mask_true.float(), multiclass=False)
                    loss_score += loss.item()
                else:
                    assert mask_true.min() >= 0 and mask_true.max() < net.module.n_classes, 'True mask indices should be in [0, n_classes['
                    # convert to one-hot format
                    loss = criterion(mask_pred, mask_true)
                    loss += dice_loss(F.softmax(mask_pred, dim=1).float(), F.one_hot(mask_true, net.module.n_classes).permute(0, 3, 1, 2).float(), 
                    multiclass=True)
                    loss_score += loss.item()




    net.train()
    return loss.item()


