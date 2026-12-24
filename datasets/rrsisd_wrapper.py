import torch
from datasets import register_wrapper


@register_wrapper('rrsisd-train')
class RRSISDTrainWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


@register_wrapper('rrsisd-val')
class RRSISDValWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


def rrsisd_collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    imgs_evf = torch.stack([b[1] for b in batch], dim=0)
    targets = torch.stack([b[2] for b in batch], dim=0)
    captions = [b[3] for b in batch]
    metas = [b[4] for b in batch]
    return imgs, imgs_evf, targets, captions, metas
