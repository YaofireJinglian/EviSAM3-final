# img: (3, 1008, 1008)
# img_evf: (3, 224, 224)
# target: (1008, 1008)

import os
import sys
import random
import numpy as np
from PIL import Image

import torch
import torch.utils.data as data
from torchvision import transforms
import torchvision.transforms.functional as TF

from refer.refer import REFER
from datasets import register


def add_random_boxes(img, min_num=20, max_num=60, size=32):
    h, w = size, size
    img = np.asarray(img).copy()
    img_size = img.shape[1]
    num = random.randint(min_num, max_num)
    for _ in range(num):
        y, x = random.randint(0, img_size - w), random.randint(0, img_size - h)
        img[y:y + h, x:x + w] = 0
    img = Image.fromarray(img.astype('uint8'), 'RGB')
    return img


def _atomic_save_mask_png(mask_arr_uint8_hw, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tmp_path = save_path + ".tmp.png"
    Image.fromarray(mask_arr_uint8_hw, mode="L").save(tmp_path)
    os.replace(tmp_path, save_path)


@register('rrsisd-refer')
class RRSISDReferDataset(data.Dataset):

    def __init__(self,
                 refer_data_root,
                 dataset='rrsisd',
                 split_by='unc',
                 split='train',
                 img_size=1008,
                 evf_img_size=224,
                 gt_cache_dir=None,
                 eval_mode=False,
                 **kwargs):
        super().__init__()
        self.split = split
        self.img_size = img_size
        self.evf_img_size = evf_img_size
        self.eval_mode = eval_mode

        self.refer = REFER(refer_data_root, dataset, split_by)

        if gt_cache_dir is None:
            gt_cache_dir = os.path.join(refer_data_root, 'mask_cache', split)
        self.gt_cache_dir = gt_cache_dir
        os.makedirs(self.gt_cache_dir, exist_ok=True)

        self.max_tokens = 20

        ref_ids = self.refer.getRefIds(split=self.split)
        img_ids = self.refer.getImgIds(ref_ids)

        self.mask_ratio = 0.2

        all_imgs = self.refer.Imgs
        self.imgs = list(all_imgs[i] for i in img_ids)
        self.ref_ids = ref_ids

        self.captions = []
        for r in ref_ids:
            ref = self.refer.Refs[r]
            cap_list = [el['raw'] for el in ref['sentences']]
            self.captions.append(cap_list)

        # 1008 x 1008
        self.img_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

        # 224 x 224
        self.evf_transform = transforms.Compose([
            transforms.Resize((evf_img_size, evf_img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def __len__(self):
        return len(self.ref_ids)

    def __getitem__(self, index):
        this_ref_id = self.ref_ids[index]
        this_img_id = self.refer.getImgIds(this_ref_id)
        this_img = self.refer.Imgs[this_img_id[0]]

        img_path = os.path.join(self.refer.IMAGE_DIR, this_img['file_name'])
        img = Image.open(img_path).convert("RGB")

        if self.split == 'train' and random.random() < self.mask_ratio:
            img = add_random_boxes(img)

        ref = self.refer.loadRefs(this_ref_id)

        ref_mask = np.array(self.refer.getMask(ref[0])['mask'])

        mask_name = f"ref_{int(this_ref_id):08d}.png"
        mask_path = os.path.join(self.gt_cache_dir, mask_name)
        if not os.path.exists(mask_path):
            gt_arr = (ref_mask > 0).astype(np.uint8) * 255
            _atomic_save_mask_png(gt_arr, mask_path)

        annot = np.zeros(ref_mask.shape)
        annot[ref_mask == 1] = 1
        annot_pil = Image.fromarray(annot.astype(np.uint8), mode="P")

        img_sam3 = self.img_transform(img)
        img_evf = self.evf_transform(img)

        annot_resized = annot_pil.resize((self.img_size, self.img_size), Image.NEAREST)
        target = torch.as_tensor(np.asarray(annot_resized).copy(), dtype=torch.uint8)

        if self.eval_mode:
            cap = list(self.captions[index])
        else:
            choice_sent = np.random.choice(len(self.captions[index]))
            cap = self.captions[index][choice_sent]

        meta = {
            "img_path": img_path,
            "mask_path": mask_path,
            "ref_id": int(this_ref_id),
            "img_id": int(this_img_id[0]),
        }

        return img_sam3, img_evf, target, cap, meta
