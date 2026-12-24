import os
import random
import numpy as np
from PIL import Image

import torch
import torch.utils.data as data
from torchvision import transforms

from datasets import register


def _add_random_boxes(img, min_num=20, max_num=60, size=32):
    h, w = size, size
    arr = np.asarray(img).copy()
    img_size = arr.shape[1]
    num = random.randint(min_num, max_num)
    for _ in range(num):
        y = random.randint(0, img_size - h)
        x = random.randint(0, img_size - w)
        arr[y:y + h, x:x + w] = 0
    return Image.fromarray(arr.astype('uint8'), 'RGB')


def _atomic_save_mask_png(mask_arr_uint8_hw, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tmp_path = save_path + ".tmp.png"
    Image.fromarray(mask_arr_uint8_hw, mode="L").save(tmp_path)
    os.replace(tmp_path, save_path)


@register('refsegrs-refer')
class RefSegRSReferDataset(data.Dataset):

    def __init__(self,
                 refer_data_root,
                 split='train',
                 img_size=1008,
                 evf_img_size=224,
                 gt_cache_dir=None,
                 eval_mode=False,
                 mask_ratio=0.2,
                 **kwargs):
        super().__init__()
        self.refer_data_root = refer_data_root
        self.split = split
        self.img_size = img_size
        self.evf_img_size = evf_img_size
        self.eval_mode = eval_mode
        self.mask_ratio = mask_ratio

        self.image_dir = os.path.join(refer_data_root, 'images')
        self.mask_dir = os.path.join(refer_data_root, 'masks')

        phrase_file = os.path.join(refer_data_root, f'output_phrase_{split}.txt')
        if not os.path.exists(phrase_file):
            raise FileNotFoundError(phrase_file)

        self.samples = []
        with open(phrase_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) != 2:
                    continue
                sample_id, phrase = parts[0], parts[1]
                self.samples.append((sample_id, phrase))

        if gt_cache_dir is None:
            gt_cache_dir = os.path.join(refer_data_root, 'mask_cache', split)
        self.gt_cache_dir = gt_cache_dir
        os.makedirs(self.gt_cache_dir, exist_ok=True)

        self.img_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        self.evf_transform = transforms.Compose([
            transforms.Resize((evf_img_size, evf_img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def __len__(self):
        return len(self.samples)

    def _load_mask_binary(self, mask_path):
        m = Image.open(mask_path)
        arr = np.array(m)
        if arr.ndim == 3:
            arr = arr[..., 0]
        return (arr > 0).astype(np.uint8)

    def __getitem__(self, index):
        sample_id, phrase = self.samples[index]

        img_path = os.path.join(self.image_dir, f'{sample_id}.tif')
        mask_path = os.path.join(self.mask_dir, f'{sample_id}.tif')

        img = Image.open(img_path).convert('RGB')

        if self.split == 'train' and random.random() < self.mask_ratio:
            img = _add_random_boxes(img)

        ref_mask = self._load_mask_binary(mask_path)

        cache_name = f'ref_{sample_id}.png'
        cache_path = os.path.join(self.gt_cache_dir, cache_name)
        if not os.path.exists(cache_path):
            _atomic_save_mask_png(ref_mask * 255, cache_path)

        annot_pil = Image.fromarray(ref_mask, mode='P')

        img_sam3 = self.img_transform(img)
        img_evf = self.evf_transform(img)

        annot_resized = annot_pil.resize((self.img_size, self.img_size), Image.NEAREST)
        target = torch.as_tensor(np.asarray(annot_resized).copy(), dtype=torch.uint8)

        if self.eval_mode:
            cap = [phrase]
        else:
            cap = phrase

        meta = {
            "img_path": img_path,
            "mask_path": cache_path,
            "ref_id": int(sample_id),
            "img_id": int(sample_id),
        }

        return img_sam3, img_evf, target, cap, meta
