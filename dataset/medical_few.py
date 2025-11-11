import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import random

CLASS_NAMES = ['Brain', 'Liver', 'Retina_RESC', 'Retina_OCT2017', 'Chest', 'Histopathology', 'Breast', 'Lung']
CLASS_INDEX = {'Brain': 3, 'Liver': 2, 'Retina_RESC': 1, 'Retina_OCT2017': -1, 'Chest': -2, 'Histopathology': -3, 'Breast': 4, 'Lung': 5}


class MedDataset(Dataset):
    def __init__(self,
                 dataset_path='/data/',
                 class_name='Brain',
                 resize=240,
                 shot=4,
                 iterate=0,
                 full_shot=False     # 🆕 thêm flag
                 ):
        assert class_name in CLASS_NAMES, f'class_name: {class_name}, should be in {CLASS_NAMES}'
        assert shot > 0, f'shot number: {shot}, should be positive integer'

        self.dataset_path = os.path.join(dataset_path, f'{class_name}_AD')
        self.resize = resize
        self.shot = shot
        self.iterate = iterate
        self.full_shot = full_shot
        self.class_name = class_name
        self.seg_flag = CLASS_INDEX[class_name]

        # Load test dataset (always)
        self.x, self.y, self.mask = self.load_dataset_folder(self.seg_flag)

        # Common transforms
        self.transform_x = transforms.Compose([
            transforms.Resize((resize, resize), Image.BICUBIC),
            transforms.ToTensor(),
        ])
        self.transform_mask = transforms.Compose([
            transforms.Resize((resize, resize), Image.NEAREST),
            transforms.ToTensor()
        ])

        # Few-shot or full-shot loader
        if self.full_shot:
            print(f"🟢 Using FULL-SHOT mode for {self.class_name}")
            self.fewshot_norm_img, self.fewshot_abnorm_img, self.fewshot_abnorm_mask = self.load_full_trainset()
        else:
            print(f"🟠 Using FEW-SHOT mode ({self.shot} shots) for {self.class_name}")
            self.fewshot_norm_img = self.get_few_normal()
            self.fewshot_abnorm_img, self.fewshot_abnorm_mask = self.get_few_abnormal()

    # =====================================================================
    # Default dataset access
    # =====================================================================
    def __getitem__(self, idx):
        x, y, mask = self.x[idx], self.y[idx], self.mask[idx]
        x = Image.open(x).convert('RGB')
        x_img = self.transform_x(x)

        if self.seg_flag < 0:
            return x_img, y, torch.zeros([1, self.resize, self.resize])

        if mask is None:
            mask = torch.zeros([1, self.resize, self.resize])
            y = 0
        else:
            mask = Image.open(mask).convert('L')
            mask = self.transform_mask(mask)
            y = 1
        return x_img, y, mask

    def __len__(self):
        return len(self.x)

    # =====================================================================
    # Load full test folder (unchanged)
    # =====================================================================
    def load_dataset_folder(self, seg_flag):
        x, y, mask = [], [], []

        # # Normal images (good)
        # normal_img_dir = os.path.join(self.dataset_path, 'valid', 'good', 'img')
        # normal_imgs = sorted(os.listdir(normal_img_dir))
        # x += [os.path.join(normal_img_dir, f) for f in normal_imgs]
        # y += [0] * len(normal_imgs)
        # mask += [None] * len(normal_imgs)

        # Abnormal images (Ungood)
        abnormal_img_dir = os.path.join(self.dataset_path, 'valid', 'Ungood', 'img')
        abnormal_imgs = sorted(os.listdir(abnormal_img_dir))
        x += [os.path.join(abnormal_img_dir, f) for f in abnormal_imgs]
        y += [1] * len(abnormal_imgs)

        if seg_flag > 0:
            mask += [os.path.join(self.dataset_path, 'valid', 'Ungood', 'anomaly_mask', f) for f in abnormal_imgs]
        else:
            mask += [None] * len(abnormal_imgs)

        assert len(x) == len(y)
        return x, y, mask

    # =====================================================================
    # FEW-SHOT loaders
    # =====================================================================
    def get_few_normal(self):
        img_dir = os.path.join(self.dataset_path, 'train', 'good', 'img')
        normal_names = os.listdir(img_dir)
        if self.iterate < 0:
            random_choice = random.sample(normal_names, self.shot)
            print("normal:")
            print(random_choice)
        else:
            random_choice = []
            
            with open(f'./dataset/fewshot_seed/{self.class_name}/my{self.shot}-shot.txt', 'r', encoding='utf-8') as infile:
                for line in infile:
                    data_line = line.strip().split()
                    if data_line[0] == f'n-{self.iterate}:':
                        random_choice = data_line[1:]
                        break

        fewshot_imgs = [self.transform_x(Image.open(os.path.join(img_dir, f)).convert('RGB')).unsqueeze(0)
                        for f in random_choice if f.endswith(('.png', '.jpeg', '.jpg'))]
        return torch.cat(fewshot_imgs)

    def get_few_abnormal(self):
        img_dir = os.path.join(self.dataset_path, 'train', 'Ungood', 'img')
        mask_dir = os.path.join(self.dataset_path, 'train', 'Ungood', 'anomaly_mask')
        abnormal_names = os.listdir(img_dir)
        if self.iterate < 0:
            random_choice = random.sample(abnormal_names, self.shot)
            print("normal:")
            print(random_choice)
        else:
            random_choice = []
            with open(f'./dataset/fewshot_seed/{self.class_name}/my{self.shot}-shot.txt', 'r', encoding='utf-8') as infile:
                for line in infile:
                    data_line = line.strip().split()
                    if data_line[0] == f'a-{self.iterate}:':
                        random_choice = data_line[1:]
                        break

        imgs, masks = [], []
        for f in random_choice:
            if f.endswith(('.png', '.jpeg', '.jpg')):
                img = self.transform_x(Image.open(os.path.join(img_dir, f)).convert('RGB')).unsqueeze(0)
                imgs.append(img)
                if CLASS_INDEX[self.class_name] > 0:
                    mask = self.transform_mask(Image.open(os.path.join(mask_dir, f)).convert('L')).unsqueeze(0)
                    masks.append(mask)
        imgs = torch.cat(imgs)
        masks = torch.cat(masks) if len(masks) > 0 else None
        return imgs, masks

    # =====================================================================
    # FULL-SHOT loader (🆕)
    # =====================================================================
    def load_full_trainset(self):
        norm_dir = os.path.join(self.dataset_path, 'train', 'good', 'img')
        abnorm_dir = os.path.join(self.dataset_path, 'train', 'Ungood', 'img')
        mask_dir = os.path.join(self.dataset_path, 'train', 'Ungood', 'anomaly_mask')

        norm_imgs = sorted(os.listdir(norm_dir))
        abnorm_imgs = sorted(os.listdir(abnorm_dir))

        fewshot_norm_img = [self.transform_x(Image.open(os.path.join(norm_dir, f)).convert('RGB')).unsqueeze(0)
                            for f in norm_imgs if f.endswith(('.png', '.jpeg', '.jpg'))]
        fewshot_abnorm_img = [self.transform_x(Image.open(os.path.join(abnorm_dir, f)).convert('RGB')).unsqueeze(0)
                              for f in abnorm_imgs if f.endswith(('.png', '.jpeg', '.jpg'))]

        if CLASS_INDEX[self.class_name] > 0:
            fewshot_abnorm_mask = [self.transform_mask(Image.open(os.path.join(mask_dir, f)).convert('L')).unsqueeze(0)
                                   for f in abnorm_imgs if f.endswith(('.png', '.jpeg', '.jpg'))]
            fewshot_abnorm_mask = torch.cat(fewshot_abnorm_mask)
        else:
            fewshot_abnorm_mask = None

        fewshot_norm_img = torch.cat(fewshot_norm_img)
        fewshot_abnorm_img = torch.cat(fewshot_abnorm_img)

        print(f"Loaded full trainset: {len(norm_imgs)} normal, {len(abnorm_imgs)} abnormal images.")
        return fewshot_norm_img, fewshot_abnorm_img, fewshot_abnorm_mask
