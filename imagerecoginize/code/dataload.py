import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class PairedDataset(Dataset):
    def __init__(self, root_dir, img_size=128):

        self.sharp_dir = root_dir + "/sharp"
        self.blur_dir  = root_dir + "/blur"
        assert os.path.exists(self.sharp_dir), f'无效路径: {self.sharp_dir}'
        assert os.path.exists(self.blur_dir),  f'无效路径: {self.blur}'

        # 按文件名排序后配对
        self.names = sorted(os.listdir(self.sharp_dir))
        assert self.names == sorted(os.listdir(self.blur_dir)), \
            '清晰/模糊文件名不一致'

        # 统一预处理
        self.tf = transforms.Compose([
            transforms.Resize(img_size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),          # [0,255] -> [0,1]
            transforms.Normalize([0.5]*3, [0.5]*3)  # -> [-1,1]
        ])

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        sharp = Image.open(os.path.join(self.sharp_dir, name)).convert('RGB')
        blur  = Image.open(os.path.join(self.blur_dir,  name)).convert('RGB')

        return self.tf(sharp), self.tf(blur), name   # (清晰, 模糊, 文件名)

    
if __name__ == '__main__':
    dataset = PairedDataset('D:/python-work/imagerecoginize/dataset', img_size=128)
    loader  = DataLoader(dataset,
                         batch_size=32,
                         shuffle=True,
                         num_workers=4,
                         pin_memory=True)

    # 检查一条数据
    for sharp, blur, name in loader:
        print(sharp.shape, blur.shape)  # torch.Size([32, 3, 128, 128])
        break