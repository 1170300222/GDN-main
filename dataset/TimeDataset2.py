from typing import Literal

import numpy as np
import torch
from numpy import ndarray
from torch import Tensor
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler


class TimeDataset(Dataset):
    def __init__(self, data: ndarray, slide_window: int, slide_stride: int, mode: Literal['train', 'test'], dtype=None):
        x, y, label = self.__cut(data, slide_window, slide_stride, mode, dtype)

        self.x: Tensor = x
        self.y: Tensor = y
        self.label: Tensor = label

        self.num_nodes = self.x.shape[1]

    @staticmethod
    def __cut(data: ndarray, slide_window: int, slide_stride: int, mode: Literal['train', 'test'], dtype) -> tuple[Tensor, Tensor, Tensor]:
        if mode == 'test':
            slide_stride = 1

        attack_labels = data[:, -1]
        data = data[:, :-1]

        x = []
        y = []
        labels = []
        select = [0, 1, 5, 6, 7, 8, 16, 17, 18, 25, 26, 27, 28, 34, 35, 36, 37, 38, 39, 40, 41, 44, 45, 46, 47]  # 传感器
        unselect = [2, 3, 4, 9, 10, 11, 12, 13, 14, 15, 19, 20, 21, 22, 23, 24, 29, 30, 31, 32, 33, 42, 43, 48, 49, 50]

        data_original = data.copy()
        data[0, :] = 0
        data[1:, :] -= data[:-1, :]

        #差值进行一次归一化，不进行
        # data = signed_abs_scale(data)
        # scaler = StandardScaler()
        # data = scaler.fit_transform(data)############可以说明带负号的训练效果差吗？
        scaler = MinMaxScaler(feature_range=(0, 1))
        data = scaler.fit_transform(data)

        #预测栏的部分差值
        part_sub_data = []
        all_cols = np.arange(data.shape[1])
        for col in all_cols:
            if np.isin(col, select):  # 列属于select，从data取
                part_sub_data.append(data[:, col])
            else:  # 列属于unselect，从oridata取
                part_sub_data.append(data_original[:, col])
        part_sub_data = np.column_stack(part_sub_data)

        for i in range(0, len(data) - slide_window, slide_stride):
            # x.append([data[i:i + slide_window],data[i:i + slide_window]])
            x.append(part_sub_data[i:i + slide_window])

            ay = part_sub_data[i + slide_window]
            # for mm in select:
            #     ay[mm] -= data[i + slide_window-1][mm]
            y.append(ay)
            # for mm in select:
            #     y[-1][mm] -= data[i + slide_window-1][mm]
            labels.append(attack_labels[i + slide_window])
        # x = torch.tensor(np.array(x), dtype=dtype).permute(0, 1, 2)
        # x = torch.tensor(np.array(x), dtype=dtype)#(n,slide_window,51)
        # xsub = torch.zeros_like(x)
        # xsub[:,1:,:] = x[:,1:,:] - x[:,:-1,:]
        #[47335, 2,5, 51]

        # x = torch.tensor(np.array(x), dtype=dtype).permute(0, 3,2,1)
        # print(mode)
        # print(x.shape)

        x = torch.tensor(np.array(x), dtype=dtype).permute(0, 2, 1)


        y = torch.tensor(np.array(y), dtype=dtype)
        labels = torch.tensor(np.array(labels), dtype=torch.long)

        return x, y, labels

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx], self.label[idx]


def signed_abs_scale(data):
    """
    对二维ndarray进行归一化，保持符号不变，绝对值缩放到0~1
    Args:
        data: 二维ndarray，形状为[样本数, 特征数]
    Returns:
        scaled_data: 归一化后的数组
    """
    scaled_data = np.zeros_like(data, dtype=np.float32)
    # 按列处理每个特征
    for col in range(data.shape[1]):
        col_data = data[:, col]
        # 提取正数和负数
        positives = col_data[col_data > 0]
        negatives = col_data[col_data < 0]

        # 计算缩放因子（避免除零）
        max_positive = positives.max() if positives.size > 0 else 1.0
        min_negative = negatives.min() if negatives.size > 0 else -1.0

        # 正数缩放（除以最大正值）
        scaled_data[col_data > 0, col] = col_data[col_data > 0] / max_positive
        # 负数缩放（除以最小负值的绝对值）
        scaled_data[col_data < 0, col] = col_data[col_data < 0] / (-min_negative)
        # 零值保持为0（已由初始化保证）

    return scaled_data