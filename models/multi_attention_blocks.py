import torch
import torch.nn as nn
from einops import rearrange
from models.attn_layer import AttentionLayer
# from .Conv_Blocks import Inception_Block
from models.attn_layer import complex_dropout
import torch.nn.functional as F

class Inception_Attention_Block(nn.Module):
    def __init__(self, w_size, in_dim, d_model,n_heads, patch_list=[10, 20], init_weight=True):
        super(Inception_Attention_Block, self).__init__()
        self.w_size = w_size
        self.in_dim = in_dim #设置大小即为node_num
        self.d_model = d_model #设置大小即为node_num
        self.patch_list = patch_list
        self.n_heads = n_heads
        patch_attention_layers = []
        linear_layers = []
        # self.select = [0, 1, 5, 6, 7, 8, 16, 17, 18, 25, 26, 27, 28, 34, 35, 36, 37, 38, 39, 40, 41, 44, 45, 46, 47]
        # self.select_len = len(self.select)
        for patch_size in self.patch_list:
            patch_number = w_size // patch_size

            patch_attention_layers.append(AttentionLayer(w_size=patch_number,#倒数第二维度
                                          d_model=patch_size,#倒数第一维度
                                          n_heads=self.n_heads
                                                         )
                                          )
            linear_layers.append(nn.Linear(patch_number, patch_size))
        self.patch_attention_layers = nn.ModuleList(patch_attention_layers)
        self.linear_layers = nn.ModuleList(linear_layers)
        if init_weight:
            self._initialize_weights()

        # # conv1d\fc_transformer
        # conv1d_layers = []
        # conv1d_norm_layers = []
        # fc_transformer_layers = []
        # fc_norm_layers = []
        # for patch_size in self.patch_list:
        #     kernel_sizes = [1, 3, 5, 7, 9]
        #     conv1d_layers.append( Inception_Block(in_channels=in_dim,
        #                                   out_channels=in_dim,
        #                                   kernel_list=kernel_sizes,
        #                                   groups=in_dim
        #                                   ))
        #     conv1d_norm_layers.append( nn.LayerNorm(w_size))
        #
        #     w_model = w_size // 2 + 1
        #     attention_layer = AttentionLayer(w_size=in_dim, d_model=w_model, n_heads=1, dropout=0.1)
        #     fc_transformer_layers.append(nn.ModuleList([EncoderLayer(attn=attention_layer,
        #                                                   d_model=w_model,
        #                                                   d_ff=128,
        #                                                   dropout=0.1,
        #                                                   activation='gelu'
        #                                                   )
        #                                      for _ in range(2)]))
        #     fc_norm_layers.append( nn.LayerNorm(w_size))
        #
        # self.conv1d_layers = nn.ModuleList(conv1d_layers)
        # self.conv1d_norm_layers = nn.ModuleList(conv1d_norm_layers)
        # self.fc_transformer_layers = nn.ModuleList(fc_transformer_layers)
        # self.fc_norm_layers = nn.ModuleList(fc_norm_layers)

        ###加权求和用
        self.merge_weights = nn.Parameter(torch.randn(len(self.patch_list)))




    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        #本函数主要作用是调整形状调用AttentionLayer
        B, _, _ = x.size()
        res_list = []
        for i, p_size in enumerate(self.patch_list):
            z = rearrange(x, 'b (w p) c  -> (b c) w p', p=p_size).contiguous()
            _, z = self.patch_attention_layers[i](z)
            # print(z.shape)
            z = self.linear_layers[i](z)
            z = rearrange(z, '(b c) w p -> b (w p) c', b=B).contiguous()

            #add
            # z = z.permute(0, 2, 1)
            # z = self.conv1d_layers[i](z)
            # z = self.conv1d_norm_layers[i](z)
            # z = torch.fft.rfft(z, dim=-1)
            # z = self.fc_transformer_layers[i][0](z)
            # z = self.fc_transformer_layers[i][1](z)
            # z = torch.fft.irfft(z, dim=-1)
            # z = self.fc_norm_layers[i](z)
            # z = z.permute(0, 2, 1)

            res_list.append(z)

        res = torch.stack(res_list, dim=-1).mean(-1)
        # print(res.shape)
        # ##############attention
        # # 堆叠得到形状为[32, 10, 51, 3]的张量
        # stacked = torch.stack(res_list, dim=-1)
        # # 计算权重（使用softmax确保权重和为1）
        # weights = torch.softmax(self.merge_weights, dim=0)  # 形状为[3]
        # # 加权合并 (32,10,51,3) × (3,) → (32,10,51)
        # res = torch.sum(stacked * weights, dim=-1)

        return res

#fc-transformer使用
class EncoderLayer(nn.Module):
    def __init__(self, attn, d_model, d_ff=None, dropout=0.1, activation='relu'):
        super(EncoderLayer, self).__init__()
        # d_ff = d_ff if d_ff is not None else 4 * d_model
        self.attn_layer = attn
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)
        self.activation = nn.functional.relu if activation == 'relu' else nn.functional.gelu

    def forward(self, x):
        """
        x : N x L x C(=d_model)
        """

        out, attn = self.attn_layer(x)
        y = complex_dropout(self.dropout, out)

        return y

# Example usage
if __name__ == "__main__":
    kernel_sizes = [32, 10, 51]  # Example kernel sizes
    model = Inception_Attention_Block(w_size=10, in_dim=51, d_model=51,n_heads=51,patch_list=[5,2,1])
    # print(model)

    # Test the model with a random input
    input_tensor = torch.randn(32, 10, 51)  # Batch size of 5, 3 channels, 32 feature
    output = model(input_tensor)
    print(output.shape)  # Should be [1, 10] for 10 classes
