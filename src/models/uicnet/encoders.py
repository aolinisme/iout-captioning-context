from torchvision import models
import torch.nn.functional as F
import json
import torch
from torch import nn
from models.uicnet.utils import PositionWiseFeedForward
from models.uicnet.attention import MultiHeadAttention

def build_cnn(config):
    ResNeXt_model = models.resnext101_32x8d()
    ResNeXt_model.fc = nn.Linear(ResNeXt_model.fc.in_features, 100)
    print(config.degradation_path)
    checkpoint_file = torch.load(config.degradation_path)
    ResNeXt_model.load_state_dict(checkpoint_file['state_dict'])
    modules = list(ResNeXt_model.children())[:-2]
    model = nn.Sequential(*modules)

    if config.end2end == 'yes':
        pass
    else:
        for param in model.parameters():
            param.requires_grad = False
    return model

class Grid_Align_Dimension_reduction(nn.Module):
    def __init__(self,  file_saf_path= 'None',
                 normalize_input=True,
                 number_of_objects_threshold=30,
                 input_size = 2048):
        super(Grid_Align_Dimension_reduction, self).__init__()
        self.file_saf_path = file_saf_path
        self.normalize_input = normalize_input
        self.number_of_objects_threshold = number_of_objects_threshold
        self.encoder_change = nn.Linear(input_size,512)
        self.pool = nn.AdaptiveMaxPool2d((1, 1))
        self.max_box = []

    def open_box(self, path):
        with open(path, 'r') as f:
            file_box = json.load(f)
        return file_box

    def forward(self, origial_enc_output, image_id):
        enc_output = origial_enc_output.permute(0, 2, 3, 1)
        tensor = enc_output[:, 0, :, :]
        for i in range(1, 7):
            tensor = torch.cat((tensor, enc_output[:, i, :, :]), dim=1)
        enc_output = tensor
        enc_output = enc_output.unsqueeze(-1).permute(0, 2, 1, 3)

        if self.normalize_input:
            enc_output = F.normalize(enc_output, p=2, dim=1)

        enc_output = self.encoder_change(enc_output.transpose(1,3)).transpose(1,3)
        grad_enc_output = enc_output.squeeze(3).permute(0, 2, 1)

        spatial_attention = grad_enc_output[:, 0:7, :].unsqueeze(1)
        for i in range(1, 7):
            spatial_attention = torch.cat((spatial_attention, grad_enc_output[:, 7*i : 7*(i+1), :].unsqueeze(1)), dim=1)
        spatial_attention = spatial_attention.permute(0, 3, 1, 2)

        file_box = self.open_box(path=self.file_saf_path)
        self.jpg = image_id
        for i, img in enumerate(self.jpg):
            box = file_box[img]['box']
            self.max_box.append((len(box)))
        all_output_tensor = torch.zeros(len(self.jpg), sorted(self.max_box)[-1], 512).cuda()
        for i,img in enumerate(self.jpg):
            box = file_box[img]['box']
            for j,(x,y) in enumerate(box):
                if j < self.number_of_objects_threshold:
                    enc_output_tmp = spatial_attention[i, :, x[0]-1:x[-1], y[0]-1:y[-1]]
                    if j == 0:
                        every_output_tensor = self.pool(enc_output_tmp).permute(1,2,0)
                    else:
                        every_output_tensor = torch.cat((every_output_tensor,
                                                         self.pool(enc_output_tmp).permute(1,2,0)), dim=1)
            all_output_tensor[i, 0:every_output_tensor.shape[1], :] = every_output_tensor[0, :, :]


        return grad_enc_output, all_output_tensor



class EncoderLayer(nn.Module):
    def __init__(self, d_model=512,
                 d_k=64,
                 d_v=64,
                 h=8,
                 d_ff=2048,
                 dropout=.1,
                 identity_map_reordering=False,
                 attention_module=None,
                 attention_module_kwargs=None):
        super(EncoderLayer, self).__init__()
        self.identity_map_reordering = identity_map_reordering
        self.mhatt = MultiHeadAttention(d_model, d_k, d_v, h, dropout,
                                        identity_map_reordering=identity_map_reordering,
                                        attention_module=attention_module,
                                        attention_module_kwargs=attention_module_kwargs)
        self.dropout = nn.Dropout(dropout)
        self.lnorm = nn.LayerNorm(d_model)
        self.pwff = PositionWiseFeedForward(d_model, d_ff, dropout,
                                            identity_map_reordering=identity_map_reordering)

    def forward(self, queries, keys, values,
                attention_mask=None,
                attention_weights=None):
        att, _ = self.mhatt(queries, keys, values, attention_mask, attention_weights)
        att = self.lnorm(queries + self.dropout(att))
        ff = self.pwff(att)
        return ff


class Dual_Branch_Cross_Fusion(nn.Module):
    def __init__(self, N=3,
                 padding_idx=0,
                 d_model=512,
                 d_k=64,
                 d_v=64,
                 h=8,
                 d_ff=2048,
                 dropout=.1,
                 identity_map_reordering=False,
                 attention_module=None,
                 attention_module_kwargs=None):
        super(Dual_Branch_Cross_Fusion, self).__init__()
        self.d_model = d_model
        self.dropout = dropout
        self.padding_idx = padding_idx
        self.layers = nn.ModuleList([EncoderLayer(d_model, d_k, d_v, h, d_ff, dropout,
                                                  identity_map_reordering=identity_map_reordering,
                                                  attention_module=attention_module,
                                                  attention_module_kwargs=attention_module_kwargs)
                                     for _ in range(N)])

    def forward(self, grid_input, spatial_attention_input, attention_weights=None):
        grid_f = grid_input
        spatial_attention_f = spatial_attention_input
        spatial_attention_f_mask = (torch.sum(spatial_attention_f, -1) == self.padding_idx).unsqueeze(1).unsqueeze(1)
        grid_f_attention_mask = (torch.sum(grid_f, -1) == self.padding_idx).unsqueeze(1).unsqueeze(1)

        out = grid_f
        for l in self.layers:
            out = l(grid_f, spatial_attention_f, spatial_attention_f, spatial_attention_f_mask, attention_weights)
            grid_f = out
        return out, grid_f_attention_mask
