import torch
from torch import nn
import copy
from models.containers import ModuleList
from ..captioning_model import CaptioningModel
from models.beam_search import *

class Transformer(CaptioningModel):
    def __init__(self, bos_idx, backbone, vlad_encoder, encoder, decoder):
        super(Transformer, self).__init__()
        self.bos_idx = bos_idx
        self.backbone = backbone
        self.vlad_encoder = vlad_encoder
        self.att_encoder = encoder
        self.decoder = decoder
        self.register_state('enc_output', None)
        self.register_state('mask_enc', None)
        self.init_weights()

    @property
    def d_model(self):
        return self.decoder.d_model

    def init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() > 1 and not 'backbone' in name:
                nn.init.xavier_uniform_(p)

    def forward(self, mode, img_id, seq=None, max_len=None, eos_idx=None, beam_size=None, out_size=1, return_probs=False):
        images = img_id[0]
        self.image_id = list(img_id[1])

        if mode == 'xe':
            origial_enc_output = self.backbone(images)
            grad_enc_output, all_output_tensor = self.vlad_encoder(origial_enc_output, self.image_id)
            enc_output, mask_enc = self.att_encoder(grad_enc_output, all_output_tensor)
            dec_output = self.decoder(seq, enc_output, mask_enc)
            return dec_output

        elif mode == 'rl':
            bs = BeamSearch(self, max_len, eos_idx, beam_size)
            return bs.apply(images, out_size, return_probs)

    def init_state(self, b_s, device):
        return [torch.zeros((b_s, 0), dtype=torch.long, device=device),
                None, None]
        
    def print_model_parm_nums(model):
        total = sum([param.nelement() for param in model.parameters()])
        print('  + Number of params: %.2fM' % (total / 1e6))
        class myNet(torch.nn.Module):
            def __init__(self,backbone):
                super(myNet, self).__init__()
                self.net = backbone
            def forward(self,x):
                with torch.no_grad():
                    x = self.net(x)
                return x

    def step(self, t, prev_output, visual, seq, mode='teacher_forcing', **kwargs):
        it = None
        if mode == 'teacher_forcing':
            raise NotImplementedError
        elif mode == 'feedback':
            if t == 0:
                if isinstance(visual, torch.Tensor):
                    it = visual.data.new_full((visual.shape[0], 1), self.bos_idx).long()
                else:
                    it = visual[0].data.new_full((visual[0].shape[0], 1), self.bos_idx).long()
                self.orgial_enc_output = self.backbone(visual)
                self.grad_enc_output, self.all_output_tensor = self.vlad_encoder(self.orgial_enc_output, self.image_id)
                self.enc_output, self.mask_enc = self.att_encoder( self.grad_enc_output, self.all_output_tensor)
            else:
                it = prev_output
        dec_output = self.decoder(it, self.enc_output, self.mask_enc)
        return dec_output, torch.zeros(20, 49)

        return self.decoder(it, self.enc_output, self.mask_enc), torch.zeros(20, 49)


class TransformerEnsemble(CaptioningModel):
    def __init__(self, model: Transformer, weight_files):
        super(TransformerEnsemble, self).__init__()
        self.n = len(weight_files)
        self.models = ModuleList([copy.deepcopy(model) for _ in range(self.n)])
        for i in range(self.n):
            state_dict_i = torch.load(weight_files[i])['state_dict']
            state_dict = {}
            for k, v in state_dict_i.items():
                state_dict[k.split('module.')[-1]] = v
            if 'random_para' in state_dict.keys():
                del state_dict['random_para']
            self.models[i].load_state_dict(state_dict)

    def step(self, t, prev_output, visual, seq, mode='teacher_forcing', **kwargs):
        out_ensemble = []
        attn_ensemble = []
        for i in range(self.n):
            out_i, att_i = self.models[i].step(t, prev_output, visual, seq, mode, **kwargs)
            out_ensemble.append(out_i.unsqueeze(0))
            attn_ensemble.append(att_i.unsqueeze(0))

        return torch.mean(torch.cat(out_ensemble, 0), dim=0), torch.mean(torch.cat(attn_ensemble, 0), dim=0)
