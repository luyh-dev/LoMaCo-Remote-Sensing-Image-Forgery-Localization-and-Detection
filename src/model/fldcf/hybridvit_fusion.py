"""CNN and Transformer feature fusion inside the original M-FLnet.

The inherited decoder/detector forward, including mask.detach(), is unchanged.
This variant has no auxiliary classifier or prediction-probability fusion.
"""
import torch
from torch import nn
from .fldcf import FLDCF
from .vit_encoder_baseline import HybridViTEncoder
def load_model_checkpoint(model,path):
    state=torch.load(path,map_location="cpu",weights_only=False)
    model.load_state_dict(state.get("model",state),strict=True)


class HybridViTFusion(FLDCF):
    def __init__(self, args):
        super().__init__(args)
        cnn_path = getattr(args, 'fusion_cnn_checkpoint',
                           'model/fldcf/model_fakeV.pt')
        vit_path = getattr(args, 'fusion_vit_checkpoint', 'experiment/hybridvit_baseline_cloud_50ep_20261013/model_epoch50.pt')
        # Strictly restore the full original network BEFORE registering new modules.
        load_model_checkpoint(self, cnn_path)
        self.vit_encoder = HybridViTEncoder()
        state = torch.load(vit_path, map_location='cpu', weights_only=False)
        if 'model' in state:
            state = state['model']
        state = {k.removeprefix('module.'): v for k, v in state.items()}
        encoder_state = {k[len('encoder.'):]: v for k, v in state.items()
                         if k.startswith('encoder.')}
        # Includes positions, final norm and existing 256->512 projection/BN.
        self.vit_encoder.load_state_dict(encoder_state, strict=True)
        self.fusion = nn.Conv2d(1024, 512, 1)
        self.learned.load_state_dict(torch.load('model/model_vi.pt',map_location='cpu',weights_only=True),strict=True)
        self.learned.requires_grad_(False)
        self.learned.eval()
        self.initialization = {'cnn_checkpoint': str(cnn_path), 'vit_checkpoint': str(vit_path),
                               'vit_scope': 'entire baseline encoder including position and projection',
                               'fusion': 'random Conv2d default initialization', 'prior': 'standalone model_vi.pt, replaces differing author-checkpoint prior, frozen eval'}

    def train(self, mode=True):
        super().train(mode)
        self.learned.eval()
        return self

    def base_forward(self, x, RDNout):
        rdn1 = self.handlelern1(torch.cat(RDNout[0:4], 1))
        rdn2 = self.handlelern2(torch.cat(RDNout[4:8], 1))
        x = self.relu(self.bn1(self.conv1(x)))
        size_conv1 = x.size()[2:]
        x = self.relu(self.bn2(self.conv2(torch.cat([x, rdn1], dim=1))))
        shared = self.relu(self.bn3(self.conv3(torch.cat([x, rdn2], dim=1))))
        x = self.layer1(self.maxpool(shared))
        res2 = x
        x = self.layer2(x)
        res3 = x
        res4 = self.layer3(x)
        x = self.layer4(res4)
        cnn = self.res5_con1x1(torch.cat([x, res4], dim=1))
        vit = self.vit_encoder(shared)
        fused = self.fusion(torch.cat([cnn, vit], dim=1))
        return fused, res3, res2, size_conv1
