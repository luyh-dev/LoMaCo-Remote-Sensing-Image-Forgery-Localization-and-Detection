"""Independent MIRCD classification; class 0=fake, 1=real."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .reference_detection import ReferenceVerifier, gaussian


class MIRCDClassifierV2(ReferenceVerifier):
    def __init__(self, coarse, config=None):
        super().__init__(coarse, config)
        del self.mlp
        self.region_encoder = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        # Global mean/std (128), region embedding (32), counts/availability (3).
        self.classifier = nn.Sequential(nn.Linear(163, 64), nn.ReLU(), nn.Linear(64, 2))

    def references(self, *args, **kwargs):
        from dataclasses import replace
        mapping = self.config
        self.config = replace(mapping, s_lo=0.5)
        try:
            return super().references(*args, **kwargs)
        finally:
            self.config = mapping

    @torch.no_grad()
    def prepare_context(self, image, mask_logits):
        p = mask_logits.detach().float().softmax(1)[:, 0]
        coarse = self.coarse(image)
        low = gaussian(image, 2.)
        contexts = []
        for b in range(len(image)):
            candidates, forbidden = self.candidates(p[b])
            selected = []
            for region in candidates:
                refs = self.references(region, forbidden, coarse[b], image[b], low[b])
                if len(refs) < 3:
                    continue
                selected.append({**region, 'weight': region['weight'].cpu(), 'references': refs})
                if len(selected) == 3:
                    break
            contexts.append(dict(candidate_count=len(candidates), regions=selected))
        return contexts

    def forward_context(self, image, contexts, return_details=False, return_aux=False):
        fine = self.forensic(torch.cat((image, image-gaussian(image)), 1))
        outputs, details, auxiliary_logits, auxiliary_labels = [], [], [], []
        for b, context in enumerate(contexts):
            embeddings, records = [], []
            for cached in context['regions']:
                region = {**cached, 'weight': cached['weight'].to(image.device)}
                refs = region['references']
                positions = [(region['x'], region['y'])] + [(x,y) for _,x,y in refs]
                masks = self.masks(region, positions, image.shape[-2:])
                z = F.normalize(self.pool(fine[b], masks), dim=1)
                d = torch.quantile(1-z[1:] @ z[0], .5)
                distances = 1-z[1:] @ z[1:].T
                pairs = torch.triu_indices(len(refs),len(refs),1,device=image.device)
                values = distances[pairs[0],pairs[1]]
                mu = torch.quantile(values, .5)
                sigma = 1.4826*torch.quantile((values-mu).abs(), .5)
                anomaly = d-mu  # V2: raw difference, no MAD normalization
                rho = sum(min(1.,max(0.,(s-self.config.s_lo)/(self.config.s_hi-self.config.s_lo))) for s,_,_ in refs)/5
                v = torch.stack((d.new_tensor(region['mean']), d, anomaly,
                                 d.new_tensor(rho), d.new_tensor(math.log1p(region['area']))))
                embeddings.append(rho*self.region_encoder(v))
                records.append(dict(d=float(d.detach()), mu=float(mu.detach()), sigma=float(sigma.detach()),
                                    A=float(anomaly.detach()), rho=rho, area=region['area']))
            pooled = torch.stack(embeddings).mean(0) if embeddings else fine.new_zeros(32)
            flags = fine.new_tensor([math.log1p(context['candidate_count']), math.log1p(len(embeddings)), float(bool(embeddings))])
            features = torch.cat((fine[b].mean((1,2)), fine[b].flatten(1).std(1,unbiased=False), pooled, flags))
            outputs.append(self.classifier(features))
            if return_aux:
                # Training-only, GT-verified regions. Share the image classifier.
                for sup in context.get('supervision', []):
                    region = {**sup, 'weight': sup['weight'].to(image.device)}
                    masks = self.masks(region, [(region['x'],region['y'])], image.shape[-2:])
                    avg = self.pool(fine[b], masks)[0]
                    var = (self.pool(fine[b].square(), masks)[0]-avg.square()).clamp_min(0)
                    std = torch.sqrt(var+1e-8)
                    local_features = torch.cat((avg, std, fine.new_zeros(32), fine.new_zeros(3)))
                    auxiliary_logits.append(self.classifier(local_features))
                    auxiliary_labels.append(sup['label'])
            details.append(dict(candidate_count=context['candidate_count'], valid_count=len(embeddings), regions=records))
        logits = torch.stack(outputs)
        if return_aux:
            aux = torch.stack(auxiliary_logits) if auxiliary_logits else logits.new_empty((0,2))
            labels = torch.tensor(auxiliary_labels, device=image.device, dtype=torch.long)
            return logits, aux, labels
        return (logits, details) if return_details else logits

    def forward(self, image, mask_logits, return_details=False):
        return self.forward_context(image, self.prepare_context(image,mask_logits), return_details)


class FrozenLocalizationMIRCD(nn.Module):
    def __init__(self, backbone, detector):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        self.detector = detector

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        self.detector.coarse.eval()
        return self

    @torch.no_grad()
    def localize(self, x):
        # Same decoder as FLDCF.forward; original GFF/res detection head is never called.
        m = self.backbone
        _, rdn = m.learned(x)
        score, _, skip, size_conv1 = m.base_forward(x, rdn)
        score = m.br1(m.predict1(m.fpm1(score)))
        score = m.br5(F.interpolate(score,skip.shape[-2:],mode='bilinear',align_corners=True))
        score = m.br6(F.interpolate(score,size_conv1,mode='bilinear',align_corners=True))
        return m.br7(F.interpolate(score,x.shape[-2:],mode='bilinear',align_corners=True))

    def forward(self, x):
        loc = self.localize(x)
        return loc, self.detector(x,loc)
