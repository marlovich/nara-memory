"""Modelos de visao e linguagem executados em CPU, com interfaces trocaveis.

ClipEncoder  - embeddings de imagem e texto (recuperacao)
Grounder     - ancoragem visual de vocabulario aberto (substituto leve do apontamento do Molmo3)
TargetLLM    - LLM que extrai o alvo da instrucao
"""
import os, numpy as np, torch

W = os.path.expanduser(os.environ.get('VLA_WEIGHTS', '~/vla_rag/weights'))


class ClipEncoder:
    """OpenCLIP ViT-B/32 (LAION-400M)."""

    def __init__(self, ckpt='vit_b_32-quickgelu-laion400m_e32-46683a32.pt'):
        import open_clip
        self.m, _, self.pre = open_clip.create_model_and_transforms(
            'ViT-B-32-quickgelu', pretrained=os.path.join(W, ckpt))
        self.m.eval(); self.tok = open_clip.get_tokenizer('ViT-B-32-quickgelu')

    @torch.no_grad()
    def image(self, pil):
        x = self.m.encode_image(self.pre(pil)[None]); return torch.nn.functional.normalize(x)[0].numpy()

    @torch.no_grad()
    def text(self, s):
        x = self.m.encode_text(self.tok(s if isinstance(s, list) else [s]))
        x = torch.nn.functional.normalize(x).numpy()
        return x if isinstance(s, list) else x[0]


class Grounder:
    """YOLOE-11s-seg: recebe imagem e expressoes, devolve mascaras (substituto leve do apontamento do Molmo3)."""

    def __init__(self, ckpt='yoloe-11s-seg.pt'):
        from ultralytics import YOLOE
        cwd = os.getcwd(); os.chdir(W)        # o codificador de texto (mobileclip_blt.ts) e procurado no diretorio atual
        self.y = YOLOE(os.path.join(W, ckpt)); self.pe = {}; self.cur = None
        self.y.get_text_pe(['object']); os.chdir(cwd)

    def set(self, names):
        names = list(names)
        if names == self.cur:
            return
        key = tuple(names)
        if key not in self.pe:
            cwd = os.getcwd(); os.chdir(W); self.pe[key] = self.y.get_text_pe(names); os.chdir(cwd)
        self.y.set_classes(names, self.pe[key]); self.y.predictor = None; self.cur = names

    def __call__(self, bgr, names, conf=0.10):
        """Lista de dicionarios {label, conf, box, mask}, em ordem decrescente de confianca."""
        import cv2
        self.set(names)
        r = self.y.predict(bgr, conf=conf, imgsz=640, device='cpu', verbose=False)[0]
        out = []
        if r.masks is None:
            return out
        for b, c, k, m in zip(r.boxes.xyxy.numpy(), r.boxes.conf.numpy(), r.boxes.cls.numpy(), r.masks.xy):
            mk = np.zeros(bgr.shape[:2], np.uint8)
            if len(m) >= 3:
                cv2.fillPoly(mk, [m.astype(np.int32)], 1)
            out.append(dict(label=self.cur[int(k)], conf=float(c), box=b.tolist(), mask=mk.astype(bool)))
        return sorted(out, key=lambda d: -d['conf'])


class TargetLLM:
    """Escolhe o objeto-alvo entre os rotulos candidatos (vocabulario domestico).

    Pontua cada rotulo por log-verossimilhanca do LLM, descontada a verossimilhanca a priori do rotulo
    (PMI condicionada ao dominio), somada em escore-z a similaridade de texto do CLIP.
    """
    SYS = 'Name the single household object the person needs. Answer with one or two words only.'
    SHOTS = [('Bring me to the stairs', 'stairs'), ('I want to take a shower', 'shower'),
             ('I need to print a page', 'printer')]

    def __init__(self, clip, gguf='SmolLM2-135M-Instruct.Q4_1.gguf'):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tok = AutoTokenizer.from_pretrained(W, gguf_file=gguf)
        self.m = AutoModelForCausalLM.from_pretrained(W, gguf_file=gguf, dtype=torch.float32).eval()
        self.clip = clip; self.prior = {}; self.tv = {}

    def _prompt(self, q):
        msgs = [('system', self.SYS)] + [z for a, b in self.SHOTS for z in (('user', a), ('assistant', b))] + [('user', q)]
        return ''.join(f'<|im_start|>{r}\n{t}<|im_end|>\n' for r, t in msgs) + '<|im_start|>assistant\n'

    @torch.no_grad()
    def _ll(self, q, labels):
        """log p(rotulo | instrucao), processando o prompt uma unica vez e reaproveitando o cache de atencao."""
        a = self.tok(self._prompt(q), return_tensors='pt').input_ids
        B = [self.tok(v + '<|im_end|>').input_ids for v in labels]
        o = self.m(a, use_cache=True); c = o.past_key_values; c.batch_repeat_interleave(len(B))
        n = max(map(len, B)); x = torch.tensor([b + [0] * (n - len(b)) for b in B])
        lg = torch.cat([o.logits[:, -1:].expand(len(B), -1, -1), self.m(x, past_key_values=c).logits[:, :-1]], 1)
        lg = torch.log_softmax(lg, -1)
        return np.array([sum(lg[i, j, t].item() for j, t in enumerate(b)) for i, b in enumerate(B)])

    def __call__(self, instruction, labels, use_clip=True):
        key = tuple(labels)
        if key not in self.prior:
            self.prior[key] = self._ll('I need something', labels)
            self.tv[key] = self.clip.text([f'a photo of a {v}' for v in labels])
        s = self._ll(instruction, labels) - self.prior[key]
        s = (s - s.mean()) / (s.std() + 1e-9)
        if use_clip:
            c = self.tv[key] @ self.clip.text(instruction); s = s + (c - c.mean()) / (c.std() + 1e-9)
        return labels[int(np.argmax(s))], s
