from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss, CTCLoss


from transformers import AutoConfig, AutoModelForCausalLM, \
                         LlamaConfig, LlamaModel, LlamaForCausalLM
from transformers.trainer_pt_utils import LabelSmoother
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers import (
    WhisperProcessor,
    WhisperModel,
)

IGNORE_TOKEN_ID = LabelSmoother.ignore_index

######
from transformers.models.whisper.modeling_whisper import WhisperAttention
from transformers.activations import ACT2FN
import numpy as np
from torch.nn.utils.rnn import pad_sequence
from transformers.utils import ModelOutput
from typing import Optional, Tuple
from dataclasses import dataclass
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import os

# from models.modeling_blip_2 import Blip2PreTrainedModel, Blip2QFormerEncoder
# from transformers.modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions
from transformers import AutoConfig
from models.blip2_models.Qformer import BertConfig, BertLMHeadModel
import torch.distributed as dist
import re
from accelerate.utils import set_module_tensor_to_device
from torch.cuda.amp import autocast

import math
######

class ACLlamaConfig(LlamaConfig):
    model_type = "ACLlama"
    
def load_whisper(audio_tower_name):
    model = WhisperModel.from_pretrained(
            audio_tower_name,torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
    model.config.forced_decoder_ids = None
    return model

#######
@dataclass
class CausalLMOutputWithPast(ModelOutput):
    """
    Base class for causal language model (or autoregressive) outputs.

    Args:
        loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is provided):
            Language modeling loss (for next-token prediction).
        logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, config.vocab_size)`):
            Prediction scores of the language modeling head (scores for each vocabulary token before SoftMax).
        past_key_values (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
            Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of shape
            `(batch_size, num_heads, sequence_length, embed_size_per_head)`)

            Contains pre-computed hidden-states (key and values in the self-attention blocks) that can be used (see
            `past_key_values` input) to speed up sequential decoding.
        hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True` is passed or when `config.output_hidden_states=True`):
            Tuple of `torch.FloatTensor` (one for the output of the embeddings, if the model has an embedding layer, +
            one for the output of each layer) of shape `(batch_size, sequence_length, hidden_size)`.

            Hidden-states of the model at the output of each layer plus the optional initial embedding outputs.
        attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
            Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length,
            sequence_length)`.

            Attentions weights after the attention softmax, used to compute the weighted average in the self-attention
            heads.
    """

    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    lora_loss: Optional[torch.FloatTensor] = None
    loss_asr: Optional[torch.FloatTensor] = None
    ce_loss: Optional[torch.FloatTensor] = None
    contrastive_loss: Optional[torch.FloatTensor] = None
    uni_reg: Optional[torch.FloatTensor] = None
    contrastive_temperature: Optional[float] = None
#######

class LookBackModule(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.encoder_attn = nn.MultiheadAttention(
            cfg.hidden_size,
            cfg.num_attention_heads,
            dropout=0.1,
            batch_first=True
        )
        self.atten_layer_norm = nn.LayerNorm(cfg.hidden_size)
        #self.fc1 = nn.Linear(cfg.encoder_embed_dim, cfg.encoder_ffn_embed_dim)
        #self.fc2 = nn.Linear(cfg.encoder_ffn_embed_dim, cfg.encoder_embed_dim)
        #self.activation_fn = nn.SiLU() #utils.get_activation_fn(activation="swish")
        #self.ffn_layer_norm = LayerNorm(cfg.encoder_embed_dim)
        #self.lb_dropout = nn.Dropout(0.1)

    def forward(self, x, wav_feature, bf_shrink_padding_mask):

        residual = x
        x, _ = self.encoder_attn(
            query=x,
            key=wav_feature,
            value=wav_feature,
            key_padding_mask=bf_shrink_padding_mask,
            #attn_mask=padding_mask,
        )
        x += residual
        #x = self.lb_dropout(x)
        x = self.atten_layer_norm(x)
        #residual = x
        #x = self.fc1(x)
        #x = self.activation_fn(x)
        #x = self.fc2(x)
        #x += residual
        #x = self.lb_dropout(x)
        #x = self.ffn_layer_norm(x)
        return x

class LookBackModule_Contrastive_Layer_Blip2(nn.Module):
    def __init__(self, cfg: LlamaConfig, rms_norm_eps=1e-03, cross_attention_freq=2):
        super().__init__()
        
        self.dropout = 0.1
        
        # rms_norm_eps = 1e-02
        
        self.encoder_attn = nn.MultiheadAttention(
            cfg.hidden_size,
            cfg.num_attention_heads,
            dropout=0.1,
            batch_first=True
        )
        self.atten_layer_norm = nn.LayerNorm(cfg.hidden_size)
        
        self.contrastive_linear = nn.Sequential(nn.Linear(cfg.hidden_size , cfg.hidden_size*2),
                                            ACT2FN["gelu"],
                                            nn.Linear(cfg.hidden_size*2 , cfg.hidden_size))
        self.contrastive_linear_norm = nn.LayerNorm(cfg.hidden_size, eps=rms_norm_eps)
        
        self.contrastive_audio_projector = nn.Sequential(nn.Linear(cfg.hidden_size , cfg.hidden_size*2),
                                            ACT2FN["gelu"],
                                            nn.Linear(cfg.hidden_size*2 , cfg.hidden_size))
        # self.contrastive_audio_norm = nn.LayerNorm(cfg.hidden_size, eps=rms_norm_eps)
        self.contrastive_text_projector = nn.Sequential(nn.Linear(cfg.hidden_size , cfg.hidden_size*2),
                                            ACT2FN["gelu"],
                                            nn.Linear(cfg.hidden_size*2 , cfg.hidden_size))
        # self.contrastive_text_norm = nn.LayerNorm(config.hidden_size, eps=self.eps_value)

        encoder_config = BertConfig.from_pretrained("/data/s50042884/huggingface_model/bert-base-uncased")
        encoder_config.encoder_width = cfg.hidden_size
        # insert cross-attention layer every other block
        encoder_config.add_cross_attention = True
        encoder_config.cross_attention_freq = cross_attention_freq
        self.Qformer = BertLMHeadModel.from_pretrained("/data/s50042884/huggingface_model/bert-base-uncased", config=encoder_config,torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        self.init_bert_cross_and_query_params(self.Qformer, device="cuda", param_dtype=torch.bfloat16, reinit_if_exists=False)
        self.force_fix_mlm_head(self.Qformer)
        # metas = [n for n,p in self.Qformer.named_parameters() if getattr(p, "is_meta", False)]
        # print("NUM_META:", len(metas), metas[:10])
        # print("done")
        # exit(0)
        self.Qformer = self.Qformer.to("cuda")
        


        self.in_qformer_proj = nn.Sequential(nn.Linear(cfg.hidden_size, encoder_config.hidden_size*2),
                                            ACT2FN["gelu"],
                                            nn.Linear(encoder_config.hidden_size*2, encoder_config.hidden_size))
        self.out_qformer_proj = nn.Sequential(nn.Linear(encoder_config.hidden_size, encoder_config.hidden_size*2),
                                            ACT2FN["gelu"],
                                            nn.Linear(encoder_config.hidden_size*2, cfg.hidden_size))
        self.text_in_qformer_proj = nn.Sequential(nn.Linear(cfg.hidden_size, encoder_config.hidden_size*2),
                                            ACT2FN["gelu"],
                                            nn.Linear(encoder_config.hidden_size*2, encoder_config.hidden_size))
        self.qformer_audio_norm = nn.LayerNorm(cfg.hidden_size, eps=rms_norm_eps)
        
        self.contrastive_scalar = nn.Parameter(torch.zeros(1))
        self.final_output_norm = nn.LayerNorm(cfg.hidden_size, eps=rms_norm_eps)
            

    # 放类外做顶层函数，或放类里并加 @staticmethod（推荐）
    def init_bert_cross_and_query_params(
        self,
        model,
        device="cuda",
        param_dtype=torch.bfloat16,
        init_std=None,            # None -> 使用 config.initializer_range 或 0.02
        reinit_if_exists=False    # False: 仅 meta；True: 即使已有实参也重置
    ):
        cfg_std = getattr(getattr(model, "config", None), "initializer_range", None)
        init_std = float(init_std if init_std is not None else (cfg_std if cfg_std is not None else 0.02))

        # 仅匹配 bert 的 cross-attn + query 分支
        pat = re.compile(
            r"^bert\.encoder\.layer\.\d+\.(?:crossattention|intermediate_query|output_query)\."
        )

        def make_value(name, shape):
            lname = name.lower()
            t = torch.empty(shape, device=device, dtype=torch.float32)  # 先 FP32 再 cast，稳
            if lname.endswith("bias"):
                nn.init.zeros_(t)
            elif ("layernorm.weight" in lname) or lname.endswith("layernorm.gamma") or lname.endswith("ln.weight"):
                t.fill_(1.0)            # LN weight
            elif ("layernorm.bias" in lname) or lname.endswith("ln.bias"):
                nn.init.zeros_(t)       # LN bias
            else:
                # 线性层权重：q/k/v/out、dense 等
                nn.init.normal_(t, mean=0.0, std=init_std)
            return t.to(param_dtype)

        inited = 0
        for name, p in model.named_parameters():
            if not pat.match(name):
                continue
            need = getattr(p, "is_meta", False) or reinit_if_exists
            if not need:
                continue
            val = make_value(name, p.shape)
            set_module_tensor_to_device(model, name, device, value=val)
            inited += 1

        # 自检：目标子树不应再有 meta
        leftover = [n for n, p in model.named_parameters()
                    if pat.match(n) and getattr(p, "is_meta", False)]
        print(f"[bert cross+query init] initialized={inited}, leftover_meta={len(leftover)}")
        if leftover:
            print("Leftover examples:", leftover[:10])

    def force_fix_mlm_head(self, model):
        """
        目标：把
        - cls.predictions.decoder.weight
        - cls.predictions.decoder.bias   （若 decoder 带 bias）
        从 meta -> 实参数；优先做权重共享（tie），最后兜底用 copy。
        """
        device = next(model.parameters()).device
        dtype  = next(model.parameters()).dtype

        emb = model.bert.embeddings.word_embeddings
        assert not getattr(emb.weight, "is_meta", False), \
            "word_embeddings 仍是 meta，请先把模型加载到真实设备"

        dec = model.cls.predictions.decoder
        # 1) 如 decoder.weight 是 meta，则重建一个 Linear（避免 meta 路径残留）
        if getattr(dec.weight, "is_meta", False):
            # Linear 形状：[vocab_size, hidden_size]
            new_dec = nn.Linear(dec.in_features, dec.out_features,
                                bias=(dec.bias is not None), device=device, dtype=dtype)
            model.cls.predictions.decoder = new_dec
            dec = new_dec

        # 2) 绑权（tie）：decoder.weight -> embeddings.weight
        try:
            dec.weight = emb.weight  # 指针绑定（不是拷贝）
        except Exception as e:
            # 个别环境会对 Parameter 多处注册比较敏感，但一般可行
            pass

        # 3) 处理 bias：HF 通常使用 cls.predictions.bias；decoder.bias（若存在）指到它
        vocab_size = emb.weight.shape[0]
        need_make_bias = (not hasattr(model.cls.predictions, "bias")) or \
                        getattr(model.cls.predictions.bias, "is_meta", False) or \
                        model.cls.predictions.bias.shape[0] != vocab_size
        if need_make_bias:
            b = torch.zeros(vocab_size, device=device, dtype=dtype)
            set_module_tensor_to_device(model, "cls.predictions.bias", device, value=b)

        if hasattr(dec, "bias") and dec.bias is not None:
            # 让 decoder.bias 指到同一参数（tie）
            try:
                dec.bias = model.cls.predictions.bias
            except Exception:
                pass

        # 4) 保险：再走一遍 HF 的 tie
        if hasattr(model, "tie_weights"):
            model.tie_weights()

        # 5) 如果这两个名字仍是 meta，做最终兜底（copy，不再 tie，但能彻底消灭 meta）
        leftover = [n for n,p in model.named_parameters() if getattr(p, "is_meta", False)]
        if any(n.endswith("cls.predictions.decoder.weight") for n in leftover):
            set_module_tensor_to_device(
                model, "cls.predictions.decoder.weight", device,
                value=emb.weight.detach().clone().to(dtype)  # 拷贝一份
            )
        if any(n.endswith("cls.predictions.decoder.bias") for n in leftover):
            set_module_tensor_to_device(
                model, "cls.predictions.decoder.bias", device,
                value=model.cls.predictions.bias.detach().clone().to(dtype)
            )

        # 最终自检
        left = [n for n,p in model.named_parameters() if getattr(p, "is_meta", False)]
        print("LEFTOVER META (after fix):", left)
        # 是否真正共享（若兜底走了 copy，这里可能是 False，但已不是 meta）
        print("TIED?",
            model.cls.predictions.decoder.weight is emb.weight,
            "(decoder has bias:", hasattr(dec, 'bias') and dec.bias is not None, ")")

        
    def forward(self, x, wav_feature, bf_shrink_padding_mask, text_feature, text_mask, text_feature_bert, text_mask_bert):

        x = x.unsqueeze(0)
        wav_feature = wav_feature.unsqueeze(0)
        bf_shrink_padding_mask = bf_shrink_padding_mask.unsqueeze(0)
        text_feature = text_feature.unsqueeze(0).detach()
        text_mask = text_mask.unsqueeze(0)
        text_feature_bert = text_feature_bert.unsqueeze(0)
        text_mask_bert = text_mask_bert.unsqueeze(0)

        def compute_forward(x, wav_feature, bf_shrink_padding_mask, text_feature, text_mask, text_feature_bert, text_mask_bert):
            """
            不使用contrastive loss 更新asr参数
            """
            residual = x
            residual_asr = x.clone()
            
            x, _ = self.encoder_attn(
                query=x,
                key=wav_feature,
                value=wav_feature,
                key_padding_mask=bf_shrink_padding_mask,
                #attn_mask=padding_mask,
            )
            
            """
            在lbm后增加两层transformer layer，提升表示能力，后续stage也带着
            """
            x += residual
            x = self.atten_layer_norm(x) 
            residual_lookback = x.clone()

            residual = x
            x = self.contrastive_linear(x)
            x += residual
            x = self.contrastive_linear_norm(x)

            """
            prepare audio and text input
            """
            x = self.in_qformer_proj(x) # audio input
            audio_output = self.Qformer.bert(
                query_embeds=x,
                encoder_hidden_states=wav_feature,
                encoder_attention_mask=bf_shrink_padding_mask,
                use_cache=True,
                return_dict=True,
            )
            audio_feats = self.out_qformer_proj(audio_output.last_hidden_state)
            audio_feats = self.qformer_audio_norm(audio_feats)

            text_feature = self.text_in_qformer_proj(text_feature) # text input
            # 其他loss的话需要和audio feature concat
            text_output = self.Qformer.bert(
                # inputs_embeds=text_feature,
                input_ids=text_feature_bert,
                attention_mask=text_mask,
                return_dict=True,
            )
                        
            # text_feat = self.out_qformer_proj(text_output.last_hidden_state[:, 0, :])
            text_feat = self.out_qformer_proj(text_output.last_hidden_state)
            
            x = self.atten_layer_norm(residual_asr + residual_lookback) + self.contrastive_scalar * audio_feats
            x = self.final_output_norm(x)

            audio_contrastive_feature = self.contrastive_audio_projector(audio_feats)
            text_contrastive_feature = self.contrastive_text_projector(text_feat)
            
            return x, audio_contrastive_feature, text_contrastive_feature

        # _, audio_contrastive_feature, text_contrastive_feature = compute_forward(x.clone().detach(), wav_feature.clone().detach(), bf_shrink_padding_mask.clone().detach(), text_feature.clone().detach(), text_mask.clone().detach(), text_feature_bert, text_mask_bert)
        # x, _, _ = compute_forward(x, wav_feature, bf_shrink_padding_mask, text_feature, text_mask, text_feature_bert, text_mask_bert)
        x, audio_contrastive_feature, text_contrastive_feature = compute_forward(x.clone().detach(), wav_feature.clone().detach(), bf_shrink_padding_mask.clone().detach(), text_feature.clone().detach(), text_mask.clone().detach(), text_feature_bert, text_mask_bert)


        x = x.squeeze(0)
        audio_contrastive_feature = audio_contrastive_feature.squeeze(0)
        text_contrastive_feature = text_contrastive_feature.squeeze(0)
        
        return x, audio_contrastive_feature, text_contrastive_feature


class ACLlamaModel(LlamaModel):
    config_class = ACLlamaConfig

    def __init__(self, config: LlamaConfig):
        super(ACLlamaModel, self).__init__(config)
        
        ########
        self.eps_value = config.rms_norm_eps
        ########

        if hasattr(config, "audio_tower"):
            self.audio_tower = [load_whisper(config.audio_tower)]

        if hasattr(config, "adapter_size"):
            #self.down_sampler = Conv1dSubsampler(config.adapter_size, config.hidden_size // 2, config.hidden_size // 2, [5])
            #self.conv1 = nn.Conv1d(1280, config.hidden_size//2, kernel_size=3, stride=2, padding=1)
            #self.conv2 = nn.Conv1d(4096, 4096, kernel_size=3, stride=2, padding=1)
            self.mm_projector1 = nn.Linear(config.adapter_size*2 , config.hidden_size)
            #self.relu = nn.ReLU()
            #self.mm_projector2 = nn.Linear(config.hidden_size , config.hidden_size)
            asr_encoder_layer = nn.TransformerEncoderLayer(
                d_model=config.hidden_size,
                nhead=config.num_attention_heads,
                dim_feedforward=config.hidden_size*2,
                dropout=0.1,
                norm_first=True
            ) # 要加 batch_first=True,
            # self.lbm =  LookBackModule(config)
            # self.lbm = LookBackModule_Contrastive(config, rms_norm_eps=self.eps_value)
            # self.lbm = LookBackModule_Contrastive_Layer(config, rms_norm_eps=self.eps_value)
            self.lbm = LookBackModule_Contrastive_Layer_Blip2(config, rms_norm_eps=self.eps_value)

            self.out_norm = nn.LayerNorm(config.hidden_size)
            self.audio_feature_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            self.asr_transformer_encoder = nn.TransformerEncoder(asr_encoder_layer, num_layers=1)

        # text_encoder_layer = nn.TransformerEncoderLayer(
        #     d_model=config.hidden_size,
        #     nhead=config.num_attention_heads,
        #     dim_feedforward=config.hidden_size*2,
        #     dropout=0.1,
        #     norm_first=True
        # )
        # self.text_encoder = nn.TransformerEncoder(asr_encoder_layer, num_layers=2)
        # self.text_out_norm = nn.LayerNorm(config.hidden_size)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        audios: Optional[torch.FloatTensor] = None,
        return_dict: Optional[bool] = None,
        age_texts = None,
        age_text_masks = None,
        age_texts_bert = None,
        age_text_masks_bert = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:

        # HACK: replace back original embeddings for LLaAA pretraining
        orig_embeds_params = getattr(self, 'orig_embeds_params', None)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        #######
        if self.training:
            inputs_embeds_all = self.embed_tokens(age_texts)
            
            # inputs_embeds_all = self.asr_transformer_encoder(inputs_embeds_all)
            # inputs_embeds_all = self.out_norm(inputs_embeds_all)
            
            # print(f"inputs_embeds_all 111 is : {torch.isnan(inputs_embeds_all).any()}")
            # print(f"inputs_embeds_all 111 is : {torch.isinf(inputs_embeds_all).any()}")
        #######

        audio_tower = getattr(self, 'audio_tower', None)
        if audio_tower is not None and (input_ids.shape[1] != 1 or self.training) and audios is not None:
            audio_tower = audio_tower[0]  # HACK: for FSDP
            audio_list=[]
            
            audio_config = audio_tower.config
            #with torch.no_grad():
            #    audio_features = audio_tower.encoder(audios).last_hidden_state
            #for audio_feature in audio_features:
            #    audio_feature = audio_feature.unsqueeze(0)
            for audio in audios:
                with torch.no_grad():
                    audio=audio.unsqueeze(0)
                    audio_feature = audio_tower.encoder(audio).last_hidden_state
           
                audio_feature = audio_feature.view(audio_feature.shape[0], audio_feature.shape[1]//2, 2 * audio_feature.shape[2])
                audio_feature = self.mm_projector1(audio_feature)
                audio_feature = self.asr_transformer_encoder(audio_feature)
                audio_feature = self.out_norm(audio_feature)
                audio_list.append(audio_feature[0])

            audio_features = torch.stack(audio_list, dim=0)
            
            
            
            
            # print(f"audio_features is : {audio_features}")
            # # result = torch.matmul(audio_features, audio_features.transpose(1, 2))
            # result = torch.einsum('btc,klc->btlk', audio_features, audio_features)
            # print(f"result is : {result}")
            # print(f"result is : {result.size()}")
            # print(f"result is : {result.sum(1).sum(1)}")
            # print(f"result is : {result}")
            # print(f"result is : {result.size()}")

            # audio_features_mean = audio_features.mean(1)
            # audio_features_mean = F.normalize(audio_features_mean, dim=-1)
            # audio_features_mean_sim = audio_features_mean @ audio_features_mean.T
            # print(f"audio_features_mean_sim is : {audio_features_mean_sim}")
            
            # # X: [B, T, C]
            # Xc = audio_features - audio_features.mean(dim=1, keepdim=True)                   # CMN
            # Xs = Xc / (Xc.std(dim=1, keepdim=True) + 1e-5)         # CMVN（可选）
            # # 再做 pooling：mean / ASP / GeM / NetVLAD 等
            # pooled = Xs.mean(dim=1)                                 # 简例
            # pooled = torch.nn.functional.normalize(pooled, dim=-1)  # 句级向量再 L2
            # pooled_sim = pooled @ pooled.T
            # print(f"pooled_sim is : {pooled_sim}")







            #audio_features = audio_features.view(audio_features.shape[0], audio_features.shape[1]//2, 2 * audio_features.shape[2])
            #audio_features = self.mm_projector1(audio_features)
            #audio_features = self.asr_transformer_encoder(audio_features)
            #audio_features = self.out_norm(audio_features)

            predict_logits = self.audio_feature_head(audio_features)

            new_input_embeds = []
            label_shift = []
            label_extend = -1
            new_input_ids = []
            tokens = predict_logits.argmax(dim=-1)
            shrink_mask = tokens.roll(1) != tokens
            shrink_mask[:,0] = True

            #for i in range(shrink_mask.shape[0]):
            #    m_length = min(torch.nonzero(shrink_mask[i])[-1] + 5, shrink_mask.shape[1])
            #    shrink_mask[i][:m_length]=torch.ones(m_length).to(shrink_mask.device)
                
            lengths = shrink_mask.long().sum(-1)
            shrink_2d = audio_features[shrink_mask]
            
            
            
            
            
            # shrink_mask_ctc = shrink_mask.unsqueeze(-1)
            # audio_features_ctc_mean = audio_features * shrink_mask_ctc
            # audio_features_ctc_mean = audio_features_ctc_mean.sum(1) / shrink_mask_ctc.sum(1)
            # audio_features_ctc_mean = F.normalize(audio_features_ctc_mean, dim=-1)
            # audio_features_ctc_sim = audio_features_ctc_mean @ audio_features_ctc_mean.T
            # print(f"audio_features_ctc_sim is : {audio_features_ctc_sim}")





            #num_patches = audio_features.shape[1]
            num_patches = audio_config.audio_patch_size
            l_index=0
            shrink_features = []
            audio_contrastive_features = []
            text_contrastive_features = []
            for v, audio_feature, mask, text_feature, text_mask, text_feature_bert, text_mask_bert in zip(lengths, audio_features, ~shrink_mask, inputs_embeds_all, age_text_masks, age_texts_bert, age_text_masks_bert):
                shrink_feature = shrink_2d[l_index:l_index+v]
                # shrink_feature = self.lbm(shrink_feature, audio_feature, bf_shrink_padding_mask=mask)
                #shrink_feature = self.lbm(shrink_feature, audio_feature, bf_shrink_padding_mask=None)
                
                # shrink_feature, contrastive_feature = self.lbm(shrink_feature, audio_feature, bf_shrink_padding_mask=mask)
                shrink_feature, audio_contrastive_feature, text_contrastive_feature = self.lbm(shrink_feature, audio_feature, bf_shrink_padding_mask=mask, text_feature=text_feature, text_mask=text_mask, text_feature_bert=text_feature_bert, text_mask_bert=text_mask_bert)
                audio_contrastive_features.append(audio_contrastive_feature)
                text_contrastive_features.append(text_contrastive_feature)
                
                shrink_features.append(shrink_feature)
                l_index += v
            if self.training: 
                maxn_length = lengths.max()
                label_extend = maxn_length - num_patches
                for cur_input_ids, cur_input_embeds, shrink_feature in zip(input_ids, inputs_embeds, shrink_features):
                    pad_ids = torch.full(size=(maxn_length,), fill_value=audio_config.llm_pad_token_id, dtype=torch.long).to(attention_mask.device)
                    pad_embeds = self.embed_tokens(pad_ids)
                    v = shrink_feature.shape[0]
                    audio_start_token_pos = torch.where(cur_input_ids == audio_config.audio_patch_token)[0][:1]
                    cur_new_input_id = torch.cat((cur_input_ids[:audio_start_token_pos], cur_input_ids[audio_start_token_pos: audio_start_token_pos+1].repeat(v), cur_input_ids[audio_start_token_pos + num_patches:], pad_ids[:maxn_length - v]), dim=0)
                    cur_new_input_embeds = torch.cat((
                    cur_input_embeds[:audio_start_token_pos],
                    shrink_feature,
                    cur_input_embeds[audio_start_token_pos + num_patches:],pad_embeds[:maxn_length-v]), dim=0)
                    new_input_embeds.append(cur_new_input_embeds)
                    new_input_ids.append(cur_new_input_id)
                    label_shift.append(v - num_patches)
                    
                input_ids = torch.stack(new_input_ids, dim=0)
                attention_mask=input_ids.ne(audio_config.llm_pad_token_id)
                inputs_embeds = torch.stack(new_input_embeds, dim=0)
            else:
                for cur_input_ids, cur_input_embeds, shrink_feature in zip(input_ids, inputs_embeds, shrink_features):
                    v = shrink_feature.shape[0]

                    audio_start_token_pos = torch.where(cur_input_ids == audio_config.audio_patch_token)[0][:1]
                    cur_new_input_id = torch.cat((cur_input_ids[:audio_start_token_pos],cur_input_ids[audio_start_token_pos: audio_start_token_pos+1].repeat(v), cur_input_ids[audio_start_token_pos + num_patches:]),dim=0)
                    cur_new_input_embeds = torch.cat((
                    cur_input_embeds[:audio_start_token_pos],
                    shrink_feature,
                    cur_input_embeds[audio_start_token_pos + num_patches:]), dim=0)
                    new_input_embeds.append(cur_new_input_embeds)
                    new_input_ids.append(cur_new_input_id)
                input_ids = torch.stack(new_input_ids, dim=0)
                attention_mask=input_ids.ne(audio_config.llm_pad_token_id)
                inputs_embeds = torch.stack(new_input_embeds, dim=0)
            #else:
            #    for cur_input_ids, cur_input_embeds, cur_audio_features in zip(input_ids, inputs_embeds, audio_features):
            #        #num_patches = cur_audio_features.shape[0]
            #        num_patches = audio_config.audio_patch_size
            #        audio_start_token_pos = torch.where(cur_input_ids == audio_config.audio_patch_token)[0][:1]
            #        #if len(audio_start_tokens) != len(cur_audio_features):
            #        #    raise ValueError(f"The number of audio start tokens ({len(audio_start_tokens)}) and audio features ({len(cur_audio_features)}) should be the same.")
            #        cur_new_input_embeds = torch.cat((
            #            cur_input_embeds[:audio_start_token_pos],
            #            cur_audio_features,
            #            cur_input_embeds[audio_start_token_pos + num_patches:]), dim=0)
            #        new_input_embeds.append(cur_new_input_embeds)

            #    inputs_embeds = torch.stack(new_input_embeds, dim=0)

        return_state=super(ACLlamaModel, self).forward(
            input_ids=None, attention_mask=attention_mask, past_key_values=past_key_values,
            inputs_embeds=inputs_embeds, use_cache=False,
            output_attentions=output_attentions, output_hidden_states=output_hidden_states,
            return_dict=return_dict
        )
        
        #######
        # inputs_embeds_all = self.text_projector(inputs_embeds_all)
        # inputs_embeds_all = self.text_projector_norm(inputs_embeds_all)
        
        # print(f"inputs_embeds_all 222 is : {torch.isnan(inputs_embeds_all).any()}")
        # print(f"inputs_embeds_all 222 is : {torch.isinf(inputs_embeds_all).any()}")
        #######
        
        # return_state = {}
        if self.training:
            return_state["audio_features"] = predict_logits
            return_state["label_shift"] = label_shift
            return_state["label_extend"] = label_extend
            return_state["inputs_embeds_all"] = inputs_embeds_all
            return_state["shrink_lengths"] = lengths
            return_state["audio_contrastive_features"] = audio_contrastive_features
            return_state["text_contrastive_features"] = text_contrastive_features
        # return_state = {"audio_features": predict_logits}
        
        #########
        # return_state = {"audio_features": predict_logits}
        # return_state_update = {"inputs_embeds_all": inputs_embeds_all, "shrink_lengths": lengths, "contrastive_features": contrastive_features}
        # return_state.update(return_state_update)    
        #########
        
        return return_state 
    
    
class TrainableScalar(nn.Module):
    def __init__(self, init_value: float):
        super().__init__()
        # self.scalar = nn.Parameter(torch.log(torch.tensor([init_value])))  # 👈 注意这里是 [init_value]，不是 init_value
        self.scalar = nn.Parameter(torch.tensor([init_value]))  # 👈 注意这里是 [init_value]，不是 init_value

    def forward(self):
        return self.scalar[0]  # 返回标量值
    

class AttentiveStatPool(nn.Module):
    def __init__(self, C, hidden=128, out_dim=None):
        super().__init__()
        self.attn = nn.Sequential(
            nn.LayerNorm(C), nn.Linear(C, hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )
        self.proj = nn.Linear(2 * C, out_dim or C)  # 把 [μ, σ] 映射回 C 维

    def forward(self, x, mask=None, tau=0.5, l2_norm=False):
        """
        x: (B,T,C), mask: (B,T) bool(True=有效)
        return: (B,C)
        """
        B, T, C = x.shape
        scores = self.attn(x).squeeze(-1)     # (B,T)
        if mask is None:
            mask = torch.ones(B, T, dtype=torch.bool, device=x.device)

        # 注意力（温度+掩码+数稳）
        s = scores.float() / max(float(tau), 1e-3)
        s = s.masked_fill(~mask, torch.finfo(s.dtype).min)
        s = s - s.max(dim=1, keepdim=True).values
        a = torch.softmax(s, dim=1).to(scores.dtype)  # (B,T)

        # 加权均值/二阶矩 -> 方差
        mu  = torch.einsum('bt,btd->bd', a, x)                  # (B,C)
        m2  = torch.einsum('bt,btd->bd', a, x * x)              # (B,C)
        var = (m2 - mu * mu).clamp_min(1e-6)
        std = torch.sqrt(var)                                   # (B,C)

        y = torch.cat([mu, std], dim=-1)                        # (B,2C)
        y = self.proj(y)                                        # (B,C)
        if l2_norm:
            y = F.normalize(y, dim=-1, eps=1e-6)
        return y


class CLSPool(nn.Module):
    def __init__(self, C, nhead=4, dropout=0.1):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, C))
        self.enc = nn.TransformerEncoderLayer(
            d_model=C, nhead=nhead, dim_feedforward=4*C,
            dropout=dropout, batch_first=True, norm_first=True
        )

    def forward(self, x, mask=None, l2_norm=False, tau=0.5):
        """
        x: (B,T,C); mask: (B,T) True=有效
        return: (B,C)
        """
        B, T, C = x.shape
        cls = self.cls.expand(B, 1, C)
        h = torch.cat([cls, x], dim=1)  # (B,1+T,C)

        if mask is None:
            pad_mask = torch.zeros(B, 1 + T, dtype=torch.bool, device=x.device)
        else:
            # Transformer 的 mask: True=要忽略（padding）
            pad_mask = torch.cat([torch.zeros(B,1, dtype=torch.bool, device=x.device),
                                   ~mask], dim=1)

        h = self.enc(h, src_key_padding_mask=pad_mask)  # (B,1+T,C)
        y = h[:, 0, :]                                   # 取 CLS -> (B,C)
        if l2_norm:
            y = F.normalize(y, dim=-1, eps=1e-6)
        return y


class AttnPool(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.Tanh(),
            nn.Linear(D, 1)
        )

    # 不再禁用 autocast；沿用外层 AMP（fp16/bf16）
    def forward(self, x, mask, tau=0.5):
        assert mask.dtype == torch.bool
        score = self.scorer(x).squeeze(-1)     # [B,T]

        valid_row = mask.any(dim=1)             # [B]
        w = torch.zeros_like(score)

        if valid_row.any():
            s = score[valid_row]
            m = mask[valid_row]
            tau_eff = max(float(tau), 1e-3)

            s = s / tau_eff
            s = s.masked_fill(~m, float('-inf'))
            s = s - s.max(dim=1, keepdim=True).values

            w_valid = torch.softmax(s, dim=1)
            if w_valid.dtype != w.dtype:           # <- 关键一行
                w_valid = w_valid.to(w.dtype)
            w[valid_row] = w_valid

        y = torch.einsum('bt,btd->bd', w, x)
        y = F.normalize(y, dim=-1, eps=1e-6)
        return y.to(x.dtype)                       # <- 保持与 x 一致


class ACLlamaForCausalLM(LlamaForCausalLM):
    config_class = ACLlamaConfig

    def __init__(self, config):
        super(LlamaForCausalLM, self).__init__(config)
        self.model = ACLlamaModel(config)

        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        ########
        my_args = config.my_args
        self.text_queue_size = my_args["text_queue_size"]
        self.audio_queue_size = my_args["audio_queue_size"]
        
        # === 队列长度：文本/音频可分别配置 ===
        # 若只给了 queue_size，就作为两者的默认值
        default_q = int(my_args.get("queue_size", 2048))
        self.text_queue_size  = int(my_args.get("text_queue_size",  default_q))   # ### CHANGED
        self.audio_queue_size = int(my_args.get("audio_queue_size", default_q))   # ### CHANGED

        # === 其它超参 ===
        self.attr_dim  = int(my_args.get("attr_dim", 3))
        self.temperature = nn.Parameter(torch.ones(1))
        self.eps_value   = config.rms_norm_eps

        # === 文本队列 ===
        self.register_buffer("text_queue",
            torch.randn(config.hidden_size, self.text_queue_size))
        self.text_queue = nn.functional.normalize(self.text_queue, dim=0, eps=self.eps_value)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))   # 文本指针，沿用原名

        # 文本属性队列（-1 为空位）
        self.register_buffer("text_attr_queue",
            torch.full((self.attr_dim, self.text_queue_size), -1, dtype=torch.long))

        # === 音频队列 ===
        self.register_buffer("audio_queue",
            torch.randn(config.hidden_size, self.audio_queue_size))
        self.audio_queue = nn.functional.normalize(self.audio_queue, dim=0, eps=self.eps_value)
        self.register_buffer("audio_queue_ptr", torch.zeros(1, dtype=torch.long))

        # 音频属性队列
        self.register_buffer("audio_attr_queue",
            torch.full((self.attr_dim, self.audio_queue_size), -1, dtype=torch.long))


        self.similarity_function = nn.CosineSimilarity(dim=-1)
        # self.temperature = TrainableScalar(1.0 / 1e-1)
        # self.temperature = TrainableScalar(7e-2)
        # self.temperature = nn.Parameter(torch.ones(1) * 0.2)        
        self.temperature = nn.Parameter(torch.ones(1) * np.log(1 / 0.07))
        # self.temperature = nn.Parameter(torch.ones(1))        
        
        self.eps_value = config.rms_norm_eps
        
        # === 新增：注意力池化器（音频） ===
        D = config.hidden_size
        self.audio_attn_pool = AttnPool(D)
        # self.audio_attn_pool = AttentiveStatPool(D, hidden=4096)
        # self.audio_attn_pool = CLSPool(D)
        
        # 与 InfoNCE 的温度分开；可从配置读，否则给默认值
        self.pool_tau = float(my_args.get("pool_tau", 0.5))   # 时间池化温度（固定超参更稳）
        
        self.text_pooling_norm = nn.LayerNorm(config.hidden_size, eps=self.eps_value)
        self.audio_pooling_norm = nn.LayerNorm(config.hidden_size, eps=self.eps_value)
        ########

        # Initialize weights and apply final processing
        self.post_init()

    def get_model(self):
        return self.model

    # === 环形入队（文本） ===
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys, attrs: torch.Tensor = None) -> None:
        # keys: [B_local, D], attrs: [B_local, A]
        self._enqueue_common(
            q_buf=self.text_queue, ptr_buf=self.queue_ptr,
            keys=keys, attr_buf=self.text_attr_queue, attrs=attrs
        )

    # === 环形入队（音频） ===
    @torch.no_grad()
    def _dequeue_and_enqueue_audio(self, keys, attrs: torch.Tensor = None) -> None:
        self._enqueue_common(
            q_buf=self.audio_queue, ptr_buf=self.audio_queue_ptr,
            keys=keys, attr_buf=self.audio_attr_queue, attrs=attrs
        )

    @torch.no_grad()
    def _enqueue_common(self, q_buf: torch.Tensor, ptr_buf: torch.Tensor,
                        keys: torch.Tensor,
                        attr_buf: torch.Tensor = None, attrs: torch.Tensor = None) -> None:
        """
        通用环形入队：不要求 queue_size % B == 0；自动 wrap。
        q_buf:    [D, K]
        keys:     [B, D]
        attr_buf: [A, K]（可选）
        attrs:    [B, A]（可选）
        """
        # === 关键改动：K 不再来自 self.queue_size，而是 q_buf 的真实长度 ===
        K = int(q_buf.size(1))   # ### CHANGED
        B = int(keys.shape[0])
        if B == 0:
            return

        # 属性缓冲区与 K 的一致性
        if attr_buf is not None:
            assert int(attr_buf.size(1)) == K, \
                f"attr_buf K={attr_buf.size(1)} != emb K={K}"

        ptr = int(ptr_buf.item())

        # 第一段：从 ptr 往后尽可能写
        first = min(K - ptr, B)
        q_buf[:, ptr:ptr + first] = keys[:first].T
        if attr_buf is not None and attrs is not None:
            attr_buf[:, ptr:ptr + first] = attrs[:first].T.to(attr_buf.dtype)

        # 第二段：若溢出，从 0 开始写剩余
        remain = B - first
        if remain > 0:
            q_buf[:, 0:remain] = keys[first:].T
            if attr_buf is not None and attrs is not None:
                attr_buf[:, 0:remain] = attrs[first:].T.to(attr_buf.dtype)

        # 环形指针（对各自 K 取模）
        ptr_buf[0] = (ptr + B) % K   # ### CHANGED
    
    # @torch.no_grad()
    # def _dequeue_and_enqueue(self, keys, attrs: torch.Tensor = None) -> None:
    #     # keys: [B_local, D], attrs: [B_local, A]
    #     keys = self.concat_all_gather(keys)   # [B_world, D]
    #     batch_size = keys.shape[0]
    #     ptr = int(self.queue_ptr)
    #     assert self.queue_size % batch_size == 0

    #     self.text_queue[:, ptr:ptr+batch_size] = keys.T  # [D, B_world]

    #     if attrs is not None:
    #         attrs_g = self.concat_all_gather(attrs)      # [B_world, A]
    #         self.text_attr_queue[:, ptr:ptr+batch_size] = attrs_g.T.to(self.text_attr_queue.dtype)

    #     ptr = (ptr + batch_size) % self.queue_size
    #     self.queue_ptr[0] = ptr

    # @torch.no_grad()
    # def _dequeue_and_enqueue_audio(self, keys, attrs: torch.Tensor = None) -> None:
    #     keys = self.concat_all_gather(keys)   # [B_world, D]
    #     batch_size = keys.shape[0]
    #     ptr = int(self.audio_queue_ptr)
    #     assert self.queue_size % batch_size == 0

    #     self.audio_queue[:, ptr:ptr+batch_size] = keys.T  # [D, B_world]

    #     if attrs is not None:
    #         attrs_g = self.concat_all_gather(attrs)      # [B_world, A]
    #         self.audio_attr_queue[:, ptr:ptr+batch_size] = attrs_g.T.to(self.audio_attr_queue.dtype)

    #     ptr = (ptr + batch_size) % self.queue_size
    #     self.audio_queue_ptr[0] = ptr

    # @torch.no_grad()
    # def concat_all_gather(self, tensor):
    #     """
    #     Performs all_gather operation on the provided tensors.
    #     *** Warning ***: torch.distributed.all_gather has no gradient.
    #     """
    #     tensors_gather = [
    #         torch.ones_like(tensor) for _ in range(torch.distributed.get_world_size())
    #     ]
    #     torch.distributed.all_gather(tensors_gather, tensor, async_op=False)
        
    #     output = torch.cat(tensors_gather, dim=0)
    #     return output

    @torch.no_grad()
    def concat_all_gather_varlen(self,
                                tensor: torch.Tensor,
                                dim: int = 1,
                                pad_value: float = 0.0,
                                cat_dim: int = 0):
        """
        分布式 all_gather（变长对齐版）。
        会在 dim 上将本地张量 padding 到全局 max_len，再做 all_gather。
        返回:
        gathered:   拼接后的张量（在 cat_dim 维拼接）
        lengths:    各 rank 的原始长度 list[tensor.device,int64]
        max_len:    全局最大长度（int）
        备注:
        - 仅对 `dim` 这一维做对齐；其它维度必须在各 rank 相同。
        - `cat_dim` 通常是 batch 维（0），保持与你原来的用法一致。
        """
        if not dist.is_initialized():
            # 单卡情况下直接返回本地张量
            lengths = torch.tensor([tensor.size(dim)], device=tensor.device, dtype=torch.int64)
            return tensor, lengths, int(tensor.size(dim))

        ws = dist.get_world_size()
        dev = tensor.device
        dtype = tensor.dtype

        # 1) 先收集每个 rank 在 dim 维的长度
        local_len = torch.tensor([tensor.size(dim)], device=dev, dtype=torch.int64)
        len_bufs = [torch.zeros_like(local_len) for _ in range(ws)]
        dist.all_gather(len_bufs, local_len)
        lengths = [int(x.item()) for x in len_bufs]
        max_len = max(lengths)

        # 2) 在 dim 维 pad 到 max_len（只 pad 本地，不改变其它维度）
        if tensor.size(dim) < max_len:
            pad_shape = list(tensor.shape)
            pad_shape[dim] = max_len - tensor.size(dim)
            pad = torch.full(pad_shape, fill_value=pad_value, dtype=dtype, device=dev)
            tensor_pad = torch.cat([tensor, pad], dim=dim).contiguous()
        else:
            tensor_pad = tensor.contiguous()

        # 3) all_gather（此时每个 rank 的形状一致）
        gather_list = [torch.empty_like(tensor_pad) for _ in range(ws)]
        dist.all_gather(gather_list, tensor_pad)

        # 4) 在 cat_dim 上拼起来，得到全局张量
        gathered = torch.cat(gather_list, dim=cat_dim)

        # 可选：也把各 rank 的长度张量化返回（在当前设备上）
        lengths_tensor = torch.tensor(lengths, device=dev, dtype=torch.int64)
        return gathered, lengths_tensor, max_len


    def concat_all_gather_varlen_preserve_local(
        self,
        tensor: torch.Tensor,
        dim: int = 1,
        pad_value: float = 0.0,
        cat_dim: int = 0,
    ):
        """
        变长 all_gather：通信用 detach 版本，拼接时把本 rank 的分片换回带梯度的版本。
        返回: gathered, lengths_tensor, max_len
        """
        if not (dist.is_available() and dist.is_initialized()):
            lengths = torch.tensor([tensor.size(dim)], device=tensor.device, dtype=torch.int64)
            return tensor, lengths, int(tensor.size(dim))

        ws   = dist.get_world_size()
        rank = dist.get_rank()
        dev  = tensor.device
        dt   = tensor.dtype

        # 1) gather 每卡长度（不进计算图）
        local_len = torch.tensor([tensor.size(dim)], device=dev, dtype=torch.int64)
        len_bufs  = [torch.zeros_like(local_len) for _ in range(ws)]
        with torch.no_grad():
            dist.all_gather(len_bufs, local_len)
        lengths = [int(x.item()) for x in len_bufs]
        max_len = max(lengths)

        # 2) pad 到 max_len
        if tensor.size(dim) < max_len:
            pad_shape = list(tensor.shape); pad_shape[dim] = max_len - tensor.size(dim)
            pad = torch.full(pad_shape, fill_value=pad_value, dtype=dt, device=dev)
            x_pad = torch.cat([tensor, pad], dim=dim).contiguous()   # 保留梯度
        else:
            x_pad = tensor.contiguous()

        # 3) all_gather 用 detach 版本，避免通信进计算图
        gather_list = [torch.empty_like(x_pad) for _ in range(ws)]
        with torch.no_grad():
            dist.all_gather(gather_list, x_pad.detach())

        # 4) 把本 rank 的分片换回带梯度的 x_pad
        gather_list[rank] = x_pad

        gathered = torch.cat(gather_list, dim=cat_dim)
        lengths_tensor = torch.tensor(lengths, device=dev, dtype=torch.int64)
        return gathered, lengths_tensor, max_len

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        asr_targets: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        audios: Optional[torch.FloatTensor] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        age_texts = None,
        age_text_masks = None,
        attr_vec = None,
        age_texts_bert = None,
        age_text_masks_bert = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            audios=audios,
            age_texts=age_texts,
            age_text_masks=age_text_masks,
            age_texts_bert=age_texts_bert,
            age_text_masks_bert=age_text_masks_bert,
        )
        
        #######
        inputs_embeds_all = getattr(outputs, "inputs_embeds_all", None)
        shrink_lengths = getattr(outputs, "shrink_lengths", None)
        audio_contrastive_features = getattr(outputs, "audio_contrastive_features", None)
        text_contrastive_features = getattr(outputs, "text_contrastive_features", None)
        
        loss_asr = 0.0
        ce_loss = 0.0
        contrastive_loss = 0.0
        uni_reg = 0.0
        #######
        
        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            """
            asr loss
            """
            if asr_targets is not None:
                mask_asr_targets = (asr_targets != IGNORE_TOKEN_ID)
                target_lengths = mask_asr_targets.sum(1)
                input_lengths = torch.full(size=(outputs["audio_features"].shape[0],), fill_value=outputs["audio_features"].shape[1], dtype=torch.long)
                asr_logits = outputs["audio_features"]

                loss_ctc = CTCLoss()

                log_probs = F.log_softmax(asr_logits, dim=-1).transpose(0, 1)
                #print(asr_targets.shape)
                #print(input_lengths, target_lengths)

                with torch.backends.cudnn.flags(enabled=False):
                    loss_asr = F.ctc_loss(
                        log_probs,
                        asr_targets,
                        input_lengths,
                        target_lengths,
                        blank=self.model.audio_tower[0].config.audio_patch_token,
                        reduction='mean',
                        zero_infinity=True,
                    )
            else:
                loss_asr=0


            """
            llm ce loss
            """
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            if len(outputs["label_shift"]) >0:
                if outputs["label_extend"] != -1:
                    new_shift_labels = torch.full(size=(shift_labels.shape[0], outputs["label_extend"]+shift_labels.shape[1]), fill_value=IGNORE_TOKEN_ID, dtype=torch.long).to(shift_labels.device)
                    for i in range(len(outputs["label_shift"])):
                        #extend=torch.full(size=(outputs["label_extend"][i],), fill_value=IGNORE_TOKEN_ID, dtype=torch.long).to(shift_labels[i].device)
                        #shift_labels[i] = torch.cat((shift, shift_labels[i], extend), dim=0)
                        #print(new_shift_labels[i].shape,outputs["label_shift"][i],len(shift_labels[i]))
                        new_shift_labels[i][outputs["label_shift"][i]:outputs["label_shift"][i] + len(shift_labels[i])]= shift_labels[i]
                    shift_labels = new_shift_labels
                else:
                    for i in range(len(outputs["label_shift"])):
                        shift_labels[i]= shift_labels[i].roll(-outputs["label_shift"][i])

            loss_fct = CrossEntropyLoss()
            # Flatten the tokens
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)

            # Enable model/pipeline parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            ce_loss = loss_fct(shift_logits, shift_labels)


            """
            contrastive loss based on blip2, add neg queue + log-sum-exp + top-k negatives + uniformity，使用新输入attr_vec判断假负样本，不使用DDP收集跨卡batch，音频相似度不使用max池化，文本端表示不使用bert的cls token，多个正样本，但是好像不太对
            """
            # # ======== helpers ========
            # def topk_negatives(logits_neg: torch.Tensor, M: int = 1024):
            #     M_eff = min(M, logits_neg.size(1))
            #     if M_eff <= 0:
            #         return logits_neg
            #     vals, _ = torch.topk(logits_neg, k=M_eff, dim=1)
            #     return vals  # [B, M_eff]

            # def uniformity_offdiag(x: torch.Tensor, t: float = 2.0):
            #     with torch.cuda.amp.autocast(enabled=False):
            #         x = F.normalize(x.float(), dim=-1)
            #         sim = x @ x.T  # [B,B]
            #         B = sim.size(0)
            #         mask = ~torch.eye(B, dtype=torch.bool, device=sim.device)
            #         d2 = 2 * (1 - sim.clamp(-1, 1))
            #         vals = torch.exp(-t * d2[mask])
            #         return torch.log(vals.mean() + 1e-12)

            # # ======== 1) 打包 & 归一化 ========
            # audio_feats = pad_sequence(audio_contrastive_features, batch_first=True, padding_value=0)  # [B,T,D]
            # audio_feats = F.normalize(audio_feats, dim=-1, eps=self.eps_value)

            # # 文本现在是 [B,TT,D]
            # text_feats = F.normalize(torch.stack(text_contrastive_features, dim=0), dim=-1, eps=self.eps_value)  # [B,TT,D]

            # lens = shrink_lengths.to(device=audio_feats.device, dtype=torch.long)  # [B]
            # B, T  = audio_feats.size(0), audio_feats.size(1)
            # TT    = text_feats.size(1)
            # device = audio_feats.device

            # # masks
            # mask_audio = (torch.arange(T, device=device).unsqueeze(0) < lens.unsqueeze(1))         # [B,T] bool
            # mask_text  = age_text_masks.to(device=device).to(torch.bool)                            # [B,TT] bool

            # # ======== 2) 双时间轴相似度 + masked mean ========
            # # 假设：
            # # audio_feats: [B, T, D]
            # # text_feats:  [B, TT, D]   # 注意变量名统一，不要再用 text_feat_all（或统一为它）

            # # 计算四维相似度
            # s = torch.einsum('btd,wsd->bwts', audio_feats.float(), text_feats.float())  # [B,B,T,TT]

            # # 构造 mask 并广播
            # wa = mask_audio.unsqueeze(1).unsqueeze(-1).to(s.dtype)  # [B,1,T,1]
            # wt = mask_text .unsqueeze(0).unsqueeze(2).to(s.dtype)   # [1,B,1,TT]
            # s_masked = s * wa * wt

            # # masked mean 聚合到 [B,B]
            # num   = s_masked.sum(dim=(2, 3))  # [B,B]
            # cnt_a = mask_audio.sum(dim=1, keepdim=True).clamp_min(1).to(s.dtype)  # [B,1]
            # cnt_t = mask_text.sum(dim=1, keepdim=True).clamp_min(1).to(s.dtype)   # [B,1]
            # den   = cnt_a * cnt_t.transpose(0, 1)  # [B,B]

            # sim_i2t = num / den                    # [B,B]
            # sim_t2i = sim_i2t                      # 对称均值聚合结果相同

            # # ======== 3) 温度缩放 ========
            # tau = torch.clamp(self.temperature, min=1e-3)  # 或 tau = self.get_tau()
            # sim_i2t = (sim_i2t / tau).float()
            # sim_t2i = (sim_t2i / tau).float()

            # def neg_fill_like(t):
            #     return torch.full((), -1e4 if t.dtype == torch.float32 else -1e3,
            #                     device=t.device, dtype=t.dtype)
            # NEG_FILL = neg_fill_like(sim_i2t)

            # # ======== 4) keys（用于队列） ========
            # audio_key = self.audio_attn_pool(audio_feats, mask_audio, tau=self.pool_tau)  # [B,D]
            # cnt_t_vec = mask_text.sum(dim=1, keepdim=True).clamp_min(1).to(text_feats.dtype)
            # text_key = (text_feats.float() * mask_text.unsqueeze(-1).to(text_feats.dtype)).sum(dim=1) / cnt_t_vec  # [B,D]
            # text_key = F.normalize(text_key, dim=-1, eps=self.eps_value)

            # # ======== 5) 正样本列索引（一定要在 eq_mask 之前定义） ========
            # targets_cols = torch.arange(B, device=device, dtype=torch.long)

            # # ======== 6') 多正样本掩码（批内） ========
            # I = torch.eye(B, dtype=torch.bool, device=device)
            # if attr_vec is not None:
            #     attr_vec_local = attr_vec.to(device=device, dtype=torch.long)            # [B,A]
            #     eq_mask_bb = (attr_vec_local.unsqueeze(1) == attr_vec_local.unsqueeze(0)).all(dim=-1)  # [B,B]
            # else:
            #     eq_mask_bb = torch.zeros(B, B, dtype=torch.bool, device=device)

            # # 批内正样本：同属性 或 自身（确保每行至少一个正样本）
            # pos_bb = eq_mask_bb | I                                                      # [B,B]

            # print(f"pos_bb is : {pos_bb}")

            # # ======== 7) 队列侧 logits 与“正样本”掩码 ========
            # with torch.no_grad():
            #     text_qbuf = F.normalize(self.text_queue.T, dim=-1)                       # [K,D]
            #     text_attr_buf = self.text_attr_queue.T                                   # [K,A] long
            #     valid_text = (text_attr_buf != -1).all(dim=1)                            # [K]

            #     audio_qbuf = F.normalize(self.audio_queue.T, dim=-1)                     # [K,D]
            #     audio_attr_buf = self.audio_attr_queue.T                                 # [K,A] long
            #     valid_audio = (audio_attr_buf != -1).all(dim=1)                          # [K]

            # print(f"valid_text is : {valid_text}")
            # print(f"valid_audio is : {valid_audio}")

            # # i -> t：anchor=音频，候选=批内文本 + 文本队列
            # logits_it_batch = sim_i2t                                                   # [B,B]  已/τ
            # logits_it_queue = (audio_key.float() @ text_qbuf.float().T) / tau           # [B,K]
            # # 无效位置为 -inf，使其不参与 logsumexp
            # NEG_INF = torch.finfo(logits_it_queue.dtype).min
            # logits_it_queue = logits_it_queue.masked_fill(~valid_text.unsqueeze(0), NEG_INF)

            # if attr_vec is not None:
            #     pos_it_queue = (attr_vec_local.unsqueeze(1) == text_attr_buf.unsqueeze(0)).all(dim=-1) & valid_text.unsqueeze(0)  # [B,K]
            # else:
            #     pos_it_queue = torch.zeros(B, text_qbuf.size(0), dtype=torch.bool, device=device)

            # # t -> i：anchor=文本，候选=批内音频 + 音频队列
            # logits_ti_batch = sim_t2i                                                   # [B,B]  已/τ
            # logits_ti_queue = (text_key.float() @ audio_qbuf.float().T) / tau           # [B,K]
            # logits_ti_queue = logits_ti_queue.masked_fill(~valid_audio.unsqueeze(0), NEG_INF)

            # if attr_vec is not None:
            #     pos_ti_queue = (attr_vec_local.unsqueeze(1) == audio_attr_buf.unsqueeze(0)).all(dim=-1) & valid_audio.unsqueeze(0)  # [B,K]
            # else:
            #     pos_ti_queue = torch.zeros(B, audio_qbuf.size(0), dtype=torch.bool, device=device)

            # # ======== 8) 拼接候选与正样本掩码（多正样本） ========
            # # logits_all: [B, B+K]；valid_all: [B, B+K]；pos_mask: [B, B+K]
            # logits_i2t_all = torch.cat([logits_it_batch, logits_it_queue], dim=1)
            # valid_i2t_all  = torch.cat([torch.ones(B, B, dtype=torch.bool, device=device),
            #                             valid_text.unsqueeze(0).expand(B, -1)], dim=1)
            # pos_i2t_all    = torch.cat([pos_bb, pos_it_queue], dim=1) & valid_i2t_all

            # logits_t2i_all = torch.cat([logits_ti_batch, logits_ti_queue], dim=1)
            # valid_t2i_all  = torch.cat([torch.ones(B, B, dtype=torch.bool, device=device),
            #                             valid_audio.unsqueeze(0).expand(B, -1)], dim=1)
            # pos_t2i_all    = torch.cat([pos_bb, pos_ti_queue], dim=1) & valid_t2i_all

            # # 兜底：若某行意外没有任何正样本，强制把批内对角设为正
            # no_pos_i2t = ~pos_i2t_all.any(dim=1)
            # if no_pos_i2t.any():
            #     pos_i2t_all[no_pos_i2t, torch.arange(B, device=device)] = True
            # no_pos_t2i = ~pos_t2i_all.any(dim=1)
            # if no_pos_t2i.any():
            #     pos_t2i_all[no_pos_t2i, torch.arange(B, device=device)] = True

            # # ======== 9) 多正样本 InfoNCE（集合式，log-sum-exp） ========
            # def mp_infonce(logits_all: torch.Tensor, pos_mask: torch.Tensor, valid_mask: torch.Tensor):
            #     # 无效候选统一置 -inf
            #     logits_all = logits_all.masked_fill(~valid_mask, NEG_INF)
            #     # 分子：只保留正样本位置；如一行全是 -inf，logsumexp 会是 -inf，但上面兜底已保证至少一个正样本
            #     pos_logits = logits_all.masked_fill(~pos_mask, NEG_INF)
            #     num = torch.logsumexp(pos_logits, dim=1)          # [B]
            #     den = torch.logsumexp(logits_all, dim=1)          # [B]
            #     return -(num - den).mean()

            # loss_i2t = mp_infonce(logits_i2t_all, pos_i2t_all, valid_i2t_all)
            # loss_t2i = mp_infonce(logits_t2i_all, pos_t2i_all, valid_t2i_all)

            # contrastive_loss = 0.5 * (loss_i2t + loss_t2i)

            # # ======== 10) 均匀化正则（保持不变） ========
            # UNI_LAMBDA = 5e-3
            # uni_reg = UNI_LAMBDA * (uniformity_offdiag(text_key) + uniformity_offdiag(audio_key))

            # loss = contrastive_loss + uni_reg

            # # ======== 11) 入队（保持不变） ========
            # with torch.no_grad():
            #     attrs_arg = attr_vec.detach() if attr_vec is not None else None
            #     self._dequeue_and_enqueue(text_key.detach(),  attrs=attrs_arg)
            #     self._dequeue_and_enqueue_audio(audio_key.detach(), attrs=attrs_arg)


            """
            contrastive loss based on blip2, add neg queue + top-k negatives + uniformity，使用新输入attr_vec判断假负样本，不使用DDP收集跨卡batch，音频相似度不使用max池化，文本端表示不使用bert的cls token，自己顺了一遍，重新添加DDP跨卡同步
            """
            # # ======== helpers ========
            # def uniformity_with_queue(z_batch, q=None, t: float = 2.0):
            #     # z_batch: [B,D]（当前step可训练表示，保留计算图）
            #     z_b = F.normalize(z_batch.float(), dim=-1)
            #     parts = [z_b]
            #     sizes = [z_b.size(0)]
            #     if q is not None and q.numel() > 0:
            #         q = F.normalize(q.float(), dim=-1).detach()   # 队列：detach
            #         parts.append(q)
            #         sizes.append(q.size(0))
            #     Z = torch.cat(parts, dim=0)                       # [B+Q,D]
            #     N, B = Z.size(0), z_b.size(0)

            #     sim = Z @ Z.T
            #     d2  = 2 * (1 - sim.clamp(-1, 1))

            #     eye = torch.eye(N, dtype=torch.bool, device=Z.device)
            #     mask = ~eye
            #     if len(sizes) == 2:
            #         # 屏蔽 queue–queue（只保留 batch–batch 和 batch–queue）
            #         mask[B:, B:] = False

            #     vals = torch.exp(-t * d2[mask])
            #     return torch.log(vals.mean() + 1e-12)

            # # ======== 1) 打包 & 归一化（本卡） ========
            # audio_feats = pad_sequence(audio_contrastive_features, batch_first=True, padding_value=0)  # [B,T,D]
            # audio_feats = F.normalize(audio_feats, dim=-1, eps=self.eps_value)
            # text_feats = F.normalize(inputs_embeds_all, dim=-1, eps=self.eps_value)  # [B,TT,D]

            # lens = shrink_lengths.to(device=audio_feats.device, dtype=torch.long)  # [B]
            # B, T_local  = audio_feats.size(0), audio_feats.size(1)
            # TT_local    = text_feats.size(1)
            # device      = audio_feats.device
            # ws          = dist.get_world_size() if dist.is_initialized() else 1
            # rank        = dist.get_rank() if dist.is_initialized() else 0

            # # masks（本卡）
            # mask_audio_local = (torch.arange(T_local, device=device).unsqueeze(0) < lens.unsqueeze(1))  # [B,T] bool
            # mask_text_local  = age_text_masks.to(device=device, dtype=torch.bool)  
            
            # # ======== 2) 跨卡收集（变长对齐 + 全局掩码） ========
            # # 音频：按时间维 pad 到全局 T_max，再 all_gather
            # audio_feats_all, _, T_max = self.concat_all_gather_varlen(audio_feats, dim=1)     # [B_world, T_max, D]

            # # 逐样本的音频有效长度：all_gather 到 [B_world]，构造全局 mask_all
            # if dist.is_initialized():
            #     lens_list = [torch.zeros_like(lens) for _ in range(ws)]
            #     dist.all_gather(lens_list, lens)
            #     lens_all = torch.cat(lens_list, dim=0)  # [B_world]
            # else:
            #     lens_all = lens
            # mask_audio_all = (torch.arange(T_max, device=device).unsqueeze(0) < lens_all.unsqueeze(1))  # [B_world, T_max]

            # # 文本：按 TT 维 pad 到全局 TT_max，再 all_gather
            # text_feats_all, _, TT_max = self.concat_all_gather_varlen(text_feats, dim=1)  # [B_world, TT_max, D]
            # mask_text_all,  _, _      = self.concat_all_gather_varlen(mask_text_local.to(torch.bool), dim=1)  # [B_world, TT_max] bool

            # print(f"audio_feats_all is : {audio_feats_all}")
            # print(f"text_feats_all is : {text_feats_all}")
            # print(f"audio_feats is : {audio_feats}")
            # print(f"text_feats is : {text_feats}")

            # # ======== 3) 全局正样本列号（prefix-sum 计算 offsets） ========
            # if dist.is_initialized():
            #     B_local_t = torch.tensor([B], device=device, dtype=torch.long)
            #     B_list = [torch.zeros_like(B_local_t) for _ in range(ws)]
            #     dist.all_gather(B_list, B_local_t)               # 每卡真实 B
            #     B_each  = torch.stack(B_list, dim=0).squeeze(1)  # [ws]
            #     offsets = torch.cumsum(torch.cat([torch.zeros(1, device=device, dtype=torch.long), B_each[:-1]]), dim=0)
            #     col_offset = int(offsets[rank].item())
            #     targets_cols = col_offset + torch.arange(B, device=device, dtype=torch.long)  # [B] 全局列号
            # else:
            #     targets_cols = torch.arange(B, device=device, dtype=torch.long)
            
            # print(f"targets_cols is : {targets_cols}")
            # exit(0)
            
            # # ======== 4) 全局相似度：双时间轴 masked mean ========
            # # i -> t （本卡音频 vs 全局文本）
            # s_i2t = torch.einsum('btd,wsd->bwts', audio_feats.float(), text_feats_all.float())  # [B,GB,T_local,TT_max]
            # wa_i2t = mask_audio_local.unsqueeze(1).unsqueeze(-1).to(s_i2t.dtype)  # [B,1,T,1]
            # wt_i2t = mask_text_all.unsqueeze(0).unsqueeze(2).to(s_i2t.dtype)      # [1,GB,1,TT]
            # num_i2t = (s_i2t * wa_i2t * wt_i2t).sum(dim=(2,3))                    # [B,GB]
            # den_i2t = (mask_audio_local.sum(1,keepdim=True).clamp_min(1).to(s_i2t.dtype) *
            #         mask_text_all.sum(1,keepdim=True).clamp_min(1).to(s_i2t.dtype).transpose(0,1))  # [B,GB]
            # sim_i2t = (num_i2t / den_i2t) / torch.clamp(self.temperature, min=1e-3)
            # sim_i2t = sim_i2t.float()
            
            # # t -> i （本卡文本 vs 全局音频）
            # # 需要有 audio_feats_all: [GB,T_max,D] 和 mask_audio_all: [GB,T_max]
            # s_t2i = torch.einsum('btd,wtd->bwtt', text_feats.float(), audio_feats_all.float()) # [B,GB,TT_local,T_max]
            # wt_t2i = mask_text_local.unsqueeze(1).unsqueeze(-1).to(s_t2i.dtype)  # [B,1,TT,1]
            # wa_t2i = mask_audio_all.unsqueeze(0).unsqueeze(2).to(s_t2i.dtype)    # [1,GB,1,T]
            # num_t2i = (s_t2i * wt_t2i * wa_t2i).sum(dim=(2,3))                   # [B,GB]
            # den_t2i = (mask_text_local.sum(1,keepdim=True).clamp_min(1).to(s_t2i.dtype) *
            #         mask_audio_all.sum(1,keepdim=True).clamp_min(1).to(s_t2i.dtype).transpose(0,1))  # [B,GB]
            # sim_t2i = (num_t2i / den_t2i) / torch.clamp(self.temperature, min=1e-3)
            # sim_t2i = sim_t2i.float()

            # print(f"sim_i2t 222 is : {sim_i2t}")
            # print(f"sim_t2i 222 is : {sim_t2i}")

            # def neg_fill_like(t):
            #     return torch.full((), -1e4 if t.dtype == torch.float32 else -1e3,
            #                     device=t.device, dtype=t.dtype)
            # NEG_FILL = neg_fill_like(sim_i2t)

            # # ======== 5) per-sample key（本卡） ========
            # audio_key = self.audio_attn_pool(audio_feats, mask_audio_local, tau=self.pool_tau)  # [B,D]
            # text_key  = (text_feats.float() * mask_text_local.unsqueeze(-1).to(text_feats.dtype)).sum(dim=1) \
            #             / mask_text_local.sum(dim=1, keepdim=True).clamp_min(1).to(text_feats.dtype)          # [B,D]
            # audio_key = F.normalize(audio_key, dim=-1, eps=self.eps_value)
            # text_key  = F.normalize(text_key,  dim=-1, eps=self.eps_value)

            # print(f"audio_feats 222 is : {audio_feats.size()}")
            # print(f"mask_audio 222 is : {mask_audio.size()}")
            # print(f"mask_audio 222 is : {mask_audio}")
            # print(f"audio_key 222 is : {audio_key.size()}")
            # print(f"text_key 222 is : {text_key.size()}")

            # # ======== 6) attr 假负屏蔽（批内/跨卡） + 行去重（本卡） ========
            # if attr_vec is not None:
            #     attr_vec_local = attr_vec.to(device=device, dtype=torch.long)  # [B,A]
            #     if dist.is_initialized():
            #         a_list = [torch.zeros_like(attr_vec_local) for _ in range(ws)]
            #         dist.all_gather(a_list, attr_vec_local)
            #         attr_all = torch.cat(a_list, dim=0)                        # [B_world,A]
            #     else:
            #         attr_all = attr_vec_local
            #     # 跨卡假负：本卡 vs 全局
            #     eq_mask_global = (attr_vec_local.unsqueeze(1) == attr_all.unsqueeze(0)).all(dim=-1)  # [B,B_world]
            #     eq_mask_global[torch.arange(B, device=device), targets_cols] = False                 # 保留正类
            #     # 本卡行内去重
            #     eq_local_bb = (attr_vec_local.unsqueeze(1) == attr_vec_local.unsqueeze(0)).all(dim=-1)  # [B,B]
            #     rows_keep = dedup_rows_by_eq_mask(eq_local_bb)  # [B] bool
            # else:
            #     eq_mask_global = None
            #     rows_keep = torch.ones(B, dtype=torch.bool, device=device)

            # rows = torch.nonzero(rows_keep, as_tuple=True)[0]   # [B'] 仅保留代表样本
            # Bp = int(rows.numel())
            # if Bp == 0:
            #     # 兜底：至少保留一个
            #     rows = torch.tensor([0], device=device, dtype=torch.long)
            #     Bp = 1

            # # ======== 7) 构造 logits（正类置首列 + 负样本：跨卡 + 队列） ========
            # # ---- i -> t
            # pos_i2t = sim_i2t[torch.arange(B, device=device), targets_cols].unsqueeze(1)  # [B,1]
            # neg_i2t = sim_i2t.clone()
            # neg_i2t[torch.arange(B, device=device), targets_cols] = NEG_FILL
            # if eq_mask_global is not None:
            #     rr, cc = torch.where(eq_mask_global)
            #     if rr.numel() > 0:
            #         neg_i2t[rr, cc] = NEG_FILL

            # # 队列（文本）负样本
            # text_qbuf      = F.normalize(self.text_queue.T, dim=-1)                    # [K,D]
            # text_attr_buf  = self.text_attr_queue.T                                    # [K,A] long
            # valid_text     = (text_attr_buf != -1).all(dim=1)                           # [K]
            # logits_it_queue = (audio_key.float() @ text_qbuf.float().T) / tau          # [B,K]
            # if attr_vec is not None:
            #     eq_mask_text_q = (attr_vec_local.unsqueeze(1) == text_attr_buf.unsqueeze(0)).all(dim=-1)  # [B,K]
            #     eq_mask_text_q = eq_mask_text_q & valid_text.unsqueeze(0)
            #     logits_it_queue = logits_it_queue.masked_fill(eq_mask_text_q, NEG_FILL)

            # neg_all_i2t     = torch.cat([neg_i2t.float(), logits_it_queue.to(dtype=neg_i2t.dtype)], dim=1)  # [B, B_world+K]
            # neg_all_i2t_top = topk_negatives(neg_all_i2t, M=1024)                                           # [B, M_eff]
            # logits_i2t_total = torch.cat([pos_i2t.to(neg_all_i2t_top.dtype), neg_all_i2t_top], dim=1)        # [B, 1+M_eff]
            # targets_i2t      = torch.zeros(B, dtype=torch.long, device=device)

            # # ---- t -> i
            # # 注意：我们仍然用 [B, B_world] 的视角，正类索引用 targets_cols
            # pos_t2i = sim_t2i[targets_cols, torch.arange(B, device=device)].unsqueeze(1)  # 取等价元素（或直接用 transpose 的同一位置）
            # neg_t2i = sim_t2i.clone()
            # neg_t2i[targets_cols, torch.arange(B, device=device)] = NEG_FILL
            # if eq_mask_global is not None:
            #     # eq_mask_global: [B, B_world]，对称意义在不同轴；这里直接用同一个屏蔽也可
            #     rr2, cc2 = torch.where(eq_mask_global)
            #     if rr2.numel() > 0:
            #         # 对应到 sim_t2i 的索引：行/列互换
            #         neg_t2i[cc2, rr2] = NEG_FILL
            # # reshape 回 [B, B_world]
            # neg_t2i = neg_t2i.T.contiguous()

            # # 队列（音频）负样本
            # audio_qbuf      = F.normalize(self.audio_queue.T, dim=-1)                   # [K,D]
            # audio_attr_buf  = self.audio_attr_queue.T                                   # [K,A]
            # valid_audio     = (audio_attr_buf != -1).all(dim=1)
            # logits_ti_queue = (text_key.float() @ audio_qbuf.float().T) / tau          # [B,K]
            # if attr_vec is not None:
            #     eq_mask_audio_q = (attr_vec_local.unsqueeze(1) == audio_attr_buf.unsqueeze(0)).all(dim=-1)  # [B,K]
            #     eq_mask_audio_q = eq_mask_audio_q & valid_audio.unsqueeze(0)
            #     logits_ti_queue = logits_ti_queue.masked_fill(eq_mask_audio_q, NEG_FILL)

            # neg_all_t2i     = torch.cat([neg_t2i.float(), logits_ti_queue.to(dtype=neg_t2i.dtype)], dim=1)
            # neg_all_t2i_top = topk_negatives(neg_all_t2i, M=1024)
            # logits_t2i_total = torch.cat([pos_t2i.to(neg_all_t2i_top.dtype), neg_all_t2i_top], dim=1)
            # targets_t2i      = torch.zeros(B, dtype=torch.long, device=device)

            # # 只对保留行计算
            # logits_i2t_rows = logits_i2t_total.index_select(0, rows)    # [B', 1+M_eff]
            # logits_t2i_rows = logits_t2i_total.index_select(0, rows)    # [B', 1+M_eff]
            # targets_rows    = torch.zeros(Bp, dtype=torch.long, device=device)

            # # ======== 8) loss（按原 B 归一化以稳住有效 batch size 波动） ========
            # contrastive_loss = 0.5 * (
            #     F.cross_entropy(logits_i2t_rows, targets_rows, label_smoothing=0.1) +
            #     F.cross_entropy(logits_t2i_rows, targets_rows, label_smoothing=0.1)
            # ) * (B / max(Bp, 1))

            # # ======== 9) 均匀性正则（仅对本卡 batch 回梯度） ========
            # UNI_LAMBDA = 5e-3
            # uni_reg = UNI_LAMBDA * (uniformity_with_queue(text_key, self.text_queue.T) +
            #                         uniformity_with_queue(audio_key, self.audio_queue.T))

            # # ======== 10) 总 loss ========
            # loss = ce_loss + 0.3 * contrastive_loss + 0.3 * loss_asr + uni_reg

            # # ======== 11) 更新队列 ========
            # with torch.no_grad():
            #     attrs_arg = attr_vec.detach() if attr_vec is not None else None
            #     self._dequeue_and_enqueue(text_key.detach(),  attrs=attrs_arg)
            #     self._dequeue_and_enqueue_audio(audio_key.detach(), attrs=attrs_arg)



            """
            contrastive loss based on blip2, add neg queue + top-k negatives + uniformity，使用新输入attr_vec判断假负样本，不使用DDP收集跨卡batch，音频相似度不使用max池化，文本端表示不使用bert的cls token，自己顺了一遍，加了监控代码，gpt修正，加上token-level去均值（CMVN）
            """
            # ======== helpers ========
            def uniformity_with_queue(z_batch, q=None, t: float = 2.0):
                z_b = F.normalize(z_batch.float(), dim=-1)
                parts = [z_b]
                sizes = [z_b.size(0)]
                if q is not None and q.numel() > 0:
                    q = F.normalize(q.float(), dim=-1).detach()
                    parts.append(q)
                    sizes.append(q.size(0))
                Z = torch.cat(parts, dim=0)                       # [B+Q,D]
                N, B = Z.size(0), z_b.size(0)

                sim = Z @ Z.T
                d2  = 2 * (1 - sim.clamp(-1, 1))

                eye = torch.eye(N, dtype=torch.bool, device=Z.device)
                mask = ~eye
                if len(sizes) == 2:
                    mask[B:, B:] = False

                vals = torch.exp(-t * d2[mask])
                return torch.log(vals.mean() + 1e-12)

            # def detect_nan(tensor, name):
            #     # 判断是否有 NaN
            #     has_nan = torch.isnan(tensor).any()
            #     # 判断是否有 Inf（正无穷 / 负无穷）
            #     has_inf = torch.isinf(tensor).any()
            #     if has_nan or has_inf:
                    
            #         print("Has NaN:", has_nan.item())
            #         print("Has Inf:", has_inf.item())

            #         print(f"tensor {name} have nan of inf")
            #         exit(0)


            # ======== 1) 打包 & 归一化 ========
            audio_feats = pad_sequence(audio_contrastive_features, batch_first=True, padding_value=0)  # [B,T,D]
            audio_feats = F.normalize(audio_feats, dim=-1, eps=self.eps_value)
            
            text_feats = torch.stack(text_contrastive_features, dim=0)  # [B, TT, D]
            text_feats = F.normalize(text_feats, dim=-1, eps=self.eps_value)                   # [B,TT,D]

            lens   = shrink_lengths.to(device=audio_feats.device, dtype=torch.long)  # [B]
            B, T   = audio_feats.size(0), audio_feats.size(1)
            TT     = text_feats.size(1)
            device = audio_feats.device

            # detect_nan(audio_feats, "audio_feats")
            # detect_nan(text_feats, "text_feats")

            # masks
            mask_audio = (torch.arange(T, device=device).unsqueeze(0) < lens.unsqueeze(1))   # [B,T] bool
            mask_text  = age_text_masks.to(device=device).to(torch.bool)                     # [B,TT] bool

            # detect_nan(mask_audio, "mask_audio")
            # detect_nan(mask_text, "mask_text")

            # ======== 3) 温度（夹紧） ========
            tau = torch.clamp(self.temperature, min=1e-3, max=3e-1)  # 训练主温度

            # ===== 3) Local: audio/text feature pooling =====
            with torch.autocast(device_type=str(audio_feats.device).split(':')[0], enabled=False):
                valid = mask_audio.unsqueeze(-1).float()
                L     = valid.sum(1, keepdim=True).clamp_min(1.0)
                mu    = (audio_feats.float() * valid).sum(1, keepdim=True) / L
                xc    = audio_feats.float() - mu
                var   = ((xc * xc) * valid).sum(1, keepdim=True) / L
                xs    = xc / (var.sqrt() + 1e-5)           # CMVN
            #（可选）帧级 L2
            # xs = F.normalize(xs, dim=-1, eps=self.eps_value)
            xs = self.audio_pooling_norm(xs)
            audio_key = self.audio_attn_pool(xs.to(audio_feats.dtype), mask_audio, tau=self.pool_tau)
            # print(f"audio_key is : {audio_key}")
            # detect_nan(audio_key, "audio_key")

            # text_feats: [B, TT, D], text_mask_bool: [B, TT]
            text_feats = self.text_pooling_norm(text_feats)
            with torch.autocast(device_type=str(audio_feats.device).split(':')[0], enabled=False):
                text_mask_bool = age_text_masks.bool()          # [B, TT]
                valid_txt = text_mask_bool.unsqueeze(-1).float()                 # [B,TT,1]
                L_txt     = valid_txt.sum(1, keepdim=True).clamp_min(1.0)        # [B,1,1]
                # text_feats= F.normalize(text_feats, dim=-1, eps=self.eps_value)  
                tf32      = text_feats.float()
                mu_t      = (tf32 * valid_txt).sum(1, keepdim=True) / L_txt
                xc_t      = tf32 - mu_t
                var_t     = ((xc_t * xc_t) * valid_txt).sum(1, keepdim=True) / L_txt
                xs_t      = xc_t / (var_t.sqrt() + 1e-5)                         # token CMVN
                # xs_t      = F.normalize(xs_t, dim=-1, eps=self.eps_value)                            # token L2
            text_key = (xs_t * valid_txt).sum(1) / L_txt.squeeze(1)        # masked mean
            # print(f"text_key is : {text_key}")
            # detect_nan(text_key, "text_key")

            audio_key = F.normalize(audio_key, dim=-1, eps=self.eps_value)
            text_key  = F.normalize(text_key,  dim=-1, eps=self.eps_value)

            # audio_key_log = audio_key @ audio_key.T
            # print(f"audio_key_log is : {audio_key_log}")
            # text_key_log = text_key @ text_key.T
            # print(f"text_key_log is : {text_key_log}")
            # detect_nan(audio_key_log, "audio_key_log")
            # detect_nan(text_key_log, "text_key_log")

            # ======== 5) 同属性伪负屏蔽 & 去重 ========
            if attr_vec is not None:
                attr_vec_local = attr_vec.to(device=device, dtype=torch.long)  # [B,A]
                eq_mask = (attr_vec_local.unsqueeze(1) == attr_vec_local.unsqueeze(0)).all(dim=-1)  # [B,B]
                eq_mask.fill_diagonal_(False)
            else:
                attr_vec_local = None
                eq_mask = torch.zeros((B, B), dtype=torch.bool, device=device)

            def dedup_by_eq_mask(m):
                m = m.clone()
                m.fill_diagonal_(False)
                upper = torch.triu(m, diagonal=1)
                keep = ~upper.any(dim=0)
                if not keep.any():
                    keep[0] = True
                return keep

            In_batch_mask = dedup_by_eq_mask(eq_mask)
            rows = torch.nonzero(In_batch_mask, as_tuple=True)[0]
            cols = rows
            Bp   = rows.numel()

            # ======== 6) 批内 keys 相似度（训练口径） ========
            sim_bt = (audio_key.float() @ text_key.float().T) / tau
            sim_tb = sim_bt.T.contiguous()
            # print(f"sim_bt is : {sim_bt}")
            # print(f"sim_tb is : {sim_tb}")
            # detect_nan(sim_bt, "sim_bt")

            # ======== 7) 负样本策略（warmup + CAP） ========
            if not hasattr(self, "_k_step"):
                self._k_step = 0
            self._k_step += 1
            train_step = self._k_step

            K_MAX, K_START, WARM_STEPS = 1024, 128, 20000
            ratio    = min(1.0, train_step / float(WARM_STEPS))
            NEG_TOPK = max(int(K_START + ratio * (K_MAX - K_START)), 1)

            QUEUE_CAP      = 64
            CLAMP_MIN      = -50.0
            SOFTCAP_STD    = 2.5
            SOFTCAP_STEPS  = 5000   # 前 5k step 对队列做软封顶

            def build_batch_and_neg(sim_tensor, name, cols_idx, k=NEG_TOPK):
                # 1) 批内子矩阵（正样本在前 B' 列）
                sim_sub = sim_tensor.index_select(1, cols_idx)  # [B, B']

                # 2) 队列取出
                with torch.no_grad():
                    if name == "audio":
                        # qbuf     = F.normalize(self.audio_queue.T.clone().detach(), dim=-1, eps=self.eps_value)   # [K,D]
                        qbuf     = self.audio_queue.T.clone().detach()   # [K,D]
                        attr_buf = self.audio_attr_queue.T.clone().detach()                   # [K,A]
                    else:
                        # qbuf     = F.normalize(self.text_queue.T.clone().detach(), dim=-1, eps=self.eps_value)
                        qbuf     = self.text_queue.T.clone().detach()
                        attr_buf = self.text_attr_queue.T.clone().detach()

                    K = qbuf.size(0)
                    valid_buf = (attr_buf != -1).all(dim=1) if K > 0 else torch.zeros((0,), dtype=torch.bool, device=sim_sub.device)
                    
                B_local = sim_sub.size(0)

                # 3) 队列 logits（用较大的 tau）
                base = audio_key if name == "audio" else text_key
                logits_queue = (base.float() @ qbuf.T.float()) / tau  # [B,K]
                
                # detect_nan(logits_queue, "logits_queue")
                base_log = base @ base.T
                print(f"name is : {name}, base_log is : {base_log}")
                qbuf_log = qbuf @ qbuf.T
                print(f"name is : {name}, qbuf_log is : {qbuf_log}")
                
                # 属性过滤
                valid_bk = valid_buf.unsqueeze(0).expand(B_local, -1)  # [B,K]
                if attr_vec_local is not None:
                    same_attr = (attr_vec_local[:B_local].unsqueeze(1) == attr_buf.unsqueeze(0)).all(dim=-1)  # [B,K]
                    keep_bk   = valid_bk & (~same_attr)
                else:
                    keep_bk   = valid_bk
                logits_queue = logits_queue.masked_fill(~keep_bk, float("-inf"))

                # # 3.1 软封顶（按批内尺度逐行截断）——仅 warmup 前
                # if train_step <= SOFTCAP_STEPS:
                #     mu  = sim_sub.mean(dim=1, keepdim=True)                 # [B,1]
                #     std = sim_sub.std(dim=1, keepdim=True).clamp_min(1e-6)  # [B,1]
                #     cap = mu + SOFTCAP_STD * std                            # [B,1]
                #     print(f"cap is : {cap}")
                #     logits_queue = torch.minimum(logits_queue, cap)

                k_eff = min(k, logits_queue.size(1), keep_bk.sum(-1).min())
                if k_eff > 0:
                    neg_topk_value, _ = torch.topk(logits_queue, k=k_eff, dim=1)  # [B,k_eff]

                    row_min_valid = torch.where(
                        torch.isfinite(logits_queue), logits_queue,
                        torch.tensor(float("inf"), device=logits_queue.device)
                    ).min(dim=1, keepdim=True).values
                    row_min_valid = torch.where(torch.isfinite(row_min_valid), row_min_valid,
                                                torch.full_like(row_min_valid, -10.0))
                    fill_val = row_min_valid - 1.0
                    neg_topk_value = torch.where(torch.isfinite(neg_topk_value), neg_topk_value, fill_val)
                    neg_topk_value = torch.clamp(neg_topk_value, min=CLAMP_MIN)
                else:
                    neg_topk_value = torch.empty((B_local, 0), device=sim_sub.device, dtype=sim_sub.dtype)

                # 5) 拼接
                sim_sub = torch.clamp(sim_sub, min=CLAMP_MIN)
                logits_total = torch.cat([sim_sub.to(neg_topk_value.dtype), neg_topk_value], dim=1)  # [B, B'+k_eff]
                return logits_total, k_eff

            # ======== 8) 构造 logits（批内 + 队列） ========
            with torch.autocast(device_type=str(audio_feats.device).split(':')[0], enabled=False):
                logits_a2t_total, k_eff_a = build_batch_and_neg(sim_bt, "audio", cols_idx=cols, k=NEG_TOPK)
                logits_t2a_total, k_eff_t = build_batch_and_neg(sim_tb, "text",  cols_idx=cols, k=NEG_TOPK)
                # detect_nan(logits_a2t_total, "logits_a2t_total")
                # detect_nan(logits_t2a_total, "logits_t2a_total")

                logits_a2t_rows = logits_a2t_total.index_select(0, rows)  # [B', B'+k_eff]
                logits_t2a_rows = logits_t2a_total.index_select(0, rows)
                targets_rows    = torch.arange(Bp, device=device, dtype=torch.long)
                
            # ======== 9) 行标准化 + margin（随 warmup 递增） ========
            ROW_SCALE = 3.0
            MARGIN    = 0.2 + 0.6 * ratio   # 0.2 -> 0.8

            def _row_norm_logits(x, target_scale=ROW_SCALE, eps=1e-6):
                mu  = x.mean(dim=1, keepdim=True)
                std = x.std(dim=1, keepdim=True).clamp_min(eps)
                return (x - mu) / std * target_scale

            def _add_pos_margin_(x, m_logit=MARGIN):
                Bp_local = x.size(0)
                if Bp_local > 0:
                    idx = torch.arange(Bp_local, device=x.device)
                    x[idx, idx] += m_logit

            with torch.autocast(device_type=str(audio_feats.device).split(':')[0], enabled=False):
                # logits_a2t_rows = _row_norm_logits(logits_a2t_rows, eps=self.eps_value)
                # logits_t2a_rows = _row_norm_logits(logits_t2a_rows, eps=self.eps_value)
                # _add_pos_margin_(logits_a2t_rows)
                # _add_pos_margin_(logits_t2a_rows)

                print(f"logits_a2t_rows is : {logits_a2t_rows}")
                print(f"logits_t2a_rows is : {logits_t2a_rows}")
                print(f"targets_rows is : {targets_rows}")
                # # detect_nan(logits_a2t_rows, "logits_a2t_rows")
                # # detect_nan(logits_t2a_rows, "logits_t2a_rows")

                # ======== 10) CE（warmup 前不做 LS） ========
                ls = 0.0 if train_step < WARM_STEPS else 0.05
                contrastive_loss = 0.5 * (
                    F.cross_entropy(logits_a2t_rows, targets_rows, label_smoothing=ls) +
                    F.cross_entropy(logits_t2a_rows, targets_rows, label_smoothing=ls)
                )

            # ======== 11) 均匀化正则 ========
            UNI_LAMBDA = 0.02 #1e-4
            uni_reg = UNI_LAMBDA * (
                uniformity_with_queue(text_key,  self.text_queue.T.clone().detach()) +
                uniformity_with_queue(audio_key, self.audio_queue.T.clone().detach())
            )
            # print(f"text_key is : {text_key.size()}")
            # print(f"self.text_queue is : {self.text_queue.size()}")
            
            # detect_nan(text_key @ self.text_queue.clone().detach(), "text_key @ text_queue")
            # detect_nan(audio_key @ self.audio_queue.clone().detach(), "text_key @ text_queue")

            loss = ce_loss + 0.3 * contrastive_loss + 0.3 * loss_asr + uni_reg
            # print(f"ce_loss is : {ce_loss}")
            # print(f"contrastive_loss is : {contrastive_loss}")
            # print(f"loss_asr is : {loss_asr}")
            # print(f"uni_reg is : {uni_reg}")
            
            # ======== 13) 入队 ========
            with torch.no_grad():
                attrs_arg = attr_vec.detach() if attr_vec is not None else None
                self._dequeue_and_enqueue(text_key.float().detach(),  attrs=attrs_arg)
                self._dequeue_and_enqueue_audio(audio_key.float().detach(), attrs=attrs_arg)



            """
            contrastive loss based on blip2, add neg queue + top-k negatives + uniformity，使用新输入attr_vec判断假负样本，不使用DDP收集跨卡batch，音频相似度不使用max池化，文本端表示不使用bert的cls token，自己顺了一遍，加了监控代码，gpt修正
            """
            # # ======== helpers ========
            # def uniformity_with_queue(z_batch, q=None, t: float = 2.0):
            #     z_b = F.normalize(z_batch.float(), dim=-1)
            #     parts = [z_b]
            #     sizes = [z_b.size(0)]
            #     if q is not None and q.numel() > 0:
            #         q = F.normalize(q.float(), dim=-1).detach()
            #         parts.append(q)
            #         sizes.append(q.size(0))
            #     Z = torch.cat(parts, dim=0)                       # [B+Q,D]
            #     N, B = Z.size(0), z_b.size(0)

            #     sim = Z @ Z.T
            #     d2  = 2 * (1 - sim.clamp(-1, 1))

            #     eye = torch.eye(N, dtype=torch.bool, device=Z.device)
            #     mask = ~eye
            #     if len(sizes) == 2:
            #         mask[B:, B:] = False

            #     vals = torch.exp(-t * d2[mask])
            #     return torch.log(vals.mean() + 1e-12)


            # # ======== 1) 打包 & 归一化 ========
            # audio_feats = pad_sequence(audio_contrastive_features, batch_first=True, padding_value=0)  # [B,T,D]
            # audio_feats = F.normalize(audio_feats, dim=-1, eps=self.eps_value)
            # text_feats  = F.normalize(inputs_embeds_all, dim=-1, eps=self.eps_value)                   # [B,TT,D]

            # lens   = shrink_lengths.to(device=audio_feats.device, dtype=torch.long)  # [B]
            # B, T   = audio_feats.size(0), audio_feats.size(1)
            # TT     = text_feats.size(1)
            # device = audio_feats.device

            # # masks
            # mask_audio = (torch.arange(T, device=device).unsqueeze(0) < lens.unsqueeze(1))   # [B,T] bool
            # mask_text  = age_text_masks.to(device=device).to(torch.bool)                     # [B,TT] bool


            # # ======== 2) 仅监控（不反传） ========
            # with torch.no_grad():
            #     s  = torch.einsum('btd,wsd->bwts', audio_feats.float(), text_feats.float())  # [B,B,T,TT]
            #     wa = mask_audio.unsqueeze(1).unsqueeze(-1).to(s.dtype)
            #     wt = mask_text .unsqueeze(0).unsqueeze(2).to(s.dtype)
            #     s_masked = s * wa * wt
            #     num   = s_masked.sum(dim=(2, 3))
            #     cnt_a = mask_audio.sum(dim=1, keepdim=True).clamp_min(1).to(s.dtype)
            #     cnt_t = mask_text .sum(dim=1, keepdim=True).clamp_min(1).to(s.dtype)
            #     den   = cnt_a * cnt_t.transpose(0, 1)
            #     sim_i2t_mm = num / den
            #     sim_t2i_mm = sim_i2t_mm.T.contiguous()


            # # ======== 3) 温度（夹紧） ========
            # tau = torch.clamp(self.temperature, min=1e-3, max=3e-1)  # 训练主温度
            # TAU_Q_MIN = 0.6                                          # 队列选负样本的最小温度（更钝）
            # tau_q = max(float(tau), TAU_Q_MIN)

            # def remove_first_pc(y, iters=10, eps=1e-6):
            #     """
            #     y: (B,C)  —— 已压缩的向量
            #     近似去掉 batch 的第一主成分（power iteration）
            #     """
            #     B, C = y.shape
            #     yc = y - y.mean(dim=0, keepdim=True)           # 去均值
            #     # 随机初始向量
            #     v = torch.randn(C, device=y.device, dtype=y.dtype)
            #     v = v / (v.norm() + eps)
            #     for _ in range(iters):
            #         v = (yc.T @ (yc @ v))
            #         v = v / (v.norm() + eps)
            #     # 投影到 v 的正交子空间
            #     proj = (yc @ v).unsqueeze(-1) * v.unsqueeze(0) # (B,C)
            #     y_ortho = yc - proj
            #     return y_ortho

            # # ======== 4) keys-only ========
            # # X: [B, T, C]
            # Xc = audio_feats - audio_feats.mean(dim=1, keepdim=True)                   # CMN
            # Xs = Xc / (Xc.std(dim=1, keepdim=True) + 1e-5)         # CMVN（可选）
            # # 再做 pooling：mean / ASP / GeM / NetVLAD 等
            # audio_key = self.audio_attn_pool(Xs, mask_audio, tau=self.pool_tau)  # [B,D]
            
            # cnt_t_vec = mask_text.sum(dim=1, keepdim=True).clamp_min(1).to(text_feats.dtype)
            # text_key  = (text_feats.float() * mask_text.unsqueeze(-1).to(text_feats.dtype)).sum(dim=1) / cnt_t_vec  # [B,D]

            
            # audio_key = F.normalize(audio_key, dim=-1, eps=self.eps_value)
            # text_key  = F.normalize(text_key,  dim=-1, eps=self.eps_value)

            # audio_key_log = audio_key @ audio_key.T
            # print(f"audio_key_log is : {audio_key_log}")
            # text_key_log = text_key @ text_key.T
            # print(f"text_key_log is : {text_key_log}")
            
            # # ======== 5) 同属性伪负屏蔽 & 去重 ========
            # if attr_vec is not None:
            #     attr_vec_local = attr_vec.to(device=device, dtype=torch.long)  # [B,A]
            #     eq_mask = (attr_vec_local.unsqueeze(1) == attr_vec_local.unsqueeze(0)).all(dim=-1)  # [B,B]
            #     eq_mask.fill_diagonal_(False)
            # else:
            #     attr_vec_local = None
            #     eq_mask = torch.zeros((B, B), dtype=torch.bool, device=device)

            # def dedup_by_eq_mask(m):
            #     m = m.clone()
            #     m.fill_diagonal_(False)
            #     upper = torch.triu(m, diagonal=1)
            #     keep = ~upper.any(dim=0)
            #     if not keep.any():
            #         keep[0] = True
            #     return keep

            # In_batch_mask = dedup_by_eq_mask(eq_mask)
            # rows = torch.nonzero(In_batch_mask, as_tuple=True)[0]
            # if rows.numel() < 4:   # 兜底
            #     rows = torch.arange(B, device=device, dtype=torch.long)
            # cols = rows
            # Bp   = rows.numel()

            # # ======== 6) 批内 keys 相似度（训练口径） ========
            # sim_bt = (audio_key.float() @ text_key.float().T) / tau
            # sim_tb = sim_bt.T.contiguous()

            # # ======== 7) 负样本策略（warmup + CAP） ========
            # if not hasattr(self, "_k_step"):
            #     self._k_step = 0
            # self._k_step += 1
            # train_step = self._k_step

            # K_MAX, K_START, WARM_STEPS = 1024, 128, 20000
            # ratio    = min(1.0, train_step / float(WARM_STEPS))
            # NEG_TOPK = max(int(K_START + ratio * (K_MAX - K_START)), 1)

            # QUEUE_CAP      = 64
            # CLAMP_MIN      = -50.0
            # SOFTCAP_STD    = 2.5
            # SOFTCAP_STEPS  = 5000   # 前 5k step 对队列做软封顶


            # def build_batch_and_neg(sim_tensor, name, cols_idx, k=NEG_TOPK):
            #     # 1) 批内子矩阵（正样本在前 B' 列）
            #     sim_sub = sim_tensor.index_select(1, cols_idx)  # [B, B']

            #     # 2) 队列取出
            #     with torch.no_grad():
            #         if name == "audio":
            #             qbuf     = F.normalize(self.audio_queue.T.clone().detach(), dim=-1)   # [K,D]
            #             attr_buf = self.audio_attr_queue.T.clone().detach()                   # [K,A]
            #         else:
            #             qbuf     = F.normalize(self.text_queue.T.clone().detach(), dim=-1)
            #             attr_buf = self.text_attr_queue.T.clone().detach()

            #         K = qbuf.size(0)
            #         valid_buf = (attr_buf != -1).all(dim=1) if K > 0 else torch.zeros((0,), dtype=torch.bool, device=sim_sub.device)

            #     B_local = sim_sub.size(0)

            #     # 3) 队列 logits（用较大的 tau_q）
            #     if K == 0:
            #         logits_queue = torch.empty(B_local, 0, device=sim_sub.device, dtype=sim_sub.dtype)
            #     else:
            #         base = audio_key if name == "audio" else text_key
            #         logits_queue = (base.float() @ qbuf.T) / tau_q  # [B,K]

            #         qbuf_log = qbuf @ qbuf.T
            #         print(f"name is : {name}, qbuf_log is : {qbuf_log}")

            #         # 属性过滤
            #         valid_bk = valid_buf.unsqueeze(0).expand(B_local, -1)  # [B,K]
            #         if attr_vec_local is not None:
            #             same_attr = (attr_vec_local[:B_local].unsqueeze(1) == attr_buf.unsqueeze(0)).all(dim=-1)  # [B,K]
            #             keep_bk   = valid_bk & (~same_attr)
            #         else:
            #             keep_bk   = valid_bk
            #         logits_queue = logits_queue.masked_fill(~keep_bk, float("-inf"))

            #         # 3.1 软封顶（按批内尺度逐行截断）——仅 warmup 前
            #         if train_step <= SOFTCAP_STEPS:
            #             mu  = sim_sub.mean(dim=1, keepdim=True)                 # [B,1]
            #             std = sim_sub.std(dim=1, keepdim=True).clamp_min(1e-6)  # [B,1]
            #             cap = mu + SOFTCAP_STD * std                            # [B,1]
            #             logits_queue = torch.minimum(logits_queue, cap)

            #     # 4) 选 top-k（再施加 CAP）
            #     k_eff = min(k, logits_queue.size(1), QUEUE_CAP)
            #     if k_eff > 0:
            #         neg_topk_value, _ = torch.topk(logits_queue, k=k_eff, dim=1)  # [B,k_eff]

            #         row_min_valid = torch.where(
            #             torch.isfinite(logits_queue), logits_queue,
            #             torch.tensor(float("inf"), device=logits_queue.device)
            #         ).min(dim=1, keepdim=True).values
            #         row_min_valid = torch.where(torch.isfinite(row_min_valid), row_min_valid,
            #                                     torch.full_like(row_min_valid, -10.0))
            #         fill_val = row_min_valid - 1.0
            #         neg_topk_value = torch.where(torch.isfinite(neg_topk_value), neg_topk_value, fill_val)
            #         neg_topk_value = torch.clamp(neg_topk_value, min=CLAMP_MIN)
            #     else:
            #         neg_topk_value = torch.empty((B_local, 0), device=sim_sub.device, dtype=sim_sub.dtype)

            #     # 5) 拼接
            #     sim_sub = torch.clamp(sim_sub, min=CLAMP_MIN)
            #     logits_total = torch.cat([sim_sub.to(neg_topk_value.dtype), neg_topk_value], dim=1)  # [B, B'+k_eff]
            #     return logits_total, k_eff


            # # ======== 8) 构造 logits（批内 + 队列） ========
            # logits_a2t_total, k_eff_a = build_batch_and_neg(sim_bt, "audio", cols_idx=cols, k=NEG_TOPK)
            # logits_t2a_total, k_eff_t = build_batch_and_neg(sim_tb, "text",  cols_idx=cols, k=NEG_TOPK)

            # logits_a2t_rows = logits_a2t_total.index_select(0, rows)  # [B', B'+k_eff]
            # logits_t2a_rows = logits_t2a_total.index_select(0, rows)
            # targets_rows    = torch.arange(Bp, device=device, dtype=torch.long)

            # # ======== 9) 行标准化 + margin（随 warmup 递增） ========
            # ROW_SCALE = 3.0
            # MARGIN    = 0.2 + 0.6 * ratio   # 0.2 -> 0.8

            # def _row_norm_logits(x, target_scale=ROW_SCALE, eps=1e-6):
            #     mu  = x.mean(dim=1, keepdim=True)
            #     std = x.std(dim=1, keepdim=True).clamp_min(eps)
            #     return (x - mu) / std * target_scale

            # def _add_pos_margin_(x, m_logit=MARGIN):
            #     Bp_local = x.size(0)
            #     if Bp_local > 0:
            #         idx = torch.arange(Bp_local, device=x.device)
            #         x[idx, idx] += m_logit

            # logits_a2t_rows = _row_norm_logits(logits_a2t_rows)
            # logits_t2a_rows = _row_norm_logits(logits_t2a_rows)
            # _add_pos_margin_(logits_a2t_rows)
            # _add_pos_margin_(logits_t2a_rows)

            # print(f"logits_a2t_rows is : {logits_a2t_rows}")
            # print(f"logits_t2a_rows is : {logits_t2a_rows}")

            # # ======== 10) CE（warmup 前不做 LS） ========
            # ls = 0.0 if train_step < WARM_STEPS else 0.05
            # contrastive_loss = 0.5 * (
            #     F.cross_entropy(logits_a2t_rows, targets_rows, label_smoothing=ls) +
            #     F.cross_entropy(logits_t2a_rows, targets_rows, label_smoothing=ls)
            # ) * (B / max(Bp, 1))

            # # ======== 11) 均匀化正则 ========
            # UNI_LAMBDA = 1e-4
            # uni_reg = UNI_LAMBDA * (
            #     uniformity_with_queue(text_key,  self.text_queue.T.clone().detach()) +
            #     uniformity_with_queue(audio_key, self.audio_queue.T.clone().detach())
            # )

            # loss = contrastive_loss + uni_reg

            # # ======== 12) Debug（保留） ========
            # def _is_main():
            #     return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0

            # LOG_EVERY = 100
            # if not hasattr(self, "_dbg_step2"):
            #     self._dbg_step2 = 0
            # self._dbg_step2 += 1

            # if _is_main() and (self._dbg_step2 % LOG_EVERY == 0):
            #     with torch.no_grad():
            #         def _pos_gap_stats(L):
            #             if L is None or L.numel() == 0:
            #                 return float("nan"), float("nan"), 0, 0
            #             Bp_local = L.size(0)
            #             K_in     = Bp_local
            #             pos = L[torch.arange(Bp_local, device=L.device), torch.arange(Bp_local, device=L.device)]
            #             inb = L[:, :K_in]
            #             inb_mask = torch.ones_like(inb, dtype=torch.bool)
            #             inb_mask[torch.arange(Bp_local, device=L.device), torch.arange(Bp_local, device=L.device)] = False
            #             inb_max = torch.where(inb_mask, inb, torch.tensor(-float('inf'), device=L.device)).max(dim=1).values
            #             q_max = L[:, K_in:].max(dim=1).values if L.size(1) > K_in else torch.full_like(pos, -float('inf'))
            #             gap_inb = (pos - inb_max).mean().item()
            #             gap_q   = (pos - q_max).mean().item()
            #             n_pos_gt_inb = int((pos > inb_max).sum().item())
            #             n_pos_gt_q   = int((pos > q_max).sum().item())
            #             return gap_inb, gap_q, n_pos_gt_inb, n_pos_gt_q

            #         gi_a, gq_a, ni_a, nq_a = _pos_gap_stats(logits_a2t_rows)
            #         gi_t, gq_t, ni_t, nq_t = _pos_gap_stats(logits_t2a_rows)
            #         print(f"[CHK] step={train_step} B'={Bp} k_eff(a,t)=({k_eff_a},{k_eff_t}) tau={float(tau):.3f}/{tau_q:.3f} "
            #             f"| gap_a(inb,q)={gi_a:.3f},{gq_a:.3f} npos>(inb,q)=({ni_a},{nq_a}) "
            #             f"| gap_t(inb,q)={gi_t:.3f},{gq_t:.3f} npos>(inb,q)=({ni_t},{nq_t})")

            #     with torch.no_grad():
            #         Bp_local = logits_a2t_rows.size(0)
            #         pos_col_idx = torch.arange(Bp_local, device=device)

            #         def per_side_report(logits_rows, side_name):
            #             if logits_rows is None or logits_rows.numel() == 0:
            #                 print(f"[DBG per-row] side={side_name} logits empty"); return
            #             Bp_l = logits_rows.size(0)
            #             K_total  = logits_rows.size(1)
            #             K_in     = Bp_l
            #             K_q      = K_total - K_in
            #             ce_vec = F.cross_entropy(
            #                 logits_rows,
            #                 torch.arange(Bp_l, device=device),
            #                 label_smoothing=ls,
            #                 reduction='none'
            #             )
            #             pos_vals = logits_rows[torch.arange(Bp_l, device=device), pos_col_idx]
            #             inb = logits_rows[:, :K_in]
            #             inb_mask = torch.ones_like(inb, dtype=torch.bool)
            #             inb_mask[torch.arange(Bp_l, device=device), pos_col_idx] = False
            #             inb_max = torch.where(inb_mask, inb, torch.tensor(-float('inf'), device=device)).max(dim=1).values
            #             q_max = logits_rows[:, K_in:].max(dim=1).values if K_q > 0 else torch.full((Bp_l,), float('-inf'), device=device)
            #             TH = 5.0
            #             n_hard_inb = int(((inb_max - pos_vals) > TH).sum().item())
            #             n_hard_q   = int(((q_max  - pos_vals) > TH).sum().item())
            #             worst_k = min(2, Bp_l)
            #             worst_vals, worst_idx = torch.topk(ce_vec, k=worst_k, largest=True, sorted=True)
            #             print(f"[DBG per-row {side_name}] B'={Bp_l} K_in={K_in} K_q={K_q}  "
            #                 f"mean_ce={ce_vec.mean().item():.3f}  "
            #                 f"hard_inb(>{TH})={n_hard_inb}  hard_q(>{TH})={n_hard_q}")
            #             for rank_i in range(worst_k):
            #                 i = worst_idx[rank_i].item()
            #                 print(f"  worst#{rank_i+1} row={i:02d}  ce={ce_vec[i].item():.3f}  "
            #                     f"pos={pos_vals[i].item():.3f}  "
            #                     f"inb_max={inb_max[i].item():.3f}  "
            #                     f"q_max={q_max[i].item():.3f}  "
            #                     f"(q_max-pos)={(q_max[i]-pos_vals[i]).item():.3f}  "
            #                     f"(inb_max-pos)={(inb_max[i]-pos_vals[i]).item():.3f}")

            #         per_side_report(logits_a2t_rows, "a2t")
            #         per_side_report(logits_t2a_rows, "t2a")


            # # ======== 13) 入队 ========
            # with torch.no_grad():
            #     attrs_arg = attr_vec.detach() if attr_vec is not None else None
            #     self._dequeue_and_enqueue(text_key.float().detach(),  attrs=attrs_arg)
            #     self._dequeue_and_enqueue_audio(audio_key.float().detach(), attrs=attrs_arg)



            """
            contrastive loss based on blip2, add neg queue + top-k negatives + uniformity，使用新输入attr_vec判断假负样本，不使用DDP收集跨卡batch，音频相似度不使用max池化，文本端表示不使用bert的cls token，自己顺了一遍，加了监控代码，小数据上loss开始下降正常，但是后期上升
            """
            # # ======== helpers ========
            # def uniformity_with_queue(z_batch, q=None, t: float = 2.0):
            #     # z_batch: [B,D]（当前step可训练表示，保留计算图）
            #     z_b = F.normalize(z_batch.float(), dim=-1)
            #     parts = [z_b]
            #     sizes = [z_b.size(0)]
            #     if q is not None and q.numel() > 0:
            #         q = F.normalize(q.float(), dim=-1).detach()   # 队列：detach
            #         parts.append(q)
            #         sizes.append(q.size(0))
            #     Z = torch.cat(parts, dim=0)                       # [B+Q,D]
            #     N, B = Z.size(0), z_b.size(0)

            #     sim = Z @ Z.T
            #     d2  = 2 * (1 - sim.clamp(-1, 1))

            #     eye = torch.eye(N, dtype=torch.bool, device=Z.device)
            #     mask = ~eye
            #     if len(sizes) == 2:
            #         # 屏蔽 queue–queue（只保留 batch–batch 和 batch–queue）
            #         mask[B:, B:] = False

            #     vals = torch.exp(-t * d2[mask])
            #     return torch.log(vals.mean() + 1e-12)

            # # ======== 1) 打包 & 归一化 ========
            # audio_feats = pad_sequence(audio_contrastive_features, batch_first=True, padding_value=0)  # [B,T,D]
            # audio_feats = F.normalize(audio_feats, dim=-1, eps=self.eps_value)
            # text_feats = F.normalize(inputs_embeds_all, dim=-1, eps=self.eps_value)  # [B,TT,D]

            # lens = shrink_lengths.to(device=audio_feats.device, dtype=torch.long)  # [B]
            # B, T  = audio_feats.size(0), audio_feats.size(1)
            # TT    = text_feats.size(1)
            # device = audio_feats.device

            # # masks
            # mask_audio = (torch.arange(T, device=device).unsqueeze(0) < lens.unsqueeze(1))         # [B,T] bool
            # mask_text  = age_text_masks.to(device=device).to(torch.bool)                            # [B,TT] bool
            
            # # ======== 2) 双时间轴相似度 + masked mean ========
            # # 假设：
            # # audio_feats: [B, T, D]
            # # text_feats:  [B, TT, D]   # 注意变量名统一，不要再用 text_feat_all（或统一为它）

            # # 计算四维相似度
            # s = torch.einsum('btd,wsd->bwts', audio_feats.float(), text_feats.float())  # [B,B,T,TT]

            # # 构造 mask 并广播
            # wa = mask_audio.unsqueeze(1).unsqueeze(-1).to(s.dtype)  # [B,1,T,1]
            # wt = mask_text .unsqueeze(0).unsqueeze(2).to(s.dtype)   # [1,B,1,TT]
            # s_masked = s * wa * wt

            # # masked mean 聚合到 [B,B]
            # num   = s_masked.sum(dim=(2, 3))  # [B,B]
            # cnt_a = mask_audio.sum(dim=1, keepdim=True).clamp_min(1).to(s.dtype)  # [B,1]
            # cnt_t = mask_text.sum(dim=1, keepdim=True).clamp_min(1).to(s.dtype)   # [B,1]
            # den   = cnt_a * cnt_t.transpose(0, 1)  # [B,B]

            # sim_i2t = num / den                    # [B,B]
            # sim_t2i = sim_i2t.T.contiguous()       # 对称均值聚合结果相同

            # # ======== 3) 温度缩放 ========
            # tau = torch.clamp(self.temperature, min=1e-3)  # 或 tau = self.get_tau()
            # sim_i2t = (sim_i2t / tau).float()
            # sim_t2i = (sim_t2i / tau).float()

            # def neg_fill_like(t):
            #     return torch.full((), -1e4 if t.dtype == torch.float32 else -1e3,
            #                     device=t.device, dtype=t.dtype)
            # NEG_FILL = neg_fill_like(sim_i2t)

            # # ======== 4) keys（用于队列） ========
            # audio_key = self.audio_attn_pool(audio_feats, mask_audio, tau=self.pool_tau)  # [B,D]
            # cnt_t_vec = mask_text.sum(dim=1, keepdim=True).clamp_min(1).to(text_feats.dtype)
            # text_key = (text_feats.float() * mask_text.unsqueeze(-1).to(text_feats.dtype)).sum(dim=1) / cnt_t_vec  # [B,D]
            # audio_key = F.normalize(audio_key, dim=-1, eps=self.eps_value)
            # text_key = F.normalize(text_key, dim=-1, eps=self.eps_value)

            # # ======== 5) 正样本列索引（一定要在 eq_mask 之前定义） ========
            # targets_cols = torch.arange(B, device=device, dtype=torch.long)

            # # ======== 6) 用 attr_vec 过滤假负样本（可选） ========
            # if attr_vec is not None:
            #     attr_vec_local = attr_vec.to(device=device, dtype=torch.long)  # [B,A]
            #     attr_all = attr_vec_local
            #     eq_mask = (attr_vec_local.unsqueeze(1) == attr_all.unsqueeze(0)).all(dim=-1)  # [B,B]
            #     eq_mask[torch.arange(B, device=device), targets_cols] = False  # 保留正样本
            # else:
            #     attr_vec_local = None
            #     eq_mask = None

            # # x: [B, T, C]
            # # eq_mask: [B, B]，bool，且对称；对角线应为 False（自己不与自己比较）
            # def dedup_by_eq_mask(x: torch.Tensor, eq_mask: torch.Tensor):
            #     # 确保对角线为 False（稳妥起见）
            #     eq_mask = eq_mask.clone()
            #     eq_mask.fill_diagonal_(False)
            #     # 只看上三角：对每个样本 j，看是否存在更早的 i<j 与其相同
            #     upper = torch.triu(eq_mask, diagonal=1)          # [B, B]
            #     keep_mask = ~upper.any(dim=0)                    # [B]，True 表示保留
            #     # 兜底：极端异常导致全被过滤时，至少保留一个
            #     if not keep_mask.any():
            #         keep_mask[0] = True
            #     return keep_mask

            # In_batch_mask = dedup_by_eq_mask(mask_audio, eq_mask)
            
            # # ======== 6.1 选出去重后的行/列下标 ========
            # rows = torch.nonzero(In_batch_mask, as_tuple=True)[0]  # [B']
            # cols = rows                                            # 这里行列对齐：正类在对角
            # Bp = rows.numel()
            
            # # ======== 7) 构造 logits（批内 + 队列） ========
            # NEG_TOPK = 1024
            # def build_batch_and_neg(sim_tensor, name, cols_idx, k=1024, clamp_min=-50.0):
                
            #     # 1) 批内前半段：按保留列压缩
            #     sim_sub = sim_tensor.index_select(1, cols_idx)            # [B, B']
                
            #     with torch.no_grad():
            #         if name == "audio":
            #             qbuf = F.normalize(self.text_queue.T.clone().detach())  # [K,D]
            #             attr_buf = self.text_attr_queue.T.clone().detach()              # [K,A] long
            #         elif name == "text":
            #             qbuf = F.normalize(self.audio_queue.T.clone().detach())  # [K,D]
            #             attr_buf = self.audio_attr_queue.T.clone().detach()              # [K,A] long
            #         valid_buf = (attr_buf != -1).all(dim=1)  # [K] bool，True=有效位
                        
            #     if name == "audio":
            #         logits_queue = torch.matmul(audio_key.float(), qbuf.T)  # [B,K]
            #     elif name == "text":
            #         logits_queue = torch.matmul(text_key.float(), qbuf.T)  # [B,K]

            #     # 3) 队列中“同属性”屏蔽
            #     mask_bq = (attr_vec_local.unsqueeze(1) == attr_buf.unsqueeze(0)).all(dim=-1) & valid_buf.unsqueeze(0)  # [B,K]
                
            #     logits_queue = (logits_queue / tau).float()
            #     # 无效位 -> -inf
            #     logits_queue = logits_queue.masked_fill(~valid_buf.unsqueeze(0), float("-inf"))
            #     logits_queue = logits_queue.masked_fill(mask_bq, float("-inf"))
                
            #     # 4) 取 top-k 负样本（k 可能大于 K，做保护）
            #     k_eff = min(k, logits_queue.size(1))
            #     if k_eff > 0:
            #         neg_topk_value, _ = torch.topk(logits_queue, k=k_eff, dim=1)    # [B,k_eff]

            #     row_min_valid = torch.where(
            #         torch.isfinite(logits_queue), logits_queue, torch.tensor(float("inf"), device=logits_queue.device)
            #     ).min(dim=1, keepdim=True).values  # [B,1]
            #     row_min_valid = torch.where(torch.isfinite(row_min_valid), row_min_valid, torch.full_like(row_min_valid, -10.0))
            #     fill_val = row_min_valid - 1.0
            #     neg_topk_value = torch.where(torch.isfinite(neg_topk_value), neg_topk_value, fill_val)

            #     # 5) 最后做一次 clamp，防止任意极值影响 label_smoothing
            #     neg_topk_value = torch.clamp(neg_topk_value, min=clamp_min)
            #     sim_sub        = torch.clamp(sim_sub,        min=clamp_min)

            #     # 6) 拼接：正类仍在前 B' 列
            #     logits_total = torch.cat([sim_sub.to(neg_topk_value.dtype), neg_topk_value], dim=1)  # [B, B'+k_eff]
            #     return logits_total

            # # a -> t / t -> a
            # logits_a2t_total = build_batch_and_neg(sim_i2t, "audio", cols_idx=cols, k=NEG_TOPK)
            # logits_t2a_total = build_batch_and_neg(sim_t2i, "text",  cols_idx=cols, k=NEG_TOPK)

            # # 只保留被选中的行
            # logits_a2t_rows = logits_a2t_total.index_select(0, rows)  # [B', B'+k_eff]
            # logits_t2a_rows = logits_t2a_total.index_select(0, rows)  # [B', B'+k_eff]

            # # 目标：压缩后前 B' 列的对角线 -> 0..B'-1
            # targets_rows = torch.arange(Bp, device=device, dtype=torch.long)

            # # ======== 8) loss ========
            # # contrastive_loss = 0.5 * (
            # #     F.cross_entropy(logits_a2t_rows, targets_rows, label_smoothing=0.1) +
            # #     F.cross_entropy(logits_t2a_rows, targets_rows, label_smoothing=0.1)
            # # ) * (B / max(Bp, 1))
            # contrastive_loss = 0.5 * (
            #     F.cross_entropy(logits_a2t_rows, targets_rows) +
            #     F.cross_entropy(logits_t2a_rows, targets_rows)
            # )
            
            # UNI_LAMBDA = 1e-3
            # uni_reg = UNI_LAMBDA * (uniformity_with_queue(text_key, self.text_queue.T.clone().detach()) + uniformity_with_queue(audio_key, self.audio_queue.T.clone().detach()))

            # # 建议真的把均匀化加进去
            # # loss = ce_loss + 0.3 * contrastive_loss + 0.3 * loss_asr + uni_reg
            # loss = contrastive_loss + uni_reg







            # # ======== Enhanced Per-row Debug (drop-in) ========
            # def _is_main():
            #     return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0

            # LOG_EVERY = 100  # 可调

            # if not hasattr(self, "_dbg_step2"):
            #     self._dbg_step2 = 0
            # self._dbg_step2 += 1

            # if _is_main() and (self._dbg_step2 % LOG_EVERY == 0):
            #     with torch.no_grad():
            #         tau_val = float(tau)

            #         # === 训练口径重算 queue logits（两侧） ===
            #         # it 侧
            #         it_has_q = (self.text_queue.numel() > 0) and (self.text_attr_queue.numel() > 0)
            #         if it_has_q:
            #             t_qbuf  = F.normalize(self.text_queue.T, dim=-1)
            #             t_attr  = self.text_attr_queue.T
            #             valid_t = (t_attr != -1).all(dim=1)
            #             logits_q_it = (audio_key @ t_qbuf.T) / tau
            #             logits_q_it = logits_q_it.masked_fill(~valid_t.unsqueeze(0), NEG_FILL)
            #             if attr_vec_local is not None:
            #                 m = (attr_vec_local.unsqueeze(1) == t_attr.unsqueeze(0)).all(dim=-1) & valid_t.unsqueeze(0)
            #                 logits_q_it = logits_q_it.masked_fill(m, NEG_FILL)
            #         else:
            #             logits_q_it = None

            #         # ti 侧
            #         ti_has_q = (self.audio_queue.numel() > 0) and (self.audio_attr_queue.numel() > 0)
            #         if ti_has_q:
            #             a_qbuf  = F.normalize(self.audio_queue.T, dim=-1)
            #             a_attr  = self.audio_attr_queue.T
            #             valid_a = (a_attr != -1).all(dim=1)
            #             logits_q_ti = (text_key @ a_qbuf.T) / tau
            #             logits_q_ti = logits_q_ti.masked_fill(~valid_a.unsqueeze(0), NEG_FILL)
            #             if attr_vec_local is not None:
            #                 m = (attr_vec_local.unsqueeze(1) == a_attr.unsqueeze(0)).all(dim=-1) & valid_a.unsqueeze(0)
            #                 logits_q_ti = logits_q_ti.masked_fill(m, NEG_FILL)
            #         else:
            #             logits_q_ti = None

            #         # === 构造与训练一致的拼接 logits（仅用于诊断，不反传） ===
            #         # 先把 B', cols, rows 这套拿来，定位正样本在前 B' 列中的列号
            #         Bp = rows.numel()
            #         # 行的顺序：logits_*_rows 第 i 行对应原 batch 的 sample_id = rows[i]
            #         # 正样本在前 B' 列的列号 = i
            #         pos_col_idx = torch.arange(Bp, device=device)

            #         # a->t 诊断
            #         def per_side_report(logits_rows, side_name):
            #             # logits_rows: [B', B' + k_eff]
            #             if logits_rows is None or logits_rows.numel() == 0:
            #                 print(f"[DBG per-row] side={side_name} logits empty"); return

            #             Bp_local = logits_rows.size(0)
            #             K_total  = logits_rows.size(1)
            #             K_in     = Bp_local
            #             K_q      = K_total - K_in

            #             # 逐样本 CE
            #             targets_rows = torch.arange(Bp_local, device=logits_rows.device, dtype=torch.long)
            #             ce_vec = F.cross_entropy(logits_rows, targets_rows, label_smoothing=0.1, reduction='none')  # [B']

            #             # 逐样本正样本 logit
            #             pos_vals = logits_rows[torch.arange(Bp_local, device=logits_rows.device), pos_col_idx]

            #             # 逐样本批内最大负
            #             inb = logits_rows[:, :K_in]
            #             inb_mask = torch.ones_like(inb, dtype=torch.bool)
            #             inb_mask[torch.arange(Bp_local, device=inb.device), pos_col_idx] = False
            #             inb_max = torch.where(inb_mask, inb, torch.tensor(-float('inf'), device=inb.device)).max(dim=1).values

            #             # 逐样本队列最大负
            #             if K_q > 0:
            #                 q_max = logits_rows[:, K_in:].max(dim=1).values
            #             else:
            #                 q_max = torch.full((Bp_local,), float('-inf'), device=logits_rows.device)

            #             # 挑出最差的前2条
            #             worst_k = min(2, Bp_local)
            #             worst_vals, worst_idx = torch.topk(ce_vec, k=worst_k, largest=True, sorted=True)

            #             # 统计：超过阈值的行数
            #             TH = 5.0  # “超硬负样本阈值”
            #             hard_inb = (inb_max - pos_vals) > TH
            #             hard_q   = (q_max  - pos_vals) > TH
            #             n_hard_inb = int(hard_inb.sum().item())
            #             n_hard_q   = int(hard_q.sum().item())

            #             # 汇总打印
            #             print(f"[DBG per-row {side_name}] B'={Bp_local} K_in={K_in} K_q={K_q}  "
            #                 f"mean_ce={ce_vec.mean().item():.3f}  "
            #                 f"hard_inb(>{TH})={n_hard_inb}  hard_q(>{TH})={n_hard_q}")

            #             for rank_i in range(worst_k):
            #                 i = worst_idx[rank_i].item()
            #                 print(f"  worst#{rank_i+1} row={i:02d}  ce={ce_vec[i].item():.3f}  "
            #                     f"pos={pos_vals[i].item():.3f}  "
            #                     f"inb_max={inb_max[i].item():.3f}  "
            #                     f"q_max={q_max[i].item():.3f}  "
            #                     f"(q_max-pos)={ (q_max[i]-pos_vals[i]).item():.3f}  "
            #                     f"(inb_max-pos)={ (inb_max[i]-pos_vals[i]).item():.3f}")

            #         per_side_report(logits_a2t_rows, "a2t")
            #         per_side_report(logits_t2a_rows, "t2a")
            # # ======== END Enhanced Per-row Debug ========








            # with torch.no_grad():
            #     attrs_arg = attr_vec.detach() if attr_vec is not None else None
            #     self._dequeue_and_enqueue(text_key.float().detach(),  attrs=attrs_arg)
            #     self._dequeue_and_enqueue_audio(audio_key.float().detach(), attrs=attrs_arg)


            """
            contrastive loss based on blip2, add neg queue + log-sum-exp + top-k negatives + uniformity，使用新输入attr_vec判断假负样本，不使用DDP收集跨卡batch，音频相似度不使用max池化
            """
            # # ======== helpers ========
            # def topk_negatives(logits_neg: torch.Tensor, M: int = 1024):
            #     # logits_neg: [B, N_neg]
            #     M_eff = min(M, logits_neg.size(1))
            #     if M_eff <= 0:
            #         return logits_neg
            #     vals, _ = torch.topk(logits_neg, k=M_eff, dim=1)
            #     return vals  # [B, M_eff]

            # def uniformity_offdiag(x: torch.Tensor, t: float = 2.0):
            #     with torch.cuda.amp.autocast(enabled=False):
            #         x = F.normalize(x.float(), dim=-1)
            #         # 余弦距离的等价 L2：||xi-xj||^2 = 2(1 - cos)
            #         sim = x @ x.T  # [B,B]
            #         B = sim.size(0)
            #         mask = ~torch.eye(B, dtype=torch.bool, device=sim.device)
            #         d2 = 2 * (1 - sim.clamp(-1, 1))
            #         vals = torch.exp(-t * d2[mask])
            #         return torch.log(vals.mean() + 1e-12)

            # x_dtype = audio_contrastive_features[0].dtype
            # # ======== 1) 归一化 + 打包形状（原样保留） ========
            # audio_feats = pad_sequence(audio_contrastive_features, batch_first=True, padding_value=0)  # [B, T, D]
            # audio_feats = F.normalize(audio_feats, dim=-1, eps=self.eps_value)
            # text_feat   = F.normalize(torch.stack(text_contrastive_features, dim=0), dim=-1, eps=self.eps_value)  # [B, D]
            # lens        = shrink_lengths.to(device=audio_feats.device, dtype=torch.long)  # [B]
            
            # # ======== 2)（替换段落）本地“收集” ========
            # # 不做任何 all_gather，全部使用本地张量
            # audio_feats_all = audio_feats              # [B, T_local, D]
            # text_feat_all   = text_feat                # [B, D]
            # T_local         = audio_feats.size(1)
            # T_max           = T_local                  # 仅本地的最大时间步
            # B               = audio_feats.size(0)
            # device          = audio_feats.device
            # rank            = 0                        # 本地设置一个占位

            # # ======== 3)（替换段落）mask（本地） ========
            # mask_local = torch.arange(T_local, device=device).unsqueeze(0) < lens.unsqueeze(1)   # [B, T_local]
            # mask_all   = mask_local

            # # ======== 4) 相似度（fp32 + mask + max 聚合）（基本保留） ========
            # tau = torch.clamp(self.temperature, min=1e-3)

            # # 先算帧-文本的相似度
            # # audio_feats: [B,T_local,D], text_feat_all: [B,D] -> [B, B, T_local]
            # s_q2t = torch.einsum('btd,wd->bwt', audio_feats.float(), text_feat_all.float())  # [B, B, T]
            # # text_feat: [B,D], audio_feats_all: [B,T_local,D] -> [B, B, T_local]
            # s_t2q = torch.einsum('bd,wtd->bwt', text_feat.float(), audio_feats_all.float())  # [B, B, T]

            # # 用 masked mean 在时间维做池化，注意不能再用 -inf
            # m1 = mask_local.unsqueeze(1).to(s_q2t.dtype)  # [B,1,T]
            # cnt1 = mask_local.sum(dim=1).clamp_min(1).unsqueeze(1).to(s_q2t.dtype)  # [B,1]
            # sim_i2t = (s_q2t * m1).sum(dim=2) / cnt1   # [B,B]
            # sim_i2t = sim_i2t / tau

            # m2 = mask_all.unsqueeze(0).to(s_t2q.dtype)  # [1,B,T]
            # cnt2 = mask_all.sum(dim=1).clamp_min(1).unsqueeze(0).to(s_t2q.dtype)    # [1,B]
            # sim_t2i = (s_t2q * m2).sum(dim=2) / cnt2   # [B,B]
            # sim_t2i = sim_t2i / tau

            # sim_i2t = sim_i2t.float()
            # sim_t2i = sim_t2i.float()

            # # print(f"sim_i2t is : {sim_i2t}")
            # # print(f"sim_t2i is : {sim_t2i}")

            # def neg_fill_like(t):
            #     return torch.full((), -1e4 if t.dtype == torch.float32 else -1e3,
            #                     device=t.device, dtype=t.dtype)
            # NEG_FILL = neg_fill_like(sim_i2t)

            # # ======== 5) 正样本列索引（替换段落）=====
            # # 不再偏移 rank，正样本就是对角线
            # targets_cols = torch.arange(B, device=device, dtype=torch.long)  # [0..B-1]
            
            # # ======== 6) per-sample key（与队列做负样本）（原样保留） ========
            # # audio_key = masked_logsumexp_time(audio_feats, mask_local, tau=1.0)  # [B,D]
            # # audio_key = F.normalize(audio_key, dim=-1, eps=self.eps_value)
            # audio_key = self.audio_attn_pool(audio_feats, mask_local, tau=self.pool_tau)  # [B,D], 已归一化
            # text_key  = text_feat  # [B,D] 已归一化

            # # ======== 7) 用 attr_vec 过滤假负样本（替换段落） ========
            # if attr_vec is not None:
            #     attr_vec_local = attr_vec.to(device=device, dtype=torch.long)  # [B,A]
            #     attr_all = attr_vec_local                                     # 本地
            #     eq_mask = (attr_vec_local.unsqueeze(1) == attr_all.unsqueeze(0)).all(dim=-1)  # [B,B]
            #     eq_mask[torch.arange(B, device=device), targets_cols] = False  # 保留正样本
            # else:
            #     attr_vec_local = None
            #     eq_mask = None

            # # ======== 8) 构造 logits（Top-K 负样本采样 + 队列假负屏蔽）（基本保留） ========
            # NEG_TOPK = 1024

            # # ---- i -> t
            # pos_i2t = sim_i2t[torch.arange(B, device=device), targets_cols].unsqueeze(1)  # [B,1]
            # mask_pos_i2t = torch.zeros_like(sim_i2t, dtype=torch.bool)
            # mask_pos_i2t[torch.arange(B, device=device), targets_cols] = True
            # neg_i2t = sim_i2t.masked_fill(mask_pos_i2t, NEG_FILL)
            # if eq_mask is not None:
            #     rr, cc = torch.where(eq_mask)
            #     if rr.numel() > 0:
            #         neg_i2t[rr, cc] = NEG_FILL

            # with torch.no_grad():
            #     text_qbuf = F.normalize(self.text_queue.T, dim=-1)  # [K,D]
            #     text_attr_buf = self.text_attr_queue.T              # [K,A] long
            #     valid_text    = (text_attr_buf != -1).all(dim=1)    # [K]

            # # text 队列侧
            # logits_it_queue = torch.matmul(audio_key.float(), text_qbuf.float().T) / tau  # [B,K]
            # # 先屏蔽无效位
            # logits_it_queue = logits_it_queue.masked_fill(~valid_text.unsqueeze(0), NEG_FILL)
            # # 再按属性屏蔽假负
            # if attr_vec_local is not None:
            #     eq_mask_text_q = (attr_vec_local.unsqueeze(1) == text_attr_buf.unsqueeze(0)).all(dim=-1) & valid_text.unsqueeze(0)
            #     logits_it_queue = logits_it_queue.masked_fill(eq_mask_text_q, NEG_FILL)

            # neg_i2t         = neg_i2t.float().contiguous()
            # logits_it_queue = logits_it_queue.to(dtype=neg_i2t.dtype).contiguous()
            # neg_all_i2t     = torch.cat([neg_i2t, logits_it_queue], dim=1)    # [B, B+K]
            # neg_all_i2t_top = topk_negatives(neg_all_i2t, M=NEG_TOPK)
            # logits_i2t_total = torch.cat([pos_i2t, neg_all_i2t_top], dim=1)
            # targets_i2t = torch.zeros(B, dtype=torch.long, device=device)

            # # ---- t -> i
            # pos_t2i = sim_t2i[torch.arange(B, device=device), targets_cols].unsqueeze(1)
            # mask_pos_t2i = torch.zeros_like(sim_t2i, dtype=torch.bool)
            # mask_pos_t2i[torch.arange(B, device=device), targets_cols] = True
            # neg_t2i = sim_t2i.masked_fill(mask_pos_t2i, NEG_FILL)
            # if eq_mask is not None:
            #     rr2, cc2 = torch.where(eq_mask.to(device=neg_t2i.device))
            #     if rr2.numel() > 0:
            #         neg_t2i[rr2, cc2] = NEG_FILL

            # with torch.no_grad():
            #     audio_qbuf = F.normalize(self.audio_queue.T, dim=-1)   # [K,D]
            #     audio_attr_buf = self.audio_attr_queue.T               # [K,A] long
            #     valid_audio    = (audio_attr_buf != -1).all(dim=1)     # [K]

            # # audio 队列侧
            # logits_ti_queue = torch.matmul(text_key.float(), audio_qbuf.float().T) / tau  # [B,K]
            # # 先屏蔽无效位
            # logits_ti_queue = logits_ti_queue.masked_fill(~valid_audio.unsqueeze(0), NEG_FILL)
            # # 再按属性屏蔽假负
            # if attr_vec_local is not None:
            #     eq_mask_audio_q = (attr_vec_local.unsqueeze(1) == audio_attr_buf.unsqueeze(0)).all(dim=-1) & valid_audio.unsqueeze(0)
            #     logits_ti_queue = logits_ti_queue.masked_fill(eq_mask_audio_q, NEG_FILL)
                
            # neg_t2i         = neg_t2i.float().contiguous()
            # logits_ti_queue = logits_ti_queue.to(dtype=neg_t2i.dtype).contiguous()
            # neg_all_t2i     = torch.cat([neg_t2i, logits_ti_queue], dim=1)
            # neg_all_t2i_top = topk_negatives(neg_all_t2i, M=NEG_TOPK)
            # logits_t2i_total = torch.cat([pos_t2i, neg_all_t2i_top], dim=1)
            # targets_t2i = torch.zeros(B, dtype=torch.long, device=device)

            # # ======== 9) / 10)（原样保留） ========
            # contrastive_loss = 0.5 * (
            #     F.cross_entropy(logits_i2t_total, targets_i2t, label_smoothing=0.1) +
            #     F.cross_entropy(logits_t2i_total, targets_t2i, label_smoothing=0.1)
            # )

            # UNI_LAMBDA = 5e-3
            # uni_reg = UNI_LAMBDA * (uniformity_offdiag(text_key) + uniformity_offdiag(audio_key))

            # # loss = ce_loss + 0.3 * contrastive_loss + 0.3 * loss_asr + uni_reg
            # loss = ce_loss + 0.3 * contrastive_loss + uni_reg

            # with torch.no_grad():
            #     attrs_arg = attr_vec.detach() if attr_vec is not None else None
            #     self._dequeue_and_enqueue(text_key.detach(),  attrs=attrs_arg)
            #     self._dequeue_and_enqueue_audio(audio_key.detach(), attrs=attrs_arg)


            """
            contrastive loss based on blip2, add neg queue + log-sum-exp + top-k negatives + uniformity，使用新输入attr_vec判断假负样本，不使用DDP收集跨卡batch
            """
            # # ======== helpers ========
            # def topk_negatives(logits_neg: torch.Tensor, M: int = 1024):
            #     # logits_neg: [B, N_neg]
            #     M_eff = min(M, logits_neg.size(1))
            #     if M_eff <= 0:
            #         return logits_neg
            #     vals, _ = torch.topk(logits_neg, k=M_eff, dim=1)
            #     return vals  # [B, M_eff]

            # def uniformity(x: torch.Tensor, t: float = 2.0):
            #     # x 已经归一化；此处用 fp32 计算，允许梯度回传
            #     with torch.cuda.amp.autocast(enabled=False):
            #         x32 = x.to(torch.float32)
            #         d = torch.cdist(x32, x32, p=2) ** 2  # [B,B]
            #         return torch.log(torch.exp(-t * d).mean() + 1e-12)


            # x_dtype = audio_contrastive_features[0].dtype
            # # ======== 1) 归一化 + 打包形状（原样保留） ========
            # audio_feats = pad_sequence(audio_contrastive_features, batch_first=True, padding_value=0)  # [B, T, D]
            # audio_feats = F.normalize(audio_feats, dim=-1, eps=self.eps_value)
            # text_feat   = F.normalize(torch.stack(text_contrastive_features, dim=0), dim=-1, eps=self.eps_value)  # [B, D]
            # lens        = shrink_lengths.to(device=audio_feats.device, dtype=torch.long)  # [B]
            
            # # ======== 2)（替换段落）本地“收集” ========
            # # 不做任何 all_gather，全部使用本地张量
            # audio_feats_all = audio_feats              # [B, T_local, D]
            # text_feat_all   = text_feat                # [B, D]
            # T_local         = audio_feats.size(1)
            # T_max           = T_local                  # 仅本地的最大时间步
            # B               = audio_feats.size(0)
            # device          = audio_feats.device
            # rank            = 0                        # 本地设置一个占位

            # # ======== 3)（替换段落）mask（本地） ========
            # mask_local = torch.arange(T_local, device=device).unsqueeze(0) < lens.unsqueeze(1)   # [B, T_local]
            # mask_all   = mask_local

            # # ======== 4) 相似度（fp32 + mask + max 聚合）（基本保留） ========
            # tau = torch.clamp(self.temperature(), min=1e-3)

            # # audio_feats: [B,T_local,D], text_feat_all: [B,D] -> [B, B, T_local]
            # s_q2t = torch.einsum('btd,wd->bwt', audio_feats.float(), text_feat_all.float())  # w 现在就是本地 batch 维
            # s_q2t = s_q2t.masked_fill(~mask_local.unsqueeze(1), float('-inf'))
            # sim_i2t = s_q2t.max(dim=2).values / tau  # [B, B]

            # # text_feat: [B,D], audio_feats_all: [B,T_local,D] -> [B, B, T_local]
            # s_t2q = torch.einsum('bd,wtd->bwt', text_feat.float(), audio_feats_all.float())
            # s_t2q = s_t2q.masked_fill(~mask_all.unsqueeze(0), float('-inf'))
            # sim_t2i = s_t2q.max(dim=2).values / tau  # [B, B]

            # sim_i2t = sim_i2t.float()
            # sim_t2i = sim_t2i.float()

            # print(f"sim_i2t is : {sim_i2t}")
            # print(f"sim_t2i is : {sim_t2i}")

            # def neg_fill_like(t):
            #     return torch.full((), -1e4 if t.dtype == torch.float32 else -1e3,
            #                     device=t.device, dtype=t.dtype)
            # NEG_FILL = neg_fill_like(sim_i2t)

            # # ======== 5) 正样本列索引（替换段落）=====
            # # 不再偏移 rank，正样本就是对角线
            # targets_cols = torch.arange(B, device=device, dtype=torch.long)  # [0..B-1]
            
            # # ======== 6) per-sample key（与队列做负样本）（原样保留） ========
            # # audio_key = masked_logsumexp_time(audio_feats, mask_local, tau=1.0)  # [B,D]
            # # audio_key = F.normalize(audio_key, dim=-1, eps=self.eps_value)
            # audio_key = self.audio_attn_pool(audio_feats, mask_local, tau=self.pool_tau)  # [B,D], 已归一化
            # text_key  = text_feat  # [B,D] 已归一化

            # # ======== 7) 用 attr_vec 过滤假负样本（替换段落） ========
            # if attr_vec is not None:
            #     attr_vec_local = attr_vec.to(device=device, dtype=torch.long)  # [B,A]
            #     attr_all = attr_vec_local                                     # 本地
            #     eq_mask = (attr_vec_local.unsqueeze(1) == attr_all.unsqueeze(0)).all(dim=-1)  # [B,B]
            #     eq_mask[torch.arange(B, device=device), targets_cols] = False  # 保留正样本
            # else:
            #     attr_vec_local = None
            #     eq_mask = None

            # # ======== 8) 构造 logits（Top-K 负样本采样 + 队列假负屏蔽）（基本保留） ========
            # NEG_TOPK = 1024

            # # ---- i -> t
            # pos_i2t = sim_i2t[torch.arange(B, device=device), targets_cols].unsqueeze(1)  # [B,1]
            # mask_pos_i2t = torch.zeros_like(sim_i2t, dtype=torch.bool)
            # mask_pos_i2t[torch.arange(B, device=device), targets_cols] = True
            # neg_i2t = sim_i2t.masked_fill(mask_pos_i2t, NEG_FILL)
            # if eq_mask is not None:
            #     rr, cc = torch.where(eq_mask)
            #     if rr.numel() > 0:
            #         neg_i2t[rr, cc] = NEG_FILL

            # print(f"neg_i2t is : {neg_i2t}")

            # with torch.no_grad():
            #     text_qbuf = F.normalize(self.text_queue.T, dim=-1)  # [K,D]
            #     text_attr_buf = self.text_attr_queue.T              # [K,A] long
            #     valid_text    = (text_attr_buf != -1).all(dim=1)    # [K]

            # # text 队列侧
            # logits_it_queue = torch.matmul(audio_key.float(), text_qbuf.float().T) / tau  # [B,K]
            # # 先屏蔽无效位
            # logits_it_queue = logits_it_queue.masked_fill(~valid_text.unsqueeze(0), NEG_FILL)
            # # 再按属性屏蔽假负
            # if attr_vec_local is not None:
            #     eq_mask_text_q = (attr_vec_local.unsqueeze(1) == text_attr_buf.unsqueeze(0)).all(dim=-1) & valid_text.unsqueeze(0)
            #     logits_it_queue = logits_it_queue.masked_fill(eq_mask_text_q, NEG_FILL)

            # print(f"logits_it_queue is : {logits_it_queue}")

            # neg_i2t         = neg_i2t.float().contiguous()
            # logits_it_queue = logits_it_queue.to(dtype=neg_i2t.dtype).contiguous()
            # neg_all_i2t     = torch.cat([neg_i2t, logits_it_queue], dim=1)    # [B, B+K]
            # neg_all_i2t_top = topk_negatives(neg_all_i2t, M=NEG_TOPK)
            # logits_i2t_total = torch.cat([pos_i2t, neg_all_i2t_top], dim=1)
            # targets_i2t = torch.zeros(B, dtype=torch.long, device=device)

            # # ---- t -> i
            # pos_t2i = sim_t2i[torch.arange(B, device=device), targets_cols].unsqueeze(1)
            # mask_pos_t2i = torch.zeros_like(sim_t2i, dtype=torch.bool)
            # mask_pos_t2i[torch.arange(B, device=device), targets_cols] = True
            # neg_t2i = sim_t2i.masked_fill(mask_pos_t2i, NEG_FILL)
            # if eq_mask is not None:
            #     rr2, cc2 = torch.where(eq_mask.to(device=neg_t2i.device))
            #     if rr2.numel() > 0:
            #         neg_t2i[rr2, cc2] = NEG_FILL

            # print(f"neg_t2i is : {neg_t2i}")

            # with torch.no_grad():
            #     audio_qbuf = F.normalize(self.audio_queue.T, dim=-1)   # [K,D]
            #     audio_attr_buf = self.audio_attr_queue.T               # [K,A] long
            #     valid_audio    = (audio_attr_buf != -1).all(dim=1)     # [K]

            # # audio 队列侧
            # logits_ti_queue = torch.matmul(text_key.float(), audio_qbuf.float().T) / tau  # [B,K]
            # # 先屏蔽无效位
            # logits_ti_queue = logits_ti_queue.masked_fill(~valid_audio.unsqueeze(0), NEG_FILL)
            # # 再按属性屏蔽假负
            # if attr_vec_local is not None:
            #     eq_mask_audio_q = (attr_vec_local.unsqueeze(1) == audio_attr_buf.unsqueeze(0)).all(dim=-1) & valid_audio.unsqueeze(0)
            #     logits_ti_queue = logits_ti_queue.masked_fill(eq_mask_audio_q, NEG_FILL)
                
            # print(f"logits_ti_queue is : {logits_ti_queue}")

            # neg_t2i         = neg_t2i.float().contiguous()
            # logits_ti_queue = logits_ti_queue.to(dtype=neg_t2i.dtype).contiguous()
            # neg_all_t2i     = torch.cat([neg_t2i, logits_ti_queue], dim=1)
            # neg_all_t2i_top = topk_negatives(neg_all_t2i, M=NEG_TOPK)
            # logits_t2i_total = torch.cat([pos_t2i, neg_all_t2i_top], dim=1)
            # targets_t2i = torch.zeros(B, dtype=torch.long, device=device)

            # # ======== 9) / 10)（原样保留） ========
            # contrastive_loss = 0.5 * (
            #     F.cross_entropy(logits_i2t_total, targets_i2t, label_smoothing=0.1) +
            #     F.cross_entropy(logits_t2i_total, targets_t2i, label_smoothing=0.1)
            # )

            # UNI_LAMBDA = 1e-3
            # uni_reg = UNI_LAMBDA * (uniformity(text_key) + uniformity(audio_key))

            # loss = ce_loss + 0.3 * contrastive_loss + 0.3 * loss_asr + uni_reg

            # with torch.no_grad():
            #     attrs_arg = attr_vec.detach() if attr_vec is not None else None
            #     self._dequeue_and_enqueue(text_key.detach(),  attrs=attrs_arg)
            #     self._dequeue_and_enqueue_audio(audio_key.detach(), attrs=attrs_arg)
                
                
            """
            contrastive loss based on blip2, add neg queue + log-sum-exp + top-k negatives + uniformity，使用新输入attr_vec判断假负样本
            """
            # # ======== helpers ========
            # def masked_logsumexp_time(x, mask, tau=1.0):  # x:[B,T,D], mask:[B,T]
            #     # 计算 tau*logsumexp(x/tau) 的稳定实现
            #     with autocast(enabled=False):
            #         x = x.to(torch.float32) / float(tau)
            #         x = x.masked_fill(~mask.unsqueeze(-1), float('-inf'))
            #         m = x.max(dim=1, keepdim=True).values
            #         out = m.squeeze(1) + torch.log(torch.clamp(torch.exp(x - m).sum(dim=1), min=1e-12))
            #         return out * float(tau)  # [B,D] (fp32)


            # def topk_negatives(logits_neg: torch.Tensor, M: int = 1024):
            #     # logits_neg: [B, N_neg]
            #     M_eff = min(M, logits_neg.size(1))
            #     if M_eff <= 0:
            #         return logits_neg
            #     vals, _ = torch.topk(logits_neg, k=M_eff, dim=1)
            #     return vals  # [B, M_eff]

            # def uniformity(x: torch.Tensor, t: float = 2.0):
            #     # x 已经归一化；此处用 fp32 计算，允许梯度回传
            #     with autocast(enabled=False):
            #         x32 = x.to(torch.float32)
            #         d = torch.cdist(x32, x32, p=2) ** 2  # [B,B]
            #         return torch.log(torch.exp(-t * d).mean() + 1e-12)

            # # ======== 1) 归一化 + 打包形状 ========
            # audio_feats = pad_sequence(audio_contrastive_features, batch_first=True, padding_value=0)  # [B, T, D]
            # audio_feats = F.normalize(audio_feats, dim=-1, eps=self.eps_value)
            # text_feat   = F.normalize(torch.stack(text_contrastive_features, dim=0), dim=-1, eps=self.eps_value)  # [B, D]
            # lens        = shrink_lengths.to(device=audio_feats.device, dtype=torch.long)  # [B]

            # # ======== 2) 分布式收集 ========
            # audio_feats_all, _, T_max = self.concat_all_gather_varlen(audio_feats)       # [B_world, T_max, D]
            # text_feat_all,  _, _     = self.concat_all_gather_varlen(text_feat)          # [B_world, D]

            # # ======== 3) mask ========
            # B, T_local, D = audio_feats.shape
            # device = audio_feats.device
            # if dist.is_initialized():
            #     lens_list = [torch.zeros_like(lens) for _ in range(dist.get_world_size())]
            #     dist.all_gather(lens_list, lens)
            #     lens_all = torch.cat(lens_list, dim=0)  # [B_world]
            #     rank = dist.get_rank()
            # else:
            #     lens_all = lens
            #     rank = 0

            # mask_local = torch.arange(T_local, device=device).unsqueeze(0) < lens.unsqueeze(1)         # [B,T_local]
            # mask_all   = torch.arange(T_max,    device=device).unsqueeze(0) < lens_all.unsqueeze(1)    # [B_world,T_max]

            # # ======== 4) 相似度（fp32 + mask + max 聚合） ========
            # tau = torch.clamp(self.temperature(), min=1e-3)
            # # s_q2t = torch.matmul(audio_feats.float().unsqueeze(1), text_feat_all.float().unsqueeze(-1)).squeeze(3).squeeze(1)  # [B,B_world,T_local]
            # # s_q2t = s_q2t.masked_fill(~mask_local.unsqueeze(1), float('-inf'))
            # # sim_i2t = s_q2t.max(dim=2).values / tau  # [B, B_world]

            # # s_t2q = torch.matmul(text_feat.float().unsqueeze(1).unsqueeze(1), audio_feats_all.float().permute(0,2,1)).squeeze(2).squeeze(1)  # [B,B_world,T_max]
            # # s_t2q = s_t2q.masked_fill(~mask_all.unsqueeze(0), float('-inf'))
            # # sim_t2i = s_t2q.max(dim=2).values / tau  # [B, B_world]
            
            # # audio_feats: [B,T_local,D], text_feat_all: [B_world,D]
            # # 目标: [B, B_world, T_local]
            # s_q2t = torch.einsum('btd,wd->bwt', audio_feats.float(), text_feat_all.float())  # [B,B_world,T_local]
            # s_q2t = s_q2t.masked_fill(~mask_local.unsqueeze(1), float('-inf'))
            # sim_i2t = s_q2t.max(dim=2).values / tau  # [B, B_world]

            # # text_feat: [B,D], audio_feats_all: [B_world,T_max,D]
            # # 目标: [B, B_world, T_max]
            # s_t2q = torch.einsum('bd,wtd->bwt', text_feat.float(), audio_feats_all.float())  # [B,B_world,T_max]
            # s_t2q = s_t2q.masked_fill(~mask_all.unsqueeze(0), float('-inf'))
            # sim_t2i = s_t2q.max(dim=2).values / tau  # [B, B_world]

            # # 保证后续操作在 fp32，避免半精度溢出
            # sim_i2t = sim_i2t.float()
            # sim_t2i = sim_t2i.float()

            # # # 通用的极小值（-inf 更稳，适配 softmax / topk）
            # # NEG_FILL = torch.tensor(float('-inf'), device=device, dtype=sim_i2t.dtype)
            # # 建议改成（按 dtype 选一个很小的有限数）
            # def neg_fill_like(t):
            #     # 既足够小，又不会触发 -inf 的数值路径
            #     return torch.full((), -1e4 if t.dtype == torch.float32 else -1e3,
            #                     device=t.device, dtype=t.dtype)
            # NEG_FILL = neg_fill_like(sim_i2t)


            # # ======== 5) 正样本列索引 ========
            # if dist.is_initialized():
            #     targets_cols = torch.arange(B, device=device, dtype=torch.long) + rank * B
            # else:
            #     targets_cols = torch.arange(B, device=device, dtype=torch.long)

            # # ======== 6) per-sample key（与队列做负样本） ========
            # audio_key = masked_logsumexp_time(audio_feats, mask_local, tau=1.0)  # [B,D]
            # audio_key = F.normalize(audio_key, dim=-1, eps=self.eps_value)
            # # audio_key = self.audio_attn_pool(audio_feats, mask_local, tau=self.pool_tau)  # [B,D], 已归一化
            # text_key  = text_feat  # [B,D] 已归一化

            # # ======== 7) 用 attr_vec 过滤假负样本 ========
            # # 批内/跨卡：all_gather attr_vec
            # if attr_vec is not None:
            #     attr_vec_local = attr_vec.to(device=device, dtype=torch.long)  # [B,A]
            #     if dist.is_initialized():
            #         a_list = [torch.zeros_like(attr_vec_local) for _ in range(dist.get_world_size())]
            #         dist.all_gather(a_list, attr_vec_local)
            #         attr_all = torch.cat(a_list, dim=0)  # [B_world, A]
            #     else:
            #         attr_all = attr_vec_local

            #     # “同属性视为潜在假负”的规则：三维属性完全相等即视为同一组
            #     # 如果你想改成“某一列相等即假负”，把 all(-1) 换成 any(-1)
            #     eq_mask = (attr_vec_local.unsqueeze(1) == attr_all.unsqueeze(0)).all(dim=-1)  # [B,B_world]
            #     eq_mask[torch.arange(B, device=device), targets_cols] = False  # 保留正样本
            # else:
            #     attr_vec_local = None
            #     eq_mask = None

            # # ======== 8) 构造 logits（Top-K 负样本采样 + 队列假负屏蔽） ========
            # NEG_TOPK = 1024

            # # ---- i -> t
            # pos_i2t = sim_i2t[torch.arange(B, device=device), targets_cols].unsqueeze(1)  # [B,1]
            # mask_pos_i2t = torch.zeros_like(sim_i2t, dtype=torch.bool)
            # mask_pos_i2t[torch.arange(B, device=device), targets_cols] = True
            # neg_i2t = sim_i2t.masked_fill(mask_pos_i2t, NEG_FILL)
            # if eq_mask is not None:
            #     rr, cc = torch.where(eq_mask)        # eq_mask: [B, B_world] (bool)
            #     if rr.numel() > 0:                    # 避免空索引上的 in-place 触发奇怪 kernel
            #         neg_i2t[rr, cc] = NEG_FILL

            # with torch.no_grad():
            #     text_qbuf = F.normalize(self.text_queue.T, dim=-1)  # [K,D]
            #     # 队列属性： [K,A]；有效位（不是 -1）
            #     text_attr_buf = self.text_attr_queue.T              # [K,A] long
            #     valid_text    = (text_attr_buf != -1).all(dim=1)    # [K]
                
            # # 与队列的假负：当前 batch 的属性 vs 队列属性
            # logits_it_queue = torch.matmul(audio_key.float(), text_qbuf.float().T) / tau  # [B,K]
            # if attr_vec_local is not None:
            #     eq_mask_text_q = (attr_vec_local.unsqueeze(1) == text_attr_buf.unsqueeze(0)).all(dim=-1)  # [B,K]
            #     eq_mask_text_q = eq_mask_text_q & valid_text.unsqueeze(0)  # 只屏蔽有效位
            #     logits_it_queue = logits_it_queue.masked_fill(eq_mask_text_q, NEG_FILL)
            
            # neg_i2t         = neg_i2t.float().contiguous()
            # logits_it_queue = logits_it_queue.to(dtype=neg_i2t.dtype).contiguous()
            # neg_all_i2t = torch.cat([neg_i2t, logits_it_queue], dim=1)    # [B, B_world+K]
            # neg_all_i2t_top = topk_negatives(neg_all_i2t, M=NEG_TOPK)     # [B, M_eff]
            # logits_i2t_total = torch.cat([pos_i2t, neg_all_i2t_top], dim=1)
            # targets_i2t = torch.zeros(B, dtype=torch.long, device=device)
            
            # # ---- t -> i
            # pos_t2i = sim_t2i[torch.arange(B, device=device), targets_cols].unsqueeze(1)
            # mask_pos_t2i = torch.zeros_like(sim_t2i, dtype=torch.bool)
            # mask_pos_t2i[torch.arange(B, device=device), targets_cols] = True
            # neg_t2i = sim_t2i.masked_fill(mask_pos_t2i, NEG_FILL)
            # # 批内/跨卡假负：同样用索引写
            # if eq_mask is not None:
            #     rr2, cc2 = torch.where(eq_mask.to(device=neg_t2i.device))
            #     if rr2.numel() > 0:
            #         neg_t2i[rr2, cc2] = NEG_FILL

            # # ---- t -> i 的队列侧屏蔽
            # with torch.no_grad():
            #     audio_qbuf = F.normalize(self.audio_queue.T, dim=-1)       # [K,D]
            #     audio_attr_buf = self.audio_attr_queue.T                    # [K,A] long
            #     valid_audio    = (audio_attr_buf != -1).all(dim=1)          # [K]
                
            # logits_ti_queue = torch.matmul(text_key.float(), audio_qbuf.float().T) / tau  # [B,K]
            # if attr_vec_local is not None:
            #     eq_mask_audio_q = (attr_vec_local.unsqueeze(1) == audio_attr_buf.unsqueeze(0)).all(dim=-1)  # [B,K]
            #     eq_mask_audio_q = eq_mask_audio_q & valid_audio.unsqueeze(0)
            #     logits_ti_queue = logits_ti_queue.masked_fill(eq_mask_audio_q, NEG_FILL)

            # neg_t2i         = neg_t2i.float().contiguous()
            # logits_ti_queue = logits_ti_queue.to(dtype=neg_t2i.dtype).contiguous()
            # neg_all_t2i = torch.cat([neg_t2i, logits_ti_queue], dim=1)
            # neg_all_t2i_top = topk_negatives(neg_all_t2i, M=NEG_TOPK)
            # logits_t2i_total = torch.cat([pos_t2i, neg_all_t2i_top], dim=1)
            # targets_t2i = torch.zeros(B, dtype=torch.long, device=device)

            # # ======== 9) InfoNCE + 均匀性正则 ========
            # contrastive_loss = 0.5 * (
            #     F.cross_entropy(logits_i2t_total, targets_i2t, label_smoothing=0.1) +
            #     F.cross_entropy(logits_t2i_total, targets_t2i, label_smoothing=0.1)
            # )

            # # 均匀性（对 batch 的 audio/text key）
            # UNI_LAMBDA = 1e-3
            # uni_reg = UNI_LAMBDA * (uniformity(text_key) + uniformity(audio_key))

            # # ======== 10) 累加到总 loss ========
            # loss = ce_loss + 0.3 * contrastive_loss + 0.3 * loss_asr + uni_reg
            # # loss = 0.3 * ce_loss + contrastive_loss + uni_reg

            # # ======== 11) 更新队列 ========
            # with torch.no_grad():
            #     attrs_arg = attr_vec.detach() if attr_vec is not None else None
            #     self._dequeue_and_enqueue(text_key.detach(),  attrs=attrs_arg)
            #     self._dequeue_and_enqueue_audio(audio_key.detach(), attrs=attrs_arg)

                        
            """
            contrastive loss based on blip2, add neg queue + log-sum-exp + top-k negatives + uniformity
            """
            # # ======== helpers ========
            # def masked_logsumexp_time(x, mask, tau=1.0):  # x:[B,T,D], mask:[B,T]
            #     x = x / tau
            #     x = x.masked_fill(~mask.unsqueeze(-1), float('-inf'))
            #     m = x.max(dim=1, keepdim=True).values
            #     out = m.squeeze(1) + torch.log(torch.clamp((torch.exp(x - m)).sum(dim=1), min=1e-12))
            #     return out * tau  # [B,D]

            # def topk_negatives(logits_neg: torch.Tensor, M: int = 1024):
            #     # logits_neg: [B, N_neg]
            #     M_eff = min(M, logits_neg.size(1))
            #     if M_eff <= 0:
            #         return logits_neg
            #     vals, _ = torch.topk(logits_neg, k=M_eff, dim=1)
            #     return vals  # [B, M_eff]

            # def uniformity(x: torch.Tensor, t: float = 2.0):
            #     # x 已经归一化；此处用 fp32 计算，允许梯度回传
            #     d = torch.cdist(x.float(), x.float(), p=2) ** 2  # [B,B]
            #     return torch.log(torch.exp(-t * d).mean() + 1e-12)

            # # ======== 1) 归一化 + 打包形状 ========
            # audio_feats = pad_sequence(audio_contrastive_features, batch_first=True, padding_value=0)  # [B, T, D]
            # audio_feats = F.normalize(audio_feats, dim=-1, eps=self.eps_value)
            # text_feat   = F.normalize(torch.stack(text_contrastive_features, dim=0), dim=-1, eps=self.eps_value)  # [B, D]
            # lens        = shrink_lengths.to(device=audio_feats.device, dtype=torch.long)  # [B]

            # # ======== 2) 分布式收集 ========
            # audio_feats_all, _, T_max = self.concat_all_gather_varlen(audio_feats)       # [B_world, T_max, D]
            # text_feat_all,  _, _     = self.concat_all_gather_varlen(text_feat)          # [B_world, D]

            # # ======== 3) mask ========
            # B, T_local, D = audio_feats.shape
            # device = audio_feats.device
            # if dist.is_initialized():
            #     lens_list = [torch.zeros_like(lens) for _ in range(dist.get_world_size())]
            #     dist.all_gather(lens_list, lens)
            #     lens_all = torch.cat(lens_list, dim=0)  # [B_world]
            #     rank = dist.get_rank()
            # else:
            #     lens_all = lens
            #     rank = 0

            # mask_local = torch.arange(T_local, device=device).unsqueeze(0) < lens.unsqueeze(1)         # [B,T_local]
            # mask_all   = torch.arange(T_max,    device=device).unsqueeze(0) < lens_all.unsqueeze(1)    # [B_world,T_max]

            # # ======== 4) 相似度（fp32 + mask + max 聚合） ========
            # tau = torch.clamp(self.temperature(), min=1e-3)
            # s_q2t = torch.matmul(audio_feats.float().unsqueeze(1), text_feat_all.float().unsqueeze(-1)).squeeze(3).squeeze(1)  # [B,B_world,T_local]
            # s_q2t = s_q2t.masked_fill(~mask_local.unsqueeze(1), float('-inf'))
            # sim_i2t = s_q2t.max(dim=2).values / tau  # [B, B_world]

            # s_t2q = torch.matmul(text_feat.float().unsqueeze(1).unsqueeze(1), audio_feats_all.float().permute(0,2,1)).squeeze(3).squeeze(1)  # [B,B_world,T_max]
            # s_t2q = s_t2q.masked_fill(~mask_all.unsqueeze(0), float('-inf'))
            # sim_t2i = s_t2q.max(dim=2).values / tau  # [B, B_world]

            # # ======== 5) 正样本列索引 ========
            # if dist.is_initialized():
            #     targets_cols = torch.arange(B, device=device, dtype=torch.long) + rank * B
            # else:
            #     targets_cols = torch.arange(B, device=device, dtype=torch.long)

            # # ======== 6) per-sample key（与队列做负样本） ========
            # audio_key = masked_logsumexp_time(audio_feats, mask_local, tau=1.0)  # [B,D]
            # audio_key = F.normalize(audio_key, dim=-1, eps=self.eps_value)
            # text_key  = text_feat  # [B,D] 已归一化

            # # ======== 7) （可选）假负样本屏蔽 ========
            # pair_ids = getattr(outputs, "pair_ids", None)
            # if pair_ids is not None:
            #     if dist.is_initialized():
            #         pid_list = [torch.zeros_like(pair_ids) for _ in range(dist.get_world_size())]
            #         dist.all_gather(pid_list, pair_ids)
            #         pair_ids_all = torch.cat(pid_list, dim=0)  # [B_world]
            #     else:
            #         pair_ids_all = pair_ids
            #     eq_mask = (pair_ids.view(-1,1) == pair_ids_all.view(1,-1))  # [B,B_world]
            #     eq_mask[torch.arange(B, device=device), targets_cols] = False
            # else:
            #     eq_mask = None

            # # ======== 8) 构造 logits（Top-K 负样本采样） ========
            # NEG_TOPK = 1024  # 你可改大/小；会自动 clip 到可用负样本数

            # # ---- i -> t
            # pos_i2t = sim_i2t[torch.arange(B, device=device), targets_cols].unsqueeze(1)  # [B,1]
            # neg_i2t = sim_i2t.clone()
            # neg_i2t[torch.arange(B, device=device), targets_cols] = -1e9
            # if eq_mask is not None:
            #     neg_i2t = neg_i2t.masked_fill(eq_mask, -1e9)

            # with torch.no_grad():
            #     text_qbuf = F.normalize(self.text_queue.T, dim=-1)  # [K,D]
            # logits_it_queue = torch.matmul(audio_key.float(), text_qbuf.float().T) / tau  # [B,K]

            # # 将“批内负样本 + 队列负样本”合在一起取 Top-K
            # neg_all_i2t = torch.cat([neg_i2t, logits_it_queue], dim=1)  # [B, B_world + K]
            # neg_all_i2t_top = topk_negatives(neg_all_i2t, M=NEG_TOPK)   # [B, M_eff]
            # logits_i2t_total = torch.cat([pos_i2t, neg_all_i2t_top], dim=1)  # [B, 1 + M_eff]
            # targets_i2t = torch.zeros(B, dtype=torch.long, device=device)

            # # ---- t -> i
            # pos_t2i = sim_t2i[torch.arange(B, device=device), targets_cols].unsqueeze(1)  # [B,1]
            # neg_t2i = sim_t2i.clone()
            # neg_t2i[torch.arange(B, device=device), targets_cols] = -1e9
            # if eq_mask is not None:
            #     neg_t2i = neg_t2i.masked_fill(eq_mask, -1e9)

            # with torch.no_grad():
            #     audio_qbuf = F.normalize(self.audio_queue.T, dim=-1)  # [K,D]
            # logits_ti_queue = torch.matmul(text_key.float(), audio_qbuf.float().T) / tau  # [B,K]

            # neg_all_t2i = torch.cat([neg_t2i, logits_ti_queue], dim=1)  # [B, B_world + K]
            # neg_all_t2i_top = topk_negatives(neg_all_t2i, M=NEG_TOPK)   # [B, M_eff]
            # logits_t2i_total = torch.cat([pos_t2i, neg_all_t2i_top], dim=1)  # [B, 1 + M_eff]
            # targets_t2i = torch.zeros(B, dtype=torch.long, device=device)

            # # ======== 9) InfoNCE + 均匀性正则 ========
            # contrastive_loss = 0.5 * (
            #     F.cross_entropy(logits_i2t_total, targets_i2t, label_smoothing=0.1) +
            #     F.cross_entropy(logits_t2i_total, targets_t2i, label_smoothing=0.1)
            # )

            # # 均匀性（对 batch 的 audio/text key）
            # UNI_LAMBDA = 1e-3
            # uni_reg = UNI_LAMBDA * (uniformity(text_key) + uniformity(audio_key))

            # # ======== 10) 累加到总 loss ========
            # loss = loss + 0.5 * contrastive_loss + uni_reg

            # # ======== 11) 更新队列 ========
            # with torch.no_grad():
            #     self._dequeue_and_enqueue(text_key.detach())         # text_queue <- text_key
            #     self._dequeue_and_enqueue_audio(audio_key.detach())  # audio_queue <- audio_key

            
            
            
            
            
            """
            contrastive loss based on blip2, add neg queue and log-sum-exp
            """
            # # ======== Audio-text Contrastive (XBM + logsumexp pooling + masking) ========
            # def masked_logsumexp_time(x, mask, tau=1.0):  # x:[B,T,D], mask:[B,T]
            #     # 稍平滑的聚合（比 max 稳定）
            #     x = x / tau
            #     x = x.masked_fill(~mask.unsqueeze(-1), float('-inf'))
            #     m = x.max(dim=1, keepdim=True).values
            #     out = m.squeeze(1) + torch.log(torch.clamp((torch.exp(x - m)).sum(dim=1), min=1e-12))
            #     return out * tau  # [B,D]

            # # 1) 归一化 + 打包形状
            # audio_feats = pad_sequence(audio_contrastive_features, batch_first=True, padding_value=0)  # [B, T, D]
            # audio_feats = F.normalize(audio_feats, dim=-1, eps=self.eps_value)
            # text_feat   = F.normalize(torch.stack(text_contrastive_features, dim=0), dim=-1, eps=self.eps_value)  # [B, D]
            # lens        = shrink_lengths.to(device=audio_feats.device, dtype=torch.long)  # [B]

            # # 2) 分布式收集（audio 变长，text 定长）
            # audio_feats_all, _, T_max = self.concat_all_gather_varlen(audio_feats)       # [B_world, T_max, D]
            # text_feat_all,  _, _     = self.concat_all_gather_varlen(text_feat)          # [B_world, D]

            # # 3) 构造 mask
            # B, T_local, D = audio_feats.shape
            # device = audio_feats.device
            # if dist.is_initialized():
            #     lens_list = [torch.zeros_like(lens) for _ in range(dist.get_world_size())]
            #     dist.all_gather(lens_list, lens)
            #     lens_all = torch.cat(lens_list, dim=0)  # [B_world]
            #     rank = dist.get_rank()
            # else:
            #     lens_all = lens
            #     rank = 0

            # mask_local = torch.arange(T_local, device=device).unsqueeze(0) < lens.unsqueeze(1)         # [B,T_local]
            # mask_all   = torch.arange(T_max,    device=device).unsqueeze(0) < lens_all.unsqueeze(1)    # [B_world,T_max]

            # # 4) 相似度（fp32 + mask + max 聚合成 pairwise logits）
            # tau = torch.clamp(self.temperature(), min=1e-3)  # 稳定温度
            # s_q2t = torch.matmul(audio_feats.float().unsqueeze(1), text_feat_all.float().unsqueeze(-1)).squeeze(3).squeeze(1)  # [B, B_world, T_local]
            # s_q2t = s_q2t.masked_fill(~mask_local.unsqueeze(1), float('-inf'))
            # sim_i2t = s_q2t.max(dim=2).values / tau  # [B, B_world]

            # s_t2q = torch.matmul(text_feat.float().unsqueeze(1).unsqueeze(1), audio_feats_all.float().permute(0,2,1)).squeeze(3).squeeze(1)  # [B, B_world, T_max]
            # s_t2q = s_t2q.masked_fill(~mask_all.unsqueeze(0), float('-inf'))
            # sim_t2i = s_t2q.max(dim=2).values / tau  # [B, B_world]

            # # 5) 正样本列索引（多卡/单卡皆可）
            # if dist.is_initialized():
            #     targets_cols = torch.arange(B, device=device, dtype=torch.long) + rank * B  # 每行正样本所在的列（全局）
            # else:
            #     targets_cols = torch.arange(B, device=device, dtype=torch.long)

            # # 6) 从时间维聚合得到 per-sample key（用于与队列做负样本）
            # audio_key = masked_logsumexp_time(audio_feats, mask_local, tau=1.0)  # [B,D]
            # audio_key = F.normalize(audio_key, dim=-1, eps=self.eps_value)
            # text_key  = text_feat  # 已归一化 [B,D]

            # # 7) （可选）假负样本屏蔽：如果你提供了 pair_ids（同一 id 视为潜在假负）
            # pair_ids = getattr(outputs, "pair_ids", None)  # 例如 dataset 内的唯一样本 id 或 speaker id
            # if pair_ids is not None:
            #     if dist.is_initialized():
            #         pid_list = [torch.zeros_like(pair_ids) for _ in range(dist.get_world_size())]
            #         dist.all_gather(pid_list, pair_ids)
            #         pair_ids_all = torch.cat(pid_list, dim=0)  # [B_world]
            #     else:
            #         pair_ids_all = pair_ids
            #     # in-batch 假负屏蔽：同 id 但非自身
            #     eq_mask = (pair_ids.view(-1,1) == pair_ids_all.view(1,-1))  # [B,B_world]
            #     eq_mask[torch.arange(B, device=device), targets_cols] = False  # 保留正样本
            # else:
            #     eq_mask = None

            # # 8) 构造“正样本置左”的 logits（批内负样本 + 队列负样本）
            # # ---- i -> t
            # pos_i2t = sim_i2t[torch.arange(B, device=device), targets_cols].unsqueeze(1)  # [B,1]
            # neg_i2t = sim_i2t.clone()
            # neg_i2t[torch.arange(B, device=device), targets_cols] = -1e9
            # if eq_mask is not None:
            #     neg_i2t = neg_i2t.masked_fill(eq_mask, -1e9)
            # # 队列负样本
            # with torch.no_grad():
            #     text_q = F.normalize(self.text_queue.T, dim=-1)  # [K,D]
            # logits_it_queue = torch.matmul(audio_key.float(), text_q.float().T) / tau  # [B,K]
            # logits_i2t_total = torch.cat([pos_i2t, neg_i2t, logits_it_queue], dim=1)   # [B, 1 + B_world + K]
            # targets_i2t = torch.zeros(B, dtype=torch.long, device=device)

            # # ---- t -> i
            # pos_t2i = sim_t2i[torch.arange(B, device=device), targets_cols].unsqueeze(1)  # [B,1]
            # neg_t2i = sim_t2i.clone()
            # neg_t2i[torch.arange(B, device=device), targets_cols] = -1e9
            # if eq_mask is not None:
            #     neg_t2i = neg_t2i.masked_fill(eq_mask, -1e9)
            # with torch.no_grad():
            #     audio_q = F.normalize(self.audio_queue.T, dim=-1)  # [K,D]
            # logits_ti_queue = torch.matmul(text_key.float(), audio_q.float().T) / tau  # [B,K]
            # logits_t2i_total = torch.cat([pos_t2i, neg_t2i, logits_ti_queue], dim=1)   # [B, 1 + B_world + K]
            # targets_t2i = torch.zeros(B, dtype=torch.long, device=device)

            # # 9) InfoNCE（带 label smoothing）
            # contrastive_loss = 0.5 * (
            #     F.cross_entropy(logits_i2t_total, targets_i2t, label_smoothing=0.1) +
            #     F.cross_entropy(logits_t2i_total, targets_t2i, label_smoothing=0.1)
            # )

            # # 10) 累加到总 loss
            # loss = loss + 0.5 * contrastive_loss

            # # 11) 更新队列（注意：入队的 key 已归一化；若断言触发，请把 queue_size 设为 world_size*batch 的倍数）
            # with torch.no_grad():
            #     self._dequeue_and_enqueue(text_key.detach())         # text_queue <- text_key
            #     self._dequeue_and_enqueue_audio(audio_key.detach())  # audio_queue <- audio_key
            # # ======== End Contrastive ========

            
            """
            contrastive loss based on blip2，自己顺了一遍，ddp没问题，音频表示坍缩debug
            """
            # # ===== uniformity loss =====
            # def uniformity_offdiag(x: torch.Tensor, t: float = 2.0):
            #     with torch.cuda.amp.autocast(enabled=False):
            #         x = F.normalize(x.float(), dim=-1)
            #         # 余弦距离的等价 L2：||xi-xj||^2 = 2(1 - cos)
            #         sim = x @ x.T  # [B,B]
            #         B = sim.size(0)
            #         mask = ~torch.eye(B, dtype=torch.bool, device=sim.device)
            #         d2 = 2 * (1 - sim.clamp(-1, 1))
            #         vals = torch.exp(-t * d2[mask])
            #         return torch.log(vals.mean() + 1e-12)
                
            # # ===== gather 2d =====
            # def allgather_preserve_local_2d(z_local, tag="empty"):
            #     # z_local: [B,D]
            #     if not (dist.is_available() and dist.is_initialized()):
            #         return z_local
            #     ws = dist.get_world_size()
            #     if tag == "zero":
            #         bufs = [torch.zeros_like(z_local) for _ in range(ws)]
            #     elif tag == "empty":
            #         bufs = [torch.empty_like(z_local) for _ in range(ws)]
            #     with torch.no_grad():
            #         dist.all_gather(bufs, z_local.detach())  # collectives 不带 autograd，先 detach 再替回本地
            #     bufs[dist.get_rank()] = z_local
            #     return torch.cat(bufs, dim=0)  # [B_world, D]
            
            # # ===== basic variable =====
            # rank       = dist.get_rank()
            # bs_local   = len(text_contrastive_features)  # 本卡 batch size
            # row_start  = rank * bs_local
            # row_end    = row_start + bs_local
            
            # # ===== 1) Local: audio/text feature batch =====
            # audio_feats = pad_sequence(audio_contrastive_features, batch_first=True, padding_value=0)  # [B, T, D]
            # text_feats = torch.stack(text_contrastive_features, dim=0)  # [B, TT, D]
            
            # # print(f"audio_feats is : {audio_feats}")
            # # print(f"text_feats is : {text_feats}")
            
            # # ===== 2) Local: audio/text feature mask tensor =====
            # mask_audio_local = (torch.arange(audio_feats.size(1), device=audio_feats.device).unsqueeze(0) < shrink_lengths.unsqueeze(1))  # [B, T] True=有效
            # mask_text_local = age_text_masks.bool().unsqueeze(-1).to(text_feats.dtype)

            # # ===== 3) Local: audio feature pooling =====
            # with torch.autocast(device_type=str(audio_feats.device).split(':')[0], enabled=False):
            #     valid = mask_audio_local.unsqueeze(-1).float()
            #     L     = valid.sum(1, keepdim=True).clamp_min(1.0)
            #     mu    = (audio_feats.float() * valid).sum(1, keepdim=True) / L
            #     xc    = audio_feats.float() - mu
            #     var   = ((xc * xc) * valid).sum(1, keepdim=True) / L
            #     xs    = xc / (var.sqrt() + 1e-5)           # CMVN
            # #（可选）帧级 L2
            # xs = F.normalize(xs, dim=-1)
            # audio_feats = self.audio_attn_pool(xs.to(audio_feats.dtype), mask_audio_local, tau=self.pool_tau)
            
            # attr_vec_all = allgather_preserve_local_2d(attr_vec, tag="zero")
            # torch.set_printoptions(profile="full")   # 打印完整张量
            # # if rank == 0:
            # #     print(f"attr_vec_all is : {attr_vec_all}")

            # # ===== 3.1) Local: text feature pooling =====
            # # text_feats: [B, TT, D], text_mask_bool: [B, TT]
            # text_mask_bool = age_text_masks.bool()          # [B, TT]
            # valid_txt = text_mask_bool.unsqueeze(-1).float()                 # [B,TT,1]
            # L_txt     = valid_txt.sum(1, keepdim=True).clamp_min(1.0)        # [B,1,1]
            # text_feats= F.normalize(text_feats, dim=-1)         
            # tf32      = text_feats.float()
            # mu_t      = (tf32 * valid_txt).sum(1, keepdim=True) / L_txt
            # xc_t      = tf32 - mu_t
            # var_t     = ((xc_t * xc_t) * valid_txt).sum(1, keepdim=True) / L_txt
            # xs_t      = xc_t / (var_t.sqrt() + 1e-5)                         # token CMVN
            # xs_t      = F.normalize(xs_t, dim=-1)                            # token L2
            # text_feats = (xs_t * valid_txt).sum(1) / L_txt.squeeze(1)        # masked mean
                        
            # # ===== 4) Global: all gather =====
            # audio_feats_all = allgather_preserve_local_2d(audio_feats)
            # text_feats_all = allgather_preserve_local_2d(text_feats)
            
            # # ===== 5) Global: normalize =====
            # audio_feats_all = F.normalize(audio_feats_all, dim=-1, eps=self.eps_value)
            # text_feats_all  = F.normalize(text_feats_all , dim=-1, eps=self.eps_value)
            
            # audio_feats_all_sim = audio_feats_all @ audio_feats_all.T
            # text_feats_all_sim = text_feats_all @ text_feats_all.T
            # print(f"audio_feats_all_sim is : {audio_feats_all_sim}")
            # print(f"text_feats_all_sim is : {text_feats_all_sim}")
            
            # # if rank == 0:
            # #     audio_feats_all_sim = audio_feats_all @ audio_feats_all.T  # [32, 32]
            # #     print(f"audio_feats_all_sim is : {audio_feats_all_sim}")
            # #     text_feats_all_sim = text_feats_all @ text_feats_all.T  # [32, 32]
            # #     print(f"text_feats_all_sim is : {text_feats_all_sim}")
            
            # # ===== 6) Global: similarity =====
            # sim_a2t_local = self.temperature.exp() * (audio_feats_all[row_start:row_end].float() @ text_feats_all.float().T)   # [B_local, B_world]
            # sim_t2a_local = self.temperature.exp() * (text_feats_all[row_start:row_end].float()  @ audio_feats_all.float().T)  # [B_local, B_world]

            # if rank == 0:
            #     print(f"sim_a2t_local is : {sim_a2t_local}")
            #     print(f"sim_t2a_local is : {sim_t2a_local}")

            # targets_local    = torch.arange(row_start, row_end, device=audio_feats_all.device, dtype=torch.long)
            
            # # if rank == 0:
            # #     print(f"targets_local is : {targets_local}")

            # # ===== 4) contrastive loss =====
            # # contrastive_loss = 0.5 * (
            # #     F.cross_entropy(sim_a2t_local, targets_local) +
            # #     F.cross_entropy(sim_t2a_local, targets_local)
            # # )

            # # 同类掩码（含配对在内）
            # same_triple = (attr_vec_all[:, None, :] == attr_vec_all[None, :, :]).all(dim=-1)  # [B,B]
            # B_world = text_feats_all.size(0)  # 一定是全局 B
            # eye_bool = torch.eye(B_world, dtype=torch.bool, device=sim_a2t_local.device)
            # selfmask = eye_bool[row_start:row_end, :]                     # [B_local, B_world]
            # eps = 1e-8
            # pos_mask = same_triple[row_start:row_end, :]
            
            # if rank == 0:
            #     with torch.no_grad():
            #         pos_per = pos_mask.float().sum(1).mean().item()
            #         neg_per = (~pos_mask).float().sum(1).mean().item()
            #         print(f'avg #pos per row: {pos_per:.1f}, avg #neg per row: {neg_per:.1f}')
            #     assert (~pos_mask).any(), "每行必须有负样本"
            
            
            
            # # # 分母：包含所有样本（跨模态无“锚自身”），与 SupCon/CLIP 一致
            # # logits_a2t = sim_a2t_local - sim_a2t_local.max(dim=1, keepdim=True).values
            # # exp_all = torch.exp(logits_a2t)                              # [B_local, B_world]
            # # denom  = exp_all.sum(dim=1, keepdim=True)               # [B_local, 1]
            # # # 逐正样平均（避免把正样先求和再 -log）
            # # # 对每个 anchor i，只在正样位置取 softmax 概率后取平均
            # # p_pos  = (exp_all * pos_mask.float()) / denom           # [B_local, B_world]
            # # # 防止某些 anchor 没有正样（理论上你至少有配对那个）
            # # num_pos = pos_mask.sum(dim=1).clamp_min(1)
            # # supcon_a2t = -( (p_pos[pos_mask] + 1e-12).log().sum() / num_pos.sum() )
            
            # # # 分母：包含所有样本（跨模态无“锚自身”），与 SupCon/CLIP 一致
            # # logits_t2a = sim_t2a_local - sim_t2a_local.max(dim=1, keepdim=True).values
            # # exp_all = torch.exp(logits_t2a)                              # [B_local, B_world]
            # # denom  = exp_all.sum(dim=1, keepdim=True)               # [B_local, 1]
            # # # 逐正样平均（避免把正样先求和再 -log）
            # # # 对每个 anchor i，只在正样位置取 softmax 概率后取平均
            # # p_pos  = (exp_all * pos_mask.float()) / denom           # [B_local, B_world]
            # # # 防止某些 anchor 没有正样（理论上你至少有配对那个）
            # # num_pos = pos_mask.sum(dim=1).clamp_min(1)
            # # supcon_t2a = -( (p_pos[pos_mask] + 1e-12).log().sum() / num_pos.sum() )
            # # contrastive_loss = supcon_a2t + supcon_t2a
            
            
            
            # def supcon_from_logits(logits, pos_mask):
            #     # logits: [B_local, B_world]
            #     # pos_mask: 同形状，True 表示正样；确保每行至少有一个 True，且不要把“自身同模态列”算进去
            #     logits = logits - logits.max(dim=1, keepdim=True).values
            #     log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
            #     loss = - log_prob[pos_mask].mean()
            #     return loss
            # def mp_infonce(logits, pos_mask, exclude_positives_in_den=False):
            #     # logits: [B_local, B_world], pos_mask: 同形状
            #     logits = logits - logits.max(dim=1, keepdim=True).values
            #     # 分母：全样本，或排除正样（正样极多时建议排除）
            #     if exclude_positives_in_den:
            #         den = torch.logsumexp(logits.masked_fill(pos_mask, float('-inf')), dim=1)
            #     else:
            #         den = torch.logsumexp(logits, dim=1)
            #     # 分子：正样 logsumexp 聚合（soft-OR）
            #     num = torch.logsumexp(logits.masked_fill(~pos_mask, float('-inf')), dim=1)
            #     loss = -(num - den).mean()
            #     return loss




            # # 注意：构造 pos_mask 时，最好只把“跨模态配对/同类的列”标 True，
            # # 并且确保 (~pos_mask) 里真的有负样本。
            
            # supcon_a2t = mp_infonce(sim_a2t_local, pos_mask, True)
            # supcon_t2a = mp_infonce(sim_t2a_local, pos_mask, True)  # 视你的定义而定
            # contrastive_loss = supcon_a2t + supcon_t2a


            # # ===== 4) uniformity loss =====
            # # z_a_all, z_t_all: [B_world, D]，均已 L2 归一
            # uni_a = uniformity_offdiag(audio_feats_all, t=2.0)
            # uni_t = uniformity_offdiag(text_feats_all, t=2.0)
            # uni_reg = uni_a + uni_t
            # # lambda_u = 3e-1
            # lambda_u = 5e-2
            
            # def var_loss(x, gamma=1.0, eps=1e-4):
            #     std = x.float().std(dim=0) + eps
            #     return torch.mean(F.relu(gamma - std))

            # var_reg = var_loss(audio_feats_all) + var_loss(text_feats_all)
            # lambda_v = 1e-2  # 0.01 起步
            # loss = contrastive_loss + lambda_u * uni_reg + lambda_v * var_reg

            # # if rank == 0:
            # #     print(f"contrastive_loss is : {contrastive_loss}")
            # #     print(f"supcon_a2t is : {supcon_a2t}")
            # #     print(f"supcon_t2a is : {supcon_t2a}")
            # #     print(f"uni_a is : {uni_a}")
            # #     print(f"uni_t is : {uni_t}")
            # #     print(f"loss is : {loss}")
            # # exit(0)
            
            

            
            """
            contrastive loss based on blip2，自己顺了一遍，ddp没问题，但是batch有点小，loss几乎不掉
            # 假设你现在已有 text 的按最大长度 padding 后的张量与其 mask：
            # text_feats: [B, TT, D]
            # age_text_masks: [B, TT]，1=有效、0=padding（如相反，请在下方取反）
            """
            # def _allg_bs(xb: int, device):
            #     if not (dist.is_available() and dist.is_initialized()):
            #         return [xb], 0, xb
            #     ws = dist.get_world_size(); rank = dist.get_rank()
            #     t = torch.tensor([xb], device=device, dtype=torch.long)
            #     bufs = [torch.zeros_like(t) for _ in range(ws)]
            #     with torch.no_grad():
            #         dist.all_gather(bufs, t)
            #     bs_list = [int(b.item()) for b in bufs]
            #     row_start = sum(bs_list[:rank]); row_end = row_start + bs_list[rank]
            #     return bs_list, row_start, row_end

            # @torch.no_grad()
            # def _sim_stats(a_local, t_local, prefix="[dbg]"):
            #     # 只检查本卡 local 对齐情况
            #     s = (a_local @ t_local.T)  # [B,B]
            #     diag = torch.diag(s)
            #     offd = (s.sum() - diag.sum()) / (s.numel() - s.size(0))
            #     acc1 = (s.argmax(dim=1) == torch.arange(s.size(0), device=s.device)).float().mean()
            #     print(prefix, f"sim diag_mean={diag.mean().item():.4f} offdiag_mean={offd.item():.4f} top1(acc on local)={acc1.item():.3f}")

            # def debug_contrastive_once(audio_feats, shrink_lengths, text_feats, text_masks, temperature):
            #     device = audio_feats.device

            #     # 1) 形状与mask检查
            #     assert audio_feats.dim() == 3 and text_feats.dim() == 3, "期望 [B,T,D] / [B,TT,D]"
            #     B, T, D = audio_feats.shape
            #     Bt, TT, Dt = text_feats.shape
            #     assert B == Bt and D == Dt, "audio/text batch 或 D 不一致"
            #     if text_masks.dim() == 2:
            #         text_masks = text_masks.unsqueeze(-1)
            #     assert text_masks.shape == (B, TT, 1), f"text_masks 期望 [B,TT,1]，得到 {text_masks.shape}"

            #     # 2) 本地 masked mean pooling
            #     mask_a = (torch.arange(T, device=device).unsqueeze(0) < shrink_lengths.unsqueeze(1)).unsqueeze(-1).to(audio_feats.dtype)
            #     a_local = (audio_feats * mask_a).sum(1) / (mask_a.sum(1) + 1e-8)
            #     t_local = (text_feats  * text_masks.to(text_feats.dtype)).sum(1) / (text_masks.sum(1) + 1e-8)

            #     a_local = F.normalize(a_local, dim=-1)
            #     t_local = F.normalize(t_local, dim=-1)

            #     # 3) 行偏移正确性（不依赖各卡等 batch 假设）
            #     bs_list, row_start, row_end = _allg_bs(B, device)
            #     if dist.is_initialized():
            #         print("[dbg] bs_list across ranks:", bs_list, " row_start/end:", row_start, row_end)

            #     # 4) 全局库（no_grad gather + 本卡覆盖）
            #     if dist.is_initialized():
            #         ws = dist.get_world_size(); rank = dist.get_rank()
            #         with torch.no_grad():
            #             a_all_ng = torch.cat([torch.zeros_like(a_local) for _ in range(ws)], dim=0)
            #             t_all_ng = torch.cat([torch.zeros_like(t_local) for _ in range(ws)], dim=0)
            #             # 简版 gather：要求各卡 B 相同；若不相同请换用你封装的函数
            #             a_bufs = [torch.zeros_like(a_local) for _ in range(ws)]
            #             t_bufs = [torch.zeros_like(t_local) for _ in range(ws)]
            #             dist.all_gather(a_bufs, a_local.detach())
            #             dist.all_gather(t_bufs, t_local.detach())
            #             a_all_ng = torch.cat(a_bufs, dim=0)
            #             t_all_ng = torch.cat(t_bufs, dim=0)
            #         a_all = a_all_ng.clone(); t_all = t_all_ng.clone()
            #         a_all[row_start:row_end] = a_local
            #         t_all[row_start:row_end] = t_local
            #         logit_scale = temperature.exp()
            #         sim_a2t_local = logit_scale * (a_local @ t_all.T)
            #         sim_t2a_local = logit_scale * (t_local @ a_all.T)
            #         targets = torch.arange(row_start, row_end, device=device)
            #     else:
            #         logit_scale = temperature.exp()
            #         sim = logit_scale * (a_local @ t_local.T)
            #         sim_a2t_local, sim_t2a_local = sim, sim.T
            #         targets = torch.arange(B, device=device)

            #     # 5) 统计：是否 ln(B_world)
            #     Bw = sim_a2t_local.size(1)
            #     print("[dbg] ln(B_world)=", math.log(Bw), " temperature(exp)=", float(logit_scale))
            #     _sim_stats(a_local, t_local)

            #     # 6) 前向&反传一次，看梯度是否为 0
            #     loss = 0.5 * (F.cross_entropy(sim_a2t_local, targets) + F.cross_entropy(sim_t2a_local, targets))
            #     print("[dbg] contrastive_loss=", float(loss))
            
            
            
            # # ===== 1) 准备变长批 =====
            # audio_feats = pad_sequence(audio_contrastive_features, batch_first=True, padding_value=0)  # [B, T, D]
            # text_feats = torch.stack(text_contrastive_features, dim=0)  # [B, TT, D]
            
            # print(f"audio_feats is : {audio_feats}")
            # print(f"text_feats is : {text_feats}")
            
            # # ===== 2) gather 变长张量 =====
            # # audio_feats_all, _, T_max  = self.concat_all_gather_varlen(audio_feats)   # [B_world, T_max, D]
            # # text_feats_all,  _, TT_max = self.concat_all_gather_varlen(text_feats)    # [B_world, TT_max, D]
            # audio_feats_all, _, T_max  = self.concat_all_gather_varlen_preserve_local(audio_feats)
            # text_feats_all,  _, TT_max = self.concat_all_gather_varlen_preserve_local(text_feats)
            
            # # ===== 3) gather 长度 / 构造 mask =====
            # # 音频长度（已有）
            # if dist.is_initialized():
            #     ws = dist.get_world_size()
            #     lens_list = [torch.zeros_like(shrink_lengths, dtype=torch.long, device=audio_feats.device) for _ in range(ws)]
            #     with torch.no_grad():
            #         dist.all_gather(lens_list, shrink_lengths.detach().to(device=audio_feats.device, dtype=torch.long))
            #     lens_all = torch.cat(lens_list, dim=0)
            # else:
            #     lens_all = shrink_lengths.to(device=audio_feats.device, dtype=torch.long)

            # mask_audio_all = (torch.arange(T_max, device=audio_feats_all.device).unsqueeze(0)
            #                 < lens_all.unsqueeze(1))  # [B_world, T_max], True=有效
            # mask_audio_all = mask_audio_all.unsqueeze(-1).to(audio_feats_all.dtype)   # [B_world, T_max, 1]
            
            # # === gather 变长 text（特征 & 掩码），确保使用同一个 helper/顺序 ===
            # mask_text_all, _, _      = self.concat_all_gather_varlen(age_text_masks)  # [B_world, TT_max, 1]
            # mask_text_all = mask_text_all.bool().unsqueeze(-1).to(text_feats_all.dtype)
            
            # # ===== 4) masked mean pooling -> [B_world, D] =====
            # # 音频
            # audio_feats_all = (audio_feats_all * mask_audio_all).sum(dim=1)
            # audio_feats_all = audio_feats_all / (mask_audio_all.sum(dim=1) + 1e-8)
            # text_feats_all = (text_feats_all * mask_text_all).sum(dim=1)
            # text_feats_all = text_feats_all / (mask_text_all.sum(dim=1) + 1e-8)
            
            # # ===== 5) 归一化 =====
            # audio_feats_all = F.normalize(audio_feats_all, dim=-1, eps=self.eps_value)
            # text_feats_all  = F.normalize(text_feats_all , dim=-1, eps=self.eps_value)

            # print(f"audio_feats_all is : {audio_feats_all}")
            # print(f"text_feats_all is : {text_feats_all}")
            # print(f"audio_feats_all is : {audio_feats_all.size()}")
            # print(f"text_feats_all is : {text_feats_all.size()}")
            # print(f"audio_feats is : {audio_feats.size()}")
            # print(f"text_feats is : {text_feats.size()}")
            
            # @torch.no_grad()  # 如果在训练里需要梯度，把这一行删掉
            # def pairwise_cosine_similarity(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8, temperature: float | None = None):
            #     """
            #     在最后一个维度上计算 x 与 y 的两两相似度：
            #     - x: [..., D]
            #     - y: [..., D]
            #     返回：
            #     - 如果 x.shape == [N, D], y.shape == [M, D] -> [N, M]
            #     - 如果 x.shape == [B, T, D], y.shape == [B, S, D] -> [B, T, S]
            #     """
            #     # 用 fp32 做归一化更稳定，最后再转回原 dtype
            #     in_dtype = x.dtype
            #     x = F.normalize(x.float(), p=2, dim=-1, eps=eps)
            #     y = F.normalize(y.float(), p=2, dim=-1, eps=eps)

            #     # 广播/批量矩阵乘：在最后一维上做点积并求和
            #     sim = torch.matmul(x, y.transpose(-1, -2))  # 处理 2D 或带 batch 的 3D 情况

            #     if temperature is not None:
            #         sim = sim / temperature

            #     return sim.to(in_dtype)

            # # ========= 用在你的四个张量上 =========
            # # 1) 全局（2D×2D）：得到 [32, 32] 的相似度矩阵
            # s_all = pairwise_cosine_similarity(audio_feats_all, text_feats_all)  # [32, 32]

            # # 2) 逐样本（3D×3D，按 batch）：得到 [4, 75, 512] 的相似度张量
            # s_local = pairwise_cosine_similarity(audio_feats, text_feats)        # [4, 75, 512]

            # # （可选）如果你只想看同 index 的相似度（例如第 i 个 audio 对第 i 个 text）：
            # diag_all = s_all.diag()  # [32]

            # print(f"s_alla is : {s_all}")
            # print(f"s_local is : {s_local}")
            # print(f"diag_all is : {diag_all}")
            
            # audio_feats_all_sim = pairwise_cosine_similarity(audio_feats_all, audio_feats_all)  # [32, 32]
            # print(f"audio_feats_all_sim is : {audio_feats_all_sim}")
            # text_feats_all_sim = pairwise_cosine_similarity(text_feats_all, text_feats_all)  # [32, 32]
            # print(f"text_feats_all_sim is : {text_feats_all_sim}")
            
            # def mask_local_similarity(sim_bts: torch.Tensor, audio_lens: torch.Tensor, text_lens: torch.Tensor, fill_value: float = -1e4):
            #     # sim_bts: [B, T, S]
            #     B, T, S = sim_bts.shape
            #     t_idx = torch.arange(T, device=sim_bts.device)[None, :]  # [1, T]
            #     s_idx = torch.arange(S, device=sim_bts.device)[None, :]  # [1, S]
            #     a_mask = t_idx < audio_lens[:, None]  # [B, T]
            #     s_mask = s_idx < text_lens[:, None]   # [B, S]
            #     valid = a_mask[:, :, None] & s_mask[:, None, :]  # [B, T, S]
            #     sim_bts = sim_bts.masked_fill(~valid, fill_value)
            #     return sim_bts

            # s_local_mask = mask_local_similarity(s_local, shrink_lengths, age_text_masks.sum(1), -1e4)
            # print(f"s_local_mask is : {s_local_mask}")

            # exit(0)

            # # ===== 7) 只用本 rank 的“行”做 CE（避免重复回传）=====
            # if dist.is_initialized():
            #     rank       = dist.get_rank()
            #     bs_local   = audio_feats.size(0)  # 本卡 batch
            #     row_start  = rank * bs_local
            #     row_end    = row_start + bs_local

            #     text_bank  = text_feats_all.detach()
            #     text_bank[row_start:row_end, :] = text_feats_all[row_start:row_end, :]      # 本卡文本列可导
            #     audio_bank = audio_feats_all.detach()
            #     audio_bank[row_start:row_end, :] = audio_feats_all[row_start:row_end, :]    # 本卡音频列可导

            #     print(f"text_bank is : {text_bank}")
            #     print(f"audio_bank is : {audio_bank}")
            #     print(f"row_start is : {row_start}")
            #     print(f"row_end is : {row_end}")

            #     # 只用“本卡的行”做 CE
            #     sim_a2t_local = self.temperature.exp() * (audio_feats_all[row_start:row_end, :].float() @ text_bank.float().T)   # [B_local, B_world]
            #     sim_t2a_local = self.temperature.exp() * (text_feats_all[row_start:row_end, :].float()  @ audio_bank.float().T)  # [B_local, B_world]
                
            #     print(f"sim_a2t_local is : {sim_a2t_local}")
            #     print(f"sim_t2a_local is : {sim_t2a_local}")
                
            #     targets_local    = torch.arange(row_start, row_end, device=audio_feats_all.device, dtype=torch.long)
                
            #     print(f"targets_local is : {targets_local}")

            # else:
            #     sim_a2t_local = self.temperature.exp() * (audio_feats_all.float() @ text_feats_all.float().T)        # [B, B]
            #     sim_t2a_local = sim_a2t_local.T
            #     targets_local    = torch.arange(audio_vecs.size(0), device=device, dtype=torch.long)

            # # ===== 8) 对比学习损失 =====
            # contrastive_loss = 0.5 * (
            #     F.cross_entropy(sim_a2t_local, targets_local) +
            #     F.cross_entropy(sim_t2a_local, targets_local)
            # )

            # loss = contrastive_loss
            
            # debug_contrastive_once(audio_feats, shrink_lengths, text_feats, age_text_masks, self.temperature)

            # g_a, g_t = torch.autograd.grad(
            #     contrastive_loss, [audio_bank, text_bank],
            #     retain_graph=True, allow_unused=True
            # )

            # def _n(x): 
            #     return float(x.norm().item()) if (x is not None) else 0.0
            # print(f"[dbg] ||grad(audio_local)||={_n(g_a):.6f}  ||grad(text_local)||={_n(g_t):.6f}")
            # exit(0)
            
            
            
            """
            contrastive loss based on blip2
            """
            # audio_feats = pad_sequence(audio_contrastive_features, batch_first=True, padding_value=0)
            # audio_feats = F.normalize(audio_feats, dim=-1, eps=self.eps_value)  # [B, T, D]
            # text_feat = F.normalize(torch.stack(text_contrastive_features, dim=0), dim=-1, eps=self.eps_value)
            
            # # 不要 unsqueeze(0)，保持 [B]
            # lens = shrink_lengths.to(device=audio_feats.device, dtype=torch.long)  # [B]
            # ###============== Audio-text Contrastive ===================###
            # audio_feats_all, _, T_max = self.concat_all_gather_varlen(
            #     audio_feats
            # )  # [batch_size*num_gpu, num_query_tokens, embed_dim]
            # text_feat_all, _, _ = self.concat_all_gather_varlen(text_feat)  # [batch_size*num_gpu, embed_dim]
            
            # # ===== 构造 mask =====
            # T_local = audio_feats.size(1)
            # mask_local = torch.arange(T_local, device=audio_feats.device).unsqueeze(0) < lens.unsqueeze(1)  # [B, T_local]

            # if dist.is_initialized():
            #     lens_list = [torch.zeros_like(lens) for _ in range(dist.get_world_size())]
            #     dist.all_gather(lens_list, lens)
            #     lens_all = torch.cat(lens_list, dim=0)  # [B_world]
            # else:
            #     lens_all = lens
            # mask_all = torch.arange(T_max, device=audio_feats_all.device).unsqueeze(0) < lens_all.unsqueeze(1)  # [B_world, T_max]
            
            # # ===== 相似度（用 float32，避免 bf16 数值隐患）=====
            # sim_q2t = torch.matmul(audio_feats.float().unsqueeze(1), text_feat_all.float().unsqueeze(-1)).squeeze()  # [B, B_world, T_local]
            # sim_q2t = sim_q2t.masked_fill(~mask_local.unsqueeze(1), float('-inf'))
            # sim_i2t = sim_q2t.max(-1).values / self.temperature()  # [B, B_world]

            # sim_t2q = torch.matmul(text_feat.float().unsqueeze(1).unsqueeze(1), audio_feats_all.float().permute(0, 2, 1)).squeeze()  # [B, B_world, T_max]
            # sim_t2q = sim_t2q.masked_fill(~mask_all.unsqueeze(0), float('-inf'))
            # sim_t2i = sim_t2q.max(-1).values / self.temperature()  # [B, B_world]
            
            # # ===== 目标（单卡容错）=====
            # if dist.is_initialized():
            #     rank = dist.get_rank()
            #     bs = audio_feats.size(0)
            #     targets = torch.arange(rank * bs, rank * bs + bs, device=sim_i2t.device, dtype=torch.long)
            # else:
            #     targets = torch.arange(audio_feats.size(0), device=sim_i2t.device, dtype=torch.long)
            
            # # sim_q2t = torch.matmul(
            # #     audio_feats.float().unsqueeze(1), text_feat_all.unsqueeze(-1)
            # # ).squeeze()
            # # # [batch_size, batch_size*num_gpu, num_query_tokens]

            # # # image-text similarity: aggregate across all query tokens
            # # sim_i2t, _ = sim_q2t.max(-1)
            # # sim_i2t = sim_i2t / self.temperature()

            # # # text-query similarity: [batch_size, batch_size*num_gpu, num_query_tokens]
            # # sim_t2q = torch.matmul(
            # #     text_feat.unsqueeze(1).unsqueeze(1), audio_feats_all.permute(0, 2, 1)
            # # ).squeeze()

            # # # text-image similarity: aggregate across all query tokens
            # # sim_t2i, _ = sim_t2q.max(-1)
            # # sim_t2i = sim_t2i / self.temperature()  # [batch_size, batch_size*num_gpu]

            # # rank = dist.get_rank()
            # # bs = audio_feats.size(0)
            # # # targets = torch.linspace(rank * bs, rank * bs + bs - 1, bs, dtype=int).to(sim_i2t.device)
            # # targets = torch.arange(rank * bs, rank * bs + bs, device=sim_i2t.device, dtype=torch.long)
            
            # contrastive_loss = (
            #     F.cross_entropy(sim_i2t, targets, label_smoothing=0.1)
            #     + F.cross_entropy(sim_t2i, targets, label_smoothing=0.1)
            # ) / 2
                        
            # loss = ce_loss + 0.3 * contrastive_loss
            

        # return CausalLMOutputWithPast(
        #    loss=loss,
        #    logits=outputs["audio_features"],
        # )

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            loss_asr=loss_asr,
            ce_loss=ce_loss,
            contrastive_loss=contrastive_loss,
            uni_reg=uni_reg,
            contrastive_temperature=self.temperature.exp(),
            # contrastive_temperature=self.temperature,            
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        **kwargs,
    ):
        # If we have cache: let's slice `input_ids` through `cache_position`, to keep only the unprocessed tokens
        # Exception 1: when passing input_embeds, input_ids may be missing entries
        # Exception 2: some generation methods do special slicing of input_ids, so we don't need to do it here
        if past_key_values is not None:
            if inputs_embeds is not None:  # Exception 1
                input_ids = input_ids[:, -cache_position.shape[0] :]
            elif input_ids.shape[1] != cache_position.shape[0]:  # Default case (the "else", a no op, is Exception 2)
                input_ids = input_ids[:, cache_position]

        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1] :]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and cache_position[0] == 0:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids.contiguous()}  # `contiguous()` needed for compilation use cases

        model_inputs.update(
            {
                "position_ids": position_ids,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
                "attention_mask": attention_mask,
            }
        )
        model_inputs.update({"audios": kwargs["audios"]} if "audios" in kwargs.keys() else {})
        return model_inputs


AutoConfig.register("ACLlama", ACLlamaConfig)
AutoModelForCausalLM.register(ACLlamaConfig, ACLlamaForCausalLM)
