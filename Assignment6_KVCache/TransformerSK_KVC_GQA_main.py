import os
import sys
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "models"))

import random
import tqdm
import numpy as np
import math
import argparse

import torch
import torch.optim as optim
from AutoRegressiveWrapper_KVC import AutoRegressiveWrapper_KVC
#from TransformerSK_KVC import TransformerSK_KVC
from TransformerSK_KVC_GQA import TransformerSK_KVC_GQA
from DeviceConfig import DEVICE
import Utils
from transformers import AutoTokenizer  # pip install transformers

# ------constants------------
NUM_BATCHES = int(1e4)   # use 1e5 for full training, 1e4 when fine tuning GQA model
BATCH_SIZE = 8 if DEVICE.type == 'cuda' else 4
GRADIENT_ACCUMULATE_EVERY = 2 if DEVICE.type == 'cuda' else 4
LEARNING_RATE = 3e-4
VALIDATE_EVERY  = 1000
GENERATE_EVERY  = 1000
GENERATE_LENGTH = 128
SEQ_LENGTH = 512
RESUME_TRAINING = False  # resume fine tuning of the GQA model (or pass --resume)
TEST_MODEL = True        # for testing a trained model - perplexity and generation
TARGET_KV_HEADS = 2      # set desired GQA KV heads: 8 = MHA, 4 or 2 = GQA, 1 = multi-query (MQA)
MHA_CHECKPOINT_PATH = "checkpoint/GPT_SK_model.pt"   # regular trained model (TransformerSK_KVC_main.py)
#---------------------------

def gqa_checkpoint_path(kv_heads):  # one file per kv-head setting so 1, 2 and 4 do not overwrite each other
    return f"checkpoint/GPT_SK_model_GQA{kv_heads}.pt"

tokenizer = AutoTokenizer.from_pretrained("bert-base-cased", truncation=True, max_length=1024)

def decode_tokens(tokens): # convert token to character - for word level modeling
    return tokenizer.decode(tokens.tolist())

def count_parameters(model): # count number of trainable parameters in the model
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def configure_optimizers(mymodel):
    # separate out all parameters to those that will and won't experience regularizing weight decay
    decay = set()
    no_decay = set()
    whitelist_weight_modules = (torch.nn.Linear, )
    blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.Embedding)
    for mn, m in mymodel.named_modules():
        for pn, p in m.named_parameters():
            fpn = '%s.%s' % (mn, pn) if mn else pn # full param name
            if pn.endswith('bias'):
                no_decay.add(fpn)
            elif pn.endswith('weight') and isinstance(m, whitelist_weight_modules):
                decay.add(fpn)
            elif pn.endswith('weight') and isinstance(m, blacklist_weight_modules):
                no_decay.add(fpn)

    # validate that we considered every parameter
    param_dict = {pn: p for pn, p in mymodel.named_parameters()}
    inter_params = decay & no_decay
    union_params = decay | no_decay
    assert len(inter_params) == 0, "parameters %s made it into both decay/no_decay sets!" % (str(inter_params), )
    assert len(param_dict.keys() - union_params) == 0, "parameters %s were not separated into either decay/no_decay set!" % (str(param_dict.keys() - union_params), )

    # create the pytorch optimizer object
    optim_groups = [
        {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": 0.1},
        {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(optim_groups, lr=LEARNING_RATE, betas=(0.9,0.95))
    return optimizer

def compute_test_perplexity(model, test_loader, num_batches=200):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            if i >= num_batches:
                break
            loss = model(batch)
            total_loss += loss.item()
            total_tokens += 1  # or accumulate actual sequence lengths if variable

    avg_loss = total_loss / num_batches
    perplexity = math.exp(avg_loss)
    bpc = avg_loss / math.log(2)  # Base-2 bits per token/character depending on tokenization
    print(f"Perplexity: {perplexity:.4f} Bits Per Character: {bpc:.4f} Average Loss: {avg_loss:.4f} Evaluated Batches: {num_batches} ")
    return perplexity, bpc

def convert_mha_checkpoint_to_gqa(mha_state_dict, num_mha_heads=8, num_gqa_heads=2, dim=512):
    """
    converts MHA state_dict to GQA via Ainslie et al. (2023) mean-pooling,
    matches keys like 'model.layers.0.mhsa.to_qkv.weight'
    """
    gqa_state_dict = mha_state_dict.copy()
    dim_head = dim // num_mha_heads         # e.g., 64
    q_chunk_size = num_mha_heads * dim_head   # e.g., 512
    kv_chunk_size = num_mha_heads * dim_head  # e.g., 512
    factor = num_mha_heads // num_gqa_heads   # e.g., 8 / 2 = 4

    for key, param in mha_state_dict.items():
        if "to_qkv.weight" in key:
            qkv_weight = param.data
            # ensure the source weight is standard MHA shape [3*dim, dim] = [1536, 512]
            assert qkv_weight.shape[0] == 3 * q_chunk_size, f"Expected MHA out_features={3 * q_chunk_size}, got {qkv_weight.shape[0]}"

            # slice Q, K, V i.e., obtain Q, K, V from combined (3xdim)xdim matrix
            # (rows are ordered (k h d) by the rearrange in MHSelfAttention_KVC: all Q, then all K, then all V)
            q_weight = qkv_weight[:q_chunk_size, :]  # first part of 1536 is Qw
            k_weight = qkv_weight[q_chunk_size : q_chunk_size + kv_chunk_size, :]
            v_weight = qkv_weight[q_chunk_size + kv_chunk_size :, :] # last is Vw

            # mean-pool K and V across the group factor
            def mean_pool_kv(w):
                # shape: [512, 512] -> [num_gqa_heads, factor, dim_head, dim] -> [2, 4, 64, 512]
                w_reshaped = w.view(num_gqa_heads, factor, dim_head, dim)
                # mean pool across group factor (dim=1) -> [2, 64, 512]
                w_pooled = w_reshaped.mean(dim=1)
                # flatten to GQA KV size -> e.g., [128, 512]
                return w_pooled.reshape(num_gqa_heads * dim_head, dim)

            new_k_weight = mean_pool_kv(k_weight)
            new_v_weight = mean_pool_kv(v_weight)

            # concatenate into new GQA shape: [512 + 128 + 128, 512] = [768, 512]
            new_qkv_weight = torch.cat([q_weight, new_k_weight, new_v_weight], dim=0)
            gqa_state_dict[key] = new_qkv_weight
    return gqa_state_dict

def build_model(num_kv_heads=None):
    net = TransformerSK_KVC_GQA(
        dim = 512, # embedding
        num_unique_tokens = 28996, # for bert-base_cased for wikitext-103
        num_layers = 8,
        heads = 8,
        num_kv_heads = num_kv_heads,  # None = regular multi-head attention
        max_seq_len = SEQ_LENGTH + 100, # 100 added to test generate function not causing error
    ).to(DEVICE)
    return AutoRegressiveWrapper_KVC(net).to(DEVICE)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--kv_heads', type=int, default=TARGET_KV_HEADS, help='8 = MHA, 4/2 = GQA, 1 = MQA')
    parser.add_argument('--num_batches', type=int, default=NUM_BATCHES, help='fine tuning iterations')
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--grad_accum', type=int, default=GRADIENT_ACCUMULATE_EVERY)
    parser.add_argument('--validate_every', type=int, default=VALIDATE_EVERY)
    parser.add_argument('--val_count', type=int, default=None,
                        help='validation batches per check (handout: 1000; default: one full pass over the validation set)')
    parser.add_argument('--test_only', action='store_true',
                        help='only measure perplexity of the MHA model and of the converted GQA model, no fine tuning '
                             '(the handout\'s "uncomment return" option)')
    parser.add_argument('--resume', action='store_true', default=RESUME_TRAINING, help='resume GQA fine tuning')
    args = parser.parse_args()
    target_kv_heads = args.kv_heads

    best_perplexity = 2000
    model = build_model()  # model trained without GQA
    pcount = count_parameters(model)
    print("device = ", DEVICE, " batch size = ", args.batch_size, " grad accumulation = ", args.grad_accum)
    print("count of parameters in the model = ", pcount/1e6, " million")

    train_loader, val_loader, test_loader, val_dataset = Utils.get_loaders_wikitext_103(tokenizer, SEQ_LENGTH, args.batch_size)
    val_count = args.val_count if args.val_count is not None else math.ceil(len(val_dataset) / args.batch_size)
    optim = configure_optimizers(model)

    if TEST_MODEL == True:
        checkpoint_data = torch.load(MHA_CHECKPOINT_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint_data['state_dict'])
        print("----- original multi-head model (8 kv heads) -----")
        perplexity, bpc = compute_test_perplexity(model, val_loader, val_count)

        model = build_model(num_kv_heads=target_kv_heads)  # GQA capable model

        # convert MHA checkpoint weights to GQA via mean-pooling
        converted_state_dict = convert_mha_checkpoint_to_gqa(
            checkpoint_data['state_dict'],
            num_mha_heads=8,
            num_gqa_heads=target_kv_heads,
            dim=512
        )
        # load with strict=True and capture return value to ensure zero missing/unexpected keys
        load_info = model.load_state_dict(converted_state_dict, strict=True)
        print("Load Info (should show empty lists):", load_info)

        #optim.load_state_dict(checkpoint_data['optimizer'])  # should not load old optim
        # very important, do not use optim from checkpoint - it does not train as the model has different parameters now
        optim = configure_optimizers(model) # new optim

        pcount = count_parameters(model)
        print(f"count of parameters in GQA model (KV heads={target_kv_heads}) = {pcount/1e6:.6f} million")

        print(f"----- converted model, {target_kv_heads} kv heads, before fine tuning -----")
        perplexity, bpc = compute_test_perplexity(model, val_loader, val_count)

        if args.test_only:
            return

    if not args.resume:
        start = 0
    else:
        # the handout reloads checkpoint/GPT_AM_model.pt here, which is the MHA model and does not fit
        # a GQA model; resume from this kv-head setting's own fine tuning checkpoint instead
        checkpoint_data = torch.load(gqa_checkpoint_path(target_kv_heads), map_location=DEVICE)
        model.load_state_dict(checkpoint_data['state_dict'])
        optim.load_state_dict(checkpoint_data['optimizer'])
        start = checkpoint_data['epoch'] + 1
        best_perplexity = checkpoint_data.get('perplexity', best_perplexity)

    for i in tqdm.tqdm(range(start, args.num_batches), mininterval = 10., desc = 'training'):
        model.train()
        total_loss = 0
        for __ in range(args.grad_accum):
            loss = model(next(train_loader))
            (loss / args.grad_accum).backward()
        if (i%100 == 0):
            print(f'training loss: {loss.item()} -- iteration = {i}')

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        optim.zero_grad()

        # validate at the last iteration too, so the final fine tuned perplexity is always reported
        if i % args.validate_every == 0 or i == args.num_batches - 1:
            perplexity, bpc = compute_test_perplexity(model, val_loader, val_count)
            if perplexity < best_perplexity:
                best_perplexity = perplexity
                # ---------save the latest model---------
                print("----------saving model-----------------, best perplexity=", best_perplexity)
                checkpoint_data = {
                'epoch': i,
                'state_dict': model.state_dict(),
                'optimizer': optim.state_dict(),
                'perplexity': perplexity,
                'num_kv_heads': target_kv_heads
                }
                torch.save(checkpoint_data, gqa_checkpoint_path(target_kv_heads))
            # revert model to training mode
            model.train()

        if i % GENERATE_EVERY == 0:
            model.eval()
            inp = random.choice(val_dataset)[:-1]
            input_start_sequence = decode_tokens(inp)
            print("----------start input------------------")
            print(f'%s \n\n', (input_start_sequence))
            print("----------end of start input-----------")
            sample = model.generate(inp, GENERATE_LENGTH)
            output_str = decode_tokens(sample)
            print("----------generated output-------------")
            print(output_str)
            print("----------end generated output---------")

    print(f"best fine tuned perplexity with {target_kv_heads} kv heads: {best_perplexity:.4f}")

if __name__ == "__main__":
    sys.exit(int(main() or 0))
