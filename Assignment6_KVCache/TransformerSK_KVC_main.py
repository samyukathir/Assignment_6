import os
import sys
# run from the project folder so the relative data/ and checkpoint/ paths work,
# and add the models folder to the search path
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "models"))

import random
import tqdm
import numpy as np
import time
import math
import argparse

import torch
import torch.optim as optim
from AutoRegressiveWrapper_KVC import AutoRegressiveWrapper_KVC
from TransformerSK_KVC import TransformerSK_KVC
from DeviceConfig import DEVICE
import Utils
from transformers import AutoTokenizer  # pip install transformers

# ------constants------------
NUM_BATCHES = int(1e5)
# handout values (batch 8, accumulate 2) on a CUDA GPU; on a Mac (8 GB) use batch 4 with
# 4 accumulation steps -> same effective batch of 16 sequences per optimizer step
BATCH_SIZE = 8 if DEVICE.type == 'cuda' else 4
GRADIENT_ACCUMULATE_EVERY = 2 if DEVICE.type == 'cuda' else 4
LEARNING_RATE = 3e-4
VALIDATE_EVERY  = 1000
GENERATE_EVERY  = 1000
GENERATE_LENGTH = 128
SEQ_LENGTH = 512
RESUME_TRAINING = False  # set to false to start training from beginning (or pass --resume)
CHECKPOINT_PATH = "checkpoint/GPT_SK_model.pt"
#---------------------------

tokenizer = AutoTokenizer.from_pretrained("bert-base-cased", truncation=True, max_length=1024)

# following commented functions are for character level modeling----------
#def decode_token(token): # convert token to character
#    return str(chr(max(32, token)))

#def decode_tokens(tokens): # convert sequence of characters to tokens
#    return ''.join(list(map(decode_token, tokens)))
#------------------------------------------------------------------------

def decode_tokens(tokens): # convert token to character - for word level modeling
    return tokenizer.decode(tokens.tolist())

def count_parameters(model): # count number of trainable parameters in the model
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def configure_optimizers(mymodel):
    """
    This long function is unfortunately doing something very simple and is being very defensive:
    We are separating out all parameters of the model into two buckets: those that will experience
    weight decay for regularization and those that won't (biases, and layernorm/embedding weights).
    We are then returning the PyTorch optimizer object.
    """
    # separate out all parameters to those that will and won't experience regularizing weight decay
    decay = set()
    no_decay = set()
    whitelist_weight_modules = (torch.nn.Linear, )
    blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.Embedding)
    for mn, m in mymodel.named_modules():
        for pn, p in m.named_parameters():
            fpn = '%s.%s' % (mn, pn) if mn else pn # full param name
            # random note: because named_modules and named_parameters are recursive
            # we will see the same tensors p many many times. but doing it this way
            # allows us to know which parent module any tensor p belongs to...
            if pn.endswith('bias'):
                # all biases will not be decayed
                no_decay.add(fpn)
            elif pn.endswith('weight') and isinstance(m, whitelist_weight_modules):
                # weights of whitelist modules will be weight decayed
                decay.add(fpn)
            elif pn.endswith('weight') and isinstance(m, blacklist_weight_modules):
                # weights of blacklist modules will NOT be weight decayed
                no_decay.add(fpn)

    # validate that we considered every parameter
    param_dict = {pn: p for pn, p in mymodel.named_parameters()}
    inter_params = decay & no_decay
    union_params = decay | no_decay
    assert len(inter_params) == 0, "parameters %s made it into both decay/no_decay sets!" % (str(inter_params), )
    assert len(param_dict.keys() - union_params) == 0, "parameters %s were not separated into either decay/no_decay set!" \
                                                % (str(param_dict.keys() - union_params), )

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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_batches', type=int, default=NUM_BATCHES)
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--grad_accum', type=int, default=GRADIENT_ACCUMULATE_EVERY)
    parser.add_argument('--validate_every', type=int, default=VALIDATE_EVERY)
    parser.add_argument('--val_count', type=int, default=None,
                        help='validation batches per check; the handout uses 1000, default here is one full pass '
                             'over the validation set (the loader repeats the same data, so the average is the same)')
    parser.add_argument('--resume', action='store_true', default=RESUME_TRAINING, help='continue from the checkpoint')
    args = parser.parse_args()

    best_perplexity = 2000
    print("device = ", DEVICE, " batch size = ", args.batch_size, " grad accumulation = ", args.grad_accum,
          " seq length = ", SEQ_LENGTH)
    simple_model = TransformerSK_KVC(
        dim = 512, # embedding
        num_unique_tokens = 28996, # for bert-base_cased for wikitext-103,
                                   # it should be 256 for character level modeling
        num_layers = 8,
        heads = 8,
        max_seq_len = SEQ_LENGTH+100, # 100 added to test generate function not causing error
    ).to(DEVICE)

    model = AutoRegressiveWrapper_KVC(simple_model)
    model.to(DEVICE)
    pcount = count_parameters(model)
    print("count of parameters in the model = ", pcount/1e6, " million")

    train_loader, val_loader, test_loader, val_dataset = Utils.get_loaders_wikitext_103(tokenizer, SEQ_LENGTH, args.batch_size)
    val_count = args.val_count if args.val_count is not None else math.ceil(len(val_dataset) / args.batch_size)
    optim = configure_optimizers(model)

    # --------training---------
    if not args.resume:
        start = 0
    else:
        checkpoint_data = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint_data['state_dict'])
        optim.load_state_dict(checkpoint_data['optimizer'])
        start = checkpoint_data['epoch'] + 1
        best_perplexity = checkpoint_data.get('perplexity', best_perplexity)
        print(f'resuming after iteration {checkpoint_data["epoch"]}, best perplexity so far {best_perplexity}')

    for i in tqdm.tqdm(range(start, args.num_batches), mininterval = 10., desc = 'training'):
        model.train()
        total_loss = 0
        for __ in range(args.grad_accum):
            loss = model(next(train_loader))
            (loss / args.grad_accum).backward()   # average the accumulated gradients
        if (i%100 == 0):
            print(f'training loss: {loss.item()} -- iteration = {i}')

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        optim.zero_grad()

        if i % args.validate_every == 0:
            perplexity, bpc = compute_test_perplexity(model, val_loader, val_count)
            if perplexity < best_perplexity:
                best_perplexity = perplexity
                # ---------save the latest model---------
                print("----------saving model-----------------, best perplexity=", best_perplexity)
                checkpoint_data = {
                'epoch': i,
                'state_dict': model.state_dict(),
                'optimizer': optim.state_dict(),
                'perplexity': perplexity
                }
                torch.save(checkpoint_data, CHECKPOINT_PATH)
            # revert model to training mode
            model.train()

        if i % GENERATE_EVERY == 0:
            model.eval()
            inp = random.choice(val_dataset)[:-1]
            input_start_sequence = decode_tokens(inp)
            print("----------start input------------------")
            print(f'%s \n\n', (input_start_sequence))
            print("----------end of start input-----------")
            t0 = time.time()
            sample = model.generate(inp, GENERATE_LENGTH)
            if DEVICE.type == 'mps':
                torch.mps.synchronize()
            elif DEVICE.type == 'cuda':
                torch.cuda.synchronize()
            gen_time = time.time() - t0
            output_str = decode_tokens(sample)
            print("----------generated output-------------")
            print(output_str)
            print(f"----------end generated output--------- ({len(sample)} tokens in {gen_time:.2f} s with KV cache)")

if __name__ == "__main__":
    sys.exit(int(main() or 0))
