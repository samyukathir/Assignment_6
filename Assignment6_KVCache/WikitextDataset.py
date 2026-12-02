import torch
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer
from transformers import AutoTokenizer
from tqdm import tqdm
import os
from DeviceConfig import DEVICE

TOKENIZE_CHUNK = 10000  # lines tokenized per call to the (fast) tokenizer

class WikitextDataset(Dataset):
    def __init__(self, tokenizer, file_path, dataset_type, seq_len=1024):
        cache_path = "data/dataset_" + dataset_type + "_cache.dat"
        if os.path.isfile(cache_path):
            all_tokens = torch.load(cache_path)  # all tokens
        else:
            # regenerate the data for entire dataset
            # read all word tokens, then break them into seq_len
            with open(file_path, "r", encoding="utf-8") as f:
                all_lines = f.readlines()
            # Same tokens as the handout's
            #   convert_tokens_to_ids(tokenize(line.strip(' ').replace('\n', '[SEP]').replace('<unk>', '[UNK]')))
            # but lines are tokenized in chunks and each chunk is stored as a tensor right away.
            # A single Python list of ~120M ints for the train split does not fit in 8 GB of RAM.
            chunks = []
            for s in tqdm(range(0, len(all_lines), TOKENIZE_CHUNK), desc="tokenizing " + dataset_type):
                lines = [line.strip(' ').replace('\n', '[SEP]').replace('<unk>', '[UNK]')
                         for line in all_lines[s: s + TOKENIZE_CHUNK]]
                ids = tokenizer(lines, add_special_tokens=False)["input_ids"]
                chunks.append(torch.tensor([index for line in ids for index in line], dtype=torch.long))
            del all_lines
            all_tokens = torch.cat(chunks)
            torch.save(all_tokens, cache_path)
        num_sequences = (all_tokens.size(0) // (seq_len+1)) * (seq_len+1)
        self.data = all_tokens.narrow(0, 0, num_sequences).view(-1, (seq_len+1))

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        tokens = self.data[idx]
        return tokens.to(DEVICE)  # handout uses .cuda(); DEVICE is cuda, mps or cpu
