import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle
import numpy as np

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0
BOS_IDX = 0 # T5 uses pad_token_id as decoder_start_token_id

def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def calculate_and_print_stats(split, nl_lines, sql_lines, tokenizer):
    """
    Calculates and prints the statistics for Table 1 and Table 2
    for the Q4 written report.
    """
    if split not in ['train', 'dev']:
        return

    print(f"\n--- Calculating Statistics for {split} split ---")
    
    # Table 1: Before any pre-processing
    print("\nTable 1: Data statistics before any pre-processing")
    nl_word_lengths = [len(nltk.word_tokenize(line)) for line in nl_lines]
    sql_word_lengths = [len(nltk.word_tokenize(line)) for line in sql_lines]
    
    nl_vocab = Counter()
    for line in nl_lines:
        nl_vocab.update(nltk.word_tokenize(line))
        
    sql_vocab = Counter()
    for line in sql_lines:
        sql_vocab.update(nltk.word_tokenize(line))

    print(f"  Number of examples: {len(nl_lines)}")
    print(f"  Mean sentence length (words): {np.mean(nl_word_lengths):.2f}")
    print(f"  Mean SQL query length (words): {np.mean(sql_word_lengths):.2f}")
    print(f"  Vocabulary size (natural language): {len(nl_vocab)}")
    print(f"  Vocabulary size (SQL): {len(sql_vocab)}")

    # Table 2: After pre-processing (Tokenization)
    print("\nTable 2: Data statistics after pre-processing")
    prefix = "translate English to SQL: "
    prefixed_nl_lines = [prefix + line for line in nl_lines]
    
    tokenized_nl = tokenizer(prefixed_nl_lines, padding=False, truncation=True, max_length=512)
    tokenized_sql = tokenizer(sql_lines, padding=False, truncation=True, max_length=512)

    nl_token_lengths = [len(ids) for ids in tokenized_nl['input_ids']]
    sql_token_lengths = [len(ids) for ids in tokenized_sql['input_ids']]

    # Calculate unique tokens used in NL
    nl_token_vocab = set()
    for ids in tokenized_nl['input_ids']:
        nl_token_vocab.update(ids)
        
    # Calculate unique tokens used in SQL
    sql_token_vocab = set()
    for ids in tokenized_sql['input_ids']:
        sql_token_vocab.update(ids)
        
    # Calculate the union (total unique tokens in the dataset)
    combined_token_vocab = nl_token_vocab.union(sql_token_vocab)

    print(f"  Model name: google-t5/t5-small")
    print(f"  Mean sentence length (tokens): {np.mean(nl_token_lengths):.2f}")
    print(f"  Mean SQL query length (tokens): {np.mean(sql_token_lengths):.2f}")
    print(f"  Unique tokens used (natural language): {len(nl_token_vocab)}")
    print(f"  Unique tokens used (SQL): {len(sql_token_vocab)}")
    print(f"  Unique tokens used (total, in dataset): {len(combined_token_vocab)}")
    print(f"  Total tokenizer vocabulary size: {tokenizer.vocab_size}")
    
    print("--- End of Statistics ---")


class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        '''
        Skeleton for the class for performing data processing for the T5 model.
        '''
        self.data_folder = data_folder
        self.split = split
        self.tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
        
        global PAD_IDX, BOS_IDX
        PAD_IDX = self.tokenizer.pad_token_id
        BOS_IDX = self.tokenizer.pad_token_id 

        # Load raw text data
        nl_path = os.path.join(data_folder, f"{split}.nl")
        self.nl_lines = load_lines(nl_path)
        
        self.sql_lines = None
        if split != 'test':
            sql_path = os.path.join(data_folder, f"{split}.sql")
            self.sql_lines = load_lines(sql_path)
            assert len(self.nl_lines) == len(self.sql_lines), "NL and SQL files must have the same number of lines"

        # Calculate stats for the report (only for train/dev)
        calculate_and_print_stats(split, self.nl_lines, self.sql_lines, self.tokenizer)
        
        # Tokenize and store data
        self.process_data()


    def process_data(self):
        """Tokenizes and stores the loaded data."""
        self.encoder_input_ids = []
        self.encoder_attention_masks = []
        self.decoder_input_ids = []
        self.decoder_target_ids = []

        # Add prefix for T5 task
        prefix = "translate English to SQL: "
        prefixed_nl_lines = [prefix + line for line in self.nl_lines]
        
        tokenized_nl = self.tokenizer(prefixed_nl_lines, padding=False, truncation=True, max_length=512)

        if self.split != 'test':
            tokenized_sql = self.tokenizer(self.sql_lines, padding=False, truncation=True, max_length=512)
            
            for i in range(len(self.nl_lines)):
                self.encoder_input_ids.append(torch.tensor(tokenized_nl['input_ids'][i]))
                self.encoder_attention_masks.append(torch.tensor(tokenized_nl['attention_mask'][i]))
                
                # Decoder target IDs (labels)
                sql_target_ids = tokenized_sql['input_ids'][i]
                self.decoder_target_ids.append(torch.tensor(sql_target_ids))

                # Decoder input IDs
                decoder_input = [BOS_IDX] + sql_target_ids[:-1]
                self.decoder_input_ids.append(torch.tensor(decoder_input))
        else:
            # test set
            for i in range(len(self.nl_lines)):
                self.encoder_input_ids.append(torch.tensor(tokenized_nl['input_ids'][i]))
                self.encoder_attention_masks.append(torch.tensor(tokenized_nl['attention_mask'][i]))
    
    def __len__(self):
        return len(self.encoder_input_ids)

    def __getitem__(self, idx):
        if self.split == 'test':
            return (
                self.encoder_input_ids[idx],
                self.encoder_attention_masks[idx]
            )
        else:
            return (
                self.encoder_input_ids[idx],
                self.encoder_attention_masks[idx],
                self.decoder_input_ids[idx],
                self.decoder_target_ids[idx]
            )

def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation.
    '''
    encoder_ids = [item[0] for item in batch]
    encoder_mask = [item[1] for item in batch]
    decoder_inputs = [item[2] for item in batch]
    decoder_targets = [item[3] for item in batch]

    encoder_ids_padded = pad_sequence(encoder_ids, batch_first=True, padding_value=PAD_IDX)
    encoder_mask_padded = pad_sequence(encoder_mask, batch_first=True, padding_value=0)
    decoder_inputs_padded = pad_sequence(decoder_inputs, batch_first=True, padding_value=PAD_IDX)
    decoder_targets_padded = pad_sequence(decoder_targets, batch_first=True, padding_value=PAD_IDX)

    batch_size = len(batch)
    initial_decoder_inputs = torch.full((batch_size, 1), BOS_IDX, dtype=torch.long)

    return (
        encoder_ids_padded,
        encoder_mask_padded,
        decoder_inputs_padded,
        decoder_targets_padded,
        initial_decoder_inputs
    )

def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.
    '''
    encoder_ids = [item[0] for item in batch]
    encoder_mask = [item[1] for item in batch]

    encoder_ids_padded = pad_sequence(encoder_ids, batch_first=True, padding_value=PAD_IDX)
    encoder_mask_padded = pad_sequence(encoder_mask, batch_first=True, padding_value=0)

    batch_size = len(batch)
    initial_decoder_inputs = torch.full((batch_size, 1), BOS_IDX, dtype=torch.long)

    return (
        encoder_ids_padded,
        encoder_mask_padded,
        initial_decoder_inputs
    )

def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn, num_workers=0)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    
    return train_loader, dev_loader, test_loader

def load_prompting_data(data_folder):
    train_x = load_lines(os.path.join(data_folder, 'train.nl'))
    train_y = load_lines(os.path.join(data_folder, 'train.sql'))
    dev_x = load_lines(os.path.join(data_folder, 'dev.nl'))
    dev_y = load_lines(os.path.join(data_folder, 'dev.sql'))
    test_x = load_lines(os.path.join(data_folder, 'test.nl'))
    
    return train_x, train_y, dev_x, dev_y, test_x