import os
import argparse
from tqdm import tqdm

import torch
import torch.nn as nn
import numpy as np
import wandb

from t5_utils import initialize_model, initialize_optimizer_and_scheduler, save_model, load_model_from_checkpoint, setup_wandb
# Import T5TokenizerFast for decoding
from transformers import GenerationConfig, T5TokenizerFast
from load_data import load_t5_data
from utils import compute_metrics, save_queries_and_records


DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
PAD_IDX = 0
MODEL_NAME = 'google-t5/t5-small'
MAX_NEW_TOKENS = 512
NUM_BEAMS = 4

def get_args():
    '''
    Arguments for training. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(description='T5 training loop')

    # Model hyperparameters
    parser.add_argument('--finetune', action='store_true', help="Whether to finetune T5 or not")
    parser.add_argument('--freeze_encoder', action='store_true',
                        help="If set, freezes encoder parameters and only trains the decoder.")
    
    # Training hyperparameters
    parser.add_argument('--optimizer_type', type=str, default="AdamW", choices=["AdamW"],
                        help="What optimizer to use")
    parser.add_argument('--learning_rate', type=float, default=1e-4,  # Lowered default LR for finetuning
                        help="What learning rate to use")
    parser.add_argument('--weight_decay', type=float, default=0.01, # Added default weight decay
                        help="What weight decay to use")

    parser.add_argument('--scheduler_type', type=str, default="cosine", choices=["none", "cosine", "linear"],
                        help="Whether to use a LR scheduler and what type to use if so")
    parser.add_argument('--num_warmup_epochs', type=int, default=1,
                        help="How many epochs to warm up the learning rate for if using a scheduler")
    parser.add_argument('--max_n_epochs', type=int, default=20,
                        help="How many epochs to train the model for")
    parser.add_argument('--patience_epochs', type=int, default=3,
                        help="If validation performance stops improving, how many epochs should we wait before stopping?")

    parser.add_argument('--use_wandb', action='store_true',
                        help="If set, we will use wandb to keep track of experiments")
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help="How should we name this experiment?")

    # Data hyperparameters
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--test_batch_size', type=int, default=16)

    args = parser.parse_args()
    return args

def get_experiment_paths(args, split='dev'):
    """Helper function to generate standardized paths for outputs."""
    model_type = 'ft' if args.finetune else 'scr'
    experiment_name = args.experiment_name
    
    gt_sql_path = os.path.join(f'data/{split}.sql')
    gt_record_path = os.path.join(f'records/ground_truth_{split}.pkl')
    model_sql_path = os.path.join(f'results/t5_{model_type}_{experiment_name}_{split}.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{experiment_name}_{split}.pkl')
    
    # Returns ground-truth paths and model-specific paths
    return gt_sql_path, gt_record_path, model_sql_path, model_record_path

def train(args, model, train_loader, dev_loader, optimizer, scheduler):
    best_f1 = -1
    epochs_since_improvement = 0

    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    os.makedirs(checkpoint_dir, exist_ok=True)
    args.checkpoint_dir = checkpoint_dir # Save for loading later
    
    gt_sql_path, gt_record_path, model_sql_path, model_record_path = get_experiment_paths(args, 'dev')
    
    for epoch in range(args.max_n_epochs):
        tr_loss = train_epoch(args, model, train_loader, optimizer, scheduler)
        print(f"Epoch {epoch}: Average train loss was {tr_loss}")

        eval_loss, record_f1, record_em, sql_em, error_rate = eval_epoch(args, model, dev_loader,
                                                                         gt_sql_path, model_sql_path,
                                                                         gt_record_path, model_record_path)
        print(f"Epoch {epoch}: Dev loss: {eval_loss}, Record F1: {record_f1}, Record EM: {record_em}, SQL EM: {sql_em}")
        print(f"Epoch {epoch}: {error_rate*100:.2f}% of the generated outputs led to SQL errors")

        if args.use_wandb:
            result_dict = {
                'train/loss' : tr_loss,
                'dev/loss' : eval_loss,
                'dev/record_f1' : record_f1,
                'dev/record_em' : record_em,
                'dev/sql_em' : sql_em,
                'dev/error_rate' : error_rate,
            }
            wandb.log(result_dict, step=epoch)

        if record_f1 > best_f1:
            print(f"New best F1: {record_f1}. Saving best model.")
            best_f1 = record_f1
            epochs_since_improvement = 0
            save_model(checkpoint_dir, model, best=True)
        else:
            epochs_since_improvement += 1
        
        # Save latest model
        save_model(checkpoint_dir, model, best=False)

        if epochs_since_improvement >= args.patience_epochs:
            print(f"No improvement in {args.patience_epochs} epochs. Early stopping.")
            break

def train_epoch(args, model, train_loader, optimizer, scheduler):
    model.train()
    total_loss = 0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)


    for encoder_input, encoder_mask, decoder_input, decoder_targets, _ in tqdm(train_loader, desc="Training"):
        optimizer.zero_grad()
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_input = decoder_input.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        logits = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=decoder_input,
        )['logits']

        # Calculate loss
        loss = criterion(logits.view(-1, logits.size(-1)), decoder_targets.view(-1))
        
        loss.backward()
        optimizer.step()
        if scheduler is not None: 
            scheduler.step()

        with torch.no_grad():
            # We calculate loss only on non-pad tokens
            num_tokens = (decoder_targets != PAD_IDX).sum().item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    if total_tokens == 0:
        return 0.0
    return total_loss / total_tokens
        
def eval_epoch(args, model, dev_loader, gt_sql_pth, model_sql_path, gt_record_path, model_record_path):
    '''
    Implementation for the evaluation loop.
    '''
    model.eval()
    total_loss = 0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    all_generated_queries = []
    
    tokenizer = T5TokenizerFast.from_pretrained(MODEL_NAME)

    with torch.no_grad():
        for encoder_input, encoder_mask, decoder_input, decoder_targets, initial_decoder_inputs in tqdm(dev_loader, desc="Evaluating"):
            encoder_input = encoder_input.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)
            decoder_input = decoder_input.to(DEVICE)
            decoder_targets = decoder_targets.to(DEVICE)

            # 1. Calculate Loss
            logits = model(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                decoder_input_ids=decoder_input,
            )['logits']
            
            loss = criterion(logits.view(-1, logits.size(-1)), decoder_targets.view(-1))
            
            num_tokens = (decoder_targets != PAD_IDX).sum().item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

            # 2. Perform Generation
            generated_ids = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=NUM_BEAMS,
            )
            
            # 3. Decode Queries
            generated_queries = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            all_generated_queries.extend(generated_queries)

    # 4. Save Queries and Compute Metrics
    save_queries_and_records(all_generated_queries, model_sql_path, model_record_path)

    # computes metrics by comparing the saved files
    sql_em, record_em, record_f1, model_error_msgs = compute_metrics(
        gt_sql_pth, model_sql_path, gt_record_path, model_record_path
    )
    
    # 5. Calculate Error Rate
    num_errors = sum(1 for msg in model_error_msgs if msg)
    error_rate = num_errors / len(all_generated_queries) if all_generated_queries else 0

    if total_tokens == 0:
        avg_loss = 0.0
    else:
        avg_loss = total_loss / total_tokens

    return avg_loss, record_f1, record_em, sql_em, error_rate
        
def test_inference(args, model, test_loader, model_sql_path, model_record_path):
    '''
    Implementation for test set inference.
    '''
    model.eval()
    all_generated_queries = []
    tokenizer = T5TokenizerFast.from_pretrained(MODEL_NAME)

    with torch.no_grad():
        for encoder_input, encoder_mask, initial_decoder_inputs in tqdm(test_loader, desc="Testing"):
            encoder_input = encoder_input.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)
            
            generated_ids = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=NUM_BEAMS,
            )
            
            generated_queries = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            all_generated_queries.extend(generated_queries)
            
    # Save the final queries and records
    print(f"Saving test predictions to {model_sql_path} and {model_record_path}")
    save_queries_and_records(all_generated_queries, model_sql_path, model_record_path)
    print("Test inference complete.")


def main():
    # Get key arguments
    args = get_args()
    if args.use_wandb:
        setup_wandb(args)

    # Load the data and the model
    train_loader, dev_loader, test_loader = load_t5_data(args.batch_size, args.test_batch_size)
    

    gt_sql_path, gt_record_path, _, _ = get_experiment_paths(args, 'dev')
    if not os.path.exists(gt_record_path):
        print("Creating ground truth dev records...")
        # We need the SQL path, which get_experiment_paths provides
        gt_queries = [line.strip() for line in open(gt_sql_path, 'r')]
        # Use the official gt_record_path, but a dummy sql_path for the save util
        dummy_sql_path = os.path.join('records', 'temp_dummy.sql')
        save_queries_and_records([], dummy_sql_path, gt_record_path, queries_to_execute=gt_queries)
        if os.path.exists(dummy_sql_path):
            os.remove(dummy_sql_path) # Clean up
        print("Ground truth dev records created.")

    model = initialize_model(args)
    optimizer, scheduler = initialize_optimizer_and_scheduler(args, model, len(train_loader))

    if args.freeze_encoder:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total params: {total_params}")
        print(f"Trainable params: {trainable_params} ({(100 * trainable_params / total_params):.2f}%)")

    # Train 
    train(args, model, train_loader, dev_loader, optimizer, scheduler)

    # Evaluate
    print("Loading best model for final evaluation...")
    model = load_model_from_checkpoint(args, best=True)
    model.eval()
    
    # Dev set final evaluation
    print("Running final evaluation on dev set...")
    gt_sql_path, gt_record_path, model_sql_path, model_record_path = get_experiment_paths(args, 'dev')
    
    dev_loss, dev_record_f1, dev_record_em, dev_sql_em, dev_error_rate = eval_epoch(args, model, dev_loader,
                                                                                    gt_sql_path, model_sql_path,
                                                                                    gt_record_path, model_record_path)
    print("--- Final Dev Set Results ---")
    print(f"Loss: {dev_loss:.4f}, Record F1: {dev_record_f1:.4f}, Record EM: {dev_record_em:.4f}, SQL EM: {dev_sql_em:.4f}")
    print(f"Dev set error rate: {dev_error_rate*100:.2f}% of generated outputs led to SQL errors")

    # Test set inference
    print("Running inference on test set...")

    # Note: Test set has no ground truth, but the helper creates the output paths
    _, _, model_sql_path, model_record_path = get_experiment_paths(args, 'test')
    
    test_inference(args, model, test_loader, model_sql_path, model_record_path)
    
    print("--- Script Finished ---")

if __name__ == "__main__":
    main()