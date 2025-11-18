import os
import torch
import transformers
from transformers import T5ForConditionalGeneration, T5Config
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
import wandb
import logging 

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

def setup_wandb(args):
    # Implement this if you wish to use wandb in your experiments
    pass

def initialize_model(args):
    '''
    Helper function to initialize the model. You should be either finetuning
    the pretrained model associated with the 'google-t5/t5-small' checkpoint
    or training a T5 model initialized with the 'google-t5/t5-small' config
    from scratch.
    '''
    model_name = 'google-t5/t5-small'
    
    if args.finetune:
        # Load the pretrained model for fine-tuning
        logger.info(f"Initializing model from pretrained checkpoint: {model_name}")
        model = T5ForConditionalGeneration.from_pretrained(model_name)

        # Freeze the encoder parameters if requested
        if args.freeze_encoder:
            logger.info("--- FREEZING ENCODER PARAMETERS ---")
            logger.info("--- Only the decoder and lm_head will be trained. ---")
            for param in model.encoder.parameters():
                param.requires_grad = False     
    else:
        # Load just the configuration and initialize from scratch
        logger.info(f"Initializing model from scratch with config: {model_name}")
        config = T5Config.from_pretrained(model_name)
        model = T5ForConditionalGeneration(config)
    
    model.to(DEVICE)
    return model

def save_model(checkpoint_dir, model, best):
    """
    Saves the model's state dictionary to a checkpoint file.
    
    Args:
        checkpoint_dir (str): The directory to save the checkpoint in.
        model (torch.nn.Module): The model to save.
        best (bool): If True, save as 'best_model.pt', else 'latest_model.pt'.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    filename = "best_model.pt" if best else "latest_model.pt"
    save_path = os.path.join(checkpoint_dir, filename)
    torch.save(model.state_dict(), save_path)


def load_model_from_checkpoint(args, best):
    """
    Loads a model's state dictionary from a checkpoint file.
    
    Args:
        args (argparse.Namespace): Must contain 'checkpoint_dir' and 'finetune' args.
        best (bool): If True, load 'best_model.pt', else 'latest_model.pt'.
    
    Returns:
        torch.nn.Module: The loaded model.
    """
    model = initialize_model(args)
    
    filename = "best_model.pt" if best else "latest_model.pt"
    load_path = os.path.join(args.checkpoint_dir, filename)
    
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"No checkpoint found at {load_path}")
    logger.info(f"Loading model checkpoint from {load_path}")

    # Load the state dict and map it to the correct device
    state_dict = torch.load(load_path, map_location=DEVICE)
    
    # Load the state dict into the model
    model.load_state_dict(state_dict)
    return model

def initialize_optimizer_and_scheduler(args, model, epoch_length):
    optimizer = initialize_optimizer(args, model)
    scheduler = initialize_scheduler(args, optimizer, epoch_length)
    return optimizer, scheduler

def initialize_optimizer(args, model):

    # 1. Identify parameters that should have weight decay
    decay_parameters_set = set(get_parameter_names(model, ALL_LAYERNORM_LAYERS))
    decay_parameters_set = {name for name in decay_parameters_set if "bias" not in name}

    params_with_decay = []
    params_without_decay = []

    # 2. Single pass over all named parameters
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue  # Skip parameters that are frozen
        
        if n in decay_parameters_set:
            params_with_decay.append(p)
        else:
            params_without_decay.append(p)

    optimizer_grouped_parameters = [
        {
            "params": params_with_decay,
            "weight_decay": args.weight_decay,
        },
        {
            "params": params_without_decay,
            "weight_decay": 0.0,
        },
    ]

    if args.optimizer_type == "AdamW":
        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters, lr=args.learning_rate, eps=1e-8, betas=(0.9, 0.999)
        )
    else:
        raise ValueError(f"Optimizer type {args.optimizer_type} not recognized.")

    return optimizer
        
def initialize_scheduler(args, optimizer, epoch_length):
    num_training_steps = epoch_length * args.max_n_epochs
    num_warmup_steps = epoch_length * args.num_warmup_epochs

    if args.scheduler_type == "none":
        return None
    elif args.scheduler_type == "cosine":
        return transformers.get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    elif args.scheduler_type == "linear":
        return transformers.get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    else:
        raise NotImplementedError

def get_parameter_names(model, forbidden_layer_types):
    result = []
    for name, child in model.named_children():
        result += [
            f"{name}.{n}"
            for n in get_parameter_names(child, forbidden_layer_types)
            if not isinstance(child, tuple(forbidden_layer_types))
        ]
    result += list(model._parameters.keys())
    return result