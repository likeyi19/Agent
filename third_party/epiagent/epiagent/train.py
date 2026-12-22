import os
import torch
import logging
from typing import Literal
import numpy as np
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import LambdaLR, _LRScheduler
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score


class NoamLR(_LRScheduler):
    """Original EpiAgent data imputation schedule (EpiAgent issue #12)."""

    def __init__(self, optimizer, warmup_steps):
        self.warmup_steps = warmup_steps
        super().__init__(optimizer)

    def get_lr(self):
        step = max(1, self.last_epoch)
        scale = (
            self.warmup_steps ** 0.5
            * min(step ** (-0.5), step * self.warmup_steps ** (-1.5))
        )
        return [base_lr * scale for base_lr in self.base_lrs]


def fine_tune_epiagent_for_UFE(
    model,
    train_dataloader,
    num_steps=200000,
    save_dir='../model/fine_tune/UFE/demo_dataset/',
    device=None,
    learning_rate=5e-5,
    save_steps=20000,
    log_steps=500,
    warmup_steps=10000,
    is_logging=True,
    optimizer_fused=None,
    scheduler: Literal['LambdaLR', 'NoamLR'] = 'LambdaLR',
    resume_checkpoint: str = None,
    warm_start: bool = False,
    extra_steps: int = None,
):
    """
    Fine-tunes a pre-trained EpiAgent model using the provided DataLoader for unsupervised feature extraction.

    Args:
        model (nn.Module): The pre-trained EpiAgent model to be fine-tuned.
        train_dataloader (DataLoader): DataLoader for the fine-tuning dataset.
        num_steps (int): Number of steps to train (default is 200000).
        save_dir (str): Directory to save the fine-tuned model checkpoints (default is '../model/fine_tune/UFE/demo_dataset/').
        device (torch.device): The device to run the training on (default is 'cuda' if available).
        learning_rate (float): Learning rate for the optimizer (default is 5e-5).
        save_steps (int): Save the model every `save_steps` steps (default is 20000).
        log_steps (int): Log training details every `log_steps` steps (default is 500).
        warmup_steps (int): Number of warm-up steps for the learning rate scheduler (default is 10000).
        is_logging (bool): Whether to log and display training details (default is True).
        scheduler: Learning rate scheduler for this training task (default is LambdaLR).
    
    Returns:
        nn.Module: The fine-tuned EpiAgent model.
     """

    # Ensure the save directory exists
    os.makedirs(save_dir, exist_ok=True)
    print(f"Model directory created at: {save_dir}")

    # Set device to 'cuda' if available
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # Set up logging if required
    if is_logging:
        log_file_path = os.path.join(save_dir, "log.txt")
        logging.basicConfig(
            filename=log_file_path,
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        # Add a StreamHandler to output logs to console
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        logging.getLogger('').addHandler(console)

    # Initialize optimizer and learning rate scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, fused=optimizer_fused)
    if scheduler == 'NoamLR':
        lr_scheduler = NoamLR(optimizer, warmup_steps)
    elif scheduler == 'LambdaLR':
        def noam_scheduler(step):
            return min((step+1)**-0.5, (step+1)*(warmup_steps**-1.5))

        lr_scheduler = LambdaLR(optimizer, lr_lambda=noam_scheduler)
    else:
        raise ValueError('Select LambdaLR or NoamLR for scheduler.')

    initial_lrs = [group['lr'] for group in optimizer.param_groups]
    iteration_lrs = None
    if is_logging:
        logging.info('Scheduler: %s, configured learning rate: %s, warmup steps: %s, initial optimizer LRs: %s',
                     scheduler, learning_rate, warmup_steps, initial_lrs)

    # Initialize gradient scaler for mixed precision training
    scaler = GradScaler()

    # Training variables
    skipped_updates = 0
    observer = getattr(model, '_iteration_observer', None)
    finish_requested = getattr(model, '_finish_requested', lambda done: False)
    finish = False
    global_step = 0
    steps_in_epoch = len(train_dataloader)
    model.train()

    history = getattr(model, '_history_observer', None)
    collect = is_logging or history is not None
    window_steps = 0
    if collect:
        total_cca_loss = 0.0
        total_sr_loss = 0.0
        step_cca_loss = 0.0
        step_sr_loss = 0.0
        cell_ccre_accessibility_list = []
        predicted_ccre_accessibility_list = []

    num_epochs = (num_steps + len(train_dataloader) - 1) // len(train_dataloader)
    # Training loop
    state = getattr(model, '_agent_resume', None)
    if (resume_checkpoint is not None or warm_start or extra_steps is not None) and (state is None or not state.parent):
        raise ValueError('Resume requires a Session-authorized training state')
    if state is not None:
        counters = state.begin(train_dataloader, num_steps, save_steps,
            dict(model=model, optimizer=optimizer, scheduler=lr_scheduler, scaler=scaler),
            dict(task='UFE', learning_rate=learning_rate, warmup_steps=warmup_steps, device=str(device),
                 optimizer_fused=optimizer_fused))
        if counters.get('window'):
            (window_steps, step_cca_loss, step_sr_loss,
             cell_ccre_accessibility_list, predicted_ccre_accessibility_list) = counters['window']
        global_step = state.step
        skipped_updates = counters.get('skips', 0)
    if observer is not None:
        observer(global_step, num_steps, global_step-skipped_updates)
    for epoch in range((global_step-1)//steps_in_epoch if global_step else 0, num_epochs):
        for step, batch in enumerate(state.batches() if state else train_dataloader):
            if global_step >= num_steps:
                break
            optimizer.zero_grad()

            # Move data to the appropriate device
            cell_input_ids = batch[0].to(device)
            signals = batch[1].to(device)
            ex_cell_ccre_ids_for_CCA = [item.to(device) for item in batch[2]]
            ex_cell_ccre_accessibility_for_CCA = batch[3].to(device)

            with autocast():
                # Forward pass through the model
                outputs = model(
                    input_ids=cell_input_ids,
                    return_transformer_output=True,
                    calculate_rlm_loss=False,
                    calculate_cca_loss=True,
                    calculate_sr_loss=True,
                    ex_cell_ccre_ids=ex_cell_ccre_ids_for_CCA,
                    ex_cell_ccre_accessibility=ex_cell_ccre_accessibility_for_CCA,
                    signals=signals,
                    **({"perturbation_ids": batch[4].to(device)} if len(batch) == 5 else {})
                )

                # Retrieve losses and outputs
                cca_loss = outputs['cca_loss']
                sr_loss = outputs['sr_loss']
                predicted_ccre_accessibility = outputs['predicted_cca_accessibility']

                # Total loss is the sum of CCA loss and SR loss
                loss = cca_loss + sr_loss

            # Backpropagation with mixed precision
            scaler.scale(loss).backward()
            previous_scale = scaler.get_scale()
            iteration_lrs = [group['lr'] for group in optimizer.param_groups]
            scaler.step(optimizer)
            scaler.update()
            skipped_updates += int(scaler.get_scale() < previous_scale)
            lr_scheduler.step()

            global_step += 1
            finish = finish_requested(global_step)
            due = collect and global_step % log_steps == 0
            report = due or (history is not None and (finish or global_step == num_steps))
            if collect:
                window_steps += 1
                cca_value = cca_loss.item() if is_logging else cca_loss.detach()
                step_cca_loss = step_cca_loss + cca_value
                sr_value = sr_loss.item() if is_logging else sr_loss.detach()
                step_sr_loss = step_sr_loss + sr_value
                if report:
                    avg_cca_loss = float(step_cca_loss) / window_steps
                    avg_sr_loss = float(step_sr_loss) / window_steps
                    avg_total_loss = avg_cca_loss + avg_sr_loss

            if is_logging:
                total_cca_loss += cca_value
                total_sr_loss += sr_value
                # Collect accessibility labels and predictions (limit to 10,000 for efficiency)
                if len(cell_ccre_accessibility_list) < 10000:
                    cell_ccre_accessibility_list.extend(
                        ex_cell_ccre_accessibility_for_CCA.cpu().numpy().tolist()
                    )
                    predicted_ccre_accessibility_list.extend(predicted_ccre_accessibility)

                # Log training details every `log_steps` steps
                if due:
                    logging.info(
                        f"Epoch [{epoch + 1}/{num_epochs}], Step [{step + 1}/{steps_in_epoch}], "
                        f"Total Loss: {avg_total_loss:.4f}, CCA Loss: {avg_cca_loss:.4f}, "
                        f"SR Loss: {avg_sr_loss:.4f}, Optimizer LRs for this iteration: {iteration_lrs}"
                    )
                    
                    def _calculate_metrics(true_labels, predicted_scores):
                        """
                        Calculates performance metrics for the Cell-cCRE Alignment (CCA) task.
                    
                        Args:
                            true_labels (list): True accessibility labels (0 or 1).
                            predicted_scores (list): Predicted accessibility scores.
                    
                        Returns:
                            tuple: Positive accuracy, Negative accuracy, AUROC, AUPRC.
                        """
                        true_labels = np.array(true_labels)
                        predicted_scores = np.array(predicted_scores)
                    
                        # Positive samples (accessible cCREs)
                        ps_indices = true_labels > 0
                        # Negative samples (inaccessible cCREs)
                        ns_indices = true_labels == 0
                    
                        # Compute accuracies
                        ps_acc = np.sum(predicted_scores[ps_indices] > 0) / np.sum(ps_indices)
                        ns_acc = np.sum(predicted_scores[ns_indices] < 0) / np.sum(ns_indices)
                    
                        # Compute AUROC and AUPRC
                        auroc = roc_auc_score(true_labels, predicted_scores)
                        auprc = average_precision_score(true_labels, predicted_scores)
                    
                        return ps_acc, ns_acc, auroc, auprc
                    
                    # Calculate model performance metrics
                    ps_acc, ns_acc, auroc, auprc = _calculate_metrics(
                        cell_ccre_accessibility_list,
                        predicted_ccre_accessibility_list
                    )
                    logging.info(
                        f"CCA Metrics - Positive Acc: {ps_acc:.4f}, Negative Acc: {ns_acc:.4f}, "
                        f"AUROC: {auroc:.4f}, AUPRC: {auprc:.4f}"
                    )

                    # Reset metric samples
                    cell_ccre_accessibility_list = []
                    predicted_ccre_accessibility_list = []

            if report:
                if history is not None:
                    measured = is_logging and due
                    history(global_step, epoch + 1, avg_total_loss, iteration_lrs[0],
                        cca_loss=avg_cca_loss, sr_loss=avg_sr_loss,
                        cca_pos_acc=ps_acc if measured else None, cca_neg_acc=ns_acc if measured else None,
                        auroc=auroc if measured else None, auprc=auprc if measured else None,
                        window_steps=window_steps, lr_timing='iteration')
                window_steps = 0
                step_cca_loss = step_sr_loss = 0.0
            if observer is not None:
                observer(global_step, num_steps, global_step-skipped_updates)

            # Save the model checkpoint every `save_steps` steps
            if state is not None:
                window = (window_steps, step_cca_loss, step_sr_loss,
                          cell_ccre_accessibility_list, predicted_ccre_accessibility_list) if window_steps else None
                state.complete(global_step, dict(window=window, skips=skipped_updates))
            elif (global_step % save_steps) == 0:
                checkpoint_path = os.path.join(save_dir, f"checkpoint_step_{global_step}.pth")
                torch.save(model.state_dict(), checkpoint_path)
                if is_logging:
                    logging.info(f"Model checkpoint saved at step {global_step} to {checkpoint_path}")
            if finish:
                break

        # End of epoch logging
        if is_logging:
            epoch_total_loss = total_cca_loss + total_sr_loss
            logging.info(
                f"End of Epoch {epoch + 1}/{num_epochs}, Total Loss: {epoch_total_loss:.4f}, "
                f"CCA Loss: {total_cca_loss:.4f}, SR Loss: {total_sr_loss:.4f}"
            )
            # Reset epoch losses
            total_cca_loss = 0.0
            total_sr_loss = 0.0
        if finish:
            break

    model.training_observations = dict(executed_iterations=global_step, **getattr(model, "_training_completion", {}),
        optimizer_updates=global_step - skipped_updates, amp_skipped_updates=skipped_updates)
    final_lrs = [group['lr'] for group in optimizer.param_groups]
    model._agent_training_config = dict(
        scheduler=scheduler, learning_rate=learning_rate, warmup_steps=warmup_steps,
        log_steps=log_steps, save_steps=save_steps, num_steps=num_steps,
        optimizer_fused=optimizer_fused, initial_optimizer_learning_rates=initial_lrs,
        last_iteration_optimizer_learning_rates=iteration_lrs, final_optimizer_learning_rates=final_lrs,
    )
    if is_logging:
        logging.info('Last iteration optimizer LRs: %s, optimizer LRs after final scheduler step: %s',
                     iteration_lrs, final_lrs)
    return model



def fine_tune_epiagent_for_SCA(
    model,
    train_dataloader,
    num_steps=100000,
    save_dir='../model/fine_tune/SCA/demo_dataset/',
    device=None,
    learning_rate=5e-5,
    save_steps=20000,
    log_steps=500,
    warmup_steps=10000,
    is_logging=True,
    optimizer_fused=None,
    resume_checkpoint: str = None,
    warm_start: bool = False,
    extra_steps: int = None,
):
    """
    Fine-tunes a pre-trained supervised EpiAgent model for Supervised Cell Type Annotation (SCA).

    Args:
        model (nn.Module): The pre-trained supervised EpiAgent model to be fine-tuned.
        train_dataloader (DataLoader): DataLoader for the training dataset.
        num_steps (int): Total number of training steps (default is 200000).
        save_dir (str): Directory to save the fine-tuned model checkpoints (default is '../model/fine_tune/SCA/demo_dataset/').
        device (torch.device): The device to run the training on (default is 'cuda' if available).
        learning_rate (float): Learning rate for the optimizer (default is 5e-5).
        save_steps (int): Save the model every `save_steps` steps (default is 20000).
        log_steps (int): Log training details every `log_steps` steps (default is 500).
        warmup_steps (int): Number of warm-up steps for the learning rate scheduler (default is 10000).
        is_logging (bool): Whether to log and display training details (default is True).

    Returns:
        nn.Module: The fine-tuned supervised EpiAgent model.
    """

    # Ensure the save directory exists
    os.makedirs(save_dir, exist_ok=True)
    print(f"Model directory created at: {save_dir}")

    # Set device to 'cuda' if available
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # Set up logging if required
    if is_logging:
        log_file_path = os.path.join(save_dir, "log.txt")
        logging.basicConfig(
            filename=log_file_path,
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        # Add a StreamHandler to output logs to console
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        logging.getLogger('').addHandler(console)

    # Initialize optimizer and learning rate scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, fused=optimizer_fused)

    # Define a Noam learning rate scheduler
    def noam_scheduler(step):
        return min((step + 1) ** -0.5, (step + 1) * (warmup_steps ** -1.5))

    scheduler = LambdaLR(optimizer, lr_lambda=noam_scheduler)

    # Initialize gradient scaler for mixed precision training
    scaler = GradScaler()

    # Training variables
    observer = getattr(model, '_iteration_observer', None)
    finish_requested = getattr(model, '_finish_requested', lambda done: False)
    finish = False
    global_step = 0
    skipped_updates = 0
    if num_steps and not len(train_dataloader):
        raise ValueError("Training requires at least one batch")
    total_steps = num_steps
    model.train()

    history = getattr(model, '_history_observer', None)
    collect = is_logging or history is not None
    window_steps = 0
    if collect:
        step_classification_loss = 0.0
        cell_type_labels_list = []
        predicted_cell_type_list = []

    # Training loop
    state = getattr(model, '_agent_resume', None)
    if (resume_checkpoint is not None or warm_start or extra_steps is not None) and (state is None or not state.parent):
        raise ValueError('Resume requires a Session-authorized training state')
    if state is not None:
        counters = state.begin(train_dataloader, num_steps, save_steps,
            dict(model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler),
            dict(task='SCA', learning_rate=learning_rate, warmup_steps=warmup_steps, device=str(device),
                 optimizer_fused=optimizer_fused))
        if counters.get('window'):
            (window_steps, step_classification_loss,
             cell_type_labels_list, predicted_cell_type_list) = counters['window']
        global_step = state.step
        skipped_updates = counters.get('skips', 0)
    if observer is not None:
        observer(global_step, num_steps, global_step-skipped_updates)
    while not finish and global_step < total_steps:
        for batch in (state.batches() if state else train_dataloader):
            if global_step >= total_steps:
                break  # Exit loop if we've reached the desired number of steps

            optimizer.zero_grad()

            # Move data to the appropriate device
            cell_input_ids = batch[0].to(device)
            cell_type_labels = batch[1].to(device)

            with autocast():
                # Forward pass through the model
                # For supervised EpiAgent, assume the model outputs predictions and loss directly
                predicted_logits, classification_loss = model(
                    input_ids=cell_input_ids,
                    need_cell_embeddings=False,
                    calculate_loss=True,
                    target=cell_type_labels
                )

            # Backpropagation with mixed precision
            scaler.scale(classification_loss).backward()
            previous_scale = scaler.get_scale()
            iteration_lr = optimizer.param_groups[0]['lr']
            scaler.step(optimizer)
            scaler.update()
            skipped_updates += int(scaler.get_scale() < previous_scale)
            scheduler.step()

            global_step += 1
            finish = finish_requested(global_step)
            due = collect and global_step % log_steps == 0
            report = due or (history is not None and (finish or global_step == num_steps))
            if collect:
                window_steps += 1
                step_classification_loss += classification_loss.item()
                if report:
                    avg_classification_loss = float(step_classification_loss) / window_steps

            if is_logging:
                # Collect true labels and predicted labels
                cell_type_labels_list.extend(cell_type_labels.cpu().numpy().tolist())
                # Obtain predicted class indices
                _, predicted_classes = torch.max(predicted_logits, dim=1)
                predicted_cell_type_list.extend(predicted_classes.cpu().numpy().tolist())

                # Log training details every `log_steps` steps
                if due:
                    # Calculate performance metrics
                    classification_acc, classification_kappa, classification_macro_f1 = _calculate_classification_metrics(
                        cell_type_labels_list,
                        predicted_cell_type_list
                    )

                    logging.info(
                        f"Step [{global_step}/{total_steps}], "
                        f"Classification Loss: {avg_classification_loss:.4f}, "
                        f"Accuracy: {classification_acc:.4f}, "
                        f"Cohen's Kappa: {classification_kappa:.4f}, "
                        f"Macro F1: {classification_macro_f1:.4f}"
                    )

                    # Reset metric samples
                    cell_type_labels_list = []
                    predicted_cell_type_list = []

            if report:
                if history is not None:
                    measured = is_logging and due
                    history(global_step, (global_step - 1) // len(train_dataloader) + 1, avg_classification_loss, iteration_lr,
                        classification_loss=avg_classification_loss,
                        acc=classification_acc if measured else None, kappa=classification_kappa if measured else None,
                        macro_f1=classification_macro_f1 if measured else None,
                        window_steps=window_steps, lr_timing='iteration')
                window_steps = 0
                step_classification_loss = 0.0
            if observer is not None:
                observer(global_step, num_steps, global_step-skipped_updates)

            # Save the model checkpoint every `save_steps` steps
            if state is not None:
                window = (window_steps, step_classification_loss,
                          cell_type_labels_list, predicted_cell_type_list) if window_steps else None
                state.complete(global_step, dict(window=window, skips=skipped_updates))
            elif (global_step % save_steps) == 0:
                checkpoint_path = os.path.join(save_dir, f"checkpoint_step_{global_step}.pth")
                torch.save(model.state_dict(), checkpoint_path)
                if is_logging:
                    logging.info(f"Model checkpoint saved at step {global_step} to {checkpoint_path}")
            if finish:
                break

    model.training_observations = dict(executed_iterations=global_step, **getattr(model, "_training_completion", {}),
        optimizer_updates=global_step - skipped_updates, amp_skipped_updates=skipped_updates)
    return model

def _calculate_classification_metrics(true_labels, predicted_labels):
    """
    Calculates performance metrics for classification tasks.

    Args:
        true_labels (list): True cell type labels.
        predicted_labels (list): Predicted cell type labels.

    Returns:
        tuple: Accuracy, Cohen's Kappa, Macro F1 score.
    """
    # Convert lists to numpy arrays
    true_labels = np.array(true_labels)
    predicted_labels = np.array(predicted_labels)

    # Calculate metrics
    acc = accuracy_score(true_labels, predicted_labels)
    kappa = cohen_kappa_score(true_labels, predicted_labels)
    macro_f1 = f1_score(true_labels, predicted_labels, average='macro')

    return acc, kappa, macro_f1
    

def _seed_osp(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fine_tune_epiagent_for_OSP(
    model,
    classifier_model,
    train_dataloader,
    num_steps=500000,
    save_dir='../model/fine_tune/OSP/demo_dataset/',
    device=None,
    learning_rate=4e-5,
    save_steps=20000,
    log_steps=500,
    warmup_steps=30000,
    is_logging=True,
    optimizer_fused=None,
    seed=None,
    resume_checkpoint: str = None,
    warm_start: bool = False,
    extra_steps: int = None,
):
    """
    Fine-tunes a pre-trained EpiAgent model for the task of cellular response prediction under 
    Out-of-Sample Stimulated Perturbation (OSP). In addition to optimizing the Cell-cCRE Alignment (CCA)
    and Signal Reconstruction (SR) losses, a classifier model is employed to encourage the separation of
    cell embeddings corresponding to pre-perturbation cells and those mapped to the post-perturbation state using additive PER
    conditioning. The classification loss contributes with a weight of 0.01 to the
    overall loss to pull the mapped embeddings closer to the post-perturbation distribution while pushing 
    apart those of the pre-perturbation cells.
    
    Args:
        model (nn.Module): The pre-trained EpiAgent model to be fine-tuned.
        classifier_model (nn.Module): A classifier model that computes classification loss and outputs predictions
            based on cell embeddings. It must support a forward pass with parameters (input, calculate_loss, target).
        train_dataloader (DataLoader): DataLoader for the fine-tuning dataset. Each batch should return a tuple:
            (padded_cells_batch, signals_batch, classification_labels_batch, ex_cell_ccre_ids_for_CCA_batch, 
             ex_cell_ccre_accessibility_for_CCA_batch).
        num_steps (int): Total number of training steps (default is 500000).
        save_dir (str): Directory to save model checkpoints (default is '../model/fine_tune/OSP/demo_dataset/').
        device (torch.device): Device to run training on (defaults to 'cuda' if available).
        learning_rate (float): Learning rate for the optimizer (default is 5e-5).
        save_steps (int): Save a model checkpoint every `save_steps` steps (default is 20000).
        log_steps (int): Log training details every `log_steps` steps (default is 500).
        warmup_steps (int): Number of warm-up steps for the learning rate scheduler (default is 10000).
        is_logging (bool): Whether to log training details (default is True).
    
    Returns:
        nn.Module: The fine-tuned EpiAgent model.
    """

    if seed is not None:
        _seed_osp(seed)
    # Ensure the save directory exists.
    os.makedirs(save_dir, exist_ok=True)
    print(f"Model directory created at: {save_dir}")

    # Set device to 'cuda' if available and not provided.
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Move both the EpiAgent model and the classifier model to the specified device.
    model.to(device)
    classifier_model.to(device)
    
    # Set up logging if required.
    if is_logging:
        log_file_path = os.path.join(save_dir, "log.txt")
        logging.basicConfig(
            filename=log_file_path,
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        # Also output logs to console.
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        logging.getLogger('').addHandler(console)

    # Initialize the optimizer with parameters from both the main model and the classifier model.
    optimizer = torch.optim.AdamW(torch.nn.ModuleList([model, classifier_model]).parameters(),
                                  lr=learning_rate, fused=optimizer_fused)

    # Define a Noam-style learning rate scheduler.
    def noam_scheduler(step):
        return min((step+1)**-0.5, (step+1) * (warmup_steps**-1.5))
    scheduler = LambdaLR(optimizer, lr_lambda=noam_scheduler)

    # Initialize gradient scaler for mixed precision training.
    scaler = GradScaler()

    # Training variables.
    observer = getattr(model, '_iteration_observer', None)
    finish_requested = getattr(model, '_finish_requested', lambda done: False)
    finish = False
    global_step = 0
    steps_in_epoch = len(train_dataloader)
    model.train()
    classifier_model.train()

    history = getattr(model, '_history_observer', None)
    collect = is_logging or history is not None
    window_steps = 0
    if collect:
        total_cca_loss = 0.0
        total_sr_loss = 0.0
        total_class_loss = 0.0
        step_cca_loss = 0.0
        step_sr_loss = 0.0
        step_class_loss = 0.0
        # Lists for collecting classification true and predicted labels.
        classification_true_labels = []
        classification_predicted_labels = []
        # Also lists to track accessibility labels for CCA (as before).
        cell_ccre_accessibility_list = []
        predicted_ccre_accessibility_list = []

    
    if isinstance(num_steps, bool) or not isinstance(num_steps, (int, np.integer)) or num_steps < 1 or not steps_in_epoch:
        raise ValueError("OSP training requires a positive step budget and a nonempty loader")
    skipped_updates = 0
    losses = []
    num_epochs = (num_steps + steps_in_epoch - 1) // steps_in_epoch
    # Training loop
    state = getattr(model, '_agent_resume', None)
    if (resume_checkpoint is not None or warm_start or extra_steps is not None) and (state is None or not state.parent):
        raise ValueError('Resume requires a Session-authorized training state')
    if state is not None:
        counters = state.begin(train_dataloader, num_steps, save_steps,
            dict(model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, classifier=classifier_model),
            dict(task='OSP', learning_rate=learning_rate, warmup_steps=warmup_steps, device=str(device),
                 optimizer_fused=optimizer_fused))
        if counters.get('window'):
            (window_steps, step_cca_loss, step_sr_loss, step_class_loss,
             cell_ccre_accessibility_list, predicted_ccre_accessibility_list,
             classification_true_labels, classification_predicted_labels) = counters['window']
        global_step = state.step
        skipped_updates = counters.get('skips', 0)
        losses = counters.get('losses', [])
    if observer is not None:
        observer(global_step, num_steps, global_step-skipped_updates)
    for epoch in range((global_step-1)//steps_in_epoch if global_step else 0, num_epochs):
        for step, batch in enumerate(state.batches() if state else train_dataloader):
            optimizer.zero_grad()

            # Unpack the batch.
            # Batch returns: (padded_cells_batch, signals_batch, classification_labels_batch, ex_cell_ccre_ids_for_CCA_batch, ex_cell_ccre_accessibility_for_CCA_batch)
            cell_input_ids = batch[0].to(device)
            signals = batch[1].to(device)
            label_for_classification_batch = batch[2].to(device)
            ex_cell_ccre_ids_for_CCA = [item.to(device) for item in batch[3]]
            ex_cell_ccre_accessibility_for_CCA = batch[4].to(device)

            # Mixed precision forward pass.
            with autocast():
                # Forward pass through the EpiAgent model.
                outputs = model(
                    input_ids=cell_input_ids,
                    return_transformer_output=True,
                    calculate_rlm_loss=False,
                    calculate_cca_loss=True,
                    calculate_sr_loss=True,
                    ex_cell_ccre_ids=ex_cell_ccre_ids_for_CCA,
                    ex_cell_ccre_accessibility=ex_cell_ccre_accessibility_for_CCA,
                    condition_mask=batch[5].to(device),
                    signals=signals
                )

                # Retrieve CCA and SR losses from the model's output.
                cca_loss = outputs['cca_loss']
                sr_loss = outputs['sr_loss']

                # Forward pass through the classifier model.
                # We use the transformer outputs' [CLS] token (first token) as input for classification.
                # The classifier returns the predicted label distribution and the classification loss.
                predicted_label, loss_classification = classifier_model(
                    outputs['transformer_outputs'][:, 0, :],
                    calculate_loss=True,
                    target=label_for_classification_batch
                )
                # Retrieve the predicted class by taking the argmax.
                _, predicted_classes = torch.max(predicted_label, dim=1)

                # Combine losses: The total loss is the sum of CCA loss, SR loss, and 0.01 weighted classification loss.
                loss = cca_loss + sr_loss + 0.01 * loss_classification

            # Backpropagation using mixed precision.
            scaler.scale(loss).backward()
            previous_scale = scaler.get_scale()
            iteration_lr = optimizer.param_groups[0]['lr']
            scaler.step(optimizer)
            scaler.update()
            skipped_updates += int(scaler.get_scale() < previous_scale)
            scheduler.step()
            losses.append(dict(cca=cca_loss.item(), sr=sr_loss.item(), classification=loss_classification.item(), total=loss.item()))

            global_step += 1
            finish = finish_requested(global_step)
            due = collect and global_step % log_steps == 0
            report = due or (history is not None and (finish or global_step == num_steps))
            if collect:
                window_steps += 1
                cca_value = losses[-1]['cca']
                step_cca_loss += cca_value
                sr_value = losses[-1]['sr']
                step_sr_loss += sr_value
                class_value = losses[-1]['classification']
                step_class_loss += class_value
                if report:
                    avg_cca_loss = float(step_cca_loss) / window_steps
                    avg_sr_loss = float(step_sr_loss) / window_steps
                    avg_class_loss = float(step_class_loss) / window_steps
                    avg_total_loss = avg_cca_loss + avg_sr_loss + 0.01 * avg_class_loss

            if is_logging:
                total_cca_loss += cca_value
                total_sr_loss += sr_value
                total_class_loss += class_value
                # Collect accessibility labels (for CCA monitoring) with a limit for efficiency.
                predicted_ccre_accessibility = outputs['predicted_cca_accessibility']
                if len(cell_ccre_accessibility_list) < 10000:
                    cell_ccre_accessibility_list.extend(
                        ex_cell_ccre_accessibility_for_CCA.cpu().numpy().tolist()
                    )
                    predicted_ccre_accessibility_list.extend(predicted_ccre_accessibility)

                # Accumulate classification true and predicted labels.
                classification_true_labels.extend(label_for_classification_batch.cpu().numpy().tolist())
                classification_predicted_labels.extend(predicted_classes.cpu().numpy().tolist())

                # Log training details every 'log_steps' steps.
                if due:
                    # Calculate classification accuracy.
                    classification_true = np.array(classification_true_labels)
                    classification_pred = np.array(classification_predicted_labels)
                    classification_accuracy = np.mean(classification_true == classification_pred)

                    logging.info(
                        f"Epoch [{epoch + 1}/{num_epochs}], Step [{step + 1}/{steps_in_epoch}], "
                        f"Total Loss: {avg_total_loss:.4f}, CCA Loss: {avg_cca_loss:.4f}, "
                        f"SR Loss: {avg_sr_loss:.4f}, Class Loss: {avg_class_loss:.4f} (w=0.01), "
                        f"Classification Accuracy: {classification_accuracy:.4f}"
                    )

                    # Additional metrics for CCA task.
                    def _calculate_metrics(true_labels, predicted_scores):
                        """
                        Calculates performance metrics for the Cell-cCRE Alignment (CCA) task.
                    
                        Args:
                            true_labels (list): True accessibility labels (0 or 1).
                            predicted_scores (list): Predicted accessibility scores.
                    
                        Returns:
                            tuple: Positive accuracy, Negative accuracy, AUROC, AUPRC.
                        """
                        true_labels = np.array(true_labels)
                        predicted_scores = np.array(predicted_scores)
                    
                        ps_indices = true_labels > 0
                        ns_indices = true_labels == 0
                    
                        ps_acc = np.sum(predicted_scores[ps_indices] > 0) / np.sum(ps_indices) if np.sum(ps_indices) > 0 else 0
                        ns_acc = np.sum(predicted_scores[ns_indices] < 0) / np.sum(ns_indices) if np.sum(ns_indices) > 0 else 0
                    
                        auroc = roc_auc_score(true_labels, predicted_scores) if len(np.unique(true_labels)) > 1 else 0.0
                        auprc = average_precision_score(true_labels, predicted_scores) if len(np.unique(true_labels)) > 1 else 0.0
                    
                        return ps_acc, ns_acc, auroc, auprc
                    
                    ps_acc, ns_acc, auroc, auprc = _calculate_metrics(
                        cell_ccre_accessibility_list,
                        predicted_ccre_accessibility_list
                    )
                    logging.info(
                        f"CCA Metrics - Positive Acc: {ps_acc:.4f}, Negative Acc: {ns_acc:.4f}, "
                        f"AUROC: {auroc:.4f}, AUPRC: {auprc:.4f}"
                    )

                    # Reset metric samples.
                    cell_ccre_accessibility_list = []
                    predicted_ccre_accessibility_list = []
                    classification_true_labels = []
                    classification_predicted_labels = []

            if report:
                if history is not None:
                    measured = is_logging and due
                    history(global_step, epoch + 1, avg_total_loss, iteration_lr,
                        cca_loss=avg_cca_loss, sr_loss=avg_sr_loss, classification_loss=avg_class_loss,
                        acc=classification_accuracy if measured else None,
                        cca_pos_acc=ps_acc if measured else None, cca_neg_acc=ns_acc if measured else None,
                        auroc=auroc if measured else None, auprc=auprc if measured else None,
                        window_steps=window_steps, lr_timing='iteration')
                window_steps = 0
                step_cca_loss = step_sr_loss = step_class_loss = 0.0
            if observer is not None:
                observer(global_step, num_steps, global_step-skipped_updates)

            # Save a model checkpoint every 'save_steps' steps.
            if state is not None:
                window = (window_steps, step_cca_loss, step_sr_loss, step_class_loss,
                          cell_ccre_accessibility_list, predicted_ccre_accessibility_list,
                          classification_true_labels, classification_predicted_labels) if window_steps else None
                state.complete(global_step, dict(window=window, skips=skipped_updates, losses=losses))
            elif (global_step % save_steps) == 0 and global_step < num_steps:
                checkpoint_path = os.path.join(save_dir, f"checkpoint_step_{global_step}.pth")
                torch.save(model.state_dict(), checkpoint_path)
                if is_logging:
                    logging.info(f"Model checkpoint saved at step {global_step} to {checkpoint_path}")

            if finish or global_step == num_steps:
                break

        # End-of-epoch logging.
        if is_logging:
            epoch_total_loss = total_cca_loss + total_sr_loss + 0.01 * total_class_loss
            logging.info(
                f"End of Epoch {epoch + 1}/{num_epochs}, Total Loss: {epoch_total_loss:.4f}, "
                f"CCA Loss: {total_cca_loss:.4f}, SR Loss: {total_sr_loss:.4f}, "
                f"Class Loss: {total_class_loss:.4f}"
            )
            total_cca_loss = 0.0
            total_sr_loss = 0.0
            total_class_loss = 0.0

        if finish:
            break

    if not finish and global_step != num_steps:
        raise ValueError("OSP dataloader did not yield the requested number of iterations")
    import json
    model.training_observations = dict(executed_iterations=global_step, **getattr(model, "_training_completion", {}),
                                       optimizer_updates=global_step-skipped_updates,
                                       amp_skipped_updates=skipped_updates)
    saving = getattr(model, '_checkpoint_observer', None)
    if saving is not None:
        saving()
    if state is None or not state.split:
        torch.save(model.state_dict(), os.path.join(save_dir, "model.pth"))
        torch.save(classifier_model.state_dict(), os.path.join(save_dir, "classifier.pth"))
    with open(os.path.join(save_dir, "training_metrics.json"), "w") as report:
        json.dump(dict(losses=losses, **model.training_observations), report, allow_nan=False)
    return model


def fine_tune_epiagent_for_RDI(
    model,
    classifier_model,
    train_dataloader,
    num_steps=500000,
    save_dir='../model/fine_tune/RDI/demo_dataset/',
    device=None,
    learning_rate=4e-5,
    save_steps=20000,
    log_steps=500,
    warmup_steps=30000,
    is_logging=True,
    *, classifier_learning_rate=1e-5, weight_decay=0.01, optimizer_fused=None,
    resume_checkpoint: str = None,
    warm_start: bool = False,
    extra_steps: int = None,
):
    """
    Fine-tunes a pre-trained EpiAgent_BC model for the task of Reference Data Integration (RDI). 
    This function also uses a classifier model to separate embeddings corresponding to cells 
    from different batches by encouraging the model to push apart embeddings from different 
    batches and bring embeddings of the same batch closer together.
    
    Args:
        model (nn.Module): The pre-trained EpiAgent_BC model to be fine-tuned.
        classifier_model (nn.Module): A classifier model to enforce batch separation during training.
        train_dataloader (DataLoader): DataLoader for the fine-tuning dataset.
        num_steps (int): Total number of training steps (default is 500000).
        save_dir (str): Directory to save model checkpoints (default is '../model/fine_tune/RDI/demo_dataset/').
        device (torch.device): Device to run training on (defaults to 'cuda' if available).
        learning_rate (float): Learning rate for the optimizer (default is 4e-5).
        save_steps (int): Save a model checkpoint every `save_steps` steps (default is 20000).
        log_steps (int): Log training details every `log_steps` steps (default is 500).
        warmup_steps (int): Number of warm-up steps for the learning rate scheduler (default is 10000).
        is_logging (bool): Whether to log training details (default is True).
    
    Returns:
        nn.Module: The fine-tuned EpiAgent_BC model.
    """

    # Ensure the save directory exists
    os.makedirs(save_dir, exist_ok=True)
    print(f"Model directory created at: {save_dir}")

    # Set device to 'cuda' if available
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model.to(device)
    classifier_model.to(device)

    # Set up logging if required
    if is_logging:
        log_file_path = os.path.join(save_dir, "log.txt")
        logging.basicConfig(
            filename=log_file_path,
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        # Add a StreamHandler to output logs to console
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        logging.getLogger('').addHandler(console)

    # Initialize the optimizers
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay, fused=optimizer_fused)
    optimizer_classifier = torch.optim.AdamW(classifier_model.parameters(), lr=classifier_learning_rate,
                                             weight_decay=weight_decay, fused=optimizer_fused)

    # Define a Noam learning rate scheduler
    def noam_scheduler(step):
        return min((step+1)**-0.5, (step+1)*(warmup_steps**-1.5))
    scheduler = LambdaLR(optimizer, lr_lambda=noam_scheduler)

    # Initialize gradient scaler for mixed precision training
    scaler = GradScaler()

    # Training variables
    observer = getattr(model, '_iteration_observer', None)
    finish_requested = getattr(model, '_finish_requested', lambda done: False)
    finish = False
    global_step = 0
    steps_in_epoch = len(train_dataloader)
    model.train()
    classifier_model.train()

    history = getattr(model, '_history_observer', None)
    collect = is_logging or history is not None
    window_steps = 0
    if collect:
        total_cca_loss = 0.0
        total_sr_loss = 0.0
        total_class_loss = 0.0
        step_cca_loss = 0.0
        step_sr_loss = 0.0
        step_class_loss = 0.0
        # Lists for collecting classification true and predicted labels.
        classification_true_labels = []
        classification_predicted_labels = []
        # Also lists to track accessibility labels for CCA (as before).
        cell_ccre_accessibility_list = []
        predicted_ccre_accessibility_list = []

    if type(num_steps) is not int or num_steps < 1 or steps_in_epoch < 1:
        raise ValueError("A positive RDI iteration budget and nonempty DataLoader are required")
    num_epochs = (num_steps + steps_in_epoch - 1) // steps_in_epoch
    model_skips = classifier_skips = 0

    # Training loop
    state = getattr(model, '_agent_resume', None)
    if (resume_checkpoint is not None or warm_start or extra_steps is not None) and (state is None or not state.parent):
        raise ValueError('Resume requires a Session-authorized training state')
    if state is not None:
        counters = state.begin(train_dataloader, num_steps, save_steps,
            dict(model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, classifier=classifier_model, classifier_optimizer=optimizer_classifier),
            dict(task='RDI', learning_rate=learning_rate, warmup_steps=warmup_steps, device=str(device),
                 optimizer_fused=optimizer_fused, classifier_learning_rate=classifier_learning_rate, weight_decay=weight_decay))
        if counters.get('window'):
            (window_steps, step_cca_loss, step_sr_loss, step_class_loss,
             cell_ccre_accessibility_list, predicted_ccre_accessibility_list,
             classification_true_labels, classification_predicted_labels) = counters['window']
        global_step = state.step
        model_skips = counters.get('skips', 0)
        classifier_skips = counters.get('classifier_skips', 0)
    if observer is not None:
        observer(global_step, num_steps, global_step-model_skips)
    for epoch in range((global_step-1)//steps_in_epoch if global_step else 0, num_epochs):
        for step, batch in enumerate(state.batches() if state else train_dataloader):
            optimizer.zero_grad()
            optimizer_classifier.zero_grad()

            # Unpack the batch.
            # Batch returns: (padded_cells_batch, signals_batch, batch_ids_batch, ex_cell_ccre_ids_for_CCA_batch, ex_cell_ccre_accessibility_for_CCA_batch)
            cell_input_ids = batch[0].to(device)
            signals = batch[1].to(device)
            cell_batch_ids = batch[2].to(device)
            ex_cell_ccre_ids_for_CCA = [item.to(device) for item in batch[3]]
            ex_cell_ccre_accessibility_for_CCA = batch[4].to(device)
            
            set_requires_grad(model, False)
            set_requires_grad(classifier_model, True)
            # First forward pass: Only train classifier (model is frozen)
            with autocast():
                outputs = model(
                    input_ids=cell_input_ids,
                    batch_ids=cell_batch_ids,
                    return_transformer_output=True
                )
                
                # Classifier forward pass
                _, loss_classification = classifier_model(
                    outputs['transformer_outputs'][:, 0, :],
                    calculate_loss=True,
                    target=cell_batch_ids
                )
                # Backpropagate classification loss (only classifier is updated)
                scaler.scale(loss_classification).backward()
                previous_scale = scaler.get_scale()
                scaler.step(optimizer_classifier)
                scaler.update()
                classifier_skips += int(scaler.get_scale() < previous_scale)

            
            # Second forward pass: Train model (classifier is frozen)
            optimizer.zero_grad()
            optimizer_classifier.zero_grad()
            set_requires_grad(model, True)
            set_requires_grad(classifier_model, False)
            with autocast():
                # Forward pass through the EpiAgent model.
                outputs = model(
                    input_ids=cell_input_ids,
                    batch_ids=cell_batch_ids,
                    return_transformer_output=True,
                    calculate_rlm_loss=False,
                    calculate_cca_loss=True,
                    calculate_sr_loss=True,
                    ex_cell_ccre_ids=ex_cell_ccre_ids_for_CCA,
                    ex_cell_ccre_accessibility=ex_cell_ccre_accessibility_for_CCA,
                    signals=signals
                )

                # Retrieve CCA and SR losses
                cca_loss = outputs['cca_loss']
                sr_loss = outputs['sr_loss']

                # Classifier forward pass (we use the transformer outputs' [CLS] token as input)
                predicted_label, loss_classification = classifier_model(
                    outputs['transformer_outputs'][:, 0, :],
                    calculate_loss=True,
                    target=cell_batch_ids
                )

                # Retrieve predicted classes
                _, predicted_classes = torch.max(predicted_label, dim=1)

                # Combine losses: CCA loss, SR loss, and classification loss (with weight 0.1 for adversarial loss)
                loss = cca_loss + sr_loss - 0.1 * loss_classification

            # Backpropagation (now only model is updated)
            scaler.scale(loss).backward()
            previous_scale = scaler.get_scale()
            iteration_lr = optimizer.param_groups[0]['lr']
            scaler.step(optimizer)
            scaler.update()
            model_skips += int(scaler.get_scale() < previous_scale)
            scheduler.step()

            global_step += 1
            finish = finish_requested(global_step)
            due = collect and global_step % log_steps == 0
            report = due or (history is not None and (finish or global_step == num_steps))
            if collect:
                window_steps += 1
                cca_value = cca_loss.item()
                step_cca_loss += cca_value
                sr_value = sr_loss.item()
                step_sr_loss += sr_value
                class_value = loss_classification.item()
                step_class_loss += class_value
                if report:
                    avg_cca_loss = float(step_cca_loss) / window_steps
                    avg_sr_loss = float(step_sr_loss) / window_steps
                    avg_class_loss = float(step_class_loss) / window_steps
                    avg_total_loss = avg_cca_loss + avg_sr_loss - 0.1 * avg_class_loss

            if is_logging:
                total_cca_loss += cca_value
                total_sr_loss += sr_value
                total_class_loss += class_value
                # Collect accessibility labels (for CCA monitoring) with a limit for efficiency.
                predicted_ccre_accessibility = outputs['predicted_cca_accessibility']
                if len(cell_ccre_accessibility_list) < 10000:
                    cell_ccre_accessibility_list.extend(
                        ex_cell_ccre_accessibility_for_CCA.cpu().numpy().tolist()
                    )
                    predicted_ccre_accessibility_list.extend(predicted_ccre_accessibility)

                # Accumulate classification true and predicted labels.
                classification_true_labels.extend(cell_batch_ids.cpu().numpy().tolist())
                classification_predicted_labels.extend(predicted_classes.cpu().numpy().tolist())


                # Log training details every 'log_steps' steps.
                if due:
                    # Calculate classification accuracy.
                    classification_true = np.array(classification_true_labels)
                    classification_pred = np.array(classification_predicted_labels)
                    classification_accuracy = np.mean(classification_true == classification_pred)

                    logging.info(
                        f"Epoch [{epoch + 1}/{num_epochs}], Step [{step + 1}/{steps_in_epoch}], "
                        f"Total Loss: {avg_total_loss:.4f}, CCA Loss: {avg_cca_loss:.4f}, "
                        f"SR Loss: {avg_sr_loss:.4f}, Class Loss: {avg_class_loss:.4f} (w=0.1), "
                        f"Classification Accuracy: {classification_accuracy:.4f}"
                    )

                    # Additional metrics for CCA task.
                    def _calculate_metrics(true_labels, predicted_scores):
                        true_labels = np.array(true_labels)
                        predicted_scores = np.array(predicted_scores)
                        ps_indices = true_labels > 0
                        ns_indices = true_labels == 0

                        ps_acc = np.sum(predicted_scores[ps_indices] > 0) / np.sum(ps_indices) if np.sum(ps_indices) > 0 else 0
                        ns_acc = np.sum(predicted_scores[ns_indices] < 0) / np.sum(ns_indices) if np.sum(ns_indices) > 0 else 0
                        auroc = roc_auc_score(true_labels, predicted_scores) if len(np.unique(true_labels)) > 1 else 0.0
                        auprc = average_precision_score(true_labels, predicted_scores) if len(np.unique(true_labels)) > 1 else 0.0

                        return ps_acc, ns_acc, auroc, auprc

                    ps_acc, ns_acc, auroc, auprc = _calculate_metrics(
                        cell_ccre_accessibility_list,
                        predicted_ccre_accessibility_list
                    )
                    logging.info(
                        f"CCA Metrics - Positive Acc: {ps_acc:.4f}, Negative Acc: {ns_acc:.4f}, "
                        f"AUROC: {auroc:.4f}, AUPRC: {auprc:.4f}"
                    )

                    # Reset metric samples.
                    cell_ccre_accessibility_list = []
                    predicted_ccre_accessibility_list = []
                    classification_true_labels = []
                    classification_predicted_labels = []

            if report:
                if history is not None:
                    measured = is_logging and due
                    history(global_step, epoch + 1, avg_total_loss, iteration_lr,
                        cca_loss=avg_cca_loss, sr_loss=avg_sr_loss, classification_loss=avg_class_loss,
                        acc=classification_accuracy if measured else None, classifier_learning_rate=optimizer_classifier.param_groups[0]['lr'],
                        cca_pos_acc=ps_acc if measured else None, cca_neg_acc=ns_acc if measured else None,
                        auroc=auroc if measured else None, auprc=auprc if measured else None,
                        window_steps=window_steps, lr_timing='iteration')
                window_steps = 0
                step_cca_loss = step_sr_loss = step_class_loss = 0.0
            if observer is not None:
                observer(global_step, num_steps, global_step-model_skips)

            # Save model checkpoint
            if state is not None:
                window = (window_steps, step_cca_loss, step_sr_loss, step_class_loss,
                          cell_ccre_accessibility_list, predicted_ccre_accessibility_list,
                          classification_true_labels, classification_predicted_labels) if window_steps else None
                state.complete(global_step, dict(window=window, skips=model_skips, classifier_skips=classifier_skips))
            elif (global_step % save_steps) == 0:
                checkpoint_path = os.path.join(save_dir, f"checkpoint_step_{global_step}.pth")
                torch.save(model.state_dict(), checkpoint_path)
                logging.info(f"Model checkpoint saved at step {global_step} to {checkpoint_path}")

            if finish or global_step == num_steps:
                break

        # End of epoch logging
        if is_logging:
            epoch_total_loss = total_cca_loss + total_sr_loss - 0.1 * total_class_loss
            logging.info(
                f"End of Epoch {epoch + 1}/{num_epochs}, Total Loss: {epoch_total_loss:.4f}, "
                f"CCA Loss: {total_cca_loss:.4f}, SR Loss: {total_sr_loss:.4f}, "
                f"Class Loss: {total_class_loss:.4f}"
            )
            total_cca_loss = 0.0
            total_sr_loss = 0.0
            total_class_loss = 0.0

        if finish:
            break

    if not finish and global_step != num_steps:
        raise RuntimeError(f"RDI DataLoader supplied {global_step} of {num_steps} requested iterations")
    model.training_observations = dict(executed_iterations=global_step, **getattr(model, "_training_completion", {}),
                                       optimizer_updates=global_step-model_skips,
                                       amp_skipped_updates=model_skips, classifier_optimizer_updates=global_step-classifier_skips,
                                       classifier_amp_skipped_updates=classifier_skips)
    return model
def set_requires_grad(model, requires_grad):
    for param in model.parameters():
        param.requires_grad = requires_grad
