import csv
import os
import time
import json
import shutil
import torch
import utils
import logging
from collections import defaultdict

from options import *
from model.hidden import Hidden
from average_meter import AverageMeter


def normalize_early_stop_config(train_options: TrainingOptions) -> tuple[int, float]:
    early_stop_patience = max(0, int(getattr(train_options, 'early_stop_patience', 0)))
    early_stop_min_delta = max(0.0, float(getattr(train_options, 'early_stop_min_delta', 0.0)))
    return early_stop_patience, early_stop_min_delta


def restore_early_stop_state(
    validation_history_path: str,
    best_summary_path: str,
    early_stop_min_delta: float,
) -> tuple[float, int, int, str]:
    best_bitwise_error = float('inf')
    best_epoch = 0
    epochs_without_improvement = 0

    if os.path.exists(validation_history_path):
        try:
            processed_rows = 0
            with open(validation_history_path, 'r', encoding='utf-8', newline='') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    epoch_text = row.get('epoch')
                    bitwise_text = row.get('bitwise-error')
                    if not epoch_text or not bitwise_text:
                        continue

                    current_epoch = int(float(epoch_text))
                    current_bitwise_error = float(bitwise_text)
                    improved = current_bitwise_error < (best_bitwise_error - early_stop_min_delta)
                    if improved:
                        best_bitwise_error = current_bitwise_error
                        best_epoch = current_epoch
                        epochs_without_improvement = 0
                    else:
                        epochs_without_improvement += 1
                    processed_rows += 1

            if processed_rows > 0:
                return best_bitwise_error, best_epoch, epochs_without_improvement, 'validation.csv'
        except Exception as e:
            logging.info(f'Could not restore early stopping state from validation.csv: {e}')

    if os.path.exists(best_summary_path):
        try:
            with open(best_summary_path, 'r', encoding='utf-8') as f:
                best_data = json.load(f)
            best_bitwise_error = float(best_data.get('best_bitwise_error', best_bitwise_error))
            best_epoch = int(best_data.get('best_epoch', best_epoch))
            return best_bitwise_error, best_epoch, 0, 'best_checkpoint.json'
        except Exception as e:
            logging.info(f'Could not load best checkpoint metadata: {e}')

    return best_bitwise_error, best_epoch, epochs_without_improvement, 'fresh-start'


def train(model: Hidden,
          device: torch.device,
          hidden_config: HiDDenConfiguration,
          train_options: TrainingOptions,
          this_run_folder: str,
          tb_logger):
    """
    Trains the HiDDeN model
    :param model: The model
    :param device: torch.device object, usually this is GPU (if avaliable), otherwise CPU.
    :param hidden_config: The network configuration
    :param train_options: The training settings
    :param this_run_folder: The parent folder for the current training run to store training artifacts/results/logs.
    :param tb_logger: TensorBoardLogger object which is a thin wrapper for TensorboardX logger.
                Pass None to disable TensorboardX logging
    :return:
    """

    train_data, val_data = utils.get_data_loaders(hidden_config, train_options)
    file_count = len(train_data.dataset)
    if file_count % train_options.batch_size == 0:
        steps_in_epoch = file_count // train_options.batch_size
    else:
        steps_in_epoch = file_count // train_options.batch_size + 1

    print_each = 10
    images_to_save = 8
    saved_images_size = (512, 512)
    checkpoints_folder = os.path.join(this_run_folder, 'checkpoints')
    best_checkpoint_path = os.path.join(
        checkpoints_folder, f'{train_options.experiment_name}--best-bitwise.pyt'
    )
    best_summary_path = os.path.join(this_run_folder, 'best_checkpoint.json')
    validation_history_path = os.path.join(this_run_folder, 'validation.csv')

    early_stop_patience, early_stop_min_delta = normalize_early_stop_config(train_options)
    best_bitwise_error, best_epoch, epochs_without_improvement, restored_state_source = restore_early_stop_state(
        validation_history_path,
        best_summary_path,
        early_stop_min_delta,
    )

    if best_epoch > 0:
        logging.info(
            'Restored early stopping state from {}: epoch={} bitwise-error={:.6f} stale={}'.format(
                restored_state_source,
                best_epoch,
                best_bitwise_error,
                epochs_without_improvement,
            )
        )

    logging.info(
        'Early stopping config: patience={} min_delta={:.6f}'.format(
            early_stop_patience, early_stop_min_delta
        )
    )

    for epoch in range(train_options.start_epoch, train_options.number_of_epochs + 1):
        logging.info('\nStarting epoch {}/{}'.format(epoch, train_options.number_of_epochs))
        logging.info('Batch size = {}\nSteps in epoch = {}'.format(train_options.batch_size, steps_in_epoch))
        training_losses = defaultdict(AverageMeter)
        epoch_start = time.time()
        step = 1
        for image, _ in train_data:
            image = image.to(device, non_blocking=True)
            message = image.new_empty((image.shape[0], hidden_config.message_length)).bernoulli_(0.5)
            losses, _ = model.train_on_batch([image, message])

            for name, loss in losses.items():
                training_losses[name].update(loss)
            if step % print_each == 0 or step == steps_in_epoch:
                logging.info(
                    'Epoch: {}/{} Step: {}/{}'.format(epoch, train_options.number_of_epochs, step, steps_in_epoch))
                utils.log_progress(training_losses)
                logging.info('-' * 40)
            step += 1

        train_duration = time.time() - epoch_start
        logging.info('Epoch {} training duration {:.2f} sec'.format(epoch, train_duration))
        logging.info('-' * 40)
        utils.write_losses(os.path.join(this_run_folder, 'train.csv'), training_losses, epoch, train_duration)
        if tb_logger is not None:
            tb_logger.save_losses(training_losses, epoch)
            tb_logger.save_grads(epoch)
            tb_logger.save_tensors(epoch)

        first_iteration = True
        validation_losses = defaultdict(AverageMeter)
        logging.info('Running validation for epoch {}/{}'.format(epoch, train_options.number_of_epochs))
        for image, _ in val_data:
            image = image.to(device, non_blocking=True)
            message = image.new_empty((image.shape[0], hidden_config.message_length)).bernoulli_(0.5)
            losses, (encoded_images, noised_images, decoded_messages) = model.validate_on_batch([image, message])
            for name, loss in losses.items():
                validation_losses[name].update(loss)
            if first_iteration:
                if hidden_config.enable_fp16:
                    image = image.float()
                    encoded_images = encoded_images.float()
                utils.save_images(image.cpu()[:images_to_save, :, :, :],
                                  encoded_images[:images_to_save, :, :, :].cpu(),
                                  epoch,
                                  os.path.join(this_run_folder, 'images'), resize_to=saved_images_size)
                first_iteration = False

        utils.log_progress(validation_losses)
        logging.info('-' * 40)
        utils.save_checkpoint(model, train_options.experiment_name, epoch, checkpoints_folder)
        utils.write_losses(os.path.join(this_run_folder, 'validation.csv'), validation_losses, epoch,
                           time.time() - epoch_start)

        current_bitwise_error = None
        for loss_name, loss_meter in validation_losses.items():
            if loss_name.strip() == 'bitwise-error':
                current_bitwise_error = float(loss_meter.avg)
                break

        if current_bitwise_error is None:
            logging.info('Validation did not report bitwise-error; skipping best-checkpoint update.')
            continue

        improved = current_bitwise_error < (best_bitwise_error - early_stop_min_delta)
        if improved:
            best_bitwise_error = current_bitwise_error
            best_epoch = epoch
            epochs_without_improvement = 0

            epoch_checkpoint_path = os.path.join(
                checkpoints_folder, f'{train_options.experiment_name}--epoch-{epoch}.pyt'
            )
            if os.path.exists(epoch_checkpoint_path):
                shutil.copy2(epoch_checkpoint_path, best_checkpoint_path)
            with open(best_summary_path, 'w', encoding='utf-8') as f:
                json.dump(
                    {
                        'best_epoch': int(best_epoch),
                        'best_bitwise_error': float(best_bitwise_error),
                        'metric': 'bitwise-error',
                        'checkpoint': os.path.basename(best_checkpoint_path),
                    },
                    f,
                    indent=2,
                )
            logging.info(
                'New best checkpoint at epoch {} with bitwise-error {:.6f}'.format(
                    best_epoch, best_bitwise_error
                )
            )
        else:
            epochs_without_improvement += 1
            logging.info(
                'No improvement on bitwise-error (current {:.6f}, best {:.6f}, stale {}/{})'.format(
                    current_bitwise_error,
                    best_bitwise_error,
                    epochs_without_improvement,
                    early_stop_patience if early_stop_patience > 0 else 0,
                )
            )

        if early_stop_patience > 0 and epochs_without_improvement >= early_stop_patience:
            logging.info(
                'Early stopping triggered at epoch {}. Best epoch {} with bitwise-error {:.6f}.'.format(
                    epoch, best_epoch, best_bitwise_error
                )
            )
            break
