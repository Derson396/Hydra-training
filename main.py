import os
import pprint
import argparse
import torch
import pickle
import utils
import logging
import sys

from options import *
from model.hidden import Hidden
from noise_layers.noiser import Noiser
from noise_argparser import NoiseArgParser

from train import train


def main():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True

    parent_parser = argparse.ArgumentParser(description='Training of Hydra watermarking models')
    subparsers = parent_parser.add_subparsers(dest='command', help='Sub-parser for commands')
    new_run_parser = subparsers.add_parser('new', help='starts a new run')
    new_run_parser.add_argument('--data-dir', '-d', required=True,default='coco2017', type=str,
                                help='The directory where the data is stored.')
    new_run_parser.add_argument('--batch-size', '-b', required=True, type=int, help='The batch size.')
    new_run_parser.add_argument('--epochs', '-e', default=500, type=int, help='Number of epochs to run the simulation.')
    new_run_parser.add_argument('--name', required=True, type=str, help='The name of the experiment.')

    new_run_parser.add_argument('--size', '-s', default=256, type=int,
                                help='The size of the images (images are square so this is height and width).')
    new_run_parser.add_argument('--block-size', default=32, type=int,
                                help='Block size in pixels for block-wise embedding/decoding. Use 0 to disable.')
    new_run_parser.add_argument('--block-context', default=8, type=int,
                                help='Extra reflected context around each block before encoding. Use 0 to keep tiles isolated.')
    new_run_parser.add_argument('--message', '-m', default=64, type=int, help='The length in bits of the watermark.')
    new_run_parser.add_argument('--majority-loss', default=1, type=float,
                                help='Weight of auxiliary per-block consistency loss that improves majority decoding.')
    new_run_parser.add_argument('--seam-loss', default=0.1, type=float,
                                help='Weight of seam continuity loss that penalizes visible block boundaries.')
    new_run_parser.add_argument('--encoder-loss-weight', default=0.7, type=float,
                                help='Weight of image reconstruction loss (lower values prioritize message learning).')
    new_run_parser.add_argument('--decoder-loss-weight', default=1.0, type=float,
                                help='Weight of message decoding loss.')
    new_run_parser.add_argument('--adversarial-loss-weight', default=1e-3, type=float,
                                help='Weight of adversarial loss term from discriminator.')
    new_run_parser.add_argument('--use-vgg', action='store_true',
                                help='Use global VGG perceptual loss for image quality instead of pixel MSE.')
    new_run_parser.add_argument('--early-stop-patience', default=12, type=int,
                                help='Stop training if validation bitwise-error does not improve for N epochs. 0 disables early stopping.')
    new_run_parser.add_argument('--early-stop-min-delta', default=5e-4, type=float,
                                help='Minimum validation bitwise-error decrease to count as improvement.')
    new_run_parser.add_argument('--continue-from-folder', '-c', default='', type=str,
                                help='The folder from where to continue a previous run. Leave blank if you are starting a new experiment.')
    # parser.add_argument('--tensorboard', dest='tensorboard', action='store_true',
    #                     help='If specified, use adds a Tensorboard log. On by default')
    new_run_parser.add_argument('--tensorboard', action='store_true',
                                help='Use to switch on Tensorboard logging.')
    new_run_parser.add_argument('--enable-fp16', dest='enable_fp16', action='store_true',
                                help='Enable mixed-precision training.')

    new_run_parser.add_argument('--noise', nargs='*', action=NoiseArgParser,
                                help="Noise layers configuration. Use quotes when specifying configuration, e.g. 'cropout((0.55, 0.6), (0.55, 0.6))'")

    new_run_parser.set_defaults(tensorboard=False)
    new_run_parser.set_defaults(enable_fp16=False)

    continue_parser = subparsers.add_parser('continue', help='Continue a previous run')
    continue_parser.add_argument('--folder', '-f', required=True, type=str,
                                 help='Continue from the last checkpoint in this folder.')
    continue_parser.add_argument('--data-dir', '-d', required=False, type=str,
                                 help='The directory where the data is stored. Specify a value only if you want to override the previous value.')
    continue_parser.add_argument('--epochs', '-e', required=False, type=int,
                                help='Number of epochs to run the simulation. Specify a value only if you want to override the previous value.')
    continue_parser.add_argument('--early-stop-patience', required=False, type=int,
                                 help='Override early stopping patience for continued training.')
    continue_parser.add_argument('--early-stop-min-delta', required=False, type=float,
                                 help='Override early stopping min delta for continued training.')
    # continue_parser.add_argument('--tensorboard', action='store_true',
    #                             help='Override the previous setting regarding tensorboard logging.')

    args = parent_parser.parse_args()
    checkpoint = None
    loaded_checkpoint_file_name = None

    if args.command == 'continue':
        this_run_folder = args.folder
        options_file = os.path.join(this_run_folder, 'options-and-config.pickle')
        train_options, hidden_config, noise_config = utils.load_options(options_file)
        checkpoint, loaded_checkpoint_file_name = utils.load_last_checkpoint(os.path.join(this_run_folder, 'checkpoints'))
        train_options.start_epoch = checkpoint['epoch'] + 1
        if args.data_dir is not None:
            train_options.train_folder = os.path.join(args.data_dir, 'train')
            train_options.validation_folder = os.path.join(args.data_dir, 'val')
        if args.epochs is not None:
            if train_options.start_epoch < args.epochs:
                train_options.number_of_epochs = args.epochs
            else:
                print(f'Command-line specifies of number of epochs = {args.epochs}, but folder={args.folder} '
                      f'already contains checkpoint for epoch = {train_options.start_epoch}.')
                exit(1)
        if args.early_stop_patience is not None:
            train_options.early_stop_patience = args.early_stop_patience
        if args.early_stop_min_delta is not None:
            train_options.early_stop_min_delta = args.early_stop_min_delta

    else:
        assert args.command == 'new'
        start_epoch = 1
        train_options = TrainingOptions(
            batch_size=args.batch_size,
            number_of_epochs=args.epochs,
            train_folder=os.path.join(args.data_dir, 'train'),
            validation_folder=os.path.join(args.data_dir, 'val'),
            runs_folder=os.path.join('.', 'runs'),
            start_epoch=start_epoch,
            experiment_name=args.name,
            early_stop_patience=args.early_stop_patience,
            early_stop_min_delta=args.early_stop_min_delta,
        )

        noise_config = args.noise if args.noise is not None else []
        hidden_config = HiDDenConfiguration(H=args.size, W=args.size,
                                            message_length=args.message,
                                            encoder_blocks=7, encoder_channels=64,
                                            decoder_blocks=7, decoder_channels=64,
                                            block_size=args.block_size,
                                            block_context=args.block_context,
                                            use_discriminator=True,
                                            use_vgg=args.use_vgg,
                                            discriminator_blocks=3, discriminator_channels=64,
                                            decoder_loss=args.decoder_loss_weight,
                                            encoder_loss=args.encoder_loss_weight,
                                            adversarial_loss=args.adversarial_loss_weight,
                                            majority_loss=args.majority_loss,
                                            seam_loss=args.seam_loss,
                                            enable_fp16=args.enable_fp16
                                            )

        this_run_folder = utils.create_folder_for_run(train_options.runs_folder, args.name)
        with open(os.path.join(this_run_folder, 'options-and-config.pickle'), 'wb+') as f:
            pickle.dump(train_options, f)
            pickle.dump(noise_config, f)
            pickle.dump(hidden_config, f)


    logging.basicConfig(level=logging.INFO,
                        format='%(message)s',
                        handlers=[
                            logging.FileHandler(os.path.join(this_run_folder, f'{train_options.experiment_name}.log')),
                            logging.StreamHandler(sys.stdout)
                        ])
    if (args.command == 'new' and args.tensorboard) or \
            (args.command == 'continue' and os.path.isdir(os.path.join(this_run_folder, 'tb-logs'))):
        logging.info('Tensorboard is enabled. Creating logger.')
        from tensorboard_logger import TensorBoardLogger
        tb_logger = TensorBoardLogger(os.path.join(this_run_folder, 'tb-logs'))
    else:
        tb_logger = None

    noiser = Noiser(noise_config, device)
    model = Hidden(hidden_config, device, noiser, tb_logger)

    if args.command == 'continue':
        # if we are continuing, we have to load the model params
        assert checkpoint is not None
        logging.info(f'Loading checkpoint from file {loaded_checkpoint_file_name}')
        utils.model_from_checkpoint(model, checkpoint)

    logging.info('HiDDeN model: {}\n'.format(model.to_stirng()))
    logging.info('Model Configuration:\n')
    logging.info(pprint.pformat(vars(hidden_config)))
    logging.info('\nNoise configuration:\n')
    logging.info(pprint.pformat(str(noise_config)))
    logging.info('\nTraining train_options:\n')
    logging.info(pprint.pformat(vars(train_options)))

    train(model, device, hidden_config, train_options, this_run_folder, tb_logger)


if __name__ == '__main__':
    main()
